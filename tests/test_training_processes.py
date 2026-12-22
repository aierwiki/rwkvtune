"""The helper that starts training processes for tests (training_processes.py): with fewer GPUs than the largest of the
runs that are compared has processes, every process is started without GPUs; otherwise as this process is. A run whose
rendezvous port was taken before its rank 0 listened on it starts again on another.

Before 2026-12-23 the processes were always started as this process is. On a machine with one GPU the process of
rank 1 asked for a second GPU and failed, and the process of rank 0 waited for it until the timeout: the tests of
data-parallel and pipeline training (test_vision_reader_dp, _pp, _strip, _boundary) failed or hung there. And a run
whose port was taken failed (EADDRINUSE; test_vision_reader_pp on an L4, 12-23)."""
import json
import os
import socket
import sys

import pytest
import torch

import training_processes
from training_processes import PORT_TAKEN, gpus_for, launch, launch_all, port_taken, started_for


def gpus(monkeypatch, n):
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: n)


@pytest.mark.parametrize('have, most, hidden', [(0, 1, False), (0, 4, False),            # no GPU: as it is (the CPU)
                                                (1, 1, False), (2, 2, False), (4, 4, False), (8, 4, False),   # enough
                                                (1, 2, True), (2, 3, True), (2, 4, True), (3, 4, True)])     # too few
@pytest.mark.parametrize('before', [None, '0', '0,1'])
def test_the_environment_processes_are_started_in(monkeypatch, have, most, hidden, before):
    gpus(monkeypatch, have)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    if before is not None:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', before)
    assert gpus_for(most) == (not hidden)
    with started_for(most):
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ('' if hidden else before)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == before
    with pytest.raises(RuntimeError), started_for(most):   # also when starting them fails
        raise RuntimeError
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == before


def _report(rank, world, out):
    with open(f'{out}.{world}.{rank}.json', 'w') as f:
        json.dump({'visible': os.environ.get('CUDA_VISIBLE_DEVICES'), 'cuda': torch.cuda.is_available(),
                   'rank': os.environ.get('RANK')}, f)


def reports(out, world):
    return [json.load(open(f'{out}.{world}.{rank}.json')) for rank in range(world)]


def test_processes_are_started_without_gpus_where_there_are_too_few(tmp_path, monkeypatch):
    out = str(tmp_path / 'r')
    gpus(monkeypatch, 1)   # as a machine with one GPU sees it
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    launch(_report, 2, out)
    assert reports(out, 2) == [{'visible': '', 'cuda': False, 'rank': '0'}, {'visible': '', 'cuda': False, 'rank': '1'}]
    launch(_report, 1, out, most=2)   # a run of one process that is compared with one of two: on the CPU as well
    assert reports(out, 1) == [{'visible': '', 'cuda': False, 'rank': None}]
    launch_all((_report, 1, out + 'a'), (_report, 2, out + 'a'))   # the runs of one call: all of them
    assert [r['visible'] for r in reports(out + 'a', 1) + reports(out + 'a', 2)] == ['', '', '']
    launch_all((_report, 1, out + 'b'), most=4)
    assert reports(out + 'b', 1)[0]['visible'] == ''
    assert 'CUDA_VISIBLE_DEVICES' not in os.environ   # this process: as before


def test_processes_are_started_as_this_one_where_the_gpus_suffice(tmp_path, monkeypatch):
    out = str(tmp_path / 'r')
    here = {'visible': os.environ.get('CUDA_VISIBLE_DEVICES'), 'cuda': torch.cuda.is_available()}
    count = torch.cuda.device_count()
    for have in (0, 2, 8):   # none, enough: nothing is hidden (what the processes then find is this machine's)
        gpus(monkeypatch, have)
        launch(_report, 2, out)
        launch_all((_report, 1, out + 'a'), (_report, 2, out + 'a'), most=2)
        for r in reports(out, 2) + reports(out + 'a', 1) + reports(out + 'a', 2):
            assert {k: r[k] for k in here} == here
    monkeypatch.undo()
    assert torch.cuda.device_count() == count and training_processes.gpus_for(1)


L4_TAKEN = ('The server socket has failed to listen on any local network address. port: 43301, useIpv6: false, code: -98, '
            'name: EADDRINUSE, message: address already in use')   # torch 2.14 on the L4, 12-23


def test_what_a_taken_port_looks_like():
    before = RuntimeError('The server socket has failed to bind to [::]:29500 (errno: 98 - Address already in use).')
    assert port_taken(torch.distributed.DistNetworkError(L4_TAKEN)) and port_taken(RuntimeError(L4_TAKEN)) and port_taken(before)
    try:
        try:
            raise RuntimeError(L4_TAKEN)
        except RuntimeError as error:
            raise ValueError('while the trainer started') from error
    except ValueError as chained:
        assert port_taken(chained)
    assert not port_taken(RuntimeError('Connection refused')) and not port_taken(ValueError('address already in use'))
    assert not port_taken(None)


def _rendezvous(rank, world, out):
    import torch.distributed as dist
    dist.init_process_group('gloo')
    total = torch.ones(1) * (rank + 1)
    dist.all_reduce(total)
    with open(f'{out}.{rank}', 'w') as f:
        f.write(str(int(total.item())))
    dist.destroy_process_group()


def _taken_at_first(rank, world, out):
    """Rank 0 of the first attempt fails as a rendezvous whose port was taken does (the other rank waits for it)."""
    if rank == 0 and not os.path.exists(out + '.tried'):
        open(out + '.tried', 'w').close()
        raise torch.distributed.DistNetworkError(L4_TAKEN)
    _rendezvous(rank, world, out)


def test_a_run_whose_port_is_taken_starts_again_on_another(tmp_path, monkeypatch):
    monkeypatch.setattr(training_processes, 'ATTEMPTS', 1)   # as before 12-23: the run fails
    with pytest.raises(AssertionError, match=f'{PORT_TAKEN}, -9'):
        launch(_taken_at_first, 2, str(tmp_path / 'once'), timeout=120)
    monkeypatch.undo()
    launch(_taken_at_first, 2, str(tmp_path / 'again'), timeout=120)
    assert [(tmp_path / f'again.{rank}').read_text() for rank in (0, 1)] == ['3', '3']
    launch_all((_taken_at_first, 2, str(tmp_path / 'a')), (_rendezvous, 2, str(tmp_path / 'b')), timeout=120)   # the other run goes on
    assert [(tmp_path / f'{run}.{rank}').read_text() for run in 'ab' for rank in (0, 1)] == ['3'] * 4


@pytest.mark.skipif(sys.platform != 'linux', reason="where something listens on the port (IPv4), macOS's rendezvous "
                    'listens beside it on IPv6 and waits for the other rank instead of failing')
def test_a_port_in_use_when_rank_0_listens_on_it(tmp_path, monkeypatch):
    """With a real port in use (Linux): the rendezvous fails as on the L4, and the run starts again on another port."""
    taken = socket.socket()
    try:
        taken.bind(('0.0.0.0', 0))
    except PermissionError:
        pytest.skip('local TCP sockets are not permitted here (gloo needs them)')
    taken.listen()
    given, real = iter([taken.getsockname()[1]] * 2), training_processes.free_port
    monkeypatch.setattr(training_processes, 'free_port', lambda: next(given, None) or real())
    try:
        with monkeypatch.context() as m:
            m.setattr(training_processes, 'ATTEMPTS', 1)
            with pytest.raises(AssertionError, match=f'{PORT_TAKEN}, -9'):
                launch(_rendezvous, 2, str(tmp_path / 'once'), timeout=120)
        launch(_rendezvous, 2, str(tmp_path / 'again'), timeout=120)
        assert next(given, None) is None   # the first port it was given was in use, the second not
    finally:
        taken.close()
    assert [(tmp_path / f'again.{rank}').read_text() for rank in (0, 1)] == ['3', '3']
