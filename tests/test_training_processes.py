"""The helper that starts training processes for tests (training_processes.py): with fewer GPUs than the largest of the
runs that are compared has processes, every process is started without GPUs; otherwise as this process is.

Before 2026-12-23 the processes were always started as this process is. On a machine with one GPU the process of
rank 1 asked for a second GPU and failed, and the process of rank 0 waited for it until the timeout: the tests of
data-parallel and pipeline training (test_vision_reader_dp, _pp, _strip, _boundary) failed or hung there."""
import json
import os

import pytest
import torch

import training_processes
from training_processes import gpus_for, launch, launch_all, started_for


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
