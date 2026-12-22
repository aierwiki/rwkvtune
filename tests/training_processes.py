"""Training processes started by tests as torchrun starts them (the tests of data-parallel and pipeline training).

Where the machine has GPUs each process of a run trains on the GPU of its rank (rwkvtune.vision.reader.parallel and
pipeline), so a run of N processes needs N of them. On a machine with some GPUs but fewer than that, the process whose
rank has no GPU failed at once and its partners waited for it until the timeout (2026-12-23, an L4: one GPU, every one
of these tests failed or ran into its timeout).

Runs whose results are compared have to be on the same kind of device, so the decision is taken for all of them at
once: ``most`` is the number of processes of the largest of them (by default, the largest run of the call). With fewer
GPUs than ``most`` the processes are started without any (CUDA_VISIBLE_DEVICES empty) and train on the CPU over gloo,
as on a machine that has none. With enough GPUs, and with none, nothing changes."""
import contextlib
import multiprocessing as mp
import os
import socket
import time

import pytest
import torch


def free_port():
    s = socket.socket()
    try:
        s.bind(('127.0.0.1', 0))
    except PermissionError:
        pytest.skip('local TCP sockets are not permitted here (gloo needs them)')
    port = s.getsockname()[1]
    s.close()
    return port


def gpus_for(most):
    """Whether processes of runs of up to ``most`` processes are started with the GPUs of this machine."""
    return not 0 < torch.cuda.device_count() < most


@contextlib.contextmanager
def started_for(most):
    """The environment for starting the processes of runs of up to ``most`` processes: this process's own, or without
    GPUs where there are fewer than ``most`` (a spawned interpreter starts with the environment of the moment)."""
    if gpus_for(most):
        yield
        return
    saved = os.environ.get('CUDA_VISIBLE_DEVICES')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    try:
        yield
    finally:
        if saved is None:
            del os.environ['CUDA_VISIBLE_DEVICES']
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = saved


def _entry(fn, rank, world, port, args):
    for k in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
        os.environ.pop(k, None)
    if world > 1:
        os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world), MASTER_ADDR='127.0.0.1',
                          MASTER_PORT=str(port))
    torch.set_num_threads(1)
    fn(rank, world, *args)


def launch(fn, world, *args, timeout=600, most=None):
    """fn(rank, world, *args) in `world` fresh processes, as torchrun would start them (no environment for 1).
    most: the processes of the largest run that this one is compared with (default: its own)."""
    port = free_port() if world > 1 else 0
    ctx = mp.get_context('spawn')
    procs = [ctx.Process(target=_entry, args=(fn, r, world, port, args)) for r in range(world)]
    with started_for(most or world):
        for p in procs:
            p.start()
    for p in procs:
        p.join(timeout)
    for p in procs:
        if p.is_alive():
            p.kill()
    assert [p.exitcode for p in procs] == [0] * world, [p.exitcode for p in procs]


def launch_all(*runs, timeout=600, most=None):
    """Several independent runs at once, each as launch() starts it (its own port, torchrun-style environment).
    runs: (fn, world, *args). A process that fails ends its run at once: its partners would otherwise wait for it
    until the collective timeout. most: the processes of the largest run that these are compared with (default: the
    largest of them)."""
    ctx = mp.get_context('spawn')
    groups = []
    with started_for(most or max(world for _, world, *_ in runs)):
        for fn, world, *args in runs:
            port = free_port() if world > 1 else 0
            procs = [ctx.Process(target=_entry, args=(fn, r, world, port, tuple(args))) for r in range(world)]
            for proc in procs:
                proc.start()
            groups.append(procs)
    deadline = time.time() + timeout
    while any(proc.is_alive() for procs in groups for proc in procs) and time.time() < deadline:
        for procs in groups:
            if any(proc.exitcode not in (None, 0) for proc in procs):
                for proc in procs:
                    proc.kill()
        time.sleep(0.2)
    for procs in groups:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
            proc.join()
    codes = [[proc.exitcode for proc in procs] for procs in groups]
    assert all(c == [0] * len(c) for c in codes), codes
