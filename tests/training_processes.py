"""Training processes started by tests as torchrun starts them (the tests of data-parallel and pipeline training).

Where the machine has GPUs each process of a run trains on the GPU of its rank (rwkvtune.vision.reader.parallel and
pipeline), so a run of N processes needs N of them. On a machine with some GPUs but fewer than that, the process whose
rank has no GPU failed at once and its partners waited for it until the timeout (2026-12-23, an L4: one GPU, every one
of these tests failed or ran into its timeout).

Runs whose results are compared have to be on the same kind of device, so the decision is taken for all of them at
once: ``most`` is the number of processes of the largest of them (by default, the largest run of the call). With fewer
GPUs than ``most`` the processes are started without any (CUDA_VISIBLE_DEVICES empty) and train on the CPU over gloo,
as on a machine that has none. With enough GPUs, and with none, nothing changes.

A run's rendezvous port is one that was free when ``free_port`` asked, and its rank 0 listens on it a few seconds later,
when it has started. In between something else can take it: on an L4 (2026-12-23) a run of test_vision_reader_pp failed
so ("failed to listen ... EADDRINUSE"), once in some hundreds of runs. A rank whose rendezvous fails so exits with
``PORT_TAKEN``, and the run starts again on another port (``ATTEMPTS`` in all); PyTorch's own tests do the same
(``retry_on_connect_failures``). Nothing has been done then: the ranks were still waiting for each other."""
import contextlib
import multiprocessing as mp
import os
import socket
import sys
import time

import pytest
import torch


PORT_TAKEN = 75   # the exit code of a rank whose rendezvous port was taken before it listened on it (EX_TEMPFAIL)
ATTEMPTS = 3


def port_taken(error):
    """Whether this error, or one it came from, is a rendezvous that could not listen on its port: in use."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, RuntimeError) and 'address already in use' in str(error).lower():
            return True
        error = error.__cause__ or error.__context__
    return False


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
    try:
        fn(rank, world, *args)
    except Exception as error:   # noqa: B902 - only the one kind is handled here
        if world > 1 and port_taken(error):
            print(f'rank {rank}: port {port} was taken before the run could listen on it; it starts again on another '
                  f'({error})', file=sys.stderr, flush=True)
            os._exit(PORT_TAKEN)
        raise


def launch(fn, world, *args, timeout=600, most=None):
    """fn(rank, world, *args) in `world` fresh processes, as torchrun would start them (no environment for 1).
    most: the processes of the largest run that this one is compared with (default: its own)."""
    launch_all((fn, world, *args), timeout=timeout, most=most)


def launch_all(*runs, timeout=600, most=None):
    """Several independent runs at once, each as launch() starts it (its own port, torchrun-style environment).
    runs: (fn, world, *args). A process that fails ends its run at once: its partners would otherwise wait for it
    until the collective timeout. A run whose port was taken (``PORT_TAKEN``) starts again on another. most: the
    processes of the largest run that these are compared with (default: the largest of them)."""
    ctx = mp.get_context('spawn')
    gpus = most or max(world for _, world, *_ in runs)

    def start(fn, world, *args):
        port = free_port() if world > 1 else 0
        procs = [ctx.Process(target=_entry, args=(fn, r, world, port, tuple(args))) for r in range(world)]
        with started_for(gpus):
            for proc in procs:
                proc.start()
        return procs

    groups = [start(*run) for run in runs]
    attempts = [1] * len(runs)
    deadline = time.time() + timeout
    while time.time() < deadline:
        alive = any(proc.is_alive() for procs in groups for proc in procs)   # before the codes are read: see below
        again = False
        for i, procs in enumerate(groups):
            codes = [proc.exitcode for proc in procs]
            if all(c in (None, 0) for c in codes):
                continue
            for proc in procs:
                if proc.is_alive():
                    proc.kill()
            if PORT_TAKEN in codes and attempts[i] < ATTEMPTS:
                for proc in procs:
                    proc.join()
                attempts[i] += 1
                groups[i] = start(*runs[i])
                again = True
        if not alive and not again:   # every process had ended before its code was read: nothing is left to start
            break
        time.sleep(0.2)
    for procs in groups:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
            proc.join()
    codes = [[proc.exitcode for proc in procs] for procs in groups]
    assert all(c == [0] * len(c) for c in codes), (codes, attempts)
