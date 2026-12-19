"""The WKV operator loader must not use a collective (12-19).

rwkvtune/models/rwkv7/operators/wkv_loader.py `_load_extension` used to build on rank 0, then call a global
dist.barrier() before the other ranks loaded. A rank whose first WKV call comes while another rank does something else
then waits forever. With pipeline parallelism that is every run on GPUs: stage 0 stood at the barrier after its first
layers while stage 1 waited for stage 0's activations (2 x RTX 5090, benchmarks/pp_check.py, both processes stuck,
py-spy: rank 0 in wkv_loader._barrier, rank 1 in pipeline Comm.wait). Here rank 0 alone loads an extension (the build
itself stubbed) while rank 1 takes part in no collective: rank 0 must finish."""
import multiprocessing as mp
import os
import time

import pytest
import torch

from test_vision_reader_dp import free_port


def _rank(rank, port, tmp, ext_dir):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='2', MASTER_ADDR='127.0.0.1',
                      MASTER_PORT=str(port), TORCH_EXTENSIONS_DIR=ext_dir)
    import torch.distributed as dist
    import torch.utils.cpp_extension as cpp_ext
    from rwkvtune.models.rwkv7.operators import wkv_loader
    cpp_ext.load = lambda name, **kw: (time.sleep(0.2), f'module {name}')[1]   # the build, stubbed
    dist.init_process_group('gloo', rank=rank, world_size=2)
    done = os.path.join(tmp, f'done{rank}')
    if rank == 0:
        module, seconds = wkv_loader._load_extension('wkv_stub', [])
        assert module == 'module wkv_stub' and seconds >= 0
        open(done, 'w').close()
    else:
        # rank 1 is busy elsewhere (in a pipeline: waiting for stage 0's activations) - no collective here
        t0 = time.time()
        while not os.path.exists(os.path.join(tmp, 'done0')):
            if time.time() - t0 > 30:
                os._exit(3)   # rank 0 never finished loading: it is blocked in a collective
            time.sleep(0.1)
        module, _ = wkv_loader._load_extension('wkv_stub', [])   # its own first call, later
        assert module == 'module wkv_stub'
        open(done, 'w').close()
    os._exit(0)   # no destroy_process_group: that would be a collective-like handshake


def test_one_rank_loads_the_operator_while_the_other_is_busy(tmp_path):
    port = free_port()
    ctx = mp.get_context('spawn')
    ext = tmp_path / 'ext'
    ext.mkdir()
    procs = [ctx.Process(target=_rank, args=(r, port, str(tmp_path), str(ext))) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(90)
    for p in procs:
        if p.is_alive():
            p.kill()
            p.join()
    assert [p.exitcode for p in procs] == [0, 0], [p.exitcode for p in procs]
    assert (tmp_path / 'done0').exists() and (tmp_path / 'done1').exists()
