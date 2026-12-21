"""Pipeline-parallel reader training (rwkvtune.vision.reader.pipeline), CPU and gloo, on the tiny random RWKV-7 of
test_vision_reader (3 layers, state-channel layers 1 and 2, LoRA, prefix, second look, moving average; micro-batches
with a text-only sample, an image-first sample, a multi-turn sample and, in the 4-micro-batch runs, a re-read sample
with two images, test_vision_reader_dp.plan).

The trainer's own main() runs with the model and the data swapped for tiny ones. Findings this pins down:

- Pipeline parallel is bit-identical to one process, step after step: every step's gradients as the optimizer gets
  them, weights, optimizer state, moving average, logged loss and gradient norm. For two stages split after layer 1
  (both state layers remote) and after layer 2 (one local, one remote), for three stages (a middle stage; state
  vectors and LoRA rows sent straight to a non-neighbour), with 4 micro-batches per step in flight at once and with
  the one-at-a-time schedule. It is exact, not close: every stage runs the same operations on the same values, the
  layer mix is continued stage after stage in the same order, and every gradient reaches the same nodes in the same
  accumulation order (the autograd engine adds later layers' contributions first; a later stage sends their sum).
- Checkpoints resume across one process, pipeline parallel and data parallel, bit-identically.
- Data parallel x pipeline parallel (4 processes, 2 x 2) with one micro-batch per replica is bit-identical to one
  process, as data parallel alone is (test_vision_reader_dp).
- The pieces: the layer-mix gradient equals autograd's, a stage's block loop equals the whole model's, a LoRA shard
  equals the whole LoRA on its layers, the memory-balanced split.

The spawned processes talk over local TCP (gloo); where that is not permitted (some sandboxes) those tests skip.
"""
import itertools
import os
import sys

import pytest
import torch

from test_vision_reader_dp import (SEED, STEPS, _entry, assert_equal, free_port, load, log_lines, plan,
                                  train_argv)


# ---------------------------------------------------------------- the trainer's main() on a tiny model, any stage
def backward_on_device_thread():
    """Every backward of this process on one persistent thread, as CUDA's autograd engine runs them on its device
    thread (on CPU it runs them on the calling thread): a checkpointed block's recomputation then enters and leaves
    autocast on another thread than the forwards, as on a GPU."""
    import queue
    import threading
    jobs, backward = queue.Queue(), torch.autograd.backward

    def device_thread():
        while True:
            fn, done = jobs.get()
            try:
                fn()
            except BaseException as e:   # re-raised in the caller
                done.error = e
            done.set()
    threading.Thread(target=device_thread, name='emulated-device-thread', daemon=True).start()

    def on_device_thread(*a, **k):
        done = threading.Event()
        done.error = None
        jobs.put((lambda: backward(*a, **k), done))
        done.wait()
        if done.error is not None:
            raise done.error
    torch.autograd.backward = on_device_thread


def gpu_like_autocast():
    """GPU numerics on CPU. The trainer's torch.autocast('cuda', bf16) as CPU bf16 autocast, so the reader runs in
    bf16 as on a GPU (on CPU autocast('cuda') is off); its two mechanisms are what the 12-19 GPU discrepancy came from:
    the bf16 casts of weights cached for the life of an autocast region, and the autocast state a backward replays.
    And the frozen RWKV in bf16 (the tiny model is converted where it is built), its WKV taking and returning bf16 as
    the CUDA kernel does (computed in fp32 inside), so its backward accumulates in bf16 as on a GPU. And every
    backward on its own thread (``backward_on_device_thread``)."""
    from rwkvtune.models.rwkv7 import model as rwkv7_model
    wkv = rwkv7_model.rwkv7_wkv

    def bf16_io(r, w, k, v, a, b, head_size=64, state=None, return_state=False):
        if r.dtype != torch.bfloat16:
            return wkv(r, w, k, v, a, b, head_size, state=state, return_state=return_state)
        out = wkv(*(t.float() for t in (r, w, k, v, a, b)), head_size, state=state, return_state=return_state)
        return (out[0].to(r.dtype), out[1]) if return_state else out.to(r.dtype)
    rwkv7_model.rwkv7_wkv = bf16_io
    backward_on_device_thread()
    orig = torch.autocast

    class CpuAutocast(orig):
        def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
            super().__init__('cpu' if device_type == 'cuda' else device_type, dtype=dtype, enabled=enabled,
                             cache_enabled=cache_enabled)
    torch.autocast = CpuAutocast


def _train_pp(rank, world, argv, n_micro, result, gpu_like=False):
    """train.main(argv) with the tiny model and plan(step, n_micro) as the data (one data stream per pipeline
    replica). Stage 0 (and a one-process run) saves its weights, optimizer state, the gradient of every step, the
    ShardStream arguments and how many blocks it recomputed to result.rank<r>.pt; a later stage its rank and
    recomputations. gpu_like: gpu_like_autocast()."""
    from rwkvtune.models.rwkv7 import model as rwkv7_model
    from rwkvtune.vision.reader import pipeline, train
    from rwkvtune.vision.reader.model import VisionReaderRWKV
    from rwkvtune.vision.reader.modules import Reader
    from test_vision_reader import C, L, FakeTower, tiny_rwkv

    models, opts, streams = [], [], []

    rwkv = (lambda: tiny_rwkv().to(torch.bfloat16)) if gpu_like else tiny_rwkv

    def build(rwkv_path, qwen_dir, recipe=None, device='cuda', stage=None):
        torch.manual_seed(0)
        reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
        with torch.no_grad():
            for p in reader.parameters():
                p.add_(0.02 * torch.randn_like(p))
        models.append(VisionReaderRWKV(rwkv(), FakeTower(), train.official_tokenizer(), reader, recipe))
        return models[-1]

    def load_stage_rwkv(path, lo, hi, first, last, device='cuda', dtype=torch.bfloat16):
        return pipeline.slice_rwkv(rwkv(), lo, hi, first, last)

    class Stream:   # ShardStream's place: this replica's share of every step's micro-batches, from step seed - SEED
        def __init__(self, files, seed=0, buffer=2048, rank=0, world=1):
            streams.append((seed, rank, world))
            self.step, self.rank, self.world = seed - SEED, rank, world

        def __iter__(self):
            for step in itertools.count(self.step):
                mbs = plan(step, n_micro)
                n = len(mbs) // self.world
                for mb in mbs[self.rank * n:(self.rank + 1) * n]:
                    yield mb, mb, {'pixel_values': None}

    class AdamW(torch.optim.AdamW):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.grads = []
            opts.append(self)

        def step(self, *a, **k):
            self.grads.append([None if p.grad is None else p.grad.clone()
                               for g in self.param_groups for p in g['params']])
            return super().step(*a, **k)

    recomputed = [0]

    def counting(checkpoint):
        def run(*a, **k):
            recomputed[0] += 1
            return checkpoint(*a, **k)
        return run

    if gpu_like:
        gpu_like_autocast()
    rwkv7_model.torch_checkpoint = counting(rwkv7_model.torch_checkpoint)
    pipeline.torch_checkpoint = counting(pipeline.torch_checkpoint)
    train.build, train.ShardStream = build, Stream
    pipeline.load_stage_rwkv = load_stage_rwkv
    train.expand_mix = lambda spec, log=print: []
    train.prefetcher = lambda rows, *a, **k: rows
    torch.optim.AdamW = AdamW
    train.main(argv)
    if world == 1:   # one process never touches torch.distributed (this harness imports pipeline itself)
        assert 'rwkvtune.vision.reader.parallel' not in sys.modules and not torch.distributed.is_initialized()
    if not models:   # a later pipeline stage
        torch.save({'later_stage': rank, 'recomputed': recomputed[0]}, f'{result}.rank{rank}.pt')
        return
    torch.save({'reader': models[0].reader.state_dict(), 'opt': opts[0].state_dict(), 'grads': opts[0].grads,
                'streams': streams, 'rwkv_blocks': [type(b).__name__ for b in models[0].rwkv.blocks],
                'recomputed': recomputed[0], 'rwkv_dtype': str(models[0].rwkv.emb.weight.dtype)},
               f'{result}.rank{rank}.pt')


def launch_all(*runs, timeout=600):
    """Several independent runs at once, each as launch() starts it (its own port, torchrun-style environment).
    runs: (fn, world, *args). A process that fails ends its run at once: its partners would otherwise wait for it
    until the collective timeout."""
    import multiprocessing as mp
    import time
    ctx = mp.get_context('spawn')
    groups = []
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


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    """4 micro-batches per step: one4 one process; pp2 two stages (split after layer 1); pp2b two stages (split after
    layer 2, one micro-batch at a time); pp3 three stages; one4g, pp2g (2 in flight: later micro-batches start while
    earlier ones run backwards), pp3g the same with GPU numerics on CPU (gpu_like_autocast) and --grad-ckpt above every
    micro-batch. 2 per step: one2 one process; dppp four processes (2
    pipelines of 2 stages); r: one process to step 1, two stages resume to step 2, data parallel to step 3, two stages
    (the other split) to step 4; s: two stages to step 2, one process to step 4."""
    tmp = tmp_path_factory.mktemp('pp')

    def run(name, world, n_micro, *extra, result=None, gpu_like=False):
        return (_train_pp, world, train_argv(tmp / name, n_micro, *extra), n_micro, str(tmp / (result or name)),
                gpu_like)

    pp = lambda split: ('--pp', str(len(split.split(','))), '--pp-split', split)
    ckpt = ('--grad-ckpt', '--grad-ckpt-tokens', '100000')   # above every micro-batch: one GPU recomputes nothing
    launch_all(run('one4', 1, 4), run('pp2', 2, 4, *pp('1,2')), run('pp2b', 2, 4, *pp('2,1'), '--pp-inflight', '1'),
               run('one4g', 1, 4, *ckpt, gpu_like=True),
               run('pp2g', 2, 4, *pp('1,2'), *ckpt, '--pp-inflight', '2', gpu_like=True))
    launch_all(run('pp3', 3, 4, *pp('1,1,1')), run('one2', 1, 2), run('dppp', 4, 2, *pp('1,2')))
    launch_all(run('r', 1, 2, '--stop-at', '1', result='r1'), run('s', 2, 2, *pp('1,2'), '--stop-at', '2', result='s1'),
               run('pp3g', 3, 4, *pp('1,1,1'), *ckpt, gpu_like=True))
    launch_all(run('r', 2, 2, *pp('1,2'), '--resume', '--stop-at', '2', result='r2'),
               run('s', 1, 2, '--resume', result='s2'))
    launch_all(run('r', 2, 2, '--resume', '--stop-at', '3', result='r3'))
    launch_all(run('r', 2, 2, *pp('2,1'), '--resume', result='r4'))
    return tmp


def check_same_run(runs, ref, name, stage0_ranks=(0,), steps=slice(None), final=True):
    """Stage 0 of every replica of `name` trained exactly as the one-process run `ref`: the same gradient at every
    step (`ref`'s steps `steps`) and, when `name` ran to the end (final), the same weights and optimizer state.
    Returns the first replica's result."""
    a = load(runs / f'{ref}.rank0.pt')
    for r in stage0_ranks:
        b = load(runs / f'{name}.rank{r}.pt')
        assert_equal(b['grads'], a['grads'][steps])
        if final:
            assert_equal(b['reader'], a['reader'])
            assert_equal(b['opt'], a['opt'])
    return load(runs / f'{name}.rank{stage0_ranks[0]}.pt')


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_pipeline_trains_bit_identically_to_one_process(runs):
    a = load(runs / 'one4.rank0.pt')
    assert len(a['grads']) == STEPS and all(g is not None and g.abs().sum() > 0 for g in a['grads'][-1])
    ck_a, log_a = load(runs / 'one4' / 'last.pt'), log_lines(runs / 'one4')
    for name, P, local in (('pp2', 2, 1), ('pp2b', 2, 2), ('pp3', 3, 1)):
        b = check_same_run(runs, 'one4', name)
        assert b['streams'] == [(SEED, 0, 1)]   # stage 0 alone reads the data, as one process does
        assert b['rwkv_blocks'] == ['RWKV7Block'] * local + ['Absent'] * (3 - local)   # stage 0 holds its layers only
        assert all(load(runs / f'{name}.rank{r}.pt')['later_stage'] == r for r in range(1, P))
        ck_b = load(runs / name / 'last.pt')
        assert ck_b['step'] == STEPS
        for k in ('reader', 'reader_ema', 'opt'):
            assert_equal(ck_b[k], ck_a[k])
        assert ck_b['args']['pp'] == P and ck_b.keys() == ck_a.keys()   # the same checkpoint layout
        log_b = log_lines(runs / name)
        assert [r['step'] for r in log_b] == list(range(1, STEPS + 1))
        for ra, rb in zip(log_a, log_b):
            assert (rb['loss'], rb['ema'], rb['gn'], rb['lr'], rb['gates']) == (ra['loss'], ra['ema'], ra['gn'],
                                                                                ra['lr'], ra['gates'])
            assert len(rb['mem_gb_stages']) == P


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_gpu_like_bf16_autocast_and_recompute_stay_bit_identical(runs):
    """With the reader in bf16 as on a GPU, two and three stages train bit-identically to one process.
    2026-12-19 GPU finding (pp_check --deterministic on 2 x RTX 5090: forward bit-equal, reader gradients up to 3.6e-2
    apart), reproduced here and gone after the fix; two causes on stage 0, each enough to change bits:
    - backwards ran inside the generator's autocast region, and autograd replays the autocast state of the thread
      that starts a backward, so backward ops with fp32 inputs were cast to bf16 (train.accumulate calls backward
      after its region): every reader gradient changed;
    - an autocast region per resume of the micro-batch's generator made a bf16 cast of each reader weight per look,
      where one process shares one cast within a micro-batch: the two looks' weight gradients were summed in fp32
      after the casts' backward instead of in bf16 before it.
    Also: with --grad-ckpt and micro-batches in flight, the stages before the last recompute every micro-batch (here
    one process recomputes none), and that changes no bit either."""
    a = load(runs / 'one4g.rank0.pt')
    assert a['recomputed'] == 0 and a['rwkv_dtype'] == 'torch.bfloat16'   # the frozen RWKV in bf16 too
    ck_a, log_a = load(runs / 'one4g' / 'last.pt'), log_lines(runs / 'one4g')
    assert not torch.equal(a['grads'][0][0], load(runs / 'one4.rank0.pt')['grads'][0][0])   # bf16 really ran
    for name, P in (('pp2g', 2), ('pp3g', 3)):
        b = check_same_run(runs, 'one4g', name)
        assert b['recomputed'] > 0   # stage 0 holds several micro-batches: it recomputes
        later = [load(runs / f'{name}.rank{r}.pt')['recomputed'] for r in range(1, P)]
        assert all(n > 0 for n in later[:-1]) and later[-1] == 0   # middle stages too; the last stage does not
        ck_b = load(runs / name / 'last.pt')
        for k in ('reader', 'reader_ema', 'opt'):
            assert_equal(ck_b[k], ck_a[k])
        for ra, rb in zip(log_a, log_lines(runs / name)):
            assert (rb['loss'], rb['gn']) == (ra['loss'], ra['gn'])


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_data_parallel_pipelines_train_bit_identically_to_one_process(runs):
    """2 pipelines x 2 stages, one micro-batch per replica: (g0 + g1) as in one process (test_vision_reader_dp)."""
    check_same_run(runs, 'one2', 'dppp', stage0_ranks=(0, 2))
    assert load(runs / 'dppp.rank0.pt')['streams'] == [(SEED, 0, 2)]
    assert load(runs / 'dppp.rank2.pt')['streams'] == [(SEED, 1, 2)]
    assert load(runs / 'dppp.rank1.pt')['later_stage'] == 1 and load(runs / 'dppp.rank3.pt')['later_stage'] == 3
    ck_a, ck_b = load(runs / 'one2' / 'last.pt'), load(runs / 'dppp' / 'last.pt')
    for k in ('reader', 'reader_ema', 'opt'):
        assert_equal(ck_b[k], ck_a[k])


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_checkpoints_resume_across_one_process_pipeline_and_data_parallel(runs):
    ck_a = load(runs / 'one2' / 'last.pt')
    # r: one process (step 1) -> pipeline (2) -> data parallel (3) -> pipeline, the other split (4)
    check_same_run(runs, 'one2', 'r1', steps=slice(0, 1), final=False)
    check_same_run(runs, 'one2', 'r2', steps=slice(1, 2), final=False)
    check_same_run(runs, 'one2', 'r3', stage0_ranks=(0, 1), steps=slice(2, 3), final=False)
    check_same_run(runs, 'one2', 'r4', steps=slice(3, 4))
    assert load(runs / 'r2.rank0.pt')['streams'] == [(SEED + 1, 0, 1)]   # restarted from seed + step
    # s: pipeline (steps 1-2) -> one process (3-4)
    check_same_run(runs, 'one2', 's1', steps=slice(0, 2), final=False)
    check_same_run(runs, 'one2', 's2', steps=slice(2, 4))
    for run in ('r', 's'):
        ck = load(runs / run / 'last.pt')
        assert ck['step'] == STEPS
        for k in ('reader', 'reader_ema', 'opt'):
            assert_equal(ck[k], ck_a[k])
        assert [r['step'] for r in log_lines(runs / run)] == list(range(1, STEPS + 1))


# ---------------------------------------------------------------- the pieces, in one process
def test_layer_mix_gradient_is_autograds():
    from rwkvtune.vision.reader.modules import mix_grads, mix_sum
    torch.manual_seed(0)
    hidden = [torch.randn(2, 5, 16) for _ in range(6)]
    w = torch.softmax(torch.randn(6), 0).requires_grad_()
    h = mix_sum(w, hidden)
    g = torch.randn_like(h)
    h.backward(g)
    assert torch.equal(mix_grads(g, hidden), w.grad)
    # continued over two "stages" from the running sum: the same value
    assert torch.equal(mix_sum(w.detach()[3:], hidden[3:], mix_sum(w.detach()[:3], hidden[:3])), h.detach())


def test_stage_blocks_and_lora_rows_equal_the_whole_model():
    from rwkvtune.models.rwkv7.image_context import ImageContext
    from rwkvtune.vision.reader.pipeline import ImageLoRAShard, run_blocks, slice_rwkv
    from test_vision_reader import C, FFN, context, random_lora, tiny_rwkv

    whole = tiny_rwkv()
    mask, inject, lo, hi = context()
    inject = {k: v.requires_grad_() for k, v in inject.items()}
    lora = random_lora()
    x = torch.randn(2, 18, C, requires_grad=True)
    h = whole.forward_from_embeddings(x, img=ImageContext(mask=mask, lora=lora, inject=inject), return_hidden=True)
    g = torch.randn_like(h)
    h.backward(g)

    first, second = slice_rwkv(tiny_rwkv(), 0, 1, True, False), slice_rwkv(tiny_rwkv(), 1, 3, False, True)
    shard = ImageLoRAShard(1, 3, C, FFN, lora.rank)
    with torch.no_grad():
        for p, q in zip(shard.parameters(), lora.parameters()):
            p.copy_(q[1:3])
    lora_0 = random_lora()
    lora_0.load_state_dict(lora.state_dict())
    x0 = x.detach().requires_grad_()
    inj = {k: v.detach().requires_grad_() for k, v in inject.items()}
    a, v = run_blocks(first, 0, 1, x0, None, ImageContext(mask=mask, lora=lora_0, inject=inj), False)
    a_in, v_in = a.detach().requires_grad_(), v.detach().requires_grad_()
    b, _ = run_blocks(second, 1, 3, a_in, v_in, ImageContext(mask=mask, lora=shard, inject=inj), False)
    assert torch.equal(b, h)
    b.backward(g)
    torch.autograd.backward([a, v], [a_in.grad, v_in.grad])
    assert torch.equal(x0.grad, x.grad) and torch.equal(inj[1].grad, inject[1].grad)
    for (n, p), q, r in zip(lora.named_parameters(), lora_0.parameters(), shard.parameters()):
        assert torch.equal(q.grad[:1], p.grad[:1]) and torch.equal(r.grad, p.grad[1:3]), n
    with pytest.raises(RuntimeError, match='another pipeline stage'):
        first.blocks[2](x, x)


def test_layer_split_by_memory():
    from rwkvtune.vision.reader.pipeline import balance_split, parse_split, stage_bounds
    # 13.3B-like: 61 equal layers of 0.41 GB; stage 0 also holds ~3 GB (embedding, tower, reader training state),
    # the last 0.5 GB (head): 27 + 34 layers hold 14.07 / 14.44 GB, 28 + 33 14.48 / 14.03
    gb = 2**30
    counts = balance_split([0.41 * gb] * 61, 3.0 * gb, 0.5 * gb, 2)
    assert counts == [27, 34]
    mem = [counts[0] * 0.41 + 3.0, counts[1] * 0.41 + 0.5]
    assert max(mem) - min(mem) <= 0.41   # within one layer of even
    assert balance_split([1] * 8, 0, 0, 4) == [2, 2, 2, 2]
    assert balance_split([1] * 5, 100, 0, 3) == [1, 2, 2]   # stage 0 can never go below one layer
    assert stage_bounds([2, 3, 1]) == [(0, 2), (2, 5), (5, 6)]
    assert parse_split('', 2) is None and parse_split('28', 2, 61) == [28, 33] and parse_split('1,2', 2) == [1, 2]
    for bad in ('0,3', '1,1,1', '30,30'):
        with pytest.raises(ValueError):
            parse_split(bad, 2, 61 if bad == '30,30' else None)


def test_stage_loading_and_split_from_files(tmp_path):
    """The real loaders on an official-style .pth (memory-mapped) and a Qwen directory's safetensors headers: a
    stage's parts equal the one-GPU loader's, the others are absent; the memory plan counts the files' tensors."""
    import json
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from rwkvtune.vision.reader.pipeline import Absent, load_stage_rwkv, memory_plan, plan_split, rwkv_layout
    from rwkvtune.vision.reader.train import load_frozen_rwkv
    from test_vision_reader import C, L, tiny_rwkv

    path = str(tmp_path / 'rwkv7-tiny.pth')
    torch.save(tiny_rwkv().state_dict(), path)
    whole = load_frozen_rwkv(path, device='cpu', dtype=torch.float32)
    for lo, hi, first, last in ((0, 1, True, False), (1, 3, False, True), (1, 2, False, False)):
        part = load_stage_rwkv(path, lo, hi, first, last, device='cpu', dtype=torch.float32)
        assert all(isinstance(part.blocks[i], Absent) != (lo <= i < hi) for i in range(L))
        assert isinstance(part.emb, Absent) != first and isinstance(part.head, Absent) != last
        sd = part.state_dict()
        assert sd and all(torch.equal(v, whole.state_dict()[k]) for k, v in sd.items())
        assert set(sd) == {k for k in whole.state_dict() if (k.startswith('emb.') and first) or (
            k.startswith(('ln_out.', 'head.')) and last) or any(k.startswith(f'blocks.{i}.') for i in range(lo, hi))}
        if first:
            assert part.blocks[0].skip_ln0 == whole.blocks[0].skip_ln0

    qwen = tmp_path / 'qwen'
    qwen.mkdir()
    (qwen / 'config.json').write_text(json.dumps({'vision_config': {'out_hidden_size': 32}}))
    save_file({'model.visual.w': torch.zeros(1000, 100), 'model.language_model.w': torch.zeros(10)},
              str(qwen / 'model.safetensors'))
    cfg, per_block, emb, last = rwkv_layout(path)
    assert (cfg.n_layer, cfg.n_embd, emb) == (L, C, 65536 * C) and len(per_block) == L
    assert per_block == [sum(p.numel() for p in whole.blocks[i].parameters()) for i in range(L)]
    args = SimpleNamespace(rwkv=path, qwen=str(qwen), ema=0.9, lora_rank=0, pp_split='')
    _, block, first, last_b = memory_plan(args, 2)
    assert block == [2 * n for n in per_block] and last_b == 2 * last
    from rwkvtune.vision.reader.modules import Reader
    reader = sum(p.numel() for p in Reader(L, C, 32).parameters())
    assert first == 2 * (emb + 100_000) + 20 * reader   # bf16 embedding and tower; reader weights, grads, Adam, average
    counts, gib = plan_split(args, 2)
    assert counts == [1, 2] and len(gib) == 2   # stage 0 carries the reader: as few layers as possible
    assert plan_split(SimpleNamespace(**{**vars(args), 'pp_split': '2'}), 2)[0] == [2, 1]


# ---------------------------------------------------------------- the GPU check script, on CPU (--tiny)
def _pp_check_module():
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'benchmarks', 'pp_check.py')
    spec = importlib.util.spec_from_file_location('pp_check', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check(rank, world, argv, stale, result):
    """benchmarks/pp_check.py's main on rank `rank` (rank 0 writes its report and exit status to result.*). stale:
    the later stage keeps the LoRA rows of the first step it served (the stale-copy bug the check must catch)."""
    from rwkvtune.vision.reader import pipeline
    check = _pp_check_module()
    if stale:
        apply = pipeline.Pipeline._apply_lora

        def stale_rows(self, shard, spec, ts):
            if shard is None:
                return apply(self, shard, spec, ts)
            for p in shard.parameters():   # fresh gradients, old values
                p.grad = None
            return shard
        pipeline.Pipeline._apply_lora = stale_rows
    if rank == 0:
        sys.stdout = open(f'{result}.log', 'w', buffering=1)
    code = check.main(argv)
    if rank == 0:
        with open(f'{result}.code', 'w') as f:
            f.write(str(code))


def tiny_checkpoint(path, steps=3):
    """A trainer-format checkpoint (last.pt) of pp_check's tiny reader, a few steps in (LoRA and prefix on)."""
    check = _pp_check_module()
    a = check.parse(['--tiny'])
    args = check.trainer_args(a, 2)
    recipe = check.make_recipe(args)
    model = check.tiny_build(None, None, recipe, device='cpu')
    check.prepare(model, args, None)
    opt, params = check.optimizer(model, args, None)
    for mbs in check.tiny_steps(a)[:steps]:
        opt.zero_grad(set_to_none=True)
        check.train.accumulate(model, iter(mbs), args, args.batch)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    torch.save({'reader': model.reader.state_dict(), 'opt': opt.state_dict(), 'step': 123, 'args': vars(args),
                'recipe': recipe.to_dict()}, path)


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_gpu_check_script_passes_and_catches_a_stale_later_stage(tmp_path):
    """pp_check --tiny --init: bit-identical on CPU, so it passes; with the later stage keeping its first step's LoRA
    rows it fails, at the second teacher-forced weight point (the first is the rows it did receive), on that stage's
    LoRA rows."""
    tiny_checkpoint(tmp_path / 'last.pt')
    argv = ['--tiny', '--init', str(tmp_path / 'last.pt'), '--steps', '3', '--inflight', '0']
    diag = ['--tiny', '--init', str(tmp_path / 'last.pt'), '--steps', '1', '--grad-ckpt', '--deterministic',
            '--no-free', '--cross-gpu', '--probe', str(tmp_path / 'probe')]   # the GPU diagnostic run's flags
    launch_all((_check, 2, argv, False, str(tmp_path / 'ok')), (_check, 2, argv, True, str(tmp_path / 'stale')),
               (_check, 2, diag, False, str(tmp_path / 'diag')))
    diag_log = (tmp_path / 'diag.log').read_text()
    assert (tmp_path / 'diag.code').read_text() == '0' and diag_log.rstrip().endswith('PASS')
    assert 'pp: every block output gradient identical' in diag_log and '121 of 121 units bit-identical' in diag_log
    assert '2. free-running steps' not in diag_log and sorted(os.listdir(tmp_path / 'probe')) == [
        'pp.rank0.pt', 'pp.rank1.pt', 'ref.gpu0.pt']
    ok, stale = ((tmp_path / f'{r}.log').read_text() for r in ('ok', 'stale'))
    assert (tmp_path / 'ok.code').read_text() == '0' and ok.rstrip().endswith('PASS') and 'MISMATCH' not in ok
    assert 'from ' + str(tmp_path / 'last.pt') + ' (step 123)' in ok
    assert (tmp_path / 'stale.code').read_text() == '1' and stale.rstrip().endswith('FAIL')
    tf = stale.split('1. teacher-forced')[1].split('2. free-running')[0]
    point1, rest = tf.split('  point 2:')
    assert 'MISMATCH' not in point1 and '121 of 121 units bit-identical' in point1
    point2 = rest.split('  point 3:')[0]
    assert any('MISMATCH: lora.' in line and 'stage 1' in line for line in point2.splitlines())


def test_backward_thread_keeps_the_forward_threads_autocast_casts():
    """On a GPU the autograd engine runs backwards on its device thread. Stage 0 runs them while other micro-batches
    are between their two looks inside its step's autocast region; a checkpointed block's recomputation in such a
    backward enters and leaves autocast at that thread's nesting 0, which cleared the process-wide cast cache, so
    those micro-batches' looks got separate casts of the reader's weights (2026-12-19 GPU finding: ~2e-3 in exactly
    the autocast-cast reader tensors). Here a persistent thread runs the backwards, as the device thread does:
    without the pipeline's hold the forward thread's casts are cleared, with it they are kept. The hold never pins
    the calling thread (whose region exits must keep clearing: casts of old weights must not outlive a step)."""
    import queue
    import threading
    from torch.utils.checkpoint import checkpoint
    from rwkvtune.vision.reader.pipeline import hold_autocast_cache_in_backward_thread
    from test_vision_reader import first_cast

    jobs = queue.Queue()

    def device_thread():
        while True:
            fn, done = jobs.get()
            fn()
            done.set()
    threading.Thread(target=device_thread, daemon=True).start()
    backward = torch.autograd.backward

    def on_device_thread(*a, **k):
        done = threading.Event()
        jobs.put((lambda: backward(*a, **k), done))
        done.wait()

    w = torch.randn(4, 4, requires_grad=True)
    recomputed = lambda: checkpoint(lambda t: torch.tanh(t @ w), torch.randn(3, 4), use_reentrant=False).sum()
    lin, x = torch.nn.Linear(8, 8), torch.randn(2, 8)

    def casts_kept_across(run_backward):
        loss = recomputed()   # built outside the region, as the answer pass's blocks run with autocast off
        with torch.autocast('cpu', dtype=torch.bfloat16):
            first = first_cast(lin(x))
            run_backward(loss)
            return first_cast(lin(x)) is first

    hold_autocast_cache_in_backward_thread(torch.device('cpu'))   # backward on the calling thread: must not pin it
    with torch.autocast('cpu', dtype=torch.bfloat16):
        before = first_cast(lin(x))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert first_cast(lin(x)) is not before   # the calling thread's region exit still clears
    torch.autograd.backward = on_device_thread
    try:
        assert not casts_kept_across(lambda loss: loss.backward())   # the recomputation cleared the forward's casts
        hold_autocast_cache_in_backward_thread(torch.device('cpu'))   # its one-off backward runs on that thread
        assert casts_kept_across(lambda loss: loss.backward())
        assert w.grad is not None
    finally:
        torch.autograd.backward = backward
