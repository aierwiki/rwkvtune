"""Data-parallel reader training (rwkvtune.vision.reader.parallel), CPU and gloo, on the tiny random RWKV-7 of
test_vision_reader.

The trainer's own main() runs with the model and the data swapped for tiny ones (a step's micro-batches are fixed;
with N processes rank r gets the r-th N-th of them). Findings this pins down:

- One micro-batch per rank and step: two processes train bit-identically to one process given both micro-batches
  (gradients g0 + g1 either way, IEEE addition being commutative): weights, moving average, optimizer state, every
  step's gradient, logged loss and gradient norm. The same holds across a resume: a two-process checkpoint resumed by
  one process and a one-process checkpoint resumed by two end bit-identical to the uninterrupted run.
- Several micro-batches per rank: one process sums ((g0 + g1) + g2) + g3, two (g0 + g1) + (g2 + g3), which differ
  in the last bits. The first step's gradient (identical weights) agrees to 1e-6 relative; Adam's normalisation then
  turns last-bit differences of near-zero gradient components into differences of up to a few per cent of a step's
  update in those components (the zero-initialised LoRA B matrices show it most), so later weights agree to 1e-3
  relative per tensor, not bit for bit. Not a defect of the data parallel; any change of micro-batch split does it.
- The ranks always hold bit-identical weights and optimizer state; rank 0 alone writes the log.

Also: ShardStream's per-rank split of the row groups (one process unchanged), and the step all-reduce's handling of
gradients that only some ranks have. The spawned processes talk over local TCP (gloo); where that is not permitted
(some sandboxes) those tests skip.
"""
import itertools
import json
import multiprocessing as mp
import os
import random
import socket
import sys

import pytest
import torch

from rwkvtune.vision.reader.data import ShardStream

SEED, STEPS = 5, 4


# ---------------------------------------------------------------- spawned processes, torchrun-style environment
def free_port():
    s = socket.socket()
    try:
        s.bind(('127.0.0.1', 0))
    except PermissionError:
        pytest.skip('local TCP sockets are not permitted here (gloo needs them)')
    port = s.getsockname()[1]
    s.close()
    return port


def _entry(fn, rank, world, port, args):
    for k in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
        os.environ.pop(k, None)
    if world > 1:
        os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world), MASTER_ADDR='127.0.0.1',
                          MASTER_PORT=str(port))
    torch.set_num_threads(1)
    fn(rank, world, *args)


def launch(fn, world, *args, timeout=600):
    """fn(rank, world, *args) in `world` fresh processes, as torchrun would start them (no environment for 1)."""
    port = free_port() if world > 1 else 0
    ctx = mp.get_context('spawn')
    procs = [ctx.Process(target=_entry, args=(fn, r, world, port, args)) for r in range(world)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout)
    for p in procs:
        if p.is_alive():
            p.kill()
    assert [p.exitcode for p in procs] == [0] * world, [p.exitcode for p in procs]


# ---------------------------------------------------------------- the trainer's main() on a tiny model
def plan(step, n_micro):
    """A step's first n_micro (2 or 4) micro-batches of two samples each: the same whatever the number of processes.
    The third micro-batch has a re-read sample with two images (--reread-frac; 2026-12-21: pipeline.py reads the
    images with its own copy of the read logic, which test_vision_reader_pp holds to one process's)."""
    return [[{'question': f'How many? {step}', 'image': 0, 'answer': str(3 + step), 'K': 16},
             {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first',
              'turns': [('And the colour?', 'red')]}],
            [{'question': 'Text only', 'image': None, 'answer': 'yes'},
             {'question': f'Where is it? {step}', 'image': 1, 'answer': 'left', 'K': 25}],
            [{'question': 'Describe.', 'images': [1, 0], 'answer': 'a grid of dots' if step % 2 else 'dots',
              'K': [25, 16], 'fmt': 'reread'},
             {'question': f'Count {step}', 'image': 0, 'answer': 'many', 'K': 48}],
            [{'question': 'Colour?', 'image': 0, 'answer': 'blue' if step % 2 else 'green', 'K': 16,
              'fmt': 'image_first'},
             {'question': 'Text', 'image': None, 'answer': 'no'}]][:n_micro]


def _train(rank, world, argv, n_micro, result):
    """train.main(argv) with the tiny model and plan(step, n_micro) as the data. Saves this rank's weights, optimizer
    state, the gradient of every step (as the optimizer got it) and the ShardStream arguments to result.rank<r>.pt."""
    from rwkvtune.vision.reader import train
    from rwkvtune.vision.reader.model import VisionReaderRWKV
    from rwkvtune.vision.reader.modules import Reader
    from test_vision_reader import C, L, FakeTower, tiny_rwkv

    models, opts, streams = [], [], []

    def build(rwkv_path, qwen_dir, recipe=None, device='cuda'):
        torch.manual_seed(0)
        reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
        with torch.no_grad():
            for p in reader.parameters():
                p.add_(0.02 * torch.randn_like(p))
        models.append(VisionReaderRWKV(tiny_rwkv(), FakeTower(), train.official_tokenizer(), reader, recipe))
        return models[-1]

    class Stream:   # ShardStream's place: this rank's share of every step's micro-batches, from step seed - SEED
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

    train.build, train.ShardStream = build, Stream
    train.expand_mix = lambda spec, log=print: []
    train.prefetcher = lambda rows, *a, **k: rows
    torch.optim.AdamW = AdamW
    train.main(argv)
    if world == 1:   # one process never touches torch.distributed
        assert 'rwkvtune.vision.reader.parallel' not in sys.modules and not torch.distributed.is_initialized()
    torch.save({'reader': models[0].reader.state_dict(), 'opt': opts[0].state_dict(), 'grads': opts[0].grads,
                'streams': streams}, f'{result}.rank{rank}.pt')


def train_argv(out, n_micro, *extra):
    return ['--data', 'unused', '--rwkv', 'unused', '--qwen', 'unused', '--out', str(out), '--steps', str(STEPS),
            '--batch', str(2 * n_micro), '--lr', '1e-3', '--warmup', '0.25', '--lora-rank', '4', '--prefix', '3',
            '--two-look', '6', '--len-power', '0.75', '--ema', '0.9', '--save-every', '2', '--log-every', '1',
            '--seed', str(SEED), '--workers', '1', *extra]


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    """One micro-batch per rank and step (2 per step): a one process; b two; c two to step 2, then one resumes;
    d one to step 2, then two resume. Two per rank (4 per step): e one process; f two."""
    tmp = tmp_path_factory.mktemp('dp')
    run = lambda name, world, n_micro, *extra, result=None: launch(
        _train, world, train_argv(tmp / name, n_micro, *extra), n_micro, str(tmp / (result or name)))
    run('a', 1, 2)
    run('b', 2, 2)
    run('c', 2, 2, '--stop-at', '2', result='c-first')
    run('c', 1, 2, '--resume')
    run('d', 1, 2, '--stop-at', '2', result='d-first')
    run('d', 2, 2, '--resume')
    run('e', 1, 4)
    run('f', 2, 4)
    # --micro-batches with another --batch than the 4 samples a step gets
    run('g', 1, 2, '--batch', '8', '--micro-batches', '2')
    run('h', 2, 2, '--batch', '16', '--micro-batches', '1')
    return tmp


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def log_lines(out):
    with open(out / 'log.jsonl') as f:
        return [json.loads(line) for line in f]


def assert_equal(a, b):
    """Nested dicts / lists of tensors and numbers, bit for bit."""
    if torch.is_tensor(a):
        assert a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_equal(x, y)
    else:
        assert a == b


def rel_diff(a, b):
    """Per-tensor relative difference |a - b| / |b| (Frobenius norms; 0 when both are zero)."""
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-300)).item()


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_two_processes_train_bit_identically_to_one(runs):
    a, b0, b1 = load(runs / 'a.rank0.pt'), load(runs / 'b.rank0.pt'), load(runs / 'b.rank1.pt')
    assert a['streams'] == [(SEED, 0, 1)]
    assert b0['streams'] == [(SEED, 0, 2)] and b1['streams'] == [(SEED, 1, 2)]
    for b in (b0, b1):   # every rank: the one-process weights, optimizer state and per-step gradients
        assert_equal(b['reader'], a['reader'])
        assert_equal(b['opt'], a['opt'])
        assert_equal(b['grads'], a['grads'])
    assert len(a['grads']) == STEPS and all(g is not None for g in a['grads'][-1])   # every tensor trained
    ck_a, ck_b = load(runs / 'a' / 'last.pt'), load(runs / 'b' / 'last.pt')
    assert ck_a['step'] == ck_b['step'] == STEPS
    assert_equal(ck_b['reader'], ck_a['reader'])
    assert_equal(ck_b['reader_ema'], ck_a['reader_ema'])
    assert_equal(ck_b['opt'], ck_a['opt'])
    assert any(not torch.equal(ck_b['reader'][k], ck_b['reader_ema'][k]) for k in ck_b['reader'])   # a real average
    # rank 0 alone writes the log, with the whole step's loss, gradient norm and token rate
    la, lb = log_lines(runs / 'a'), log_lines(runs / 'b')
    assert [r['step'] for r in lb] == list(range(1, STEPS + 1))
    for ra, rb in zip(la, lb):
        assert (rb['loss'], rb['ema'], rb['gn'], rb['lr'], rb['gates']) == (ra['loss'], ra['ema'], ra['gn'],
                                                                            ra['lr'], ra['gates'])
        assert rb['gn'] > 0


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_checkpoints_resume_across_process_counts(runs):
    a, ck_a = load(runs / 'a.rank0.pt'), load(runs / 'a' / 'last.pt')
    c, d0, d1 = load(runs / 'c.rank0.pt'), load(runs / 'd.rank0.pt'), load(runs / 'd.rank1.pt')
    # resumed at step 2: the stream restarts from seed + step, split over the resuming run's processes
    assert c['streams'] == [(SEED + 2, 0, 1)]
    assert d0['streams'] == [(SEED + 2, 0, 2)] and d1['streams'] == [(SEED + 2, 1, 2)]
    assert load(runs / 'c-first.rank0.pt')['streams'] == [(SEED, 0, 2)]
    for run, ranks in (('c', (c,)), ('d', (d0, d1))):
        ck = load(runs / run / 'last.pt')
        assert ck['step'] == STEPS
        for k in ('reader', 'reader_ema', 'opt'):
            assert_equal(ck[k], ck_a[k])
        for r in ranks:
            assert_equal(r['reader'], a['reader'])
            assert_equal(r['opt'], a['opt'])
            assert_equal(r['grads'], a['grads'][2:])
        assert [r['step'] for r in log_lines(runs / run)] == list(range(1, STEPS + 1))


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_several_micro_batches_per_rank_differ_only_in_summation_order(runs):
    e, f0, f1 = load(runs / 'e.rank0.pt'), load(runs / 'f.rank0.pt'), load(runs / 'f.rank1.pt')
    assert_equal(f0['reader'], f1['reader'])
    assert_equal(f0['opt'], f1['opt'])
    # the first step's gradient, from identical weights: the same sum in another order
    assert all(rel_diff(gf, ge) < 1e-6 for gf, ge in zip(f0['grads'][0], e['grads'][0]))
    # afterwards Adam magnifies last-bit differences of near-zero gradient components (see the module docstring)
    assert all(rel_diff(f0['reader'][k], e['reader'][k]) < 1e-3 for k in e['reader'])
    ck_e, ck_f = load(runs / 'e' / 'last.pt'), load(runs / 'f' / 'last.pt')
    assert all(rel_diff(ck_f['reader_ema'][k], ck_e['reader_ema'][k]) < 1e-3 for k in ck_e['reader_ema'])
    for re_, rf in zip(log_lines(runs / 'e'), log_lines(runs / 'f')):
        assert abs(re_['loss'] - rf['loss']) <= 1e-4 and abs(re_['gn'] - rf['gn']) <= 1e-3


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_a_fixed_number_of_micro_batches_is_the_mean_over_its_samples(runs):
    """The same micro-batches as run a, taken by count: the same training bit for bit, although --batch (which weighs
    the micro-batches) is 2 or 4 times the samples of a step (powers of two, so that the rescaling is exact)."""
    a, g, h0, h1 = (load(runs / f'{n}.pt') for n in ('a.rank0', 'g.rank0', 'h.rank0', 'h.rank1'))
    for r in (g, h0, h1):
        for k in ('reader', 'opt', 'grads'):
            assert_equal(r[k], a[k])
    for ra, rg, rh in zip(*(log_lines(runs / n) for n in 'agh')):
        assert ra['loss'] == rg['loss'] == rh['loss'] and ra['gn'] == rg['gn'] == rh['gn']


# ---------------------------------------------------------------- the step all-reduce and the sync check
def _reduce(rank, world):
    from rwkvtune.vision.reader.parallel import DataParallel
    dp = DataParallel()
    ps = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(2, 3)) for _ in range(3)])
    if rank == 0:   # p0: only rank 0's micro-batches reached it; p1: no rank's; p2: every rank's
        ps[0].grad = torch.full((2, 3), 1.5)
    ps[2].grad = torch.arange(6.).view(2, 3) * (rank + 1)
    loss, counts, late = dp.reduce_step(list(ps), torch.tensor(0.25 * (rank + 1)), [10 + rank, 100 * (rank + 1), 7],
                                        late=rank == 1)
    assert torch.equal(ps[0].grad, torch.full((2, 3), 1.5))
    assert ps[1].grad is None
    assert torch.equal(ps[2].grad, torch.arange(6.).view(2, 3) * 3)
    assert (loss.item(), counts, late) == (0.75, [21, 300, 14], True)

    opt = torch.optim.AdamW(ps, lr=0.1)
    opt.step()
    assert ps[1] not in opt.state   # skipped, as in one process
    dp.check_in_sync(ps, opt)
    if rank == 1:
        with torch.no_grad():
            ps[2][0, 0] += 1e-6
    with pytest.raises(RuntimeError, match='out of sync'):
        dp.check_in_sync(ps, opt)
    dp.close()


def test_step_all_reduce_and_sync_check():
    launch(_reduce, 2)


# ---------------------------------------------------------------- ShardStream: each rank its own row groups
def write_shards(tmp_path, groups_per_file=(3, 2, 1), rows_per_group=4):
    import pyarrow as pa
    import pyarrow.parquet as pq
    files, n = [], 0
    for i, groups in enumerate(groups_per_file):
        ids = list(range(n, n + groups * rows_per_group))
        n += len(ids)
        files.append(str(tmp_path / f'shard{i}.parquet'))
        pq.write_table(pa.table({'id': ids}), files[-1], row_group_size=rows_per_group)
    return files, n


def ids(stream, n):
    return [r['id'] for r in itertools.islice(iter(stream), n)]


def old_stream(files, seed, buffer):
    """ShardStream.__iter__ before the rank split (one generator for the group order and the buffer)."""
    import pyarrow.parquet as pq
    rng = random.Random(seed)
    groups = [(f, g) for f in files for g in range(pq.ParquetFile(f).num_row_groups)]
    buf = []
    while True:
        order = groups[:]
        rng.shuffle(order)
        for f, g in order:
            buf.extend(pq.ParquetFile(f).read_row_group(g).to_pylist())
            if len(buf) >= buffer:
                rng.shuffle(buf)
                while len(buf) > buffer // 2:
                    yield buf.pop()
        rng.shuffle(buf)
        while buf:
            yield buf.pop()


def test_shard_stream_splits_row_groups_over_ranks(tmp_path):
    files, n = write_shards(tmp_path)   # 6 row groups of 4 rows
    one = ids(ShardStream(files, seed=3, buffer=8), 3 * n)
    assert one == [r['id'] for r in itertools.islice(old_stream(files, 3, 8), 3 * n)]   # one process: unchanged
    half = n // 2   # 3 row groups each: a pass of a rank is exactly its 12 rows (the buffer empties at a pass's end)
    r0, r1 = (ids(ShardStream(files, seed=3, buffer=8, rank=r, world=2), 3 * half) for r in (0, 1))
    for p in range(3):
        a, b = r0[p * half:(p + 1) * half], r1[p * half:(p + 1) * half]
        assert sorted(a + b) == list(range(n))   # disjoint within each pass, together every row
    assert r0 == ids(ShardStream(files, seed=3, buffer=8, rank=0, world=2), 3 * half)   # a function of the seed
    assert r0 != ids(ShardStream(files, seed=4, buffer=8, rank=0, world=2), 3 * half)   # (seed + step on resume)
    with pytest.raises(ValueError):
        ShardStream(files[2:], world=2)   # one row group cannot feed two processes
