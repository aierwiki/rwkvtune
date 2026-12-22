"""Pipeline-parallel check of the reader trainer on GPUs: --pp 2 against one GPU on real steps, speed and memory.

Run on a machine with 2 GPUs (one process per GPU), from the rwkvtune directory:

    python -m torch.distributed.run --standalone --nproc_per_node=2 benchmarks/pp_check.py \\
        --rwkv /models/rwkv7-g1m-1.5b-20261130-ctx65536.pth --qwen /models/Qwen3.5-0.8B \\
        --data '/data/mix/*.parquet' --init runs/r37/last.pt --steps 4 --batch 16 --token-budget 4000 \\
        --grad-ckpt --grad-ckpt-tokens 4000 [--deterministic]

Rank 0 cuts a fixed set of micro-batches from --data with the trainer's own pipeline (ShardStream, SampleFormat,
prefetcher; K drawn once), --steps optimizer steps of --batch samples. Every run below uses exactly these.

Start (--init): a trainer checkpoint (last.pt: the reader's training weights, its optimizer moments, the recipe and
the data-format and loss arguments; the learning rate of its schedule at its step unless --lr is given), so the
steps run in the real regime (loss ~1, gradient norm ~3). Without --init: a fresh random reader (loss ~20, gradient
norms in the thousands, Adam far from steady: later free-running steps are chaotic there).

Two comparisons, each against the GPU's own run-to-run noise (atomic adds in some backward kernels), measured the same
way on the one-GPU reference:

1. Teacher-forced gradients (the decisive one). At each of --steps weight points, one step's gradient (that step's
   micro-batches, no optimizer) is computed by the reference twice and by the pipeline once, from exactly the same
   weights. Point k is the start plus a seeded random perturbation of --jump (relative to each tensor's RMS; point 1
   is the start itself), so between points every reader tensor changes: a later stage that kept a stale copy of
   anything (LoRA rows) or mixed up steps shows a difference of that size. Compared per unit: each reader tensor,
   and per pipeline stage for the tensors indexed by layer (the LoRA's rows, layer_mix), so a stage-specific error
   is not diluted by the other stage's rows. A unit fails when its relative difference from the reference exceeds
   max(--tol, --noise-factor x its own reference noise at that point, 2 x the median unit noise there).
2. Free-running steps (the trainer's step: train.accumulate or the pipeline, clipping, AdamW): the reference runs
   twice from the same start, the pipeline once per --inflight value. Per step, loss and gradient norm of the
   pipeline must stay within --noise-factor x the reference-vs-reference divergence so far (or --tol). This also
   gives samples/s (steps 2.. only) and the peak memory of every GPU.

--deterministic: deterministic kernels where PyTorch has them, and no kernel choices that may depend on the process
(``set_deterministic``: cuBLAS workspace, math attention, cuDNN off, plain cuBLAS, no reduced-precision reductions).
The report shows the remaining noise; with none left, every comparison is bit for bit. The math attention backend
keeps the reader's attention matrices: lower --token-budget (e.g. 2000) if it runs out of memory.

Diagnostics: --cross-gpu computes the reference's first teacher-forced gradient again on the second GPU (do the two
cards give the same bits?); --probe DIR records, for the first micro-batch of that point, the gradient of every
block's output, of every state-channel injection and of the RWKV input, in the reference(s) and in both pipeline
stages, and reports the first layer (from the top, backward order) where they part.

Order: reference teacher-forced points (each twice), reference free runs 1 and 2, then the pipeline's teacher-forced
points and free runs. The host keeps one reference gradient per point (the reader's size in fp32 each).

Exit status 1 when any comparison fails. On CPU (gloo) everything is bit-identical (tests/test_vision_reader_pp.py).
For the 13.3B (no single 32 GB GPU holds it) pass --no-reference: the pipeline's speed and memory only.
--tiny runs everything on CPU with a random 3-layer model and synthetic micro-batches (gloo), to try the script without
GPUs or weights (--init then takes a checkpoint of that tiny reader):
    python -m torch.distributed.run --nnodes=1 --nproc_per_node=2 --master-addr=127.0.0.1 --master-port=29500 \\
        benchmarks/pp_check.py --tiny
"""
import argparse
import copy
import os
import re
import statistics
import sys
import threading
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from rwkvtune.vision.reader import pipeline, train   # noqa: E402
from rwkvtune.vision.reader.data import (SampleFormat, ShardStream, TowerAhead, expand_mix,   # noqa: E402
                                         prefetcher)
from rwkvtune.vision.reader.model import ReaderRecipe, VisionReaderRWKV, load_reader   # noqa: E402
from rwkvtune.vision.reader.modules import Reader   # noqa: E402
from rwkvtune.vision.reader.profile import make_optimizer   # noqa: E402

# Trainer arguments a checkpoint fixes (its data format and loss), taken from it with --init.
CKPT_ARGS = ('len_power', 'no_state', 'mc_shuffle', 'blind_frac', 'reread_frac', 'max_answer_chars', 'multi_k_cap',
             'dense_k', 'two_look', 'question_after', 'lora_skip_second', 'lora_lr_mult', 'prefix_lr_mult',
             'boundary_lr_mult')


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rwkv', help='official RWKV-7 .pth')
    ap.add_argument('--qwen', help='Qwen3.5-0.8B directory (the vision tower)')
    ap.add_argument('--data', help='parquet globs, as the trainer\'s --data')
    ap.add_argument('--init', help='trainer checkpoint to start from (last.pt): weights, optimizer, recipe, lr')
    ap.add_argument('--steps', type=int, default=4, help='optimizer steps, and teacher-forced weight points')
    ap.add_argument('--batch', type=int, default=16, help='samples per optimizer step')
    ap.add_argument('--token-budget', type=int, default=4000)
    ap.add_argument('--grad-ckpt', action='store_true')
    ap.add_argument('--grad-ckpt-tokens', default='auto')
    ap.add_argument('--two-look', type=int, default=144, help='(without --init)')
    ap.add_argument('--lora-rank', type=int, default=0, help='(without --init)')
    ap.add_argument('--prefix', type=int, default=0, help='(without --init)')
    ap.add_argument('--no-state', action='store_true', help='(without --init)')
    ap.add_argument('--pp-split', default='', help='layers per stage (default: balanced memory)')
    ap.add_argument('--inflight', default='0,1', help='comma-separated --pp-inflight values of the free runs (0 = 2 x '
                                                      'stages); the teacher-forced pass uses the first')
    ap.add_argument('--lr', type=float, default=None, help='default: the --init schedule\'s at its step, else 2e-4')
    ap.add_argument('--jump', type=float, default=0.02, help='teacher-forced points: perturbation (x tensor RMS)')
    ap.add_argument('--noise-factor', type=float, default=10.0, help='allowed multiple of the reference\'s own noise')
    ap.add_argument('--tol', type=float, default=1e-5, help='relative difference always allowed')
    ap.add_argument('--deterministic', action='store_true', help='deterministic kernels where available')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--no-reference', action='store_true', help='pipeline only (a model no single GPU holds)')
    ap.add_argument('--no-free', action='store_true', help='skip the free-running part (diagnostic runs: teacher-forced '
                                                           'gradients, --cross-gpu, --probe only)')
    ap.add_argument('--cross-gpu', action='store_true',
                    help='also compute the reference\'s first teacher-forced gradient on the second GPU: do the two '
                         'cards give the same bits for the same computation?')
    ap.add_argument('--probe', metavar='DIR', help='record, for the first micro-batch of the first teacher-forced '
                    'point, every layer\'s gradients (block outputs, state-channel injections, the RWKV input) in '
                    'the reference(s) and the pipeline (files in DIR, shared by both ranks) and report where they part')
    ap.add_argument('--tiny', action='store_true', help='CPU self-test: random 3-layer model, synthetic data')
    a = ap.parse_args(argv)
    if not a.tiny and not (a.rwkv and a.qwen and a.data):
        ap.error('--rwkv, --qwen and --data are required (or --tiny)')
    if a.tiny:
        a.batch, a.two_look, a.lora_rank, a.prefix = 5, 6, a.lora_rank or 4, a.prefix or 3   # tiny_steps' 5 samples
    return a


def load_checkpoint(path):
    if path is None:
        return None
    try:
        return torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    except RuntimeError:
        return torch.load(path, map_location='cpu', weights_only=False)


def trainer_args(a, P, ck=None):
    argv = ['--data', a.data or 'unused', '--out', 'unused', '--rwkv', a.rwkv or 'unused', '--qwen', a.qwen or 'unused',
            '--batch', str(a.batch), '--token-budget', str(a.token_budget), '--two-look', str(a.two_look),
            '--lora-rank', str(a.lora_rank), '--prefix', str(a.prefix), '--seed', str(a.seed),
            '--grad-ckpt-tokens', a.grad_ckpt_tokens, '--workers', str(a.workers), '--pp', str(P),
            '--pp-split', a.pp_split or ('1,2' if a.tiny else '')]
    argv += ['--grad-ckpt'] * a.grad_ckpt + ['--no-state'] * a.no_state
    args = train.parse_args(argv)
    args.lr = a.lr if a.lr is not None else 2e-4
    if ck is not None:
        ca, sd = ck.get('args') or {}, ck['reader']
        for k in CKPT_ARGS:
            if k in ca:
                setattr(args, k, ca[k])
        args.lora_rank = sd['lora.A_r'].shape[1] if 'lora.A_r' in sd else 0   # for the memory-balanced split
        args.prefix = sd['prefix'].shape[0] if 'prefix' in sd else 0
        if a.lr is None and {'steps', 'lr', 'warmup'} <= set(ca):
            args.lr = train.lr_at(ck['step'], ca['steps'], ca['lr'], max(1, int(ca['warmup'] * ca['steps'])))
    return args


def make_recipe(args, ck=None):
    if ck is not None and ck.get('recipe'):
        return ReaderRecipe(**ck['recipe'])
    return ReaderRecipe(two_look_k=args.two_look, question_after=bool(args.question_after),
                        lora_skip_second=bool(args.lora_skip_second))


def set_deterministic():
    """Deterministic kernels where PyTorch has them, and no kernel choice that may depend on the process's state
    (both runs must pick the same kernels, not just reproducible ones). Before any CUDA work (the cuBLAS workspace).
    - cuBLAS workspace fixed, use_deterministic_algorithms (warn_only: adaptive pooling's backward has no
      deterministic CUDA kernel; its last-bit noise only reaches vis_in), math attention backend;
    - cuDNN off (native convolutions): its algorithm choice weighs the workspace the caching allocator can give,
      which differs between the one-GPU process and a pipeline stage (the reader's convolutions, base.*);
    - plain cuBLAS instead of cuBLASLt (whose heuristics take the operands' alignment), and no reduced-precision
      split-K reductions in bf16 GEMMs."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cudnn.enabled = False
    for name in ('enable_flash_sdp', 'enable_mem_efficient_sdp', 'enable_cudnn_sdp'):
        if hasattr(torch.backends.cuda, name):
            getattr(torch.backends.cuda, name)(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if torch.cuda.is_available() and hasattr(torch.backends.cuda, 'preferred_blas_library'):
        torch.backends.cuda.preferred_blas_library('cublas')


# ------------------------------------------------------------------------------------------------ --tiny (CPU)
TINY_L, TINY_C, TINY_FFN = 3, 128, 256


def tiny_rwkv():
    """A random 3-layer RWKV-7 (as tests/test_vision_reader.tiny_rwkv)."""
    from rwkvtune.models.auto_model import AutoModel
    from rwkvtune.models.configuration import RWKVConfig
    from rwkvtune.models.rwkv7.model import RWKV7Model
    torch.manual_seed(0)
    src = RWKV7Model(RWKVConfig(n_layer=TINY_L, n_embd=TINY_C, vocab_size=65536, head_size_a=64, dim_att_lora=32,
                                dim_gate_lora=32, dim_mv_lora=32, dim_ffn=TINY_FFN))
    with torch.no_grad():
        for n, p in src.named_parameters():
            if n.endswith(('ln0.weight', 'ln1.weight', 'ln2.weight', 'ln_out.weight', 'ln_x.weight')):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif p.ndim >= 2:
                p.normal_(std=1.0 if n == 'emb.weight' else 0.3 / p.shape[-1] ** 0.5)
            else:
                p.add_(0.1 * torch.randn_like(p))
    sd = src.state_dict()
    model = RWKV7Model(AutoModel.config_from_state_dict(sd))
    model.load_state_dict(sd, strict=True)
    return model.eval().requires_grad_(False)


class TinyTower:
    out_dim, merge = 32, 2

    def __init__(self):
        g = torch.Generator().manual_seed(1)
        self.grids = {0: torch.randn(6, 8, 32, generator=g), 1: torch.randn(5, 5, 32, generator=g)}

    def __call__(self, images, prepared=None):
        return [self.grids[i] for i in images]


def tiny_build(rwkv_path, qwen_dir, recipe=None, device='cuda', stage=None):
    torch.manual_seed(0)
    reader = Reader(TINY_L, TINY_C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    return VisionReaderRWKV(tiny_rwkv(), TinyTower(), train.official_tokenizer(), reader, recipe)


def tiny_steps(a):
    steps = []
    for s in range(a.steps):
        mbs = [[{'question': f'How many? {s}', 'image': 0, 'answer': str(3 + s), 'K': 16},
                {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first',
                 'turns': [('And the colour?', 'red')]}],
               [{'question': f'Where is it? {s}', 'image': 1, 'answer': 'left', 'K': 25}],
               [{'question': 'Describe.', 'image': 1, 'answer': 'a grid of dots', 'K': 25},
                {'question': f'Count {s}', 'image': 0, 'answer': 'many', 'K': 48}]]
        steps.append([(mb, mb, {'pixel_values': None}) for mb in mbs])
    return steps


# ------------------------------------------------------------------------------------------------ the probe
class Probe:
    """Answer-pass gradients of one micro-batch, per layer: every block's output, every state-channel injection, the
    RWKV input (the first micro-batch run with gradients while ``on``; a block recomputed in backward is skipped).
    Installed by patching RWKV7Block.forward and ImageContext.entry in this process."""

    def __init__(self):
        self.on, self.out, self.inj, self.inp = False, {}, {}, {}
        self.seen, self.inj_seen = set(), set()

    def reset(self):
        self.__init__()

    def install(self):
        from rwkvtune.models.rwkv7.image_context import ImageContext
        from rwkvtune.models.rwkv7.model import RWKV7Block
        probe, forward, entry = self, RWKV7Block.forward, ImageContext.entry

        def keep(store, key):
            def hook(g):
                store[key] = g.detach().float().cpu()
            return hook

        def probed_forward(block, x, v_first, img=None):
            record = probe.on and torch.is_grad_enabled() and block.layer_id not in probe.seen
            if record:
                probe.seen.add(block.layer_id)
                if block.layer_id == 0 and x.requires_grad:
                    x.register_hook(keep(probe.inp, 0))
            out = forward(block, x, v_first) if img is None else forward(block, x, v_first, img)
            if record and out[0].requires_grad:
                out[0].register_hook(keep(probe.out, block.layer_id))
            return out

        def probed_entry(ctx, layer, x):
            add = ctx.inject.get(layer)
            if (probe.on and add is not None and add.requires_grad and torch.is_grad_enabled()
                    and layer not in probe.inj_seen):
                probe.inj_seen.add(layer)
                add.register_hook(keep(probe.inj, layer))
            return entry(ctx, layer, x)
        RWKV7Block.forward, ImageContext.entry = probed_forward, probed_entry

    def save(self, path):
        torch.save({'out': self.out, 'inj': self.inj, 'inp': self.inp}, path + '.tmp')
        os.replace(path + '.tmp', path)


PROBE = Probe()


def merge_probes(*parts):
    out = {'out': {}, 'inj': {}, 'inp': {}}
    for part in parts:
        for k in out:
            out[k].update(part[k])
    return out


def wait_for(path, timeout=300):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout:
            raise TimeoutError(f'{path} did not appear')
        time.sleep(0.5)
    return torch.load(path, weights_only=False)


# ------------------------------------------------------------------------------------------------ data, model
class CpuPrep:
    """The tower's CPU preprocessing alone (``Tower.prepare``, ``merge``): the data threads outlive the cut and must not
    keep a model on the GPU alive (they held the reference's tower)."""

    def __init__(self, tower):
        self.proc, self.merge = tower.proc, tower.merge

    def prepare(self, images):
        return self.proc(images=images, return_tensors='pt')


def fixed_steps(a, args, tower):
    """--steps optimizer steps of micro-batches from the trainer's data pipeline, cut once; then the data threads stop
    (parked on the row lock)."""
    stream, done = iter(ShardStream(expand_mix(args.data, log=lambda m: print(m, flush=True)), seed=args.seed)), []

    def rows():
        for r in stream:
            if done:
                threading.Event().wait()
            yield r
    fmt = SampleFormat(args.mc_shuffle, args.blind_frac, args.max_answer_chars, args.reread_frac)
    feed = prefetcher(rows(), CpuPrep(tower), fmt, args.token_budget, workers=args.workers, extra_k=args.two_look,
                      dense_re=re.compile(args.dense_k) if args.dense_k else None, multi_k_cap=args.multi_k_cap)
    steps = []
    for _ in range(a.steps):
        mbs, got = [], 0
        while got < args.batch:
            mbs.append(next(feed))
            got += len(mbs[-1][0])
        steps.append(mbs)
    done.append(True)
    return steps


def prepare(model, args, ck):
    """The reader's start: the checkpoint's weights (with its prefix and LoRA), or a fresh one with the flags'."""
    if ck is not None:
        load_reader(model, ck, ema=False)
    else:
        if args.prefix:
            model.enable_prefix(args.prefix)
        if args.lora_rank:
            model.enable_lora(args.lora_rank)
    model.reader.train()
    return {k: v.detach().cpu().clone() for k, v in model.reader.state_dict().items()}


def optimizer(model, args, ck):
    """The trainer's optimizer groups (profile.make_optimizer), with the checkpoint's moments when it has them."""
    opt, params = make_optimizer(model, args, fused=torch.cuda.is_available())
    if ck is not None and 'opt' in ck:
        opt.load_state_dict(copy.deepcopy(ck['opt']))   # a copy: on CPU the state would alias the checkpoint's
    return opt, params


def point(init, k, jump, seed):
    """Teacher-forced weight point k: the start, plus (k > 0) a seeded perturbation of `jump` x each tensor's RMS
    (an absolute `jump` for an all-zero tensor, e.g. a fresh LoRA's B)."""
    if k == 0 or not jump:
        return init
    g = torch.Generator().manual_seed(seed * 1000 + k)
    out = {}
    for n, v in init.items():
        if v.is_floating_point():
            rms = v.float().pow(2).mean().sqrt().item()
            v = v + (jump * (rms if rms > 0 else 1.0) * torch.randn(v.shape, generator=g)).to(v.dtype)
        out[n] = v
    return out


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def fixed_grids(model, steps):
    """The frozen tower's grids of every micro-batch, computed once (kept in host memory) and given to every run, as
    the tower-ahead thread gives them (so the tower is no longer part of the comparison). With cuDNN, also when
    --deterministic turned it off: the tower's patch embedding is a Conv3d, very slow without it."""
    out = []
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True), torch.no_grad(), \
            torch.autocast('cuda', dtype=torch.bfloat16):
        for mbs in steps:
            row = []
            for items, batch, prepared in (mb[:3] for mb in mbs):
                grids = model.tower_grids(batch, prepared)
                row.append((items, batch, prepared, None if grids is None else [g.cpu() for g in grids]))
            out.append(row)
    return out


def feed_of(model, mbs, args):
    feed = iter(mbs)
    if len(mbs[0]) == 4:   # grids given (fixed_grids)
        return feed
    return TowerAhead(feed, model) if torch.cuda.is_available() and not args.no_tower_overlap else feed


def gradient(model, weights, mbs, args, step_fn):
    """One step's gradient (pre-clip, fp32 on the host) and loss from `weights`, without an optimizer step."""
    model.reader.load_state_dict(weights)
    model.reader.zero_grad(set_to_none=True)
    feed = feed_of(model, mbs, args)
    total_t = step_fn(model, feed, args, args.batch)[0]
    loss = total_t.item()
    if isinstance(feed, TowerAhead):
        feed.close()
    return {n: p.grad.detach().float().cpu().clone() for n, p in model.reader.named_parameters()
            if p.grad is not None}, loss


def free_run(model, init, ck, steps, args, step_fn, label):
    """The trainer's steps from `init` (and the checkpoint's optimizer moments). Returns per-step records."""
    model.reader.load_state_dict(init)
    opt, params = optimizer(model, args, ck)
    records = []
    for i, mbs in enumerate(steps):
        for g in opt.param_groups:
            g['lr'] = args.lr * g.get('lr_mult', 1.0)
        opt.zero_grad(set_to_none=True)
        feed = feed_of(model, mbs, args)
        sync()
        t0 = time.perf_counter()
        total_t, _, n_seq = step_fn(model, feed, args, args.batch)[:3]
        loss = total_t.item()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        if model.reader.lora is not None:
            torch.nn.utils.clip_grad_norm_(model.reader.lora.parameters(), 1.0)
        opt.step()
        sync()
        dt = time.perf_counter() - t0
        if isinstance(feed, TowerAhead):
            feed.close()
        records.append({'loss': loss, 'gn': gn, 's': dt, 'samples': sum(len(mb[0]) for mb in mbs)})
        print(f'  {label} step {i + 1}: loss {loss:.6f}  gn {gn:.6f}  {dt:.2f}s', flush=True)
    return records


def units(grads, bounds):
    """Comparison units: every reader tensor; the ones indexed by layer (the LoRA's, layer_mix) per pipeline stage."""
    n_layer = bounds[-1][1]
    out = {}
    for n, g in grads.items():
        if (n.startswith('lora.') or n == 'layer_mix') and g.shape[0] == n_layer:
            for s, (lo, hi) in enumerate(bounds):
                out[f'{n}[stage {s}: layers {lo}-{hi - 1}]'] = g[lo:hi]
        else:
            out[n] = g
    return out


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def rel_num(a, b):
    return abs(a - b) / max(abs(b), 1e-30)


def samples_per_s(records):
    later = records[1:] or records
    return sum(r['samples'] for r in later) / sum(r['s'] for r in later)


def peak_gib():
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def free_memory():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    a = parse(argv)
    if a.deterministic:
        set_deterministic()
    train.default_alloc_conf()
    if a.tiny:   # the trainer's builders swapped for the random model (the tests' setup)
        train.build = tiny_build
        pipeline.load_stage_rwkv = lambda path, lo, hi, first, last, device='cuda', dtype=None: \
            pipeline.slice_rwkv(tiny_rwkv(), lo, hi, first, last)
    if int(os.environ.get('WORLD_SIZE', '1')) != 2:
        sys.exit('run with torchrun --nproc_per_node=2 (one process per GPU)')
    ck = load_checkpoint(a.init)
    args = trainer_args(a, 2, ck)
    recipe = make_recipe(args, ck)
    if a.probe:
        os.makedirs(a.probe, exist_ok=True)
        PROBE.install()
    pipe = pipeline.Pipeline(args)
    if pipe.stage:
        if a.probe and not a.no_reference:   # its first step is the pipeline's first teacher-forced point
            PROBE.on = True
            serve_step = pipeline.Pipeline._serve_step

            def serve_then_save(self, *args_, **kwargs):
                out = serve_step(self, *args_, **kwargs)
                if PROBE.on:   # saved at once: rank 0 prints the probe table right after its first point
                    PROBE.save(os.path.join(a.probe, f'pp.rank{self.stage}.pt'))
                    PROBE.on = False
                return out
            pipeline.Pipeline._serve_step = serve_then_save
        pipe.serve(args)
        return 0
    dev = pipe.device
    t_start = time.time()
    say = lambda m: print(f'[{(time.time() - t_start) / 60:5.1f} min] {m}', flush=True)
    say(f'pipeline check: {a.steps} steps of {a.batch} samples, token budget {a.token_budget}, grad-ckpt '
        f'{"on" if a.grad_ckpt else "off"}, ' + (f'from {a.init} (step {ck.get("step")})' if ck else 'fresh reader')
        + f', lr {args.lr:.3g}, recipe {recipe.to_dict()}, len_power {args.len_power}, LoRA rank {args.lora_rank}, '
        f'prefix {args.prefix}' + (', deterministic kernels, tower grids computed once' if a.deterministic else '')
        + (', no free-running part' if a.no_free else ''))
    ok = True

    steps, init, ref = (tiny_steps(a) if a.tiny else None), None, None
    if not a.no_reference:
        say('reference: one GPU, the whole model')
        torch.manual_seed(args.seed)
        model = train.build(args.rwkv, args.qwen, recipe, device=dev)
        model.grad_ckpt_tokens, _ = train.resolve_grad_ckpt_tokens(args.grad_ckpt_tokens, dev)
        init = prepare(model, args, ck)
        if steps is None:
            steps = fixed_steps(a, args, model.tower)
        if a.deterministic:
            steps = fixed_grids(model, steps)
        ref = {'tf': []}
        for k, mbs in enumerate(steps):   # teacher-forced: each point twice (the noise)
            w = point(init, k, a.jump, a.seed)
            PROBE.on = bool(a.probe) and k == 0
            g1, l1 = gradient(model, w, mbs, args, train.accumulate)
            if PROBE.on:
                PROBE.save(os.path.join(a.probe, 'ref.gpu0.pt'))
                PROBE.reset()
            g2, l2 = gradient(model, w, mbs, args, train.accumulate)
            u1, u2 = units(g1, pipe.bounds), units(g2, pipe.bounds)
            noise = {u: rel(u2[u], u1[u]) for u in u1 if u in u2}
            ref['tf'].append({'grads': g1, 'loss': l1, 'loss_noise': rel_num(l2, l1), 'noise': noise,
                              'missing': sorted(set(u1) ^ set(u2))})
            say(f'  reference point {k + 1}: loss {l1:.6f}, noise: median {statistics.median(noise.values()):.1e}, '
                f'max {max(noise.values()):.1e} (' + ', '.join(f'{u} {noise[u]:.1e}' for u in sorted(
                    noise, key=noise.get, reverse=True)[:3] if noise[u]) + ')')
        if a.cross_gpu and torch.cuda.is_available():
            other = torch.device('cuda', 1 - dev.index)
            say(f'reference on {other}: the first teacher-forced point again')
            with torch.cuda.device(other):   # the WKV kernels launch on the current device
                torch.manual_seed(args.seed)
                model1 = train.build(args.rwkv, args.qwen, recipe, device=other)
                model1.grad_ckpt_tokens, _ = train.resolve_grad_ckpt_tokens(args.grad_ckpt_tokens, other)
                prepare(model1, args, ck)
                PROBE.on = bool(a.probe)
                g, loss = gradient(model1, point(init, 0, a.jump, a.seed), steps[0], args, train.accumulate)
                if PROBE.on:
                    PROBE.save(os.path.join(a.probe, 'ref.gpu1.pt'))
                    PROBE.reset()
                ref['cross'] = {'grads': g, 'loss': loss, 'device': str(other)}
                del model1
                free_memory()
            report_cross(ref, pipe.bounds)
        if not a.no_free:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            ref['free'] = free_run(model, init, ck, steps, args, train.accumulate, 'reference run 1')
            ref['mem'] = peak_gib()
            ref['free2'] = free_run(model, init, ck, steps, args, train.accumulate, 'reference run 2')
        del model
        free_memory()
        if torch.cuda.is_available():
            say(f'GPU 0 after freeing the reference: {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated, '
                f'{torch.cuda.memory_reserved() / 2**30:.2f} GiB reserved')

    torch.manual_seed(args.seed)
    model = pipe.attach(train.build(args.rwkv, args.qwen, recipe, device=dev, stage=pipe.bounds[0]))
    model.grad_ckpt_tokens, _ = train.resolve_grad_ckpt_tokens(args.grad_ckpt_tokens, dev)
    start = prepare(model, args, ck)
    init = start if init is None else init
    if steps is None:
        steps = fixed_steps(a, args, model.tower)
        if a.deterministic:
            steps = fixed_grids(model, steps)
    inflight = [int(x) or 2 * pipe.P for x in a.inflight.split(',')]
    pp = {'tf': [], 'free': []}
    if ref is not None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        pipe.inflight = inflight[0]
        say(f'pipeline: {pipe.P} stages, layers {pipe.counts}; teacher-forced points, {pipe.inflight} in flight')
        for k, mbs in enumerate(steps):
            PROBE.on = bool(a.probe) and k == 0
            g, loss = gradient(model, point(init, k, a.jump, a.seed), mbs, args, pipe.step)
            if PROBE.on:
                PROBE.save(os.path.join(a.probe, 'pp.rank0.pt'))
                PROBE.on = False
                probes = {'ref': torch.load(os.path.join(a.probe, 'ref.gpu0.pt'), weights_only=False),
                          'pp': merge_probes(*(wait_for(os.path.join(a.probe, f'pp.rank{r}.pt'))
                                               for r in range(pipe.P)))}
                if 'cross' in ref:
                    probes['ref other GPU'] = torch.load(os.path.join(a.probe, 'ref.gpu1.pt'), weights_only=False)
                report_probe(probes)
            pp['tf'].append({'grads': g, 'loss': loss})
            ok &= report_tf_point(a, ref, pp, pipe.bounds, k)
    if not a.no_free:
        for w in inflight:
            pipe.inflight = w
            say(f'pipeline: {pipe.P} stages, layers {pipe.counts}, {w} micro-batch(es) in flight')
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            records = free_run(model, init, ck, steps, args, pipe.step, f'pipeline ({w} in flight)')
            pp['free'].append({'inflight': w, 'records': records, 'mem': list(pipe.mem)})
        ok &= report_free(a, ref, pp)
    pipe.close()
    say('PASS' if ok else 'FAIL')
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ report
def report_cross(ref, bounds):
    """Section 0 (--cross-gpu), printed as soon as both reference gradients exist."""
    c, r = ref['cross'], ref['tf'][0]
    uc, ur = units(c['grads'], bounds), units(r['grads'], bounds)
    d = {u: rel(uc[u], ur[u]) for u in ur if u in uc}
    worst = sorted(d, key=d.get, reverse=True)[:6]
    print(f'0. the same reference gradient (point 1) on {c["device"]} vs GPU 0: loss {c["loss"]:.6f} vs {r["loss"]:.6f} '
          f'({rel_num(c["loss"], r["loss"]):.1e}); {sum(v == 0 for v in d.values())} of {len(d)} units bit-identical; '
          'largest: ' + ', '.join(f'{u} {d[u]:.1e}' for u in worst), flush=True)


def report_probe(probes):
    ref = probes['ref']
    print('probe: the first micro-batch of point 1, relative difference from the reference on GPU 0 (0 = identical)')
    others = [k for k in probes if k != 'ref']
    print('  ' + f'{"gradient":28s}' + ''.join(f'{k:>16s}' for k in others))
    rows = [(f'block {l} output', 'out', l) for l in sorted(ref['out'], reverse=True)]
    rows += [(f'injection at layer {l}', 'inj', l) for l in sorted(ref['inj'], reverse=True)]
    rows += [('RWKV input', 'inp', 0)] if 0 in ref['inp'] else []
    first = {}
    for name, kind, key in rows:
        cells = []
        for k in others:
            other = probes[k][kind].get(key)
            if other is None:
                cells.append(f'{"missing":>16s}')
                continue
            dv = rel(other, ref[kind][key])
            cells.append(f'{dv:16.1e}')
            if dv and kind == 'out' and k not in first:
                first[k] = key
        print(f'  {name:28s}' + ''.join(cells))
    for k in others:
        print(f'  {k}: ' + (f'block outputs differ from block {first[k]} down (backward order: from the top)'
                            if k in first else 'every block output gradient identical'))
    sys.stdout.flush()


def report_tf_point(a, ref, pp, bounds, k):
    """Section 1, weight point k: printed as soon as the pipeline's gradient there is known. Returns ok."""
    nf, r, p = a.noise_factor, ref['tf'][k], pp['tf'][k]
    if k == 0:
        print(f'1. teacher-forced gradients ({len(ref["tf"])} weight points, jump {a.jump}; a unit fails above '
              f'max({a.tol:g}, {nf:g} x its reference noise, 2 x the median unit noise))', flush=True)
    bad = []   # (how far over its limit, text): the worst first
    ur, up = units(r['grads'], bounds), units(p['grads'], bounds)
    missing = sorted(set(ur) ^ set(up)) + r['missing']
    if missing:
        bad.append((float('inf'), f'gradients missing or extra: {missing[:4]}'))
    med = statistics.median(r['noise'].values())
    worst, worst_ratio, identical = None, 0.0, 0
    for u in ur:
        if u not in up:
            continue
        d = rel(up[u], ur[u])
        thr = max(a.tol, nf * r['noise'].get(u, 0.0), 2 * med)
        identical += d == 0
        if d / thr > worst_ratio:
            worst, worst_ratio, worst_d, worst_thr = u, d / thr, d, thr
        if not d <= thr:
            bad.append((d / thr, f'{u}: {d:.2e} (allowed {thr:.1e}, its reference noise {r["noise"].get(u, 0):.1e})'))
    dl = rel_num(p['loss'], r['loss'])
    if not dl <= max(a.tol, nf * r['loss_noise']):
        bad.append((float('inf'), f'loss {p["loss"]:.6f} vs {r["loss"]:.6f} ({dl:.2e}, reference noise '
                                  f'{r["loss_noise"]:.1e})'))
    print(f'  point {k + 1}: loss reference {r["loss"]:.6f} pipeline {p["loss"]:.6f} ({dl:.1e}); reference '
          f'noise median {med:.1e} max {max(r["noise"].values()):.1e}; {identical} of {len(ur)} units '
          f'bit-identical' + (f'; closest to its limit: {worst} {worst_d:.1e} of {worst_thr:.1e}' if worst else ''))
    bad.sort(key=lambda b: -b[0])
    for _, b in bad[:12]:
        print('    MISMATCH: ' + b)
    if len(bad) > 12:
        print(f'    ... {len(bad) - 12} more units over their limits')
    sys.stdout.flush()
    return not bad


def report_free(a, ref, pp):
    """Section 2: the free-running steps, speed and memory. Returns ok."""
    ok, nf = True, a.noise_factor
    if ref is not None:
        print(f'2. free-running steps (pipeline vs reference run 1; floor: reference run 2 vs run 1 so far; fails '
              f'above max({a.tol:g}, {nf:g} x floor))')
        print(f'  reference: {samples_per_s(ref["free"]):.2f} samples/s, peak {ref["mem"]:.1f} GiB (GPU 0)')
    for run in pp['free']:
        sps = samples_per_s(run['records'])
        line = (f'  pipeline, {run["inflight"]} in flight: {sps:.2f} samples/s, peak '
                + ' / '.join(f'{m:.1f}' for m in run['mem']) + ' GiB (stage 0 / 1)')
        if ref is not None:
            line += f', {sps / (2 * samples_per_s(ref["free"])):.0%} of ideal (2 x one GPU)'
        print(line)
        if ref is None:
            continue
        floor = {'loss': 0.0, 'gn': 0.0}
        for i, (r1, r2, p) in enumerate(zip(ref['free'], ref['free2'], run['records'])):
            for k in ('loss', 'gn'):
                floor[k] = max(floor[k], rel_num(r2[k], r1[k]))
                d = rel_num(p[k], r1[k])
                lim = max(a.tol, nf * floor[k])
                flag = '' if d <= lim else '   MISMATCH'
                print(f'    step {i + 1} {k:4s} reference {r1[k]:.6f} / {r2[k]:.6f}  pipeline {p[k]:.6f}  '
                      f'difference {d:.1e}, floor {floor[k]:.1e}{flag}')
                ok &= not flag
    sys.stdout.flush()
    return ok


if __name__ == '__main__':
    sys.exit(main())
