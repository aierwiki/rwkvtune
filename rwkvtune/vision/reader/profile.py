"""Profile one training step of the question-first reader trainer on a GPU.

python -m rwkvtune.vision.reader.profile --rwkv rwkv7-g1m-1.5b.pth --qwen Qwen3.5-0.8B/ \\
    --data '/data/mix/*.parquet' [--init runs/r1/last.pt] [--batch 64 --token-budget 8000] [--torch-profiler] \\
    [--grad-ckpt --grad-ckpt-tokens auto,9000,20000] [--tower-overlap both]

A step is exactly the trainer's (``train.py``): the same model (``train.build``), optimizer groups, data pipeline
and loss call, micro-batches until ``--batch`` samples, gradient clipping and an AdamW step. Reported:

1. step time without instrumentation (the default stream synchronised only at step boundaries, as the trainer's
   per-step ``item()`` does), for every configuration: each recompute threshold of --grad-ckpt-tokens, with the
   tower in line and/or one micro-batch ahead on a side stream (--tower-overlap); peak memory, and how long the
   trainer waited for the tower thread. The tower's grids from both paths are compared bit for bit first;
2. the overlap's effect: speed-up in padded tokens/s (steps differ in data, tokens/s evens that out) and the share
   of the in-line tower time it hides; the thresholds' effect relative to the first one;
3. a breakdown (tower in line, first threshold) from timers bracketed by ``torch.cuda.synchronize()``: data wait,
   tower, question pass, reader, second look, main RWKV forward, head + loss, backward, optimizer. The
   synchronisations remove the overlap between host and device, so the instrumented total is a little above the
   plain one;
4. optionally (``--torch-profiler``) the top kernels of one step by device time, and a Chrome trace (with the tower
   ahead when that is measured, so the trace shows both streams).

Nothing is saved: the reader weights change in memory only. Every wait is bounded by --timeout.
"""
import argparse
import contextlib
import gc
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict

import torch

from rwkvtune.models.rwkv7.model import blocks_to_recompute
from .data import TowerAhead, with_grids

# ------------------------------------------------------------------------------------------------ timers
class PhaseTimer:
    """Nested phase timer. ``sync``: synchronise the device around each phase and record its time (self time =
    own time minus nested phases); otherwise phases only appear as ``record_function`` ranges in a profile."""

    def __init__(self, sync=True, device_sync=None):
        self.sync = sync
        self.device_sync = device_sync or (torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None))
        self._local = threading.local()   # phases nest per thread (the tower may run in its own thread)
        self.self_s = defaultdict(float)
        self.calls = Counter()

    @property
    def stack(self):
        stack = getattr(self._local, 'stack', None)
        if stack is None:
            stack = self._local.stack = []
        return stack

    def inside(self, label):
        return any(frame[0] == label for frame in self.stack)

    @contextlib.contextmanager
    def phase(self, label):
        with torch.profiler.record_function(label):
            if not self.sync:
                self.stack.append([label, 0.0])
                try:
                    yield
                finally:
                    self.stack.pop()
                return
            self.device_sync()
            start = time.perf_counter()
            self.stack.append([label, 0.0])
            try:
                yield
            finally:
                self.device_sync()
                elapsed = time.perf_counter() - start
                _, nested = self.stack.pop()
                self.self_s[label] += elapsed - nested
                self.calls[label] += 1
                if self.stack:
                    self.stack[-1][1] += elapsed


class _NullTimer(PhaseTimer):
    """Records nothing and adds no profiler ranges (the plain, un-instrumented step)."""

    def __init__(self):
        super().__init__(sync=False, device_sync=lambda: None)

    @contextlib.contextmanager
    def phase(self, label):
        yield


NULL_TIMER = _NullTimer()


# ------------------------------------------------------------------------------------------------ instrumentation
PHASES = [  # report order; labels produced by instrument() and train_step()
    'data: prefetch wait', 'tower', 'question pass: RWKV', 'question pass: reader interface', 'reader: first look',
    'read_images: glue', 'second look: RWKV', 'second look: reader interface', 'second look: reader',
    'second look: glue', 'assemble', 'main RWKV forward', 'loss: head + CE + glue', 'backward',
    'optimizer: clip + step', 'step: other',
]


class _TimedCallable:
    """Wraps a plain callable attribute (a tower that is not an nn.Module) and forwards everything else."""

    def __init__(self, inner, call):
        self._inner, self._call = inner, call

    def __call__(self, *args, **kwargs):
        return self._call(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


@contextlib.contextmanager
def instrument(model, timer):
    """Time the reader's passes inside ``model.loss`` without changing any computation: instance-level wrappers
    around the tower, ``read_images``, ``_second_look``, ``run_rwkv``, ``assemble`` and the reader's ``question``
    and ``forward``. Labels follow the active phase (the RWKV runs once for the question, once for the second
    look and once for the answer). Removed on exit."""
    def second():
        return timer.inside('second look: glue')

    def wrap(fn, label_of):
        def wrapped(*args, **kwargs):
            with timer.phase(label_of()):
                return fn(*args, **kwargs)
        return wrapped

    installed = []   # (object, attribute, previous instance value or _MISSING)

    def install(obj, name, label_of):
        previous = obj.__dict__.get(name, _MISSING)
        setattr(obj, name, wrap(getattr(obj, name), label_of))
        installed.append((obj, name, previous))

    install(model, 'read_images', lambda: 'read_images: glue')
    install(model, '_second_look', lambda: 'second look: glue')
    install(model, 'run_rwkv', lambda: ('second look: RWKV' if second() else
                                        'question pass: RWKV' if timer.inside('read_images: glue') else
                                        'main RWKV forward'))
    install(model, 'assemble', lambda: 'assemble')
    install(model.reader, 'question', lambda: ('second look: reader interface' if second() else
                                               'question pass: reader interface'))
    install(model.reader, 'forward', lambda: 'second look: reader' if second() else 'reader: first look')
    tower = model.tower
    tower_swapped = False
    if isinstance(tower, torch.nn.Module):
        install(tower, 'forward', lambda: 'tower')
    elif tower is not None:
        model.tower = _TimedCallable(tower, wrap(tower, lambda: 'tower'))
        tower_swapped = True
    try:
        yield model
    finally:
        for obj, name, previous in reversed(installed):
            if previous is _MISSING:
                obj.__dict__.pop(name, None)
            else:
                obj.__dict__[name] = previous
        if tower_swapped:
            model.tower = tower


_MISSING = object()


# ------------------------------------------------------------------------------------------------ the trainer's step
def make_optimizer(model, args, fused=True):
    """The trainer's optimizer groups (reader weights with decay, vectors without, then LoRA, prefix, image boundary).

    train.py builds the first two groups before the prefix, the boundary vectors and the LoRA exist, so none of them
    is in those (nor in the clipped ``params``); here they may already be enabled (--init, --prefix, --boundary),
    hence the explicit exclusion."""
    params = [p for n, p in model.reader.named_parameters()
              if p.requires_grad and not n.startswith(('lora.', 'boundary.', 'changes.')) and n != 'prefix']
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': args.wd}, {'params': no_decay, 'weight_decay': 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=fused)
    if model.reader.lora is not None:
        opt.add_param_group({'params': list(model.reader.lora.parameters()), 'weight_decay': 0.0,
                             'lr_mult': args.lora_lr_mult})
    if model.reader.prefix is not None:
        opt.add_param_group({'params': [model.reader.prefix], 'weight_decay': 0.0, 'lr_mult': args.prefix_lr_mult})
    if model.reader.boundary is not None:
        opt.add_param_group({'params': list(model.reader.boundary.parameters()), 'weight_decay': 0.0,
                             'lr_mult': args.boundary_lr_mult})
    return opt, params


def train_step(model, opt, params, feed, args, timer=NULL_TIMER, lr=None):
    """One optimizer step exactly as in ``train.py``'s loop. Returns a dict of step statistics."""
    lr = args.lr if lr is None else lr
    for g in opt.param_groups:
        g['lr'] = lr * g.get('lr_mult', 1.0)
    opt.zero_grad(set_to_none=True)
    total, got, micro, tokens, seq_tokens, longest, recomputed = 0.0, 0, 0, 0, 0, 0, 0
    while got < args.batch:
        with timer.phase('data: prefetch wait'):
            items, batch, prepared, grids = with_grids(next(feed))
        w = len(batch) / args.batch
        with timer.phase('loss: head + CE + glue'):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, info = model.loss(batch, use_state=not args.no_state,
                                        grad_ckpt='auto' if args.grad_ckpt else False,
                                        prepared=prepared, len_power=args.len_power, grids=grids,
                                        turn_power=getattr(args, 'turn_power', None))
        with timer.phase('backward'):
            (loss * w).backward()
        total += loss.item() * w
        got += len(items)
        micro += 1
        tokens += info['tokens']
        seq_tokens += info['seq_tokens']
        longest = max(longest, info['seq_tokens'] // max(1, len(batch)))
        n = model.rwkv.config.n_layer
        recomputed += blocks_to_recompute(info['seq_tokens'], model.grad_ckpt_tokens, n) / n if args.grad_ckpt else 0
    with timer.phase('optimizer: clip + step'):
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        if model.reader.lora is not None:
            torch.nn.utils.clip_grad_norm_(model.reader.lora.parameters(), 1.0)
        opt.step()
    return {'loss': total, 'grad_norm': gn, 'samples': got, 'micro_batches': micro, 'answer_tokens': tokens,
            'seq_tokens': seq_tokens, 'longest_padded': longest, 'recomputed': recomputed}


def timed_step(model, opt, params, feed, args, timer=NULL_TIMER):
    """Wall time of one step between syncs of the default stream: the tower thread's side stream keeps running
    across the boundary, as in training (the trainer only syncs through its per-step ``item()``)."""
    sync = (lambda: torch.cuda.current_stream().synchronize()) if torch.cuda.is_available() else (lambda: None)
    sync()
    start = time.perf_counter()
    stats = train_step(model, opt, params, feed, args, timer)
    sync()
    stats['seconds'] = time.perf_counter() - start
    return stats


# ------------------------------------------------------------------------------------------------ report
def breakdown_table(timer, steps, step_seconds):
    """Rows (label, ms per step, share of the instrumented step); 'step: other' = what no phase covers."""
    per_step = {label: s / steps for label, s in timer.self_s.items()}
    covered = sum(per_step.values())
    step_ms = step_seconds * 1e3
    per_step['step: other'] = max(0.0, step_seconds - covered)
    rows = []
    for label in PHASES + sorted(set(per_step) - set(PHASES)):
        if label in per_step:
            ms = per_step[label] * 1e3
            rows.append((label, ms, ms / step_ms if step_ms > 0 else float('nan'), timer.calls[label] / steps))
    return rows


def print_table(rows, plain_ms, instrumented_ms):
    print(f"\n{'phase':<36}{'ms/step':>10}{'share':>8}{'calls':>7}")
    for label, ms, share, calls in rows:
        print(f"{label:<36}{ms:>10.1f}{share:>8.1%}{calls:>7.1f}")
    print(f"{'total (instrumented)':<36}{instrumented_ms:>10.1f}")
    print(f"{'total (plain, no phase syncs)':<36}{plain_ms:>10.1f}")
    groups = {
        'data / tower': ('data: prefetch wait', 'tower'),
        'question pass': ('question pass: RWKV', 'question pass: reader interface', 'read_images: glue'),
        'reader (first look)': ('reader: first look',),
        'second look': ('second look: RWKV', 'second look: reader interface', 'second look: reader',
                        'second look: glue'),
        'main RWKV forward (+ assemble, head, loss)': ('assemble', 'main RWKV forward', 'loss: head + CE + glue'),
        'backward': ('backward',),
        'optimizer': ('optimizer: clip + step',),
    }
    by_label = {label: ms for label, ms, _, _ in rows}
    print('\ngrouped:')
    for name, labels in groups.items():
        ms = sum(by_label.get(label, 0.0) for label in labels)
        print(f"  {name:<44}{ms:>10.1f} ms {ms / instrumented_ms if instrumented_ms else float('nan'):>7.1%}")


def top_kernels(model, opt, params, make_feed, args):
    """One step under torch.profiler (phase labels as record_function ranges, no extra syncs). make_feed() gives
    the step's feed; a TowerAhead is filled by one untimed step first and closed afterwards."""
    from torch.profiler import ProfilerActivity, profile
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    labels = PhaseTimer(sync=False)
    with instrument(model, labels) as m:
        feed = make_feed()
        ahead = isinstance(feed, TowerAhead)
        try:
            if ahead:
                timed_step(m, opt, params, feed, args, labels)
            with profile(activities=activities, record_shapes=False) as prof:
                timed_step(m, opt, params, feed, args, labels)
        finally:
            if ahead:
                feed.close()
    averages = prof.key_averages()
    table = None
    for key in ('self_device_time_total', 'self_cuda_time_total', 'self_cpu_time_total'):
        try:
            table = averages.table(sort_by=key, row_limit=args.top)
            break
        except Exception:
            continue
    print(f'\ntop {args.top} operators/kernels of one step (tower {"ahead" if ahead else "in line"}):')
    print(table if table is not None else '(no table available)')
    if args.trace:
        prof.export_chrome_trace(args.trace)
        print(f'Chrome trace written to {args.trace}')


def check_tower(model, feed):
    """One micro-batch's tower grids in line (main thread, current stream, the trainer's autocast) and through
    TowerAhead (its thread and side stream). Returns (bit-identical, max abs difference, images)."""
    mb = next(feed)
    _, batch, prepared, _ = with_grids(mb)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        ref = model.tower_grids(batch, prepared)
    ahead = TowerAhead(iter([mb]), model)
    try:
        grids = next(ahead)[3]
    finally:
        ahead.close()
    torch.cuda.synchronize()
    ref, grids = ref or [], grids or []
    same = len(ref) == len(grids) and all(a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
                                          for a, b in zip(ref, grids))
    diff = max([(a.float() - b.float()).abs().max().item() for a, b in zip(ref, grids) if a.shape == b.shape] or [0.0])
    return same, diff, len(ref)


def summarize(label, stats, wait_s, peak_gb, reserved_gb, oom=None):
    secs = sum(s['seconds'] for s in stats)
    return {'label': label, 'steps': len(stats), 'oom': oom, 'finite': all(math.isfinite(s['loss']) for s in stats),
            's_step': secs / len(stats) if stats else float('nan'),
            'samples_s': sum(s['samples'] for s in stats) / secs if secs else float('nan'),
            'tok_s': sum(s['seq_tokens'] for s in stats) / secs if secs else float('nan'),
            'tok_step': sum(s['seq_tokens'] for s in stats) / len(stats) if stats else float('nan'),
            'micro': sum(s['micro_batches'] for s in stats) / len(stats) if stats else float('nan'),
            'recomputed': sum(s['recomputed'] for s in stats) / len(stats) if stats else float('nan'),
            'wait_step': None if wait_s is None or not stats else wait_s / len(stats),
            'peak_gb': peak_gb, 'reserved_gb': reserved_gb}


def print_configs(results):
    print(f"\n{'configuration':<34}{'s/step':>8}{'samples/s':>11}{'pad tok/s':>11}{'micro':>7}{'recomp':>8}"
          f"{'peak GB':>9}{'resv GB':>9}{'tower wait/step':>17}")
    for r in results:
        if r['oom']:
            print(f"{r['label']:<34}  out of memory ({r['oom']})")
            continue
        wait = '' if r['wait_step'] is None else f"{r['wait_step'] * 1e3:.0f} ms"
        print(f"{r['label']:<34}{r['s_step']:>8.3f}{r['samples_s']:>11.2f}{r['tok_s']:>11.0f}{r['micro']:>7.1f}"
              f"{r['recomputed']:>8.1f}{r['peak_gb']:>9.1f}{r['reserved_gb']:>9.1f}{wait:>17}")


def print_effects(results, tower_s_per_ktok=None):
    """Overlap: in line vs ahead at each threshold. Threshold: each against the first, same tower mode.
    Rates are per padded token, so steps with different data compare."""
    ok = [r for r in results if not r['oom'] and r['steps']]
    print('\neffects (per padded token; steps differ in data):')
    for tokens in dict.fromkeys(r['tokens'] for r in ok):
        pair = {r['overlap']: r for r in ok if r['tokens'] == tokens}
        if False in pair and True in pair:
            off, on = pair[False], pair[True]
            saved = 1e3 / off['tok_s'] - 1e3 / on['tok_s']   # seconds per 1000 padded tokens
            line = (f"  tower ahead at ckpt>{tokens}: {off['s_step']:.2f} -> {on['s_step']:.2f} s/step, "
                    f"{on['tok_s'] / off['tok_s']:.3f}x tokens/s, saves {saved * 1e3:.1f} ms per 1k padded tokens, "
                    f"peak {off['peak_gb']:.1f} -> {on['peak_gb']:.1f} GB")
            if tower_s_per_ktok:
                line += (f"; the tower in line costs {tower_s_per_ktok * 1e3:.1f} ms per 1k -> "
                         f"{saved / tower_s_per_ktok:.0%} of it hidden")
            print(line)
    for overlap in (False, True):
        rows = [r for r in ok if r['overlap'] == overlap]
        for r in rows[1:]:
            base = rows[0]
            print(f"  ckpt>{r['tokens']} vs ckpt>{base['tokens']} (tower {'ahead' if overlap else 'in line'}): "
                  f"{r['tok_s'] / base['tok_s']:.3f}x tokens/s, recomputed micro-batches/step "
                  f"{base['recomputed']:.1f} -> {r['recomputed']:.1f}, peak {base['peak_gb']:.1f} -> {r['peak_gb']:.1f} GB")
    sys.stdout.flush()


def ab_fused(model, opt, params, raw, args, watchdog):
    """Same micro-batches, fused element-wise kernels off vs on. Data differ a lot from step to step (padded tokens
    vary by a third), so separate runs cannot resolve a few percent; replaying recorded steps can. Learning rate 0
    keeps the weights fixed, so both variants must give the same loss (the kernels are bit-identical to eager)."""
    from rwkvtune.models.rwkv7.model import RWKV7ChannelMix, RWKV7TimeMix
    saved = (RWKV7TimeMix.fused_mix, RWKV7ChannelMix.fused_relu2)

    def set_fused(on):
        RWKV7TimeMix.fused_mix = on
        RWKV7ChannelMix.fused_relu2 = on

    watchdog.arm('A/B fused: recording steps')
    steps = []
    for _ in range(args.steps):
        rec, got = [], 0
        while got < args.batch:
            mb = next(raw)
            rec.append(mb)
            got += len(with_grids(mb)[0])
        steps.append(rec)
    sync = torch.cuda.current_stream().synchronize

    def run(rec, on, seed):
        set_fused(on)
        random.seed(seed)
        torch.manual_seed(seed)
        sync()
        t = time.perf_counter()
        st = train_step(model, opt, params, iter(rec), args, lr=0.0)
        sync()
        return time.perf_counter() - t, st

    rows = []
    try:
        for on in (False, True):   # kernel builds and allocator warm-up for both paths
            watchdog.arm(f'A/B fused: warm-up {"on" if on else "off"}')
            run(steps[0], on, 0)
        for i, rec in enumerate(steps):
            res = {}
            for on in ((False, True) if i % 2 == 0 else (True, False)):
                watchdog.arm(f'A/B fused: step {i + 1} {"on" if on else "off"}')
                res[on] = run(rec, on, 1000 + i)
            (t0, s0), (t1, s1) = res[False], res[True]
            rows.append((t0, t1, s0['loss'] == s1['loss']))
            print(f'A/B fused step {i + 1}: off {t0:.3f}s  on {t1:.3f}s  ({100 * (t0 - t1) / t0:+.1f}%)  '
                  f'{s0["seq_tokens"]} padded tokens, {s0["micro_batches"]} micro-batches, loss off {s0["loss"]:.6f} '
                  f'on {s1["loss"]:.6f} ({"equal" if s0["loss"] == s1["loss"] else "DIFFERENT"})', flush=True)
    finally:
        RWKV7TimeMix.fused_mix, RWKV7ChannelMix.fused_relu2 = saved
    watchdog.deadline = None
    off, on = sum(r[0] for r in rows), sum(r[1] for r in rows)
    savings = sorted(100 * (r[0] - r[1]) / r[0] for r in rows)
    print(f'A/B fused over {len(rows)} steps: off {off / len(rows):.3f} s/step, on {on / len(rows):.3f} s/step, '
          f'saving {100 * (off - on) / off:.1f}% (median per step {savings[len(savings) // 2]:.1f}%, '
          f'range {savings[0]:.1f}..{savings[-1]:.1f}%); losses equal in {sum(r[2] for r in rows)}/{len(rows)}',
          flush=True)


# ------------------------------------------------------------------------------------------------ main
def parse_args(argv=None):
    from .train import pixel_count, smallest_pixels
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rwkv', required=True, help='official RWKV-7 .pth (or an rwkvtune model directory)')
    ap.add_argument('--qwen', required=True, help='Qwen3.5-0.8B directory (the vision tower is taken from it)')
    ap.add_argument('--data', required=True, help='comma-separated parquet globs, "glob@N" = sampling weight N')
    ap.add_argument('--init', default=None, help='reader weights to start from (a training checkpoint)')
    # the trainer's options that change the step (same defaults as train.py)
    ap.add_argument('--batch', type=int, default=64, help='samples per optimizer step')
    ap.add_argument('--token-budget', type=int, default=8000)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--len-power', type=float, default=0.5)
    ap.add_argument('--grad-ckpt', action='store_true')
    ap.add_argument('--grad-ckpt-tokens', default='auto',
                    help='recompute threshold(s), comma-separated integers or "auto" (each is measured)')
    ap.add_argument('--no-state', action='store_true')
    ap.add_argument('--two-look', type=int, default=144)
    ap.add_argument('--question-after', type=int, default=1)
    ap.add_argument('--lora-skip-second', type=int, default=1)
    ap.add_argument('--lora-rank', type=int, default=0)
    ap.add_argument('--lora-lr-mult', type=float, default=1.0)
    ap.add_argument('--prefix', type=int, default=0)
    ap.add_argument('--prefix-lr-mult', type=float, default=1.0)
    ap.add_argument('--boundary', action='store_true')
    ap.add_argument('--boundary-lr-mult', type=float, default=1.0)
    ap.add_argument('--blind-frac', type=float, default=0.0)
    ap.add_argument('--reread-frac', type=float, default=0.0)
    ap.add_argument('--reread-by', nargs='+', default=[], metavar='SHARE:REGEX', help='as the trainer\'s option')
    ap.add_argument('--reread-strip', type=int, default=0)
    ap.add_argument('--mc-shuffle', type=float, default=0.5)
    ap.add_argument('--think-open', nargs='+', default=[], metavar='SHARE:REGEX')
    ap.add_argument('--multi-single', nargs='+', default=[], metavar='SHARE[:REGEX]')
    ap.add_argument('--dense-k', default='')
    ap.add_argument('--max-answer-chars', type=int, default=2000)
    ap.add_argument('--min-pixels', type=smallest_pixels, default=None, help='as the trainer\'s --min-pixels')
    ap.add_argument('--max-pixels', type=pixel_count, default=None,
                    help='the tower\'s pixel budget per image, as the trainer\'s option (a pixel count or 1792x1792)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    # profiling
    ap.add_argument('--tower-overlap', choices=('both', 'on', 'off'), default='both',
                    help='measure the tower in line (off), one micro-batch ahead on a side stream (on), or both')
    ap.add_argument('--warmup', type=int, default=2, help='untimed steps first (kernel builds, autotuning, data pool)')
    ap.add_argument('--settle', type=int, default=1,
                    help='untimed steps after switching configuration (allocator, tower pipeline fill)')
    ap.add_argument('--steps', type=int, default=3, help='timed steps per configuration (and instrumented steps)')
    ap.add_argument('--no-breakdown', action='store_true', help='skip the synchronised per-phase breakdown')
    ap.add_argument('--torch-profiler', action='store_true', help='also list the top kernels of one step')
    ap.add_argument('--top', type=int, default=25)
    ap.add_argument('--trace', default=None, help='with --torch-profiler: write a Chrome trace here')
    ap.add_argument('--timeout', type=float, default=1800, help='seconds before giving up on a stalled step')
    ap.add_argument('--ab-fused', action='store_true',
                    help='paired A/B of the fused element-wise kernels (token-shift mix6 and relu^2): --steps recorded '
                         'steps, each replayed with the kernels off and on in alternating order at learning rate 0 '
                         '(weights unchanged, so the two losses must be equal); tower in line')
    return ap.parse_args(argv)


class Watchdog:
    """Ends the process if a stage does not finish in time (a dead prefetch worker blocks the queue forever)."""

    def __init__(self, seconds):
        self.seconds, self.deadline, self.stage = seconds, None, ''
        threading.Thread(target=self._watch, daemon=True).start()

    def arm(self, stage):
        self.stage, self.deadline = stage, time.time() + self.seconds

    def _watch(self):
        while True:
            time.sleep(5)
            if self.deadline is not None and time.time() > self.deadline:
                print(f'\nprofile: "{self.stage}" did not finish within {self.seconds:.0f}s (stalled data '
                      f'workers or a hung kernel?); exiting', file=sys.stderr, flush=True)
                os._exit(3)


def main(argv=None):
    args = parse_args(argv)
    from .train import default_alloc_conf
    default_alloc_conf()
    if not torch.cuda.is_available():
        sys.exit('profile: a CUDA (or ROCm) GPU is required')
    if args.batch < 1 or args.steps < 1 or args.warmup < 0 or args.settle < 0:
        sys.exit('profile: --batch and --steps must be positive, --warmup and --settle nonnegative')
    from .data import SampleFormat, ShardStream, expand_mix, parse_multi_single, parse_think_open, prefetcher
    from .model import ReaderRecipe, load_reader, pixel_budget
    from .train import build, resolve_grad_ckpt_tokens

    watchdog = Watchdog(args.timeout)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()
    watchdog.arm('model build')
    recipe = ReaderRecipe(two_look_k=args.two_look, question_after=bool(args.question_after),
                          lora_skip_second=bool(args.lora_skip_second), reread_strip=args.reread_strip,
                          **pixel_budget(args.max_pixels, args.min_pixels))
    model = build(args.rwkv, args.qwen, recipe)
    thresholds = {}   # tokens -> how it was chosen (a value given twice, or auto = a given one, runs once)
    for v in args.grad_ckpt_tokens.split(','):
        if v.strip():
            tokens, note = resolve_grad_ckpt_tokens(v, model.device)
            thresholds.setdefault(tokens, note)
    thresholds = list(thresholds.items())
    if not thresholds:
        sys.exit('profile: --grad-ckpt-tokens needs at least one value')
    modes = {'both': [False, True], 'on': [True], 'off': [False]}[args.tower_overlap]
    model.grad_ckpt_tokens = thresholds[0][0]
    if args.init:
        load_reader(model, args.init, rank=args.lora_rank)
    elif args.lora_rank:
        model.enable_lora(args.lora_rank)
    if args.prefix and model.reader.prefix is None:
        model.enable_prefix(args.prefix)
    if args.boundary and model.reader.boundary is None:
        model.enable_boundary()
    opt, params = make_optimizer(model, args)
    model.reader.train()
    files = expand_mix(args.data, log=lambda m: print(m, flush=True))
    if not files:
        sys.exit(f'profile: no parquet files match {args.data!r}')
    fmt = SampleFormat(args.mc_shuffle, args.blind_frac, args.max_answer_chars, args.reread_frac,
                       parse_think_open(args.think_open), parse_multi_single(args.multi_single),
                       reread_by=parse_multi_single(args.reread_by))
    raw = prefetcher(iter(ShardStream(files, seed=args.seed)), model.tower, fmt, args.token_budget,
                     workers=args.workers, extra_k=args.two_look,
                     dense_re=re.compile(args.dense_k) if args.dense_k else None,
                     largest=recipe.largest_image_features)
    cfg = model.rwkv.config
    reader_m = sum(p.numel() for p in model.reader.parameters()) / 1e6
    total_gb = torch.cuda.get_device_properties(model.device).total_memory / 2**30
    print(f'GPU {torch.cuda.get_device_name()} ({total_gb:.1f} GB) | torch {torch.__version__} '
          f'({"HIP " + torch.version.hip if torch.version.hip else "CUDA " + str(torch.version.cuda)}) | '
          f'RWKV {cfg.n_layer}x{cfg.n_embd} | reader {reader_m:.1f}M | '
          f'lora {model.reader.lora.rank if model.reader.lora is not None else 0} | '
          f'prefix {0 if model.reader.prefix is None else model.reader.prefix.shape[0]} | '
          f'boundary {"on" if model.reader.boundary is not None else "off"} | '
          f'recipe {recipe.to_dict()} | built in {time.time() - t0:.0f}s', flush=True)
    print(f'step = {args.batch} samples, micro-batches under {args.token_budget} tokens, '
          f'grad_ckpt={"auto" if args.grad_ckpt else "off"}, state={"off" if args.no_state else "on"}; '
          f'thresholds {", ".join(f"{t} ({n})" for t, n in thresholds)}; '
          f'tower {" / ".join("ahead" if m else "in line" for m in modes)}', flush=True)
    if len(thresholds) > 1 and not args.grad_ckpt:
        print('note: without --grad-ckpt nothing is recomputed, so the thresholds do not change the step', flush=True)

    ahead = [None]   # the live TowerAhead over `raw`, if any

    def feed_for(overlap):
        """The step feed for a tower mode; leaving the overlap drops the tower's lookahead (a micro-batch or two)."""
        if ahead[0] is not None and not overlap:
            ahead[0].close()
            ahead[0] = None
        if overlap and ahead[0] is None:
            ahead[0] = TowerAhead(raw, model)
        return ahead[0] if overlap else raw

    def run(stage, feed, timer=NULL_TIMER):
        watchdog.arm(stage)
        return timed_step(model, opt, params, feed, args, timer)

    if True in modes:
        watchdog.arm('tower check')
        same, diff, n = check_tower(model, raw)
        print(f'tower grids in line vs ahead (side stream, own thread), {n} images: '
              + ('bit-identical' if same else f'DIFFERENT (max abs diff {diff:.3g})'), flush=True)

    feed = feed_for(modes[0])
    for i in range(args.warmup):
        stats = run(f'warm-up step {i + 1}', feed)
        print(f'warm-up step {i + 1}: {stats["seconds"]:.2f}s ({stats["micro_batches"]} micro-batches)', flush=True)

    results, first = [], True
    for tokens, note in thresholds:
        model.grad_ckpt_tokens = tokens
        for overlap in modes:
            label = f'ckpt>{tokens} tower {"ahead" if overlap else "in line"}'
            stats, oom = [], None
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                feed = feed_for(overlap)
                for i in range(0 if first else args.settle):
                    run(f'{label}: settle step {i + 1}', feed)
                wait0 = feed.wait_s if overlap else None
                for i in range(args.steps):
                    s = run(f'{label}: step {i + 1}', feed)
                    stats.append(s)
                    print(f'{label}: step {i + 1}: {s["seconds"]:.3f}s | loss {s["loss"]:.4f} | gn {s["grad_norm"]:.3f}'
                          f' | {s["micro_batches"]} micro-batches ({s["recomputed"]} recomputed), {s["seq_tokens"]} '
                          f'padded tokens, {s["answer_tokens"]} answer tokens', flush=True)
                wait_s = feed.wait_s - wait0 if overlap else None
            except torch.cuda.OutOfMemoryError:
                oom = f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB'
                print(f'profile: out of memory in "{label}" ({oom}); next configuration', file=sys.stderr, flush=True)
                wait_s = None
                opt.zero_grad(set_to_none=True)
                feed_for(False)   # drop the tower thread; the next configuration starts clean
            first = False
            r = summarize(label, stats, wait_s, torch.cuda.max_memory_allocated() / 2**30,
                          torch.cuda.max_memory_reserved() / 2**30, oom)
            r.update(tokens=tokens, overlap=overlap)
            results.append(r)
            if oom:
                gc.collect()
                torch.cuda.empty_cache()
    feed_for(False)
    watchdog.deadline = None
    print_configs(results)
    if not all(r['finite'] for r in results):
        print('warning: non-finite loss in a profiled step', flush=True)

    tower_s_per_ktok = None
    if not args.no_breakdown:
        model.grad_ckpt_tokens = thresholds[0][0]
        timer = PhaseTimer(sync=True)
        instrumented = []
        with instrument(model, timer):
            for i in range(args.steps):
                stats = run(f'instrumented step {i + 1}', raw, timer)
                instrumented.append(stats)
                print(f'instrumented step {i + 1} (tower in line, ckpt>{thresholds[0][0]}): {stats["seconds"]:.3f}s '
                      f'({stats["micro_batches"]} micro-batches)', flush=True)
        watchdog.deadline = None
        inst_s = sum(s['seconds'] for s in instrumented) / len(instrumented)
        rows = breakdown_table(timer, len(instrumented), inst_s)
        base = next((r for r in results if not r['oom'] and not r['overlap'] and r['tokens'] == thresholds[0][0]),
                    None)
        print_table(rows, (base['s_step'] if base else float('nan')) * 1e3, inst_s * 1e3)
        tower_s_per_ktok = timer.self_s.get('tower', 0.0) / (sum(s['seq_tokens'] for s in instrumented) / 1e3)
    print_effects(results, tower_s_per_ktok)
    if args.ab_fused:
        ab_fused(model, opt, params, raw, args, watchdog)

    if args.torch_profiler:
        watchdog.arm('torch.profiler step')
        try:
            top_kernels(model, opt, params, lambda: TowerAhead(raw, model) if True in modes else raw, args)
        except Exception as e:   # the timing report above stands on its own
            print(f'torch.profiler failed: {type(e).__name__}: {e}', file=sys.stderr, flush=True)
    watchdog.deadline = None


if __name__ == '__main__':
    main()
    # The prefetch threads never stop on their own (they may sit in a decoder); leave without waiting for them.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
