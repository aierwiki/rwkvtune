"""Pipeline parallel for the reader trainer: the frozen RWKV's layers split over GPUs (2026-12-19).

Launch with torchrun, one process per stage (or per stage and replica)::

    python -m torch.distributed.run --standalone --nproc_per_node=2 -m rwkvtune.vision.reader.train --pp 2 ...

Flags (``train.py``):
  --pp N            N stages. Stage 0 holds the embedding, the vision tower, the reader (and its optimizer state and
                    moving average) and the first layers; the last stage holds the last layers, ln_out, the head and
                    the loss; stages in between hold layers only. 1 = off (the one-GPU trainer, untouched).
                    WORLD_SIZE = N x R runs R pipelines as R-way data parallel (rank = replica * N + stage): the R
                    stage-0 processes all-reduce the reader's gradients exactly as ``parallel.DataParallel`` does
                    without pipelines, and --batch is split over the R replicas.
  --pp-split A,B,.. layers per stage (all N counts, or the first N-1). Default: balance the memory the stages hold
                    for good, frozen bf16 layers plus, on stage 0, the embedding, the vision tower and the reader's
                    training state (fp32 weights, gradients, two Adam moments, the moving average; the LoRA too), on
                    the last stage ln_out and the head (``memory_plan`` / ``balance_split``; printed at start).
                    Activations are not counted: stage 0 keeps up to --pp-inflight micro-batches' activations of its
                    layers, the last stage only one micro-batch's (its forward is followed at once by its
                    backward), so move a layer or two to the last stage if stage 0 runs out of memory first.
  --pp-inflight W   micro-batches in flight (default 2 x N). 1 = the simple schedule: one micro-batch at a time,
                    one GPU busy at any moment (about 1 / N of the pipeline's throughput; the reference for
                    correctness). Memory: every stage but the last holds up to W micro-batches between their forward
                    and their backward. Per micro-batch in flight, stage 0 keeps the reader's activations (never
                    recomputed; with the math attention backend of pp_check --deterministic, its attention matrices
                    too), the question/second-look pass outputs of its layers and its layers' activations. Use
                    --grad-ckpt: with W > 1 the stages before the last then recompute every micro-batch (``recompute``:
                    only the block inputs stay, B x T x C bf16 per layer), whatever --grad-ckpt-tokens is.
                    Without it, the 1.5B's 10 layers keep ~10 GiB per 4000-token micro-batch on stage 0 (2026-12-19:
                    4 in flight ran a 32 GB card out of memory).

What crosses a stage boundary, per micro-batch (each message: a pickled header over a gloo group with the shapes,
then the tensors over NCCL, or gloo on CPU; one pair of groups per direction and stage pair):
  - the question pass and the second-look pass (no gradient): the residual stream x, v_first (layer 0's value,
    used by every later layer), the image-position mask, the reader's layer-mix weights softmax(layer_mix) and the
    running layer mix acc = sum_i w_i LN(x_i) of the layers so far. Each stage continues the sum over its own layers
    (``modules.mix_sum``, the same additions in the same order as ``Reader.question``) and the last stage returns
    acc to stage 0, whose reader turns it into question vectors. The layers' outputs stay on their stage: the
    layer-mix gradient sum((dL/dacc) LN(x_i)) is computed where x_i is (``modules.mix_grads``), from dL/dacc that
    stage 0 sends once its backward is done; stage 0 applies the softmax backward when the answers come back.
  - the answer pass: x, v_first, the token ids, targets and the LoRA mask; the state-channel vectors of the layers
    on a later stage (dense [B, T, C], as ``assemble`` builds them) go straight from stage 0 to their stage. Their
    gradients come back the same way.
  - the image-position LoRA: every stage holds a copy of its layers' rows (``ImageLoRAShard``), refreshed from
    stage 0 at the start of each step; their gradients go to stage 0 at the end of the step, into the rows of the
    reader's LoRA gradients.

Exactness. Every stage runs the same operations on the same values as the one-process path, the reader's gradient
reaches the same nodes with the same values in the same accumulation order (later layers' contributions first, as
the autograd engine adds them), and every per-micro-batch accumulation (reader gradients, LoRA rows, the step's loss)
runs in micro-batch order whatever the schedule. Autocast as in train.accumulate: stage 0 runs all forwards of a step
in one bf16 autocast region (so a reader weight's bf16 cast is shared by all its uses in a micro-batch, as one process
shares it, and their weight gradients are summed in bf16 at that cast), and every backward runs outside autocast
(autograd replays the autocast state of the thread that starts a backward). That cache is one map for the whole
process, cleared by any thread leaving its outermost autocast region: the backward thread and the tower-ahead thread
hold a nesting level for their lives so they never clear it (``hold_autocast_cache_in_backward_thread``,
``data.TowerAhead``). Both were wrong at first and changed
reader gradients by up to 4e-2 on GPUs while CPU, where autocast('cuda') is off, stayed exact; the tests now also run
the reader in bf16 on CPU (CPU autocast standing in for the GPU's). The tests (tests/test_vision_reader_pp.py, CPU,
gloo) therefore require bit-identical losses, gradients, weights, optimizer states and moving averages against one
process, in fp32 and with the reader in bf16. On GPUs the same holds wherever the kernels themselves are deterministic
(``benchmarks/pp_check.py`` measures it).

Schedule. A micro-batch's work alternates between stages: stage 0 (tower, question pass layers) -> later stages ->
stage 0 (reader's first look, second-look layers) -> later stages -> stage 0 (second look, assemble, answer pass
layers) -> later stages (answer layers, loss, backward) -> stage 0 (backward, reader backward) -> later stages
(layer-mix gradients). Each stage runs whichever of its tasks is ready: the earliest phase first (question pass,
second look, answer pass, backward, layer-mix gradients), then the oldest micro-batch; stage 0 starts a new micro-batch
whenever fewer than --pp-inflight are unfinished. On a GPU the host lets the device run at most one task behind it
(``_paced``): a task picked now runs after everything already queued on the device, so unbounded run-ahead would
turn the priorities into first-come-first-served, while one task of run-ahead still hides the host's preparation.
Stage 0 drives: it reads the data, runs the optimizer, saves, logs; the other stages have no optimizer and stop when
stage 0 says so.

Expected speed (2 stages, balanced, discrete-event model of this schedule; per micro-batch and stage: answer pass
forward 1, backward 2 (3 with recompute), second-look pass 0.8, question pass 0.05, reader 0.1-0.5): one micro-batch
at a time keeps one GPU busy, 50% of ideal (ideal = 2 x one GPU holding the whole model). With 2 in flight ~70%,
3 ~80%, 4 ~85-95% for 13 or more micro-batches per step (6 micro-batches: ~85%): the remaining loss is the step's
fill and drain (a micro-batch crosses the stage boundary eight times; its answer pass reaches stage 1 at the fifth)
and the uneven alternation. Not modelled: host overhead per task (Python, one pickled header per
message), and an imbalanced split (the memory-balanced default gives stage 0 fewer layers, which roughly offsets
the reader's own compute there). Activation traffic is small next to the compute: per micro-batch x and v_first
(B x T x C bf16 each) each way for the answer pass, plus the second-look pass's x, v_first and fp32 layer mix, about
0.3 GB for a 4000-token micro-batch of the 13.3B, a few per cent of its compute time over PCIe, overlapped (NCCL on
its own streams). With the LoRA on, each step also sends every later stage its LoRA rows (fp32) and gets their
gradients back: about 0.6 GB each way per step at rank 64 on the 13.3B.

Recompute: with --grad-ckpt the stages before the last recompute every micro-batch when more than one is in flight
(see --pp-inflight); the last stage follows --grad-ckpt-tokens as one GPU does. --grad-ckpt-tokens auto was calibrated
on the 1.5B on one GPU; with a large model under --pp set it explicitly (0 = recompute every micro-batch), and check the
per-stage peaks the log reports (mem_gb_stages).
"""
import datetime
import math
import os
import pickle
import sys
import threading
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.models.rwkv7.model import blocks_to_recompute
from .data import with_grids
from .model import answer_loss, placed, sample_images, target_tokens
from .modules import ImageLoRA, Reader, mix_grads, mix_sum

# Phases of a micro-batch on stage 0 (task priority: lower first).
ADMIT, AFTER_Q, AFTER_S, AFTER_X, FINISH = range(5)


# ------------------------------------------------------------------------------------------------ the layer split
def stage_bounds(counts):
    """Layer counts per stage -> [(lo, hi)] per stage."""
    out, lo = [], 0
    for c in counts:
        out.append((lo, lo + c))
        lo += c
    return out


def parse_split(spec, P, n_layer=None):
    """--pp-split: all P layer counts, or the first P-1 (the last stage takes the rest of n_layer). Returns the P
    counts, or None when spec is empty (balance by memory)."""
    counts = [int(c) for c in str(spec).split(',') if c.strip()]
    if not counts:
        return None
    if len(counts) == P - 1:
        if n_layer is None:
            raise ValueError('--pp-split with P - 1 counts needs the model\'s layer count')
        counts.append(n_layer - sum(counts))
    if len(counts) != P or min(counts) < 1 or (n_layer is not None and sum(counts) != n_layer):
        raise ValueError(f'--pp-split {spec!r}: need {P} stages of at least one layer each'
                         + (f', {n_layer} layers in all' if n_layer is not None else ''))
    return counts


def balance_split(block_bytes, first_bytes, last_bytes, P):
    """Contiguous layer counts (one per stage, each at least 1) minimising the largest stage's memory, then the
    second largest, and so on: stage 0 holds first_bytes plus its layers' block_bytes, the last stage last_bytes plus
    its layers', the others their layers'. Remaining ties go to the earliest boundaries."""
    n = len(block_bytes)
    if not 1 <= P <= n:
        raise ValueError(f'{P} stages for {n} layers')
    prefix = [0]
    for b in block_bytes:
        prefix.append(prefix[-1] + b)

    def cost(s, lo, hi):
        return prefix[hi] - prefix[lo] + (first_bytes if s == 0 else 0) + (last_bytes if s == P - 1 else 0)

    # best[s][i]: (stage memories sorted largest first, boundaries) for stages 0..s covering layers [0, i)
    best = [{} for _ in range(P)]
    for i in range(1, n - P + 2):
        best[0][i] = ([cost(0, 0, i)], [i])
    for s in range(1, P):
        for i in range(s + 1, n - P + s + 2):
            cands = [(sorted(best[s - 1][j][0] + [cost(s, j, i)], reverse=True), best[s - 1][j][1] + [i])
                     for j in range(s, i) if j in best[s - 1]]
            best[s][i] = min(cands)
    bounds = best[P - 1][n][1]
    return [b - a for a, b in zip([0] + bounds[:-1], bounds)]


def _official_pth(path):
    return (str(path).endswith('.pth') and os.path.isfile(path)
            and not os.path.isfile(os.path.join(os.path.dirname(path) or '.', 'config.json')))


def _load_official(path):
    """An official RWKV-7 .pth, memory-mapped when possible (only the tensors a stage keeps are ever read)."""
    try:
        return torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    except RuntimeError:   # a legacy (non-zip) file cannot be mapped
        return torch.load(path, map_location='cpu', weights_only=True)


def rwkv_layout(path):
    """(config, parameters per block, parameters of emb, parameters of ln_out + head) of an RWKV-7 checkpoint,
    without loading it (official .pth: memory-mapped shapes; a model directory: its config on the meta device)."""
    from rwkvtune.models.auto_model import AutoModel
    if _official_pth(path):
        sd = _load_official(path)
        cfg = AutoModel.config_from_state_dict(sd)
        per = [sum(t.numel() for k, t in sd.items() if k.startswith(f'blocks.{i}.')) for i in range(cfg.n_layer)]
        emb = sd['emb.weight'].numel()
        last = sum(sd[k].numel() for k in sd if k.startswith(('ln_out.', 'head.')))
        return cfg, per, emb, last
    with torch.device('meta'):
        model = AutoModel.from_pretrained(path, device=None, load_weights=False)
    count = lambda m: sum(p.numel() for p in m.parameters())
    return (model.config, [count(b) for b in model.blocks], count(model.emb),
            count(model.ln_out) + count(model.head))


def tower_layout(qwen_dir):
    """(parameters, output width) of the Qwen3.5 vision tower in qwen_dir, from the safetensors headers."""
    import glob
    import json
    from safetensors import safe_open
    d_vis, n = 1024, 0
    try:
        with open(os.path.join(qwen_dir, 'config.json')) as f:
            d_vis = json.load(f)['vision_config']['out_hidden_size']
    except (OSError, KeyError, ValueError):
        pass
    for f in sorted(glob.glob(os.path.join(qwen_dir, '*.safetensors'))):
        whole = os.path.basename(f) == 'tower.safetensors'
        with safe_open(f, 'pt') as st:
            for k in st.keys():
                if whole or k.startswith('model.visual.'):
                    n += math.prod(st.get_slice(k).get_shape())
    return n, d_vis


def memory_plan(args, P):
    """Bytes per block, on stage 0 besides its blocks, and on the last stage besides its blocks (see the module
    docstring). Returns (layout config, block_bytes, first_bytes, last_bytes)."""
    cfg, per_block, emb, last = rwkv_layout(args.rwkv)
    tower, d_vis = tower_layout(args.qwen)
    with torch.device('meta'):
        reader = sum(p.numel() for p in Reader(cfg.n_layer, cfg.n_embd, d_vis).parameters())
    train_bytes = 16 + (4 if args.ema else 0)   # fp32 weight, gradient, two Adam moments (+ moving average)
    ffn = getattr(cfg, 'dim_ffn', 0) or 4 * cfg.n_embd
    lora_layer = args.lora_rank * (10 * cfg.n_embd + 2 * ffn) + 2 * cfg.n_embd if args.lora_rank else 0
    first = 2 * (emb + tower) + train_bytes * (reader + lora_layer * cfg.n_layer)
    block = [2 * b + 8 * lora_layer for b in per_block]   # bf16 layers; a later stage's LoRA rows and their gradients
    return cfg, block, first, 2 * last


def plan_split(args, P):
    """Layer counts per stage from --pp-split, or by memory (``memory_plan`` and ``balance_split``)."""
    counts = parse_split(args.pp_split, P) if len(str(args.pp_split).split(',')) == P else None
    if counts is not None:
        return counts, None
    cfg, block, first, last = memory_plan(args, P)
    counts = parse_split(args.pp_split, P, cfg.n_layer) or balance_split(block, first, last, P)
    bounds = stage_bounds(counts)
    gib = [(sum(block[lo:hi]) + (first if s == 0 else 0) + (last if s == P - 1 else 0)) / 2**30
           for s, (lo, hi) in enumerate(bounds)]
    return counts, gib


# ------------------------------------------------------------------------------------------------ a stage's RWKV
class Absent(nn.Module):
    """A part of the frozen RWKV that another pipeline stage holds."""

    def __init__(self, what):
        super().__init__()
        self.what = what

    def forward(self, *args, **kwargs):
        raise RuntimeError(f'{self.what} is held by another pipeline stage')


def slice_rwkv(rwkv, lo, hi, first, last):
    """Keep blocks [lo, hi) of an RWKV7Model (the others become ``Absent``, indices unchanged), the embedding only
    when first, ln_out and the head only when last. In place; returns rwkv."""
    for i in range(len(rwkv.blocks)):
        if not lo <= i < hi and not isinstance(rwkv.blocks[i], Absent):
            rwkv.blocks[i] = Absent(f'block {i}')
    if not first:
        rwkv.emb = Absent('the embedding')
    if not last:
        rwkv.ln_out, rwkv.head = Absent('ln_out'), Absent('the head')
    return rwkv


def load_stage_rwkv(path, lo, hi, first, last, device='cuda', dtype=torch.bfloat16):
    """The frozen RWKV with only a stage's parts in memory (``slice_rwkv``), in `dtype` on `device`: the values the
    one-GPU trainer's ``load_frozen_rwkv`` gives. An official .pth is memory-mapped, so only the stage's tensors are
    read; another model directory is loaded whole into host memory first."""
    from rwkvtune.models.auto_model import AutoModel
    from rwkvtune.models.rwkv7.model import RWKV7Model
    if _official_pth(path):
        sd = _load_official(path)
        with torch.device('meta'):
            rwkv = RWKV7Model(AutoModel.config_from_state_dict(sd))
        missing, unexpected = rwkv.load_state_dict(sd, strict=False, assign=True)
        if missing or unexpected:
            raise ValueError(f'Official weights do not match RWKV7Model: missing {missing[:5]}, '
                             f'unexpected {unexpected[:5]}')
        del sd
    else:
        rwkv = AutoModel.from_pretrained(path, device='cpu', dtype=dtype, strict=True)
    slice_rwkv(rwkv, lo, hi, first, last)
    rwkv = rwkv.to(dtype=dtype).to(device)
    return rwkv.eval().requires_grad_(False)


def run_blocks(rwkv, lo, hi, x, v_first, img, n_ckpt):
    """``RWKV7Model.forward_from_embeddings``' block loop over layers [lo, hi) (v_first None: the first stage's
    ``empty_like(x)``). n_ckpt: the first this many of them are recomputed in backward. Returns the residual stream
    after layer hi - 1 and v_first."""
    if v_first is None:
        v_first = torch.empty_like(x)
    for i, block in enumerate(rwkv.blocks[lo:hi]):
        if i < n_ckpt and torch.is_grad_enabled():
            if img is None:
                x, v_first = torch_checkpoint(block, x, v_first, use_reentrant=False)
            else:
                x, v_first = torch_checkpoint(block, x, v_first, img, use_reentrant=False)
        else:
            x, v_first = block(x, v_first) if img is None else block(x, v_first, img)
        if img is not None:
            img.keep(x)
    return x, v_first


class ImageLoRAShard(ImageLoRA):
    """Rows [lo, hi) of the reader's ``ImageLoRA`` on a later pipeline stage, indexed by global layer exactly like the
    whole (``ImageContext`` subtracts ``lo``). Same parameter names and order as the whole, each [hi - lo, ...]."""

    def __init__(self, lo, hi, n_embd, ffn_dim, rank):
        super().__init__(hi - lo, n_embd, ffn_dim, rank)
        self.lo, self.hi = lo, hi

    def delta(self, name, i, x):
        return super().delta(name, i - self.lo, x)


# ------------------------------------------------------------------------------------------------ messages
_DTYPES = {str(d): d for d in (torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.int64,
                                torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool)}
_STOP = '__stop__'


class Comm:
    """Messages between the stages of one pipeline: send(dst, kind, m, meta, tensors) on one side, a mailbox keyed by
    (kind, m, src) on the other.

    links: {(a, b): (control group, data group)} for the directed stage pairs this process is in. A message is a
    pickled header (kind, m, meta, the tensors' shapes and dtypes; None entries allowed) over the gloo control group,
    then the tensors over the data group (NCCL with GPUs, gloo on CPU), in order. A receiver thread per incoming link
    reads the header, allocates the tensors, receives them (on its own CUDA stream) and delivers the message only once
    the data has arrived, so whoever takes it never waits on communication. Sends are asynchronous; their buffers are
    held until they complete: NCCL sends are dropped as soon as they have (``_reap``, so a stage does not keep a
    step's worth of sent activations and gradients alive); gloo's completion cannot be polled, so gloo sends (the
    headers, and everything on CPU) are waited for in batches, long after the peer's receiver took them."""

    def __init__(self, stage, ranks, links, device):
        self.stage, self.ranks, self.links, self.device = stage, ranks, links, torch.device(device)
        self.cuda = self.device.type == 'cuda'
        self._box, self._version, self._error = {}, 0, None
        self._cv = threading.Condition()
        self._sent, self._sent_nccl = [], []
        self._nccl = dist.get_backend(next(iter(links.values()))[1]) == 'nccl' if links else False
        self._threads = [threading.Thread(target=self._receive, args=(a,), name=f'pp-recv-{a}', daemon=True)
                         for a, b in sorted(links) if b == stage]
        for t in self._threads:
            t.start()

    # ---- sending (the main thread)
    def send(self, dst, kind, m, meta=None, tensors=()):
        specs, wire = [], []
        for t in tensors:
            if t is None:
                specs.append(None)
                continue
            t = t.detach()
            specs.append((tuple(t.shape), str(t.dtype)))
            if t.dtype == torch.bool:
                t = t.view(torch.uint8)
            if t.numel():
                wire.append(t.contiguous())
        self._post(dst, {'kind': kind, 'm': m, 'meta': meta, 'specs': specs}, wire)

    def _post(self, dst, head, wire):
        ctrl, data = self.links[(self.stage, dst)]
        peer = self.ranks[dst]
        b = pickle.dumps(head, protocol=pickle.HIGHEST_PROTOCOL)
        n = torch.tensor([len(b)], dtype=torch.int64)
        buf = torch.frombuffer(bytearray(b), dtype=torch.uint8)
        self._sent.append(([dist.isend(n, peer, group=ctrl), dist.isend(buf, peer, group=ctrl)], (n, buf)))
        data_works = [dist.isend(t, peer, group=data) for t in wire]
        (self._sent_nccl if self._nccl else self._sent).append((data_works, wire))
        self._reap()

    def _reap(self):
        self._sent_nccl = [e for e in self._sent_nccl if not all(w.is_completed() for w in e[0])]
        if len(self._sent) > 256:   # long finished (the peer's receiver thread takes every message at once)
            for ws, _ in self._sent[:128]:
                for w in ws:
                    w.wait()
            del self._sent[:128]

    def flush(self):
        for works, _ in self._sent + self._sent_nccl:
            for w in works:
                w.wait()
        self._sent.clear()
        self._sent_nccl.clear()

    # ---- receiving (one thread per incoming link)
    def _receive(self, src):
        try:
            ctrl, data = self.links[(src, self.stage)]
            peer = self.ranks[src]
            stream = None
            if self.cuda:
                torch.cuda.set_device(self.device)
                stream = torch.cuda.Stream(self.device)
            while True:
                n = torch.zeros(1, dtype=torch.int64)
                dist.recv(n, peer, group=ctrl)
                buf = torch.empty(int(n.item()), dtype=torch.uint8)
                dist.recv(buf, peer, group=ctrl)
                head = pickle.loads(buf.numpy().tobytes())
                if head['kind'] == _STOP:
                    return
                tensors, works = [], []
                with torch.cuda.stream(stream) if stream is not None else nullcontext():
                    for spec in head['specs']:
                        if spec is None:
                            tensors.append(None)
                            continue
                        shape, dtype = spec[0], _DTYPES[spec[1]]
                        t = torch.empty(shape, dtype=torch.uint8 if dtype == torch.bool else dtype, device=self.device)
                        if t.numel():
                            works.append(dist.irecv(t, peer, group=data))
                        tensors.append(t.view(torch.bool) if dtype == torch.bool else t)
                    for w in works:
                        w.wait()
                    if stream is not None:   # deliver only what has arrived: the taker never waits on a transfer
                        event = torch.cuda.Event()
                        event.record(stream)
                        event.synchronize()
                with self._cv:
                    self._box[(head['kind'], head['m'], src)] = (head['meta'], tensors)
                    self._version += 1
                    self._cv.notify_all()
        except BaseException as e:   # surfaces in the main thread's next mailbox call
            with self._cv:
                self._error = e
                self._version += 1
                self._cv.notify_all()

    # ---- the mailbox (the main thread)
    def _check(self):
        if self._error is not None:
            raise RuntimeError(f'pipeline stage {self.stage}: receiving failed') from self._error

    def version(self):
        self._reap()
        with self._cv:
            self._check()
            return self._version

    def wait(self, version, timeout=None):
        """Block until a message arrives after `version` (from ``version()``)."""
        with self._cv:
            self._cv.wait_for(lambda: self._version != version, timeout)
            self._check()

    def ready(self, kind, m, src):
        with self._cv:
            self._check()
            return (kind, m, src) in self._box

    def available(self, kind, src):
        """The m of every delivered message of this kind from src, in order."""
        with self._cv:
            self._check()
            return sorted(m for k, m, s in self._box if k == kind and s == src)

    def peek(self, kind, m, src):
        with self._cv:
            return self._box[(kind, m, src)][0]

    def take(self, kind, m, src):
        """(meta, tensors) of a delivered message, removed from the mailbox."""
        with self._cv:
            self._check()
            meta, tensors = self._box.pop((kind, m, src))
        if self.cuda:   # allocated on the receiver thread's stream, used on this one
            cur = torch.cuda.current_stream(self.device)
            for t in tensors:
                if t is not None:
                    t.record_stream(cur)
        return meta, tensors

    def take_wait(self, kind, m, src):
        while True:
            v = self.version()
            if self.ready(kind, m, src):
                return self.take(kind, m, src)
            self.wait(v)

    def close(self):
        """Stop every receiver (one stop message per outgoing link) and wait for them."""
        for a, b in sorted(self.links):
            if a == self.stage:
                self._post(b, {'kind': _STOP, 'm': 0, 'meta': None, 'specs': []}, [])
        self.flush()
        for t in self._threads:
            t.join()
        self._check()


def hold_autocast_cache_in_backward_thread(device):
    """Keep backwards from clearing the autocast cache of the thread that runs the forwards.

    Autocast caches the bf16 casts of weights in one map for the whole process and clears it whenever any thread
    leaves its outermost autocast region (the nesting count is per thread). Stage 0 runs a step's forwards in one
    region (``Pipeline.step``) and in between runs backwards of earlier micro-batches; on a GPU the autograd engine
    runs those on its device thread, where a checkpointed block's recomputation enters and leaves autocast regions at
    nesting 0 and so cleared the cache. A micro-batch between its two looks then got a second cast of every reader
    weight, its looks' weight gradients were summed in fp32 instead of at one bf16 cast, and the reader's weight
    gradients differed from one process (2026-12-19: ~2e-3 in exactly the autocast-cast tensors, pp_check
    --deterministic on 2 x RTX 5090). On CPU the engine runs backwards on the calling thread, inside the region,
    so nothing was cleared and the CPU tests could not see it.

    A one-off backward on `device` adds a nesting level to whichever thread runs it, held for that thread's life,
    but only if it is not the calling thread: the CUDA device thread is pinned, a CPU caller never (pinning the
    thread that runs the forwards would keep casts of old weights across optimizer steps)."""
    caller = threading.get_ident()

    class Hold(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 1

        @staticmethod
        def backward(ctx, g):
            if threading.get_ident() != caller:
                torch.autocast_increment_nesting()
            return g

    Hold.apply(torch.zeros((), device=device, requires_grad=True)).backward()


def _backward(roots, grads):
    """torch.autograd.backward outside autocast, as train.accumulate calls it (outside its autocast region): the
    autograd engine replays the autocast state of the thread that starts the backward. No roots: nothing to do."""
    if roots:
        with torch.autocast('cuda', enabled=False):
            torch.autograd.backward(roots, grads)


def pipeline_pairs(P):
    """Directed stage pairs that exchange messages: neighbours both ways (the passes forward, gradients back), stage 0
    with every stage both ways (state-channel vectors, layer-mix gradients, LoRA rows, step control, and the last
    stage's question-pass results)."""
    pairs = set()
    for s in range(P - 1):
        pairs |= {(s, s + 1), (s + 1, s)}
    for s in range(1, P):
        pairs |= {(0, s), (s, 0)}
    return sorted(pairs)


# ------------------------------------------------------------------------------------------------ the pipeline
class Pipeline:
    """One process of a pipeline-parallel run (see the module docstring). Stage 0 calls ``attach`` with its model and
    ``step`` once per optimizer step (in place of ``train.accumulate``), then ``close``; the other stages call
    ``serve``, which returns when stage 0 closes."""

    def __init__(self, args, timeout_minutes=60):
        P = args.pp
        rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
        if world % P:
            raise ValueError(f'{world} processes do not make pipelines of {P} stages')
        self.P, self.dp_world = P, world // P
        self.dp_rank, self.stage = divmod(rank, P)
        local = int(os.environ.get('LOCAL_RANK', rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local)   # before anything is built: 'cuda' then means this rank's GPU
            self.device, backend = torch.device('cuda', local), 'nccl'
        else:
            self.device, backend = torch.device('cpu'), 'gloo'
        timeout = datetime.timedelta(minutes=timeout_minutes)
        dist.init_process_group(backend, timeout=timeout, device_id=self.device if backend == 'nccl' else None)
        if rank:
            sys.stdout = open(os.devnull, 'w')
        self.counts, gib = plan_split(args, P)
        self.bounds = stage_bounds(self.counts)
        # Every process creates every group, in the same order (new_group is collective over the world).
        links = {}
        for d in range(self.dp_world):
            for a, b in pipeline_pairs(P):
                ranks = [d * P + a, d * P + b]
                groups = (dist.new_group(ranks, backend='gloo', timeout=timeout),
                          dist.new_group(ranks, backend=backend, timeout=timeout))
                if d == self.dp_rank and self.stage in (a, b):   # other pairs' handles are non-member stubs
                    links[(a, b)] = groups
        self.everyone = dist.new_group(list(range(world)), backend='gloo', timeout=timeout)
        self.dp = None
        if self.dp_world > 1:
            heads = [d * P for d in range(self.dp_world)]
            group = dist.new_group(heads, timeout=timeout)
            if self.stage == 0:
                from .parallel import DataParallel
                self.dp = DataParallel(group=group, ranks=heads, device=self.device)
        if backend == 'nccl':
            self._warm_up(links)
        self.comm = Comm(self.stage, [self.dp_rank * P + s for s in range(P)], links, self.device)
        hold_autocast_cache_in_backward_thread(self.device)
        self.inflight = args.pp_inflight or 2 * P
        self.mb = 0      # micro-batches started (message keys)
        self.steps = 0   # optimizer steps
        self.mem = []
        self._queued = []   # device events of the tasks the host has queued (``_paced``)
        print(f'pipeline parallel: {P} stages x {self.dp_world} replica(s) ({backend}), layers per stage '
              f'{self.counts}' + (f' (by memory: {", ".join(f"{g:.1f}" for g in gib)} GiB besides activations)'
                                  if gib else '') + f', {self.inflight} micro-batch(es) in flight', flush=True)

    def _warm_up(self, links):
        """Open the NCCL point-to-point channels in one global order (a lazily created communicator would block its
        first sender until the receiver's first call: an inconsistent order could deadlock later)."""
        for (a, b), (_, data) in sorted(links.items()):
            t = torch.zeros(1, device=self.device)
            if self.stage == a:
                dist.send(t, self.dp_rank * self.P + b, group=data)
            else:
                dist.recv(t, self.dp_rank * self.P + a, group=data)
        torch.cuda.synchronize(self.device)

    def _paced(self):
        """After each task (GPU only): wait until the device has finished all but the last task queued, so the next
        pick sees the device's progress (see the module docstring)."""
        if self.device.type != 'cuda':
            return
        event = torch.cuda.Event()
        event.record()
        self._queued.append(event)
        while len(self._queued) > 1:
            self._queued.pop(0).synchronize()

    def recompute(self, args, tokens, keep_tokens):
        """Per stage: how many of its blocks (the first ones) to recompute in backward for a micro-batch of ``tokens``
        padded tokens; keep_tokens: --grad-ckpt-tokens. With --grad-ckpt, a stage that holds several micro-batches
        between their forward and their backward (all but the last, with --pp-inflight above 1) recomputes every
        micro-batch: otherwise it keeps --pp-inflight micro-batches' activations of its layers (on the 1.5B, ~0.25 MiB
        per token and layer: 10 GiB per 4000-token micro-batch for 10 layers). The last stage runs each backward right after its forward and follows
        the one-GPU rule (``blocks_to_recompute``). Recomputation repeats the same forward, so gradients do not change
        (the tests compare against one process that recomputes nothing)."""
        sizes = [hi - lo for lo, hi in self.bounds]
        if not args.grad_ckpt:
            return [0] * self.P
        fit = [blocks_to_recompute(tokens, keep_tokens, n) for n in sizes]
        return (sizes[:-1] if self.inflight > 1 else fit[:-1]) + fit[-1:]

    def stage_of(self, layer):
        return next(s for s, (lo, hi) in enumerate(self.bounds) if lo <= layer < hi)

    @staticmethod
    def _mem():
        return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0

    # ---------------------------------------------------------------- stage 0
    def attach(self, model):
        """Stage 0's model (``train.build``): its RWKV is cut to the first stage's layers and the embedding."""
        n = model.rwkv.config.n_layer
        if sum(self.counts) != n:
            raise ValueError(f'layers per stage {self.counts} do not add up to the model\'s {n}')
        slice_rwkv(model.rwkv, *self.bounds[0], first=True, last=self.P == 1)
        return model

    def step(self, model, feed, args, samples):
        """One optimizer step's forward and backward over the pipeline (stage 0, in place of ``train.accumulate``):
        micro-batches from `feed` until `samples` samples, the reader's gradients left in .grad exactly as
        ``accumulate`` leaves them. Returns (summed loss on the device, answer tokens, padded tokens)."""
        P = self.P
        self._begin(model)
        active, finished = {}, {}   # m -> [generator, phase, needs]; m -> record awaiting its layer-mix gradients
        admitting, got, tokens, seq = True, 0, 0, 0
        e_next = self.mb
        # One autocast region for the step's forwards (train.accumulate opens one per micro-batch around the loss):
        # a reader weight is cast to bf16 once and the cast shared by all its uses (both looks, both question passes),
        # so a backward sums those uses' weight gradients in bf16 before the cast's backward, exactly as one process
        # does. A region per resume made a cast per use and summed in fp32 after it: bit-different reader gradients
        # on GPUs (2026-12-19; on CPU autocast('cuda') is off, which is why the fp32 tests could not see it). The
        # cast is shared across micro-batches too; each backward still sums only its own micro-batch's uses, since
        # the autograd engine only follows edges reachable from that backward's roots. Backwards run outside
        # autocast (``_backward``).
        region = torch.autocast('cuda', dtype=torch.bfloat16)
        region.__enter__()
        try:
            tokens, seq = self._schedule(model, feed, args, samples, active, finished, e_next)
        finally:
            region.__exit__(None, None, None)
        total = self._collect(model)
        self.steps += 1
        return total, tokens, seq

    def _schedule(self, model, feed, args, samples, active, finished, e_next):
        P = self.P
        admitting, got, tokens, seq = True, 0, 0, 0
        while admitting or active or finished:
            version = self.comm.version()
            task = None
            if admitting and len(active) < self.inflight:
                task = (ADMIT, None)
            for m in sorted(active):
                g, phase, needs = active[m]
                if task is not None and (phase, m) >= task:
                    continue
                if (all(active[o][1] > phase for o in active if o < m)   # older micro-batches passed this phase
                        and all(self.comm.ready(k, m, s) for k, s in needs)):
                    task = (phase, m)
            if task is None and e_next in finished and all(self.comm.ready('gw', e_next, s) for s in range(1, P)):
                task = (FINISH, e_next)
            if task is None:
                self.comm.wait(version)
                continue
            phase, m = task
            if phase == ADMIT:
                items, batch, prepared, grids = with_grids(next(feed))
                got += len(items)
                m = self.mb
                self.mb += 1
                if got >= samples:
                    admitting = False
                    for s in range(1, P):
                        self.comm.send(s, 'end', self.steps, {'m_end': self.mb})
                gen = self._micro(m, model, batch, prepared, grids, len(batch) / args.batch, args)
                self._advance(active, finished, m, gen, None)
            elif phase == FINISH:
                self._finish(e_next, finished.pop(e_next))
                e_next += 1
            else:
                g, _, needs = active[m]
                msgs = {(k, s): self.comm.take(k, m, s) for k, s in needs}
                self._advance(active, finished, m, g, msgs)
            self._paced()
            if m in finished and 'tokens' in finished[m]:
                tokens += finished[m].pop('tokens')
                seq += finished[m].pop('seq')
        return tokens, seq

    @staticmethod
    def _advance(active, finished, m, gen, msgs):
        try:   # inside step()'s autocast region
            phase, needs = gen.send(msgs)
            active[m] = [gen, phase, needs]
        except StopIteration as stop:
            active.pop(m, None)
            finished[m] = stop.value

    def _begin(self, model, stop=False):
        """Step start: the LoRA rows of every later stage (and the first micro-batch number), or stop."""
        lora = None if model is None else model.reader.lora
        for s in range(1, self.P):
            lo, hi = self.bounds[s]
            spec = None if lora is None else {'rank': lora.rank, 'scale': lora.scale, 'ffn': lora.B_fk.shape[1]}
            self.comm.send(s, 'begin', self.steps, {'stop': stop, 'm0': self.mb, 'lora': spec},
                           [] if lora is None else [p.detach()[lo:hi] for p in lora.parameters()])

    def _collect(self, model):
        """Step end: the later stages' LoRA row gradients into the reader's LoRA gradients, the last stage's loss."""
        lora, total = model.reader.lora, None
        self.mem = [self._mem()]
        for s in range(1, self.P):
            meta, ts = self.comm.take_wait('done', self.steps, s)
            self.mem.append(meta['mem'])
            if ts[0] is not None:
                total = ts[0]
            if lora is not None:
                lo, hi = self.bounds[s]
                for p, g in zip(lora.parameters(), ts[1:]):
                    if g is not None:
                        if p.grad is None:
                            raise RuntimeError('LoRA rows of a later stage have gradients, stage 0\'s have none')
                        p.grad[lo:hi].copy_(g)
        self.comm.flush()
        return total

    def _micro(self, m, model, batch, prepared, grids, weight, args):
        """Stage 0's part of micro-batch m (a generator): ``VisionReaderRWKV.loss`` with the RWKV passes over the
        pipeline, then the backward. Yields (phase, [(kind, src) of the messages it waits for]); returns a record for
        ``_finish`` (and the micro-batch's token counts)."""
        P, (lo, hi) = self.P, self.bounds[0]
        reader = model.reader
        rec = {'mix': {}}
        imgs = [b for b in batch if sample_images(b)]
        embeds, state = [], None
        if imgs:   # read_samples / read_images / _second_look
            if grids is None:
                grids = model.tower_grids(batch, prepared)
            questions, Ks, blind, grids = model.read_args(imgs, grids)   # per reading (re-read: two per image)
            if blind:
                questions = ['' if b else q for q, b in zip(questions, blind)]
            places = model.sample_places(imgs)
            if places:
                questions = [placed(q, p) for q, p in zip(questions, places)]
            q_ids = model._question_ids(questions)
            idx, mask = model.question_batch(q_ids)
            with torch.no_grad():
                x = model.embed(idx)
            h = yield from self._mix_pass(m, 'q', model, x, None, rec)
            q = reader.q_in(h)
            embeds, state = reader(grids, Ks, q, mask)
            if model.two_look_k and not model.recipe.look2_pass:
                embeds, state = model.join_looks(embeds, state, *reader(grids, model.second_look_ks(grids), q, mask))
            elif model.two_look_k:
                x, img, mask = model.second_look_inputs(q_ids, embeds)
                img = img.to(x.device)
                h = yield from self._mix_pass(m, 's', model, x, img, rec)
                e2, s2 = reader(grids, model.second_look_ks(grids), reader.q_in(h), mask)
                embeds, state = model.join_looks(embeds, state, e2, s2)
            strips = model.sample_strips(imgs)
            if strips:
                embeds, state = model.strip_readings(embeds, state, grids, Ks, strips)
            if args.no_state:
                state = None
        x, ctx, tgt, _, idx = model.assemble(model.loss_items(batch), embeds, state)
        tmasks = model._tgt_masks
        rec['tokens'] = sum(target_tokens(n, t) for (_, n), t in zip(tgt, tmasks))
        rec['seq'] = x.shape[0] * x.shape[1]
        ckpt = self.recompute(args, rec['seq'], model.grad_ckpt_tokens)
        with torch.autocast('cuda', enabled=False):   # run_rwkv(dtype=bf16)
            x, v = run_blocks(model.rwkv, lo, hi, x.to(torch.bfloat16), None, ctx, ckpt[0])
        remote, lora_mask = {}, None   # stage -> [(layer, state-channel vectors)] of the layers it holds
        if ctx is not None:
            for layer, t in ctx.inject.items():
                if self.stage_of(layer):
                    remote.setdefault(self.stage_of(layer), []).append((layer, t))
            lora_mask = None if ctx.mask is None else ctx.mask[..., 0]
        for s, lst in sorted(remote.items()):
            self.comm.send(s, 'inj', m, {'layers': [l for l, _ in lst], 'grad': [t.requires_grad for _, t in lst]},
                           [t for _, t in lst])
        self.comm.send(1, 'x', m, {'ckpt': ckpt, 'ctx': ctx is not None, 'inj': sorted(remote), 'tgt': tgt,
                                   'tmasks': tmasks, 'weight': weight, 'grad': (x.requires_grad, v.requires_grad)},
                       [x, v, lora_mask, idx])
        msgs = yield AFTER_X, [('gx', 1)] + [('ginj', s) for s in sorted(remote)]
        roots, grads = [], []
        for t, g in zip((x, v), msgs[('gx', 1)][1]):
            if g is not None:
                roots.append(t)
                grads.append(g)
        for s, lst in sorted(remote.items()):
            for (_, t), g in zip(lst, msgs[('ginj', s)][1]):
                if g is not None:
                    roots.append(t)
                    grads.append(g)
        _backward(roots, grads)
        # The layer mix: stage 0's own layers now, the later stages' from dL/dh (``_finish`` adds them up).
        gs = []
        for kind in ('q', 's'):
            w, h, hidden = rec['mix'].get(kind, (None, None, None))
            g = None if h is None else h.grad
            gs.append(g)
            if h is not None:
                with torch.autocast('cuda', enabled=False):
                    rec['mix'][kind] = (w, None if g is None else mix_grads(g, hidden))
        for s in range(1, P):
            self.comm.send(s, 'g', m, None, gs)
        return rec

    def _mix_pass(self, m, kind, model, x, img, rec):
        """Stage 0's part of the question pass ('q') or the second-look pass ('s'), no gradient: its layers and the
        layer mix over them, the rest on the next stages. Returns the mixed question vectors h, a leaf whose gradient
        the backward leaves for the layer-mix gradients."""
        reader = model.reader
        lo, hi = self.bounds[0]
        w = torch.softmax(reader.layer_mix, 0)   # Reader.question's, kept for _finish's softmax backward
        with torch.no_grad():
            ctx = ImageContext(mask=img, lora=reader.lora, collect=True) if kind == 's' else ImageContext(collect=True)
            with torch.autocast('cuda', enabled=False):   # run_rwkv
                x, v = run_blocks(model.rwkv, lo, hi, x.to(model.rwkv.emb.weight.dtype), None, ctx, 0)
            acc = mix_sum(w.detach()[lo:hi], ctx.hidden)
        self.comm.send(1, kind, m, None, [x, v, acc, w.detach(), img])
        msgs = yield (AFTER_Q if kind == 'q' else AFTER_S), [(kind + 'h', self.P - 1)]
        h = msgs[(kind + 'h', self.P - 1)][1][0].requires_grad_()
        rec['mix'][kind] = (w, h, ctx.hidden)
        return h

    def _finish(self, m, rec):
        """The layer-mix weights' gradient of micro-batch m: every stage's share of each pass, the softmax backward,
        accumulated into layer_mix.grad in micro-batch order (as one process accumulates it)."""
        gws = {s: self.comm.take('gw', m, s)[1] for s in range(1, self.P)}
        roots, grads = [], []
        for i, kind in enumerate(('q', 's')):
            w, local = rec['mix'].get(kind, (None, None))
            if local is not None:
                roots.append(w)
                grads.append(torch.cat([local] + [gws[s][i] for s in range(1, self.P)]))
        _backward(roots, grads)

    def close(self):
        """Stage 0: stop the other stages. Every stage: stop the receivers, tear the process group down."""
        if self.stage == 0:
            self._begin(None, stop=True)
        self.comm.close()
        dist.barrier(group=self.everyone)
        dist.destroy_process_group()

    # ---------------------------------------------------------------- later stages
    def serve(self, args):
        """A later stage: load its layers, then run every step stage 0 starts until it says stop."""
        s = self.stage
        lo, hi = self.bounds[s]
        self.rwkv = load_stage_rwkv(args.rwkv, lo, hi, first=False, last=s == self.P - 1, device=self.device)
        if sum(self.counts) != self.rwkv.config.n_layer:
            raise ValueError(f'layers per stage {self.counts} do not add up to the model\'s {self.rwkv.config.n_layer}')
        shard = None
        while True:
            meta, ts = self.comm.take_wait('begin', self.steps, 0)
            if meta['stop']:
                break
            shard = self._apply_lora(shard, meta['lora'], ts)
            self._serve_step(args, shard, meta['m0'])
            self.steps += 1
        self.close()

    def _apply_lora(self, shard, spec, ts):
        if spec is None:
            return None
        lo, hi = self.bounds[self.stage]
        if shard is None or shard.rank != spec['rank']:
            shard = ImageLoRAShard(lo, hi, self.rwkv.config.n_embd, spec['ffn'], spec['rank']).to(self.device)
        shard.scale = spec['scale']
        with torch.no_grad():
            for p, t in zip(shard.parameters(), ts):
                p.copy_(t)
                p.grad = None
        return shard

    def _serve_step(self, args, shard, m0):
        s, P = self.stage, self.P
        m_end, served, next_x, next_gx = None, m0, m0, m0
        self._hidden, self._saved, self._total = {}, {}, None
        while m_end is None or served < m_end:
            version = self.comm.version()
            if m_end is None and self.comm.ready('end', self.steps, 0):
                m_end = self.comm.take('end', self.steps, 0)[0]['m_end']
                continue
            task = None   # the earliest phase first: question pass, second look, answer pass, backward, layer mix
            for kind in ('q', 's'):
                ms = self.comm.available(kind, s - 1)
                if ms:
                    task = (kind, ms[0])
                    break
            if task is None and self.comm.ready('x', next_x, s - 1):
                if s not in self.comm.peek('x', next_x, s - 1)['inj'] or self.comm.ready('inj', next_x, 0):
                    task = ('x', next_x)
            if task is None and s < P - 1 and self.comm.ready('gx', next_gx, s + 1):
                task = ('gx', next_gx)
            if task is None and self.comm.ready('g', served, 0):
                task = ('g', served)
            if task is None:
                self.comm.wait(version)
                continue
            kind, m = task
            with torch.autocast('cuda', dtype=torch.bfloat16):   # as train.accumulate runs the loss
                if kind in ('q', 's'):
                    self._serve_mix(kind, m, shard)
                elif kind == 'x':
                    self._serve_answer(m, shard, args)
                    next_x += 1
                elif kind == 'gx':
                    self._serve_backward(m)
                    next_gx += 1
                else:
                    self._serve_mix_grads(m)
                    served += 1
            self._paced()
        grads = [] if shard is None else [p.grad for p in shard.parameters()]
        self.comm.send(0, 'done', self.steps, {'mem': self._mem()}, [self._total] + grads)
        self.comm.flush()

    def _serve_mix(self, kind, m, shard):
        s, (lo, hi) = self.stage, self.bounds[self.stage]
        _, (x, v, acc, w, img) = self.comm.take(kind, m, s - 1)
        with torch.no_grad():
            ctx = ImageContext(mask=img, lora=shard, collect=True) if kind == 's' else ImageContext(collect=True)
            with torch.autocast('cuda', enabled=False):
                x, v = run_blocks(self.rwkv, lo, hi, x, v, ctx, 0)
            acc = mix_sum(w[lo:hi], ctx.hidden, acc)
        self._hidden[(kind, m)] = ctx.hidden
        if s == self.P - 1:
            self.comm.send(0, kind + 'h', m, None, [acc])
        else:
            self.comm.send(s + 1, kind, m, None, [x, v, acc, w, img])

    def _serve_answer(self, m, shard, args):
        s, (lo, hi) = self.stage, self.bounds[self.stage]
        meta, (x, v, lora_mask, idx) = self.comm.take('x', m, s - 1)
        inject, leaves = None, []
        if s in meta['inj']:
            im, ts = self.comm.take('inj', m, 0)
            inject = {layer: t.requires_grad_(g) for layer, t, g in zip(im['layers'], ts, im['grad'])}
            leaves = list(inject.values())
        x.requires_grad_(meta['grad'][0])
        v.requires_grad_(meta['grad'][1])
        ctx = ImageContext(mask=lora_mask, lora=shard, inject=inject) if meta['ctx'] else None
        with torch.autocast('cuda', enabled=False):
            xo, vo = run_blocks(self.rwkv, lo, hi, x, v, ctx, meta['ckpt'][s])
        if s < self.P - 1:
            self.comm.send(s + 1, 'x', m, meta, [xo, vo, lora_mask, idx])
            self._saved[m] = (x, v, xo, vo, leaves)
            return
        rwkv = self.rwkv
        loss, _ = answer_loss(lambda h: rwkv.head(rwkv.ln_out(h)), xo, meta['tgt'], idx, meta['tmasks'],
                              args.len_power, getattr(args, 'turn_power', None), getattr(args, 'robust_loss', None))
        with torch.autocast('cuda', enabled=False):   # as train.accumulate: (loss * w).backward() after its region
            weighted = loss * meta['weight']
        _backward([weighted], [None])
        part = loss.detach().float() * meta['weight']
        self._total = part if self._total is None else self._total + part
        self._send_back(m, x, v, leaves)

    def _serve_backward(self, m):
        x, v, xo, vo, leaves = self._saved.pop(m)
        _, gs = self.comm.take('gx', m, self.stage + 1)
        roots = [(t, g) for t, g in zip((xo, vo), gs) if g is not None]
        _backward([t for t, _ in roots], [g for _, g in roots])
        self._send_back(m, x, v, leaves)

    def _send_back(self, m, x, v, leaves):
        self.comm.send(self.stage - 1, 'gx', m, None, [x.grad, v.grad])
        if leaves:
            self.comm.send(0, 'ginj', m, None, [t.grad for t in leaves])

    def _serve_mix_grads(self, m):
        _, gs = self.comm.take('g', m, 0)
        out = []
        for kind, g in zip(('q', 's'), gs):
            hidden = self._hidden.pop((kind, m), None)
            out.append(None if g is None else mix_grads(g, hidden))
        self.comm.send(0, 'gw', m, None, out)
