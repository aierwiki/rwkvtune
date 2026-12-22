"""A whole RWKV-7 block (after ``ln0``) as one autograd node, computed by one C++ call each way (``cuda/block_op.cpp``).

    x_mid = x + time_mix(ln1(x));   out = x_mid + channel_mix(ln2(x_mid))

The GPU does the same work as with ``RWKVTUNE_FUSED_MIX``, ``_TMIX`` and ``_CMIX``: same kernels, same matrix products on
the same operands, summed in the same order, so the output and all gradients are bit-identical to that code, and to the
eager code but for the six mixing vectors' gradients (``tmix_mix6`` sums them over positions in another order). What changes:

- CPU time. A block with two adapters is some 270 calls and 30 autograd nodes from Python; a fast GPU finishes a small
  batch before Python has launched it. Here they are 160 calls from C++ and one node.
- Memory. The node keeps x, x_mid, r, k, v, the key's output of channel mix (4 x C channels) and the low-rank activations:
  9.5 [B, T, C] tensors per block, against 18 with the switches above and 42 in the eager graph. Backward computes the
  rest again, one WKV forward being the only cost that matters; ``RWKVTUNE_FUSED_TMIX_KEEP=1`` keeps its states instead
  (13 more tensors per block).

Weights may be frozen or train, with ``LoraLinear`` adapters on any of the linear maps or an ``ImageContext``'s adapters
at image positions. Off by default: set ``RWKVTUNE_FUSED_BLOCK=1`` (or ``RWKV7Block.fused_block = True``) to use it. Only
bf16 tensors on CUDA/ROCm devices with 64-channel heads and plain modules (no hooks, no autocast) take this path; everything
else runs the module code.
"""
import os

import torch
from torch import nn

from ..image_context import ImageContext
from ..packed import PackedPass
from . import fused_tmix
from .plain import is_plain

_ENV = "RWKVTUNE_FUSED_BLOCK"
MAPS = ('r', 'k', 'v', 'o', 'fk', 'fv')   # the linear maps in the order of ``Map`` in block_op.cpp
_empty = {}


def fused_block_requested() -> bool:
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _ops():
    from .wkv_loader import load_cuda_operator_block
    return load_cuda_operator_block()


class _Call:
    """What a block's node needs besides its autograd inputs: the weights p (order of ``Weight`` in block_op.cpp), the
    adapters' tensors (order of ``Lora`` there), their rows, and which weights train."""
    __slots__ = ('p', 'train', 'lora', 'rows', 'slot', 'cuts', 'scales', 'eps', 'order', 'lists', 'sizes')

    def args(self):
        return self.p, self.lora, self.rows, self.slot, self.cuts, self.scales, self.eps, self.order, self.lists, self.sizes


def _collect(block, x, img, rows):
    """The block's ``_Call``, or None if a part of it is not what the node computes. rows: x holds packed rows
    (``packed.PackedRows``)."""
    att, ffn, none = block.att, block.ffn, _empty.get(x.device)
    if none is None:
        none = _empty[x.device] = x.new_empty(0)
    ln1, ln2, ln_x = block.ln1, block.ln2, att.ln_x
    if not (is_plain(ln1, nn.LayerNorm) and is_plain(ln2, nn.LayerNorm) and is_plain(ln_x, nn.GroupNorm)
            and is_plain(att, type(att)) and is_plain(ffn, type(ffn))) or att.head_size != fused_tmix.N:
        return None
    a, m, f, c = att._parameters, att._modules, ffn._modules, _Call()
    maps, lora, scales = [], [], set()
    for i, mod in enumerate((m['receptance'], m['key'], m['value'], m['output'], f['key'], f['value'])):
        if type(mod) is not nn.Linear:   # a LoRA layer on every position, or something unknown
            from ....peft.lora.layer import LoraLinear
            if not is_plain(mod, LoraLinear):
                return None
            if not (mod.disabled or mod.merged):
                drop = mod.lora_dropout
                if img is not None or not (type(drop) is nn.Identity or type(drop) is nn.Dropout and not (drop.training and drop.p)):
                    return None
                lora = lora or [none] * (2 * len(MAPS) + 2)
                lora[2 * i], lora[2 * i + 1] = mod.lora_A, mod.lora_B
                scales.add(float(mod.scaling))
            mod = mod.base_layer
        if not is_plain(mod, nn.Linear) or mod._parameters.get('bias') is not None:
            return None
        maps.append(mod._parameters['weight'])
    if len(scales) > 1:
        return None
    v0, v1, v2 = (a['v0'], a['v1'], a['v2']) if 'v0' in a else (none, none, none)
    c.p = [ln1.weight, ln1.bias, a['x_r'], a['x_w'], a['x_k'], a['x_v'], a['x_a'], a['x_g'], a['w0'], a['w1'], a['w2'], a['a0'],
           a['a1'], a['a2'], v0, v1, v2, a['g1'], a['g2'], a['k_k'], a['k_a'], a['r_k'], *maps[:4], ln_x.weight, ln_x.bias,
           ln2.weight, ln2.bias, ffn._parameters['x_k'], *maps[4:]]
    c.lora, c.rows, c.slot, c.cuts, c.scales = lora, None, None, [0, x.shape[0] * x.shape[1]] if lora else [0], sorted(scales)
    if img is not None:
        if type(img) is not ImageContext:
            return None
        if img.adapters:
            for stacks, _, _ in img.adapters:
                if not all(stacks.has(name) for name in MAPS):
                    return None
                for name in MAPS:
                    c.lora += stacks.low_rank(name, block.layer_id, x.dtype)
                c.lora += [stacks(name, block.layer_id, x.dtype) for name in ('w0', 'a0')]
                c.scales.append(float(stacks.lora.scale))
            c.rows, c.slot, c.cuts = (img.rows, img.slot, img.cuts) if rows is None else (None, rows.slot, rows.cuts)
    if any(t is None for t in c.p):
        return None
    c.eps, c.order = [ln1.eps, ln_x.eps, ln2.eps], fused_tmix.reduction_order(x.device)
    c.lists, c.sizes = ([], []) if rows is None else (rows.lists, rows.sizes)
    return c


def prepare(block, x, v_first, img=None, rows=None):
    """What the node of ``block`` is called with for an input like x (after ``ln0``) and v_first, or None where this path does
    not apply. rows: x holds packed rows (``packed.PackedRows``)."""
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 3) or torch.is_autocast_enabled():
        return None
    c = _collect(block, x, img, rows)
    if c is None or c.order is None or not _ops().supported(x, None if block.layer_id == 0 else v_first, c.p, c.lora):
        return None
    return c


class _Block(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c, keep, x, v_first, *tensors):
        """tensors: the weights that train (``c.train``), then the adapters' that are there. Returns the block's output, and
        v in layer 0 (v_first None)."""
        ctx.set_materialize_grads(False)
        out, *saved = _ops().forward(x, v_first, *c.args(), True, keep)
        ctx.c = c
        ctx.save_for_backward(x, v_first, *saved, *tensors[:len(c.train)])
        return out if v_first is not None else (out, saved[3])

    @staticmethod
    def backward(ctx, g, g_v=None):
        c, need, n = ctx.c, ctx.needs_input_grad, len(ctx.c.train)
        x, v_first, *saved = ctx.saved_tensors
        if n:   # (checks that no optimizer step changed the weights in between)
            saved = saved[:-n]
        if g is None:
            if g_v is None:
                return (None,) * len(need)
            g = torch.zeros_like(x)
        need_w = need_l = 0
        for i, wanted in zip(c.train, need[4:]):
            need_w |= wanted << i
        given = [i for i, t in enumerate(c.lora) if t.numel()]
        for i, wanted in zip(given, need[4 + n:]):
            need_l |= wanted << i
        out = iter(_ops().backward(g, g_v, x, v_first, saved, *c.args(), need[2], need[3], need_w, need_l))
        return (None, None, *[next(out) if wanted else None for wanted in need[2:]])


def fused_block(block, x, v_first, img=None):
    """(output, v_first) of ``block`` for its input x after ``ln0`` and v_first (ignored in layer 0), or None where this path
    does not apply. img: an ``ImageContext``, or the ``PackedPass`` that x's rows belong to."""
    if type(img) is PackedPass:
        c = img.calls[block.layer_id]
    else:
        c = prepare(block, x, v_first, img)
        if c is None:
            return None
    if block.layer_id == 0:
        v_first = None
    if torch.is_grad_enabled():
        c.train = [i for i, t in enumerate(c.p) if t.requires_grad]
        given = [t for t in c.lora if t.numel()]
        if c.train or x.requires_grad or (v_first is not None and v_first.requires_grad) or any(t.requires_grad for t in given):
            out = _Block.apply(c, fused_tmix.KEEP_STATES, x, v_first, *[c.p[i] for i in c.train], *given)
            return out if v_first is None else (out, v_first)
    out, v = _ops().forward(x, v_first, *c.args(), False, False)
    return out, v if v_first is None else v_first
