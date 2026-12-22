"""Fused RWKV-7 channel mix: value(relu(key(x + (shift(x) - x) * x_k)) ** 2) with three autograd nodes instead of ten.

- The token shift is one kernel each way instead of five and eight (``shift_*`` in ``cuda/tmix_mix6_cuda.cu``).
- The squared ReLU is part of the value projection's node, which keeps h = key(...) and squares it again in backward.
  The eager graph keeps both, relu(h) and its square, when the value map trains or carries an adapter: one [B, T, 4C]
  less per layer, the largest tensor a block keeps.

The output and all gradients are bit-identical to the eager bf16 code. Off by default: set ``RWKVTUNE_FUSED_CMIX=1`` (or
``RWKV7ChannelMix.fused_cmix = True``) to use it. Only bf16 tensors on CUDA/ROCm devices take this path; everything else
keeps the eager code.
"""
import os

import torch
import torch.nn.functional as F

from .fused_relu2 import fused_relu2_supported, relu2
from .plain import is_plain

_ENV = "RWKVTUNE_FUSED_CMIX"


def fused_cmix_requested() -> bool:
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def fused_cmix_supported(x: torch.Tensor, x_k: torch.Tensor) -> bool:
    """bf16 [B, T, C] input and C bf16 mixing factors on one CUDA/ROCm device."""
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 3 and x_k.dtype == torch.bfloat16
            and x_k.device == x.device and x_k.numel() == x.shape[-1])


def _shift_ops():
    from .wkv_loader import load_cuda_operator_tmix_mix6
    return load_cuda_operator_tmix_mix6()


class _TokenShift(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, x_k):
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, x_k)
        return _shift_ops().shift_forward(x, x_k, 0)

    @staticmethod
    def backward(ctx, g):
        x, x_k = ctx.saved_tensors
        out = _shift_ops().shift_backward(g.contiguous(), x, x_k, 0)
        # out[1]: the terms of x_k's gradient, summed over the positions by the reduction autograd uses
        return out[0] if ctx.needs_input_grad[0] else None, out[1].sum_to_size(x_k.shape) if x is not None else None


def token_shift(x, x_k):
    """``x + (shift(x) - x) * x_k``: shift moves every row of [B, T, C] one position on, a zero row comes first."""
    return _TokenShift.apply(x.contiguous(), x_k.contiguous())


class SquaredRelu:
    """relu(h) ** 2 for a node that computes it inside: the value, the gradient of h, and the autograd form."""
    apply = staticmethod(relu2)

    @staticmethod
    def forward(h):
        if not fused_relu2_supported(h):
            return torch.relu(h) ** 2
        from .fused_relu2 import _ops, VEC
        return _ops().forward(h, VEC)

    @staticmethod
    def backward(g, h):
        if not fused_relu2_supported(h):
            r = torch.relu(h)
            return torch.where(h > 0, g * (r * 2), torch.zeros((), dtype=g.dtype, device=g.device))
        from .fused_relu2 import _ops, VEC
        return _ops().backward(g.contiguous(), h, VEC)


class _SquaredReluLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w):
        ctx.save_for_backward(h, w if ctx.needs_input_grad[0] else None)
        return F.linear(SquaredRelu.forward(h), w)

    @staticmethod
    def backward(ctx, g):
        h, w = ctx.saved_tensors
        rows = g.reshape(-1, g.shape[-1])
        gh = SquaredRelu.backward(torch.mm(rows, w).view(h.shape), h) if ctx.needs_input_grad[0] else None
        gw = torch.mm(rows.t(), SquaredRelu.forward(h).view(-1, h.shape[-1])) if ctx.needs_input_grad[1] else None
        return gh, gw


def squared_relu_linear(h, module):
    """``module(relu(h) ** 2)``, as one node when ``module`` is a plain linear map without bias."""
    if not is_plain(module, torch.nn.Linear) or module.bias is not None or module.weight.dtype != h.dtype:
        return module(relu2(h))
    return _SquaredReluLinear.apply(h.contiguous(), module.weight)
