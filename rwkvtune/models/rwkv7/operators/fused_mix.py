"""Fused RWKV-7 time-mix token shift ("mix6"): one kernel each way instead of a dozen element-wise ops.

    xx = time_shift(x) - x
    xr, xw, xk, xv, xa, xg = (x + xx * p for p in (x_r, x_w, x_k, x_v, x_a, x_g))

Port of BlinkDL's official ``rwkv7_tmix_mix6_bf16_v5`` kernel (RWKV-LM/RWKV-v7/train_temp). Outputs and the input
gradient are bit-identical to the eager bf16 code (see ``cuda/tmix_mix6_cuda.cu``); the mixing-vector gradients are
computed only when the vectors require grad.

Off by default: set ``RWKVTUNE_FUSED_MIX=1`` (or ``RWKV7TimeMix.fused_mix = True``) to use it. Only bf16 tensors on
CUDA/ROCm devices take this path; everything else keeps the eager code.
"""
import os

import torch

_ENV = "RWKVTUNE_FUSED_MIX"
_announced = False


def fused_mix_requested() -> bool:
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def fused_mix_supported(x: torch.Tensor, params) -> bool:
    """bf16 [B, T, C] input on a CUDA/ROCm device with bf16 mixing vectors of C elements on the same device."""
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 3):
        return False
    C = x.shape[-1]
    return all(p.dtype == torch.bfloat16 and p.device == x.device and p.numel() == C for p in params)


def _ops():
    from .wkv_loader import load_cuda_operator_tmix_mix6
    return load_cuda_operator_tmix_mix6()


# Tuning knobs: channels per thread (0 = automatic: 8 forward, 4 backward, as wide as shape and alignment allow) and
# (b, t) rows per backward thread. Any setting gives the same results.
VEC = int(os.environ.get("RWKVTUNE_FUSED_MIX_VEC", "0"))
TILE = int(os.environ.get("RWKVTUNE_FUSED_MIX_TILE", "16"))


class TmixMix6(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, x_r, x_w, x_k, x_v, x_a, x_g):
        params = [p.contiguous() for p in (x_r, x_w, x_k, x_v, x_a, x_g)]
        ctx.param_grad = any(ctx.needs_input_grad[1:])
        outs = _ops().forward(x, *params, VEC)
        # x is needed only for the mixing-vector gradients (frozen vectors: not kept alive).
        ctx.save_for_backward(x if ctx.param_grad else None, *params)
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        x, *params = ctx.saved_tensors
        grads = [g.contiguous() for g in grads]
        res = _ops().backward(*grads, x, *params, ctx.param_grad, VEC, TILE)
        gx = res[0] if ctx.needs_input_grad[0] else None
        gps = [None] * 6
        if ctx.param_grad:
            gps = [res[1][i].to(p.dtype).view(p.shape) if ctx.needs_input_grad[1 + i] else None
                   for i, p in enumerate(params)]
        return (gx, *gps)


def tmix_mix6(x, x_r, x_w, x_k, x_v, x_a, x_g):
    """xr, xw, xk, xv, xa, xg of RWKV-7 time mix (bf16 CUDA/ROCm tensors; mixing vectors of any shape with C
    elements, e.g. the [1, 1, C] parameters)."""
    global _announced
    if not _announced:
        _announced = True
        print("[rwkvtune] fused token-shift mix (mix6) active", flush=True)
    return TmixMix6.apply(x.contiguous(), x_r, x_w, x_k, x_v, x_a, x_g)
