"""Fused RWKV-7 channel-mix activation ``relu(h) ** 2``: one kernel each way instead of two forward and four backward
element-wise ops on [B, T, 4C] tensors.

Output and input gradient are bit-identical to the eager bf16 code (see ``cuda/relu2_cuda.cu``). Saves h for backward
in place of eager's relu(h) (same size).

Off by default: set ``RWKVTUNE_FUSED_RELU2=1`` (or ``RWKV7ChannelMix.fused_relu2 = True``) to use it. Only bf16
tensors on CUDA/ROCm devices take this path; everything else keeps the eager code.
"""
import os

import torch

_ENV = "RWKVTUNE_FUSED_RELU2"
_announced = False

# Channels per thread (0 = widest the shape and alignment allow, up to 8). Any setting gives the same results.
VEC = int(os.environ.get("RWKVTUNE_FUSED_RELU2_VEC", "0"))


def fused_relu2_requested() -> bool:
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def fused_relu2_supported(h: torch.Tensor) -> bool:
    return h.is_cuda and h.dtype == torch.bfloat16


def _ops():
    from .wkv_loader import load_cuda_operator_relu2
    return load_cuda_operator_relu2()


class Relu2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h):
        ctx.save_for_backward(h)
        return _ops().forward(h, VEC)

    @staticmethod
    def backward(ctx, g):
        (h,) = ctx.saved_tensors
        return _ops().backward(g.contiguous(), h, VEC)


def relu2(h):
    """``torch.relu(h) ** 2``: fused kernel for a bf16 CUDA/ROCm tensor, the eager expression otherwise."""
    global _announced
    if not fused_relu2_supported(h):
        return torch.relu(h) ** 2
    if not _announced:
        _announced = True
        print("[rwkvtune] fused channel-mix relu^2 active", flush=True)
    return Relu2.apply(h.contiguous())
