"""Fused RWKV-7 time mix: everything between the linear maps and the output projection as one autograd node.

    w = -softplus(-w_pre) - 0.5;   v = v + (v_first - v) * sigmoid(v_gate);   a = sigmoid(a_pre)
    kk = normalize(k * k_k);       k = k * (1 + (a - 1) * k_a)
    y = group_norm(wkv(r, w, k, v, -kk, kk * a))
    out = (y + sum_head(r * k * r_k) * v) * g

Speed: some 25 element-wise kernels forward and 60 backward become two and two (``cuda/tmix_core_cuda.cu``) around the
official WKV kernel and PyTorch's own group norm. The output and all gradients are bit-identical to the eager bf16 code.

Memory: the node keeps its seven [B, T, C] inputs and little else; the eager graph keeps about 27 such tensors, ten of
them the WKV kernel's states. Backward computes the rest again, one WKV forward being the only cost that matters.
``RWKVTUNE_FUSED_TMIX_KEEP=1`` keeps the states instead, on a GPU with room for 12 more tensors per layer.

Off by default: set ``RWKVTUNE_FUSED_TMIX=1`` (or ``RWKV7TimeMix.fused_tmix = True``) to use it. Only bf16 tensors on
CUDA/ROCm devices with 64-channel heads take this path; everything else keeps the eager code.
"""
import os

import torch
import torch.nn.functional as F

_ENV = "RWKVTUNE_FUSED_TMIX"
KEEP_STATES = os.environ.get("RWKVTUNE_FUSED_TMIX_KEEP", "0").strip().lower() in ("1", "true", "yes", "on")
N = 64   # head size
CHUNK = 16   # the WKV kernel's
_NO_SUMS = [], [], [], [], None   # w_pre, a_pre and v_gate have everything added already (``Sums`` in the kernel source)
_orders = {}


def fused_tmix_requested() -> bool:
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _ops():
    from .wkv_loader import load_cuda_operator_tmix_core
    return load_cuda_operator_tmix_core()


def _wkv_kernels():
    from .wkv_loader import load_cuda_train_kernels
    return load_cuda_train_kernels(N)


def reduction_order(device):
    """The order in which this PyTorch adds up the 64 channels of a head (``leaf`` in the kernel source), found by
    comparing the kernel's sums and norms with ``torch.sum`` and ``torch.norm`` on wide-ranged random numbers; None if
    none of the known orders reproduces them (then the eager code is used)."""
    device = torch.device(device)
    if device not in _orders:
        rng = torch.Generator().manual_seed(0)
        x = torch.randn(4, 64, 8, N, generator=rng) * torch.exp2(torch.randint(-6, 7, (4, 64, 8, N), generator=rng).float())
        x = x.bfloat16().to(device)
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            want = torch.sum(x, -1), torch.norm(x, 2.0, -1)
            for order in range(3):
                got = _ops().head_sum(x.view(4, 64, 8 * N), order)
                if all(torch.equal(a, b) for a, b in zip(got, want)):
                    break
            else:
                order = None
        _orders[device] = order
        print("[rwkvtune] fused time mix " + ("active" if order is not None else "off: PyTorch's reduction order is unknown to "
              "the kernel, using the eager code"), flush=True)
    return _orders[device]


def fused_tmix_supported(r, tensors, params, head_size) -> bool:
    """bf16 [B, T, C] ``tensors`` (None allowed) and ``params`` of C elements on one CUDA/ROCm device (a sharding wrapper
    that gathers weights module by module leaves empty ones), 64-channel heads, no autocast (which would run parts of the
    eager code in fp32), at least 32 sums per reduction (PyTorch adds in another order below that)."""
    if not (r.is_cuda and r.dim() == 3 and head_size == N and r.shape[-1] % N == 0) or torch.is_autocast_enabled():
        return False
    bf16 = lambda t, n: t.dtype == torch.bfloat16 and t.device == r.device and t.numel() == n
    return (r.numel() >= 32 * N and all(t is None or bf16(t, r.numel()) for t in tensors)
            and all(bf16(p, r.shape[-1]) for p in params) and reduction_order(r.device) is not None)


def _heads(t, pad=0, value=0.0):
    """[B, T, C] -> contiguous [B, T + pad, H, 64], padded at the end."""
    if pad:
        t = F.pad(t, (0, 0, 0, pad), value=value)
    return t.reshape(t.shape[0], t.shape[1], -1, N)


def _wkv_forward(w, r, k, v, z, b, keep):
    """(output [B, T, C], states or None). Lengths that are not a multiple of the kernel's chunk are padded with steps
    that change nothing (decay exp(-exp(-20)), no write), as ``wkv_loader`` does."""
    B, T, C = r.shape
    pad = -T % CHUNK
    x = [_heads(w, pad, -20.0)] + [_heads(t, pad) for t in (r, k, v, z, b)]
    y = torch.empty_like(x[0])
    size = (B, C // N, (T + pad) // CHUNK, N, N), (B, T + pad, C // N, N)
    s, sa = (torch.empty(n if keep else (0,), dtype=torch.float32, device=r.device) for n in size)
    _wkv_kernels().forward(*x, y, s, sa)
    y = y.view(B, T + pad, C)
    return (y[:, :T].contiguous() if pad else y), ((s, sa) if keep else None)


def _wkv_backward(w, r, k, v, z, b, d_y, states):
    """Gradients of w, r, k, v, z, b."""
    B, T, C = r.shape
    pad = -T % CHUNK
    x = [_heads(w, pad, -20.0)] + [_heads(t, pad) for t in (r, k, v, z, b)]
    out = [torch.empty_like(x[0]) for _ in range(6)]
    _wkv_kernels().backward(*x, _heads(d_y, pad), *states, *out)
    out = [t.view(B, T + pad, C) for t in out]
    return [t[:, :T].contiguous() for t in out] if pad else out


class TimeMixCore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, k, v, v_wkv, w_pre, a_pre, v_gate, g, v_first, k_k, k_a, r_k, weight, bias, eps, order, keep):
        """v_wkv: v again in a layer without a gate, where v goes to later layers too: its two gradients are then handed
        to autograd one by one, the bonus term's first, to be added in the eager code's order; None with a gate."""
        B, T, C = r.shape
        w, z, b, k2, v2, _ = _ops().pre_forward(k, v, w_pre, a_pre, v_gate, v_first, k_k, k_a, order, *_NO_SUMS)
        if v_gate is None:
            v2 = v
        keep = keep and any(ctx.needs_input_grad)
        raw, states = _wkv_forward(w, r, k2, v2, z, b, keep)
        del w, z, b
        y, mean, rstd = torch.native_group_norm(raw.view(B * T, C), weight, bias, B * T, C, 1, C // N, eps)
        out, bonus = _ops().post_forward(y.view(B, T, C), r, k2, v2, g, r_k, order)
        ctx.eps, ctx.order = eps, order
        ctx.save_for_backward(r, k, v, w_pre, a_pre, v_gate, g, v_first, k_k, k_a, r_k, weight, bias, bonus,
                              *((raw, y, mean, rstd, *states) if keep else ()))
        return out

    @staticmethod
    def backward(ctx, d_out):
        r, k, v, w_pre, a_pre, v_gate, g, v_first, k_k, k_a, r_k, weight, bias, bonus, *kept = ctx.saved_tensors
        need, order, (B, T, C) = ctx.needs_input_grad, ctx.order, r.shape
        w, z, b, k2, v2, norm = _ops().pre_forward(k, v, w_pre, a_pre, v_gate, v_first, k_k, k_a, order, *_NO_SUMS)
        if v_gate is None:
            v2 = v
        if kept:
            raw, y, mean, rstd, *states = kept
        else:
            raw, states = _wkv_forward(w, r, k2, v2, z, b, True)
            y, mean, rstd = torch.native_group_norm(raw.view(B * T, C), weight, bias, B * T, C, 1, C // N, ctx.eps)
        d_y, d_g, d_bonus = _ops().post_backward(d_out.contiguous(), y.view(B, T, C), v2, g, bonus, order)
        del y
        d_raw, d_weight, d_bias = torch.ops.aten.native_group_norm_backward(
            d_y.view(B * T, C), raw.view(B * T, C), mean, rstd, weight, B * T, C, 1, C // N, [True, need[12], need[13]])
        d_w, d_r, d_k, d_v, d_z, d_b = _wkv_backward(w, r, k2, v2, z, b, d_raw.view(B, T, C), states)
        del w, b, k2, v2, raw, states, kept, d_raw
        params = any(need[9:12])
        out = _ops().pre_backward([d_w, d_r, d_k, d_v, d_z, d_b, d_y, d_bonus], r, k, v, w_pre, a_pre, v_gate, v_first,
                                  z, norm, bonus, k_k, k_a, r_k, params, order, *_NO_SUMS)
        g_r, g_k, g_v, g_w, g_a = out[:5]
        g_gate, g_first = (None, None) if v_gate is None else out[5:7]
        g_kk = g_ka = g_rk = None
        if params:   # the same reductions over positions as autograd's for the broadcast parameters
            g_kk, g_ka, g_rk = out[-3:]
            g_kk, g_ka = g_kk.sum_to_size(k_k.shape), g_ka.sum_to_size(k_a.shape)
            g_rk = g_rk.view(B, T, -1, N).sum_to_size(r_k.shape)
        grads = (g_r, g_k, g_v, d_v if v_gate is None else None, g_w, g_a, g_gate, d_g, g_first, g_kk, g_ka, g_rk, d_weight,
                 d_bias)
        return tuple(t if n else None for t, n in zip(grads, need)) + (None, None, None)


def time_mix_core(r, k, v, w_pre, a_pre, v_gate, g, v_first, k_k, k_a, r_k, ln_x, keep=None):
    """The input of the output projection, from r, k, v, the pre-activations of the decay, the learning rate and the v
    gate (None: layer 0), the output gate g and the first layer's v."""
    r, k, v, w_pre, a_pre, g = [t.contiguous() for t in (r, k, v, w_pre, a_pre, g)]
    if v_gate is not None:
        v_gate, v_first = v_gate.contiguous(), v_first.contiguous()
    return TimeMixCore.apply(r, k, v, v if v_gate is None else None, w_pre, a_pre, v_gate, g, v_first if v_gate is not None else None,
                             k_k, k_a, r_k, ln_x.weight, ln_x.bias, ln_x.eps, reduction_order(r.device),
                             KEEP_STATES if keep is None else keep)
