"""Numerics and speed of the fused element-wise kernels against the eager code, on GPU: time-mix token shift
(operators/fused_mix.py) and channel-mix relu^2 (operators/fused_relu2.py).

    python tests/fused_mix_check.py [--B 4 --T 1024 --C 2048] [--kernels mix,relu2] [--model] [--model-B 4]
                                    [--configs eager,mix,mix+relu2] [--ckpt] [--mem-frac 0.4]

1. kernel numerics at [B, T, C]: the six outputs and the input gradient (torch.equal), the first-token rows
   separately; the mixing-vector gradients when they require grad (max abs / rel diff); the official v5 backward
   summation order emulated in PyTorch, for reference (fraction of elements differing from eager).
2. kernel timings: eager vs fused, forward and forward+backward (frozen mixing vectors).
3. relu^2 on [B, T, 4C]: output and input gradient (torch.equal), timings.
4. --model: a 1.5B-shaped random RWKV-7 (24 layers, C=2048, H=32, frozen bf16): forward_from_embeddings(return_hidden)
   + backward on [model-B, T] for each config: bit-identity of hidden states and input gradient vs eager, activation
   peak of one step (max allocated minus allocated before it), paired step times.
Not a pytest file (no test_ prefix); run it from any directory.
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from rwkvtune.models.rwkv7.model import RWKV7TimeMix  # noqa: E402
from rwkvtune.models.rwkv7.operators import fused_mix  # noqa: E402

BF = torch.bfloat16


def eager_mix(x, params):
    xx = torch.nn.ZeroPad2d((0, 0, 1, -1))(x) - x
    return [x + xx * p for p in params]


def official_v5_dx(grads, params):
    """Input gradient in the official v5 kernel's order: sum_k g_k*(1-p_k), then + g_next_k*p_k (bf16 ops)."""
    d = torch.zeros_like(grads[0])
    for g, p in zip(grads, params):
        d = d + g * (1 - p)
    for g, p in zip(grads, params):
        d = d + torch.nn.functional.pad(g[:, 1:], (0, 0, 0, 1)) * p
    return d


def diff_stats(a, b):
    a, b = a.double(), b.double()
    d = (a - b).abs()
    rel = d / b.abs().clamp_min(1e-30)
    return (f"differ {(a != b).double().mean().item() * 100:.3f}%  max_abs {d.max().item():.3e}  "
            f"mean_abs {d.mean().item():.3e}  "
            f"max_rel(where |ref|>1e-3) {rel[b.abs() > 1e-3].max().item() if (b.abs() > 1e-3).any() else 0:.3e}")


def timeit(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts), min(ts)


def kernel_check(B, T, C, iters):
    torch.manual_seed(0)
    x = torch.randn(B, T, C, device="cuda").to(BF)
    params = [torch.rand(1, 1, C, device="cuda").to(BF) for _ in range(6)]
    grads = [torch.randn(B, T, C, device="cuda").to(BF) for _ in range(6)]

    xe = x.clone().requires_grad_()
    ref = eager_mix(xe, params)
    torch.autograd.backward(ref, grads)
    xf = x.clone().requires_grad_()
    out = fused_mix.tmix_mix6(xf, *params)
    torch.autograd.backward(out, grads)
    names = "rwkvag"
    print(f"== kernel numerics [B={B}, T={T}, C={C}]")
    for n, a, b in zip(names, ref, out):
        print(f"  x{n}: equal={torch.equal(a, b)}  first-token rows equal={torch.equal(a[:, 0], b[:, 0])}")
    print(f"  grad x: equal={torch.equal(xe.grad, xf.grad)}  first-token={torch.equal(xe.grad[:, 0], xf.grad[:, 0])}"
          f"  last-token={torch.equal(xe.grad[:, -1], xf.grad[:, -1])}")
    if not torch.equal(xe.grad, xf.grad):
        print("  grad x vs eager:", diff_stats(xf.grad, xe.grad))

    # reference only: the official v5 kernel's summation order (emulated with bf16 torch ops)
    off = official_v5_dx(grads, params)
    x64 = x.double().requires_grad_()
    torch.autograd.backward(eager_mix(x64, [p.double() for p in params]), [g.double() for g in grads])
    print("  official-v5-order grad x vs eager:", diff_stats(off, xe.grad))
    print("  vs fp64 truth: eager/fused", diff_stats(xe.grad, x64.grad), "| official order", diff_stats(off, x64.grad))

    # mixing-vector gradients (when the vectors require grad)
    pe = [p.clone().requires_grad_() for p in params]
    pf = [p.clone().requires_grad_() for p in params]
    xe2, xf2 = x.clone().requires_grad_(), x.clone().requires_grad_()
    torch.autograd.backward(eager_mix(xe2, pe), grads)
    torch.autograd.backward(fused_mix.tmix_mix6(xf2, *pf), grads)
    print(f"  with trainable mixing vectors: grad x equal={torch.equal(xe2.grad, xf2.grad)}")
    for n, a, b in zip(names, pe, pf):
        print(f"    grad x_{n}: {diff_stats(b.grad, a.grad)}")

    print(f"== kernel timings (ms, median/min of {iters})")
    del xe, xf, ref, out, xe2, xf2, pe, pf
    xg = x.clone().requires_grad_()

    def fwd_e():
        with torch.no_grad():
            eager_mix(x, params)

    def fwd_f():
        with torch.no_grad():
            fused_mix.tmix_mix6(x, *params)

    def fb_e():
        torch.autograd.backward(eager_mix(xg, params), grads)
        xg.grad = None

    def fb_f():
        torch.autograd.backward(fused_mix.tmix_mix6(xg, *params), grads)
        xg.grad = None

    for name, fn in (("eager fwd", fwd_e), ("fused fwd", fwd_f), ("eager fwd+bwd", fb_e), ("fused fwd+bwd", fb_f),
                     ("eager fwd", fwd_e), ("fused fwd", fwd_f), ("eager fwd+bwd", fb_e), ("fused fwd+bwd", fb_f)):
        med, mn = timeit(fn, iters)
        print(f"  {name:15s} {med:8.3f} {mn:8.3f}")


def relu2_check(B, T, F, iters):
    from rwkvtune.models.rwkv7.operators import fused_relu2
    torch.manual_seed(0)
    h = (torch.randn(B, T, F, device="cuda") * 2).to(BF)
    g = torch.randn(B, T, F, device="cuda").to(BF)
    he = h.clone().requires_grad_()
    ref = torch.relu(he) ** 2
    ref.backward(g)
    hf = h.clone().requires_grad_()
    out = fused_relu2.relu2(hf)
    out.backward(g)
    print(f"== relu^2 numerics [B={B}, T={T}, F={F}]")
    print(f"  relu(h)**2: equal={torch.equal(ref, out)}   grad h: equal={torch.equal(he.grad, hf.grad)}")
    if not torch.equal(he.grad, hf.grad):
        print("  grad h vs eager:", diff_stats(hf.grad, he.grad))
    del he, hf, ref, out
    hg = h.clone().requires_grad_()

    def fwd_e():
        with torch.no_grad():
            torch.relu(h) ** 2

    def fwd_f():
        with torch.no_grad():
            fused_relu2.relu2(h)

    def fb_e():
        (torch.relu(hg) ** 2).backward(g)
        hg.grad = None

    def fb_f():
        fused_relu2.relu2(hg).backward(g)
        hg.grad = None

    print(f"== relu^2 timings (ms, median/min of {iters})")
    for name, fn in (("eager fwd", fwd_e), ("fused fwd", fwd_f), ("eager fwd+bwd", fb_e), ("fused fwd+bwd", fb_f),
                     ("eager fwd", fwd_e), ("fused fwd", fwd_f), ("eager fwd+bwd", fb_e), ("fused fwd+bwd", fb_f)):
        med, mn = timeit(fn, iters)
        print(f"  {name:15s} {med:8.3f} {mn:8.3f}")


CONFIGS = {"eager": (False, False), "mix": (True, False), "relu2": (False, True), "mix+relu2": (True, True)}


def model_check(B, T, ckpt, iters, configs, vocab):
    """24-layer 1.5B-shaped frozen model: bit-identity vs eager, activation peak and paired step time per config."""
    from rwkvtune.models.configuration import RWKVConfig
    from rwkvtune.models.rwkv7.model import RWKV7ChannelMix, RWKV7Model
    torch.manual_seed(0)
    cfg = RWKVConfig(n_layer=24, n_embd=2048, vocab_size=vocab, head_size_a=64, dim_ffn=8192)
    with torch.device("cuda"):
        model = RWKV7Model(cfg)
    model = model.to(BF).train()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim >= 2:
                p.normal_(std=0.5 / p.shape[-1] ** 0.5)
    model.requires_grad_(False)
    x = (torch.randn(B, T, 2048, device="cuda") * 0.5).to(BF)
    w = torch.randn(B, T, 2048, device="cuda").to(BF)

    def step(name):
        RWKV7TimeMix.fused_mix, RWKV7ChannelMix.fused_relu2 = CONFIGS[name]
        try:
            xe = x.clone().requires_grad_()
            h = model.forward_from_embeddings(xe, grad_ckpt=ckpt, return_hidden=True)
            (h.float() * w.float()).sum().backward()
            return h.detach(), xe.grad
        finally:
            RWKV7TimeMix.fused_mix = RWKV7ChannelMix.fused_relu2 = None

    print(f"== 1.5B-shaped model [B={B}, T={T}, grad_ckpt={ckpt}]")
    names = ["eager"] + [c for c in configs if c != "eager"]
    ref = None
    for name in names:
        step(name)  # warm-up (kernel builds, allocator)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        hid, grad = step(name)
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base) / 2**30
        if ref is None:
            h2, g2 = step(name)
            ref = (hid, grad)
            print(f"  eager run-to-run deterministic: hidden={torch.equal(hid, h2)} grad={torch.equal(grad, g2)}")
            del h2, g2
            print(f"  {name:10s} step activation peak {peak:6.2f} GiB")
        else:
            print(f"  {name:10s} step activation peak {peak:6.2f} GiB   vs eager: hidden equal="
                  f"{torch.equal(ref[0], hid)}  input grad equal={torch.equal(ref[1], grad)}")
        del hid, grad
    del ref
    # Paired step times, configs interleaved (a shared GPU's load drifts); report min and median of each.
    times = {n: [] for n in names}
    for i in range(iters):
        for name in (names if i % 2 == 0 else names[::-1]):
            times[name].append(timeit(lambda: step(name), 1, warmup=0)[0])
    e = statistics.median(times["eager"])
    for name in names:
        ts = times[name]
        print(f"  {name:10s} fwd+bwd step over {len(ts)}: min {min(ts):7.1f} ms  median {statistics.median(ts):7.1f} ms"
              f"  ({100 * (e - statistics.median(ts)) / e:+.1f}% vs eager)")
    for name in names[1:]:
        d = [a - b for a, b in zip(times["eager"], times[name])]
        print(f"  paired saving eager-{name}: mean {statistics.mean(d):.1f} +- "
              f"{statistics.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0:.1f} ms")
    if len(names) > 2:
        d = [a - b for a, b in zip(times[names[-2]], times[names[-1]])]
        print(f"  paired saving {names[-2]}-{names[-1]}: mean {statistics.mean(d):.1f} +- "
              f"{statistics.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0:.1f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--C", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--kernels", default="mix,relu2", help="kernel-level checks to run: mix, relu2")
    ap.add_argument("--model", action="store_true")
    ap.add_argument("--model-B", type=int, default=4)
    ap.add_argument("--model-iters", type=int, default=10)
    ap.add_argument("--configs", default="eager,mix,mix+relu2", help=f"model-level configs among {list(CONFIGS)}")
    ap.add_argument("--vocab", type=int, default=65536, help="emb/head size (unused by the hidden-state pass)")
    ap.add_argument("--ckpt", action="store_true", help="recompute blocks in backward (grad checkpointing)")
    ap.add_argument("--skip-kernel", action="store_true")
    ap.add_argument("--mem-frac", type=float, default=0.0, help="cap this process's GPU memory (shared GPU)")
    args = ap.parse_args()
    if args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    print(f"torch {torch.__version__} hip={torch.version.hip} cuda={torch.version.cuda} "
          f"device={torch.cuda.get_device_name(0)} vec={fused_mix.VEC} tile={fused_mix.TILE}")
    t0 = time.time()
    fused_mix._ops()
    from rwkvtune.models.rwkv7.operators import fused_relu2
    fused_relu2._ops()
    print(f"kernels ready in {time.time() - t0:.1f}s")
    if not args.skip_kernel:
        kernels = args.kernels.split(",")
        if "mix" in kernels:
            kernel_check(args.B, args.T, args.C, args.iters)
        if "relu2" in kernels:
            relu2_check(args.B, args.T, 4 * args.C, args.iters)
    if args.model:
        model_check(args.model_B, args.T, args.ckpt, args.model_iters, args.configs.split(","), args.vocab)


if __name__ == "__main__":
    main()
