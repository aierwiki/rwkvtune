"""Fused element-wise kernels against the eager code: time-mix token shift (operators/fused_mix.py) and channel-mix
relu^2 (operators/fused_relu2.py).

GPU tests (skipped without CUDA/ROCm): bit-identical outputs and input gradient, at the kernel and whole-model
level. CPU test: the switches leave CPU models on the eager path."""
from contextlib import contextmanager

import pytest
import torch

from rwkvtune.models.configuration import RWKVConfig
from rwkvtune.models.rwkv7.model import RWKV7ChannelMix, RWKV7Model, RWKV7TimeMix
from rwkvtune.models.rwkv7.operators import wkv_loader

# which fused kernels a model-level test turns on
KERNELS = {"mix": (True, None), "relu2": (None, True), "both": (True, True)}

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm GPU")
BF = torch.bfloat16


def eager_mix(x, params):
    xx = torch.nn.ZeroPad2d((0, 0, 1, -1))(x) - x
    return [x + xx * p for p in params]


def random_mix(B, T, C, seed=0, device="cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(B, T, C, generator=g).to(device, BF)
    params = [torch.rand(1, 1, C, generator=g).to(device, BF) for _ in range(6)]
    grads = [torch.randn(B, T, C, generator=g).to(device, BF) for _ in range(6)]
    return x, params, grads


def tiny_model(device, n_layer=2, C=128):
    torch.manual_seed(0)
    model = RWKV7Model(RWKVConfig(n_layer=n_layer, n_embd=C, vocab_size=97, head_size_a=64, dim_att_lora=16,
                                  dim_gate_lora=16, dim_mv_lora=16, dim_ffn=4 * C))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim >= 2:
                p.normal_(std=0.3 / p.shape[-1] ** 0.5)
    return model.to(device)


@contextmanager
def fused(mix=False, relu2=False):
    """Force the switches (False: eager) and restore the environment-driven default afterwards."""
    RWKV7TimeMix.fused_mix, RWKV7ChannelMix.fused_relu2 = bool(mix), bool(relu2)
    try:
        yield
    finally:
        RWKV7TimeMix.fused_mix = RWKV7ChannelMix.fused_relu2 = None


def test_extension_name():
    assert wkv_loader.extension_name("tmix_mix6") == "rwkvtune_tmix_mix6"
    assert wkv_loader.extension_name("relu2") == "rwkvtune_relu2"


def test_switch_keeps_cpu_on_eager_path():
    model = tiny_model("cpu").eval()
    x = torch.randn(2, 16, 128)
    with fused():
        ref = model.forward_from_embeddings(x)
    with fused(True, True):
        out = model.forward_from_embeddings(x)
    assert torch.equal(ref, out)


@gpu
@pytest.mark.parametrize("B,T,C", [(2, 64, 256), (3, 17, 96), (1, 1, 64), (2, 33, 30)])
def test_kernel_matches_eager(B, T, C):
    from rwkvtune.models.rwkv7.operators.fused_mix import tmix_mix6
    x, params, grads = random_mix(B, T, C)
    xe = x.clone().requires_grad_()
    ref = eager_mix(xe, params)
    torch.autograd.backward(ref, grads)
    xf = x.clone().requires_grad_()
    out = tmix_mix6(xf, *params)
    torch.autograd.backward(out, grads)
    for a, b in zip(ref, out):
        assert torch.equal(a, b)
    assert torch.equal(xe.grad, xf.grad)


@gpu
@pytest.mark.parametrize("C", [256, 30])
def test_rows_in_any_order(C):
    """Sequences of different lengths as rows in any order (lists of the previous and the next row) against the same
    sequences padded: both token shifts, their input gradients, and the mixing vectors' gradients."""
    lengths, T = [19, 1, 40, 33], 40
    x, params, grads = random_mix(len(lengths), T, C)
    real = torch.arange(T)[None] < torch.tensor(lengths)[:, None]
    for g in grads:
        g[~real] = 0
    flat = real.view(-1).nonzero()[:, 0]
    flat = flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(2))]
    place = torch.full((real.numel() + 1,), -1, dtype=torch.int32)
    place[flat] = torch.arange(len(flat), dtype=torch.int32)
    prev = torch.where(flat % T == 0, -1, place[flat - 1]).int().cuda()
    after = torch.where((flat + 1) % T == 0, -1, place[flat + 1]).int().cuda()
    pick = lambda t: t.flatten(0, 1)[flat.cuda()][None].contiguous()
    close = lambda a, b: torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=2e-2)
    ops = wkv_loader.load_cuda_operator_tmix_mix6()
    xp, gp = pick(x), [pick(g) for g in grads]
    for a, b in zip(ops.forward(x, *params, 0), ops.forward(xp, *params, 0, prev)):
        assert torch.equal(pick(a), b)
    a, b = ops.backward(*grads, None, *params, False, 0, 16), ops.backward(*gp, None, *params, False, 0, 16, None, after)
    assert torch.equal(pick(a[0]), b[0])
    a, b = ops.backward(*grads, x, *params, True, 0, 16), ops.backward(*gp, xp, *params, True, 0, 16, prev, after)
    assert torch.equal(pick(a[0]), b[0])
    close(a[1], b[1])
    assert torch.equal(pick(ops.shift_forward(x, params[0], 0)), ops.shift_forward(xp, params[0], 0, prev))
    a, b = ops.shift_backward(grads[0], x, params[0], 0), ops.shift_backward(gp[0], xp, params[0], 0, prev, after)
    assert torch.equal(pick(a[0]), b[0]) and torch.equal(pick(a[1]), b[1])


@gpu
def test_parameter_gradients_close_to_eager():
    from rwkvtune.models.rwkv7.operators.fused_mix import tmix_mix6
    x, params, grads = random_mix(2, 48, 128, seed=3)
    pe = [p.clone().requires_grad_() for p in params]
    pf = [p.clone().requires_grad_() for p in params]
    xe, xf = x.clone().requires_grad_(), x.clone().requires_grad_()
    torch.autograd.backward(eager_mix(xe, pe), grads)
    torch.autograd.backward(tmix_mix6(xf, *pf), grads)
    assert torch.equal(xe.grad, xf.grad)
    for a, b in zip(pe, pf):
        assert b.grad.shape == a.grad.shape and b.grad.dtype == a.grad.dtype
        torch.testing.assert_close(b.grad.float(), a.grad.float(), rtol=2e-2, atol=2e-2)


@gpu
@pytest.mark.parametrize("B, T, C", [(4, 512, 256), (3, 37, 30)])
def test_parameter_gradients_are_the_same_bits_every_run(B, T, C):
    """The mixing vectors' gradients: per tile of 16 rows the fp32 sum of the eager bf16 terms g * xx in row order, then
    the tiles' sums in tile order. Until 2026-12-23 the tiles added theirs with atomics, in whatever order they
    finished: the last bits changed from run to run (about 20 of a 1.5B model's 795 gradient tensors)."""
    x, params, grads = random_mix(B, T, C, seed=5)
    ops = wkv_loader.load_cuda_operator_tmix_mix6()
    runs = [ops.backward(*grads, x, *params, True, 0, 16)[1] for _ in range(5)]
    assert all(torch.equal(r, runs[0]) for r in runs[1:])
    xx = torch.nn.ZeroPad2d((0, 0, 1, -1))(x) - x                                   # bf16, as eager
    terms = torch.stack([(g * xx).float() for g in grads], 2).flatten(0, 1).flatten(1)   # [B * T, 6 * C]
    tiles = -(-terms.shape[0] // 16)
    terms = torch.cat([terms, terms.new_zeros(tiles * 16 - terms.shape[0], terms.shape[1])]).view(tiles, 16, -1)
    sums = terms.new_zeros(tiles, terms.shape[2])
    for row in range(16):                                                           # in a tile: row after row
        sums = sums + terms[:, row]
    want = terms.new_zeros(terms.shape[2])
    for tile in range(tiles):                                                       # then tile after tile
        want = want + sums[tile]
    assert torch.equal(runs[0].flatten(), want)


@gpu
@pytest.mark.parametrize("shape", [(2, 64, 512), (3, 17, 96), (1, 1, 7), (5, 3, 11)])
def test_relu2_kernel_matches_eager(shape):
    from rwkvtune.models.rwkv7.operators.fused_relu2 import relu2
    g = torch.Generator(device="cpu").manual_seed(0)
    h = torch.randn(*shape, generator=g) * 3
    flat = h.view(-1)
    special = torch.tensor([0.0, -0.0, 1e-38, -1e-38, 1e-40, 3e38, -3e38, 1e19, 2e19])  # zeros, denormal, overflow
    flat[: min(len(special), flat.numel())] = special[: flat.numel()]
    h = h.to("cuda", BF)
    grad = (torch.randn(*shape, generator=g) * 2).to("cuda", BF)
    he = h.clone().requires_grad_()
    ref = torch.relu(he) ** 2
    ref.backward(grad)
    hf = h.clone().requires_grad_()
    out = relu2(hf)
    out.backward(grad)
    assert torch.equal(ref, out)
    assert torch.equal(he.grad, hf.grad)


@gpu
@pytest.mark.parametrize("kernels", list(KERNELS))
def test_frozen_model_bit_identical_with_switch(kernels):
    model = tiny_model("cuda").to(BF).train()
    for p in model.parameters():
        p.requires_grad_(False)
    x = (torch.randn(2, 48, 128, device="cuda") * 0.5).to(BF)

    def run(mix, relu2):
        with fused(mix, relu2):
            xe = x.clone().requires_grad_()
            logits = model.forward_from_embeddings(xe)
            (logits.float() * torch.linspace(-1, 1, logits.shape[-1], device="cuda")).sum().backward()
            return logits.detach(), xe.grad

    logits0, grad0 = run(False, False)
    logits1, grad1 = run(*KERNELS[kernels])
    assert torch.equal(logits0, logits1)
    assert torch.equal(grad0, grad1)


@gpu
@pytest.mark.parametrize("kernels", list(KERNELS))
def test_image_context_lora_and_inject_bit_identical(kernels):
    """Image-position LoRA / offsets / residual injection (vision reader) on top of the fused kernels: same hidden
    states and the same gradients for the input, the LoRA and the injected vectors."""
    from rwkvtune.models.rwkv7.image_context import ImageContext
    from rwkvtune.vision.reader.modules import ImageLoRA
    model = tiny_model("cuda").to(BF).train()
    model.requires_grad_(False)
    B, T, C = 2, 48, 128
    torch.manual_seed(1)
    lora = ImageLoRA(2, C, 4 * C, rank=8).cuda()
    with torch.no_grad():
        for n, p in lora.named_parameters():
            p.normal_(std=0.05)
    mask = torch.zeros(B, T, dtype=torch.bool, device="cuda")
    mask[:, 5:20] = True
    x = (torch.randn(B, T, C, device="cuda") * 0.5).to(BF)
    inject0 = torch.randn(B, T, C, device="cuda") * 0.1 * mask.unsqueeze(-1)

    def run(mix, relu2):
        with fused(mix, relu2):
            lora.zero_grad(set_to_none=True)
            xe = x.clone().requires_grad_()
            inj = inject0.clone().requires_grad_()
            ctx = ImageContext(mask=mask, lora=lora, inject={1: inj})
            h = model.forward_from_embeddings(xe, img=ctx, return_hidden=True)
            (h.float() * torch.linspace(-1, 1, C, device="cuda")).sum().backward()
            return [h.detach(), xe.grad, inj.grad] + [p.grad.clone() for p in lora.parameters()]

    ref, out = run(False, False), run(*KERNELS[kernels])
    assert all(torch.equal(a, b) for a, b in zip(ref, out))
