"""Fused time mix (operators/fused_tmix.py) against the eager code of RWKV7TimeMix.forward: the output and every gradient,
bit for bit: on random and extreme inputs, in whole models (frozen, fully trained, with image-position adapters, with
recomputed blocks), and what the node keeps in memory.

GPU tests (skipped without CUDA/ROCm). CPU tests: the switch leaves CPU models on the eager path."""
import pytest
import torch
import torch.nn.functional as F

from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.models.rwkv7.model import RWKV7TimeMix
from rwkvtune.models.rwkv7.operators import fused_tmix, wkv_loader

from test_image_context import adapter, positions
from test_vision_reader import C, L, tiny_rwkv

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA/ROCm GPU')
BF, N = torch.bfloat16, 64


@pytest.fixture(autouse=True)
def restore():
    yield
    RWKV7TimeMix.fused_tmix = None


def test_switch_keeps_cpu_on_eager_path():
    assert wkv_loader.extension_name('tmix_core') == 'rwkvtune_tmix_core'
    model, x = tiny_rwkv(), torch.randn(2, 32, C)
    ref = model.forward_from_embeddings(x)
    RWKV7TimeMix.fused_tmix = True
    assert torch.equal(ref, model.forward_from_embeddings(x))


# ---------------------------------------------------------------- the node alone
def eager(r, k, v, w_pre, a_pre, v_gate, g, v_first, k_k, k_a, r_k, weight, bias):
    """RWKV7TimeMix.forward between its linear maps, op for op."""
    from rwkvtune.models.rwkv7.operators import rwkv7_wkv
    B, T, c = r.shape
    H = c // N
    w = -F.softplus(-w_pre) - 0.5
    if v_gate is not None:
        v = v + (v_first - v) * torch.sigmoid(v_gate)
    a = torch.sigmoid(a_pre)
    kk = k * k_k
    kk = F.normalize(kk.view(B, T, H, -1), dim=-1, p=2.0).view(B, T, c)
    k = k * (1 + (a - 1) * k_a)
    x = rwkv7_wkv(r, w, k, v, -kk, kk * a, N)
    x = F.group_norm(x.reshape(B * T, c), H, weight, bias, 64e-5).view(B, T, c)
    x = x + ((r.view(B, T, H, -1) * k.view(B, T, H, -1) * r_k).sum(dim=-1, keepdim=True) * v.view(B, T, H, -1)).view(B, T, c)
    return x * g


NAMES = ('r', 'k', 'v', 'w_pre', 'a_pre', 'v_gate', 'g', 'v_first', 'k_k', 'k_a', 'r_k', 'weight', 'bias')


def inputs(B, T, c, gate, seed=0, scale=1.0):
    rng = torch.Generator().manual_seed(seed)
    n = lambda *s: torch.randn(*s, generator=rng)
    t = {'r': 2 * n(B, T, c), 'k': 2 * n(B, T, c), 'v': 2 * n(B, T, c), 'w_pre': 3 * n(B, T, c) - 2, 'a_pre': 2 * n(B, T, c),
         'v_gate': 2 * n(B, T, c), 'g': n(B, T, c), 'v_first': 2 * n(B, T, c), 'k_k': 0.7 + 0.2 * n(1, 1, c),
         'k_a': 1 + 0.2 * n(1, 1, c), 'r_k': 0.2 * n(c // N, N), 'weight': 1 + 0.3 * n(c), 'bias': 0.2 * n(c)}
    if not gate:
        t['v_gate'] = t['v_first'] = None
    t = {k: None if v is None else (v * scale if k in ('r', 'k', 'v') else v) for k, v in t.items()}
    return t, n(B, T, c)


def compare(t, d, grads=NAMES, keep=False, order_v=False):
    """Outputs and gradients of both forms; order_v: v also has a later consumer, as in the first layer."""
    out = []
    for form in ('eager', 'fused'):
        x = {n: None if a is None else a.to('cuda', BF).requires_grad_(n in grads) for n, a in t.items()}
        y = {n: None if a is None else a * 1 for n, a in x.items()}   # non-leaf inputs, as in the model
        if form == 'eager':
            z = eager(**y)
        else:
            norm = torch.nn.GroupNorm(y['r'].shape[-1] // N, y['r'].shape[-1], eps=64e-5)
            del norm.weight, norm.bias
            norm.weight, norm.bias = y['weight'], y['bias']
            z = fused_tmix.time_mix_core(*(y[n] for n in NAMES[:-2]), norm, keep=keep)
        loss = [z] + ([y['v'] * 0.37] if order_v else [])
        torch.autograd.backward(loss, [d.to('cuda', BF)] * len(loss))
        out.append((z.detach(), {n: a.grad for n, a in x.items() if a is not None and n in grads}))
    (a, ga), (b, gb) = out
    bad = [n for n in ga if not torch.equal(ga[n], gb[n])]
    assert torch.equal(a, b) and not bad, (torch.equal(a, b), bad)
    assert all(torch.isfinite(v).all() and v.abs().sum() > 0 for v in ga.values())
    return a, ga


@gpu
@pytest.mark.parametrize('keep', [False, True])
@pytest.mark.parametrize('gate', [True, False])
@pytest.mark.parametrize('B,T,c', [(2, 48, 128), (3, 37, 320), (1, 16, 2048), (2, 1040, 256)])
def test_random_inputs(B, T, c, gate, keep):
    compare(*inputs(B, T, c, gate, seed=T), keep=keep, order_v=not gate)


@gpu
@pytest.mark.parametrize('gate', [True, False])
def test_extreme_inputs(gate):
    """Zero heads (norm 0, clamped), saturated sigmoids, softplus beyond its threshold, tiny and large values."""
    t, d = inputs(2, 64, 256, gate, seed=9)
    t['k'][:, :8, :64] = 0
    t['k'][:, 8:12] *= 1e-20
    t['w_pre'][:, 16:24] = -30 + t['w_pre'][:, 16:24]
    t['w_pre'][:, 24:28] = 30
    t['a_pre'][:, 28:32] *= 40
    if gate:
        t['v_gate'][:, 32:36] *= 40
    t['r'][:, 36:40] *= 1e-6
    t['v'][:, 40:44] *= 100
    compare(t, d)


@gpu
def test_only_the_gradients_asked_for():
    t, d = inputs(2, 32, 128, True)
    for grads in (('r',), ('v_first',), ('w_pre', 'a_pre'), NAMES[:8], ('k_k', 'k_a', 'r_k'), ('weight',), ('bias', 'g')):
        compare(t, d, grads)


# ---------------------------------------------------------------- whole models
def run(model, x0, fused, masks=None, loras=(None, None), ckpt=False):
    RWKV7TimeMix.fused_tmix = fused
    x = x0.clone().requires_grad_(True)
    for m in (model, *loras):
        if m is not None:
            m.zero_grad(set_to_none=True)
    img = None if masks is None else ImageContext(mask=masks[0], lora=loras[0], mask2=masks[1], lora2=loras[1])
    h = model.forward_from_embeddings(x, img=img, return_hidden=True, grad_ckpt=ckpt)
    (h.float() * torch.randn(h.shape, generator=torch.Generator().manual_seed(6)).to(h.device)).sum().backward()
    grads = {'x': x.grad}
    for k, m in enumerate((model, *loras)):
        if m is not None:
            grads.update({f'{k}.{n}': p.grad for n, p in m.named_parameters() if p.grad is not None})
    return h.detach(), {n: g.clone() for n, g in grads.items()}


@gpu
@pytest.mark.parametrize('ckpt', [False, True])
@pytest.mark.parametrize('kind', ['frozen', 'all weights', 'adapters'])
def test_models_are_bit_identical(kind, ckpt):
    model = tiny_rwkv().to(BF).cuda().requires_grad_(kind == 'all weights')
    masks, loras = None, (None, None)
    if kind == 'adapters':
        masks = tuple(m.cuda() for m in positions())
        loras = adapter(4, 1).cuda(), adapter(6, 2, 0.5).cuda()
    x = (torch.randn(3, 32, C, generator=torch.Generator().manual_seed(3)) * 0.5).to('cuda', BF)
    h0, g0 = run(model, x, False, masks, loras, ckpt)
    h1, g1 = run(model, x, True, masks, loras, ckpt)
    assert torch.equal(h0, h1) and g0.keys() == g1.keys()
    assert len(g0) == {'frozen': 1, 'all weights': 1 + sum(1 for n, _ in model.named_parameters() if n.startswith('blocks')),
                       'adapters': 1 + 2 * len(list(loras[0].parameters() if loras[0] is not None else ()))}[kind]
    assert [n for n in g0 if not torch.equal(g0[n], g1[n])] == []


@gpu
def test_no_grad_and_autocast():
    model = tiny_rwkv().to(BF).cuda()
    x = torch.randn(2, 48, C, device='cuda').to(BF)
    with torch.no_grad():
        RWKV7TimeMix.fused_tmix = False
        ref = model.forward_from_embeddings(x)
        with torch.autocast('cuda', dtype=BF):
            ref_autocast = model.forward_from_embeddings(x)
        RWKV7TimeMix.fused_tmix = True
        assert torch.equal(ref, model.forward_from_embeddings(x))
        with torch.autocast('cuda', dtype=BF):   # parts of the eager code run in fp32 there: not fused
            assert torch.equal(ref_autocast, model.forward_from_embeddings(x))


@gpu
def test_memory_kept_for_backward():
    """Per layer and token: the seven inputs of the node instead of ~27 C-vectors of bf16."""
    t, d = inputs(2, 1024, 1024, True)
    unit = 2 * 2 * 1024 * 1024

    def kept(form, **kw):
        x = {n: a.to('cuda', BF).requires_grad_(True) for n, a in t.items()}
        y = {n: a * 1 for n, a in x.items()}
        norm = torch.nn.GroupNorm(16, 1024, eps=64e-5)
        del norm.weight, norm.bias
        norm.weight, norm.bias = y['weight'], y['bias']
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        z = eager(**y) if form == 'eager' else fused_tmix.time_mix_core(*(y[n] for n in NAMES[:-2]), norm, **kw)
        used = (torch.cuda.memory_allocated() - before) / unit
        z.backward(d.to('cuda', BF))
        return used
    small, large, old = kept('fused', keep=False), kept('fused', keep=True), kept('eager')
    assert small < 1.2 and large < 13.5 and old > 20, (small, large, old)   # its output included; the inputs not counted
