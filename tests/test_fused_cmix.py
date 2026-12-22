"""Fused channel mix (operators/fused_cmix.py) against the eager code of RWKV7ChannelMix.forward, bit for bit: the token
shift, the squared ReLU inside the value projection's node (plain and with image-position adapters), whole models.

The nodes run on the CPU too (except the token-shift kernel), so all but the kernels is tested without a GPU."""
import pytest
import torch

from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.models.rwkv7.model import RWKV7ChannelMix, RWKV7TimeMix
from rwkvtune.models.rwkv7.operators.fused_cmix import SquaredRelu, squared_relu_linear, token_shift

from test_fused_tmix import run
from test_image_context import adapter, positions
from test_vision_reader import C, FFN, tiny_rwkv

cuda = torch.cuda.is_available()
gpu = pytest.mark.skipif(not cuda, reason='needs a CUDA/ROCm GPU')
devices = pytest.mark.parametrize('device', ['cpu'] + ['cuda'] * cuda)
BF = torch.bfloat16


@pytest.fixture(autouse=True)
def restore():
    yield
    RWKV7TimeMix.fused_tmix = RWKV7ChannelMix.fused_cmix = None


def same(a, b):
    return (a is None and b is None) or (a.dtype == b.dtype and torch.equal(a, b))


def test_switch_keeps_cpu_on_eager_path():
    model, x = tiny_rwkv(), torch.randn(2, 32, C)
    ref = model.forward_from_embeddings(x)
    RWKV7ChannelMix.fused_cmix = True
    assert torch.equal(ref, model.forward_from_embeddings(x))


@devices
@pytest.mark.parametrize('trains', [(True, True), (True, False), (False, True)])
def test_squared_relu_and_value_projection(trains, device):
    rng = torch.Generator().manual_seed(1)
    h0, w0, d = (torch.randn(*s, generator=rng).to(device, BF) for s in ((3, 32, FFN), (C, FFN), (3, 32, C)))
    h0[0, :4] = 0
    out = []
    for form in ('eager', 'fused'):
        h, m = h0.clone().requires_grad_(trains[0]), torch.nn.Linear(FFN, C, bias=False, device=device, dtype=BF)
        m.weight.data.copy_(w0)
        m.weight.requires_grad_(trains[1])
        y = m(torch.relu(h * 1) ** 2) if form == 'eager' else squared_relu_linear(h * 1, m)
        y.backward(d)
        out.append((y.detach(), h.grad, m.weight.grad))
    assert all(same(a, b) for a, b in zip(*out))
    assert [g is not None for g in out[0][1:]] == list(trains)
    biased = torch.nn.Linear(FFN, C, device=device, dtype=BF)   # anything but a plain linear map is called as it is
    assert torch.equal(squared_relu_linear(h0, biased), biased(torch.relu(h0) ** 2))


def gathered_in_hooks(module):
    """``module`` as DeepSpeed's ZeRO stage 3 leaves it: its weight is there only while the module is being called."""
    w = module.weight.data
    empty = lambda *_: setattr(module.weight, 'data', w.new_empty(0))
    module.register_forward_pre_hook(lambda *_: setattr(module.weight, 'data', w))
    module.register_forward_hook(empty)
    empty()
    return module


def test_a_module_with_hooks_is_called():
    """2026-12-22: with ZeRO stage 3 the fused channel mix read the empty weight of a module it had not called."""
    maps = [torch.nn.Linear(FFN, C, bias=False), torch.nn.Linear(C, FFN, bias=False)]
    h, x = torch.randn(3, 32, FFN), torch.randn(3, 32, C)
    ctx = ImageContext(mask=positions()[0], lora=adapter(4, 1))
    run_all = lambda value, key: [squared_relu_linear(h, value), ctx.project('fv', 0, h, value, act=SquaredRelu), ctx.project('fk', 0, x, key)]
    with torch.no_grad():
        want = run_all(*maps)
        assert all(same(a, b) for a, b in zip(run_all(*map(gathered_in_hooks, maps)), want))


@devices
@pytest.mark.parametrize('which', [(True, True), (True, False), (False, True)])
def test_adapter_node_with_squared_relu(which, device):
    m1, m2 = (m.to(device) for m in positions())
    rng = torch.Generator().manual_seed(2)
    h0, d = torch.randn(3, 32, FFN, generator=rng).to(device, BF), torch.randn(3, 32, C, generator=rng).to(device, BF)
    value = torch.nn.Linear(FFN, C, bias=False, device=device, dtype=BF).requires_grad_(False)
    out = []
    for form in ('composed', 'node'):
        loras = [adapter(4, 1).to(device) if which[0] else None, adapter(6, 2, 0.5).to(device) if which[1] else None]
        h, ctx = h0.clone().requires_grad_(True), ImageContext(mask=m1, lora=loras[0], mask2=m2, lora2=loras[1])
        if form == 'composed':
            k = torch.relu(h * 1) ** 2
            y = ctx.linear('fv', 1, k, value(k))
        else:
            y = ctx.project('fv', 1, h * 1, value, act=SquaredRelu)
            assert type(y.grad_fn).__name__ == '_AdaptedLinearBackward'
        y.backward(d)
        out.append([y.detach(), h.grad] + [p.grad for m in loras if m is not None for p in m.parameters()])
    assert len(out[0]) == len(out[1]) and all(same(a, b) for a, b in zip(*out))
    assert sum(g is not None and bool(g.any()) for g in out[1][2:]) == 2 * sum(which)


@gpu
@pytest.mark.parametrize('B,T,c', [(2, 48, 128), (3, 1, 256), (1, 37, 2048), (2, 1040, 100), (2, 5, 33)])
def test_token_shift(B, T, c):
    rng = torch.Generator().manual_seed(T)
    x0, p0, d = 3 * torch.randn(B, T, c, generator=rng), torch.rand(1, 1, c, generator=rng), torch.randn(B, T, c, generator=rng)
    x0[:, ::7] *= 1e-30
    x0[:, 3::11] *= 1e4
    x0[:, 1::5] = 0
    d[:, ::9] = -0.0
    for trains in ((True, True), (True, False), (False, True)):
        out = []
        for form in ('eager', 'fused'):
            x, p = x0.to('cuda', BF).requires_grad_(trains[0]), p0.to('cuda', BF).requires_grad_(trains[1])
            z = x * 1
            k = z + (torch.nn.functional.pad(z, (0, 0, 1, -1)) - z) * p if form == 'eager' else token_shift(z, p)
            k.backward(d.to('cuda', BF))
            out.append((k.detach(), x.grad, p.grad))
        assert all(same(a, b) for a, b in zip(*out)), trains


@gpu
@pytest.mark.parametrize('tmix', [False, True])
@pytest.mark.parametrize('ckpt', [False, True])
@pytest.mark.parametrize('kind', ['frozen', 'all weights', 'adapters'])
def test_models_are_bit_identical(kind, ckpt, tmix):
    model = tiny_rwkv().to(BF).cuda().requires_grad_(kind == 'all weights')
    masks, loras = None, (None, None)
    if kind == 'adapters':
        masks = tuple(m.cuda() for m in positions())
        loras = adapter(4, 1).cuda(), adapter(6, 2, 0.5).cuda()
    x = (torch.randn(3, 32, C, generator=torch.Generator().manual_seed(3)) * 0.5).to('cuda', BF)
    RWKV7ChannelMix.fused_cmix = False
    h0, g0 = run(model, x, False, masks, loras, ckpt)
    RWKV7ChannelMix.fused_cmix = True
    h1, g1 = run(model, x, tmix, masks, loras, ckpt)
    assert torch.equal(h0, h1) and g0.keys() == g1.keys()
    assert [n for n in g0 if not torch.equal(g0[n], g1[n])] == []


@gpu
def test_memory_kept_for_backward():
    """A value map that trains: h alone is kept, not relu(h) and its square; the shift keeps x once, not two tensors."""
    model = tiny_rwkv().to(BF).cuda().requires_grad_(True)
    ffn, unit = model.blocks[1].ffn, 2 * 4096 * C
    x = torch.randn(4, 1024, C, device='cuda').to(BF).requires_grad_(True)
    used = {}
    for on in (False, True):
        RWKV7ChannelMix.fused_cmix = on
        z = x * 1
        before = torch.cuda.memory_allocated()
        y = ffn(z)
        used[on] = (torch.cuda.memory_allocated() - before) / unit
        y.sum().backward()
    ratio = FFN / C
    assert used[True] < ratio + 2.2 and used[False] > 2 * ratio + 2.8, used
