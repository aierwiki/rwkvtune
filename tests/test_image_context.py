"""ImageContext (models/rwkv7/image_context.py): the one-node adapted linear maps and the once-split adapters against
the composed form they replace, bit for bit: hidden states, and the gradients of the input, the state-channel vectors
and every adapter weight."""
import pytest
import torch
import torch.nn.functional as F

from rwkvtune.models.rwkv7.image_context import ImageContext, _Layers, _MaskedAdd
from rwkvtune.vision.reader.modules import ImageLoRA

from test_vision_reader import C, FFN, L, tiny_rwkv

GPU = torch.cuda.is_available()


class Composed(ImageContext):
    """The composed form: a select and a cast per weight and layer, the frozen map, the deltas, a masked add for the first
    adapter, gather and accumulating index_put for the second."""

    def project(self, name, layer, x, module, tap=False):
        y = self.linear(name, layer, x, module(x))
        return (y, x) if tap else y

    def offset(self, name, layer, pre):
        if self.mask is not None:
            pre = _MaskedAdd.apply(pre, self.lora.scale * getattr(self.lora, name)[layer].to(pre.dtype), self._m(0, pre.dtype),
                                   self.mask)
        if self.at is not None:
            d = self.lora2.scale * getattr(self.lora2, name)[layer].to(pre.dtype)
            pre = pre.index_put(self.at, d.expand(self.at[0].shape[0], -1), accumulate=True)
        return pre


def adapter(rank, seed, scale=1.0):
    torch.manual_seed(seed)
    lora = ImageLoRA(L, C, FFN, rank)
    with torch.no_grad():
        for p in lora.parameters():
            p.copy_(0.1 * torch.randn_like(p))
    lora.scale = scale
    return lora


def positions(B=3, T=32):
    m1, m2 = torch.zeros(B, T, dtype=torch.bool), torch.zeros(B, T, dtype=torch.bool)
    m1[0, 3:15], m2[0, 15:20] = True, True
    m1[1, 2:9], m2[1, 9:11], m1[1, 16:25], m2[1, 25:29] = True, True, True, True   # two images; row 2: text only
    return m1, m2


def run(cls, rwkv, x0, masks, loras, dtype, device='cpu', ckpt=False):
    x = x0.clone().to(device).requires_grad_(True)
    vec = torch.zeros_like(x0).normal_(generator=torch.Generator().manual_seed(5)).to(device).requires_grad_(True)
    for lora in loras:
        if lora is not None:
            lora.to(device).zero_grad(set_to_none=True)
    m1, m2 = (None if m is None else m.to(device) for m in masks)
    ctx = cls(mask=m1, lora=loras[0], inject={1: vec.to(dtype)}, mask2=m2, lora2=loras[1])
    h = rwkv.forward_from_embeddings(x.to(dtype), img=ctx, return_hidden=True, grad_ckpt=ckpt)
    weight = torch.randn(h.shape, generator=torch.Generator().manual_seed(6)).to(device)
    (h.float() * weight).sum().backward()
    grads = {'x': x.grad, 'vec': vec.grad}
    for k, lora in enumerate(loras):
        if lora is not None:
            grads.update({f'{k}.{n}': p.grad for n, p in lora.named_parameters()})
    return h.detach(), {n: None if g is None else g.clone() for n, g in grads.items()}


CASES = {'both': (1, 1), 'first': (1, 0), 'second': (0, 1), 'none': (0, 0)}


@pytest.mark.parametrize('device,dtype', [('cpu', torch.float32)] + [('cuda', torch.bfloat16)] * GPU)
@pytest.mark.parametrize('which', list(CASES))
@pytest.mark.parametrize('scale', [1.0, 0.5])
def test_model_is_bit_identical_to_the_composed_form(which, scale, device, dtype):
    rwkv = tiny_rwkv().to(dtype).to(device)
    m1, m2 = positions()
    x = torch.randn(3, 32, C, generator=torch.Generator().manual_seed(4))
    use = CASES[which]
    loras = [adapter(4, 1, scale) if use[0] else None, adapter(6, 2, scale) if use[1] else None]
    h0, g0 = run(Composed, rwkv, x, (m1, m2), loras, dtype, device)
    for ckpt in (False, True):
        h1, g1 = run(ImageContext, rwkv, x, (m1, m2), loras, dtype, device, ckpt)
        assert torch.equal(h0, h1)
        assert g0.keys() == g1.keys()
        for n, g in g0.items():
            assert (g is None and g1[n] is None) or (g.dtype == g1[n].dtype and torch.equal(g, g1[n])), n
    assert all(p.grad is None for p in rwkv.parameters())
    text = ~(m1 | m2)[2]
    assert which == 'none' or not torch.equal(h0[0], tiny_hidden(rwkv, x, dtype, device)[0])
    assert torch.equal(h0[2][text], tiny_hidden(rwkv, x, dtype, device, vec=True)[2][text])


def tiny_hidden(rwkv, x, dtype, device, vec=False):
    inject = {1: torch.zeros_like(x).normal_(generator=torch.Generator().manual_seed(5)).to(device).to(dtype)} if vec else None
    with torch.no_grad():
        return rwkv.forward_from_embeddings(x.to(device).to(dtype), img=ImageContext(inject=inject), return_hidden=True)


@pytest.mark.parametrize('which', ['both', 'first', 'second'])
def test_one_map_in_bf16_is_bit_identical_to_the_composed_form(which):
    """bf16 additions do not associate: x's gradient must add its consumers (the frozen map, the adapters, a later use of
    x) in autograd's order. The reference is autograd itself on the composed form."""
    m1, m2 = positions()
    use, w = CASES[which], torch.randn(C, C)
    x0, late = torch.randn(3, 32, C).bfloat16(), torch.randn(C, C).bfloat16()
    outs = []
    for cls in (Composed, ImageContext):
        loras = [adapter(4, 1) if use[0] else None, adapter(6, 2, 0.5) if use[1] else None]
        base = torch.nn.Linear(C, C, bias=False).requires_grad_(False)
        base.weight.data = w.bfloat16()
        x = x0.clone().requires_grad_(True)
        h = x * 1.5
        ctx = cls(mask=m1, lora=loras[0], mask2=m2, lora2=loras[1])
        y, h2 = ctx.project('v', 1, h, base, tap=True)
        y = y + (h2 @ late) * 0.3
        y = ctx.offset('w0', 2, ctx.project('k', 0, y, base))
        (y.float() * torch.randn(y.shape, generator=torch.Generator().manual_seed(9))).sum().backward()
        outs.append([y.detach(), x.grad] + [p.grad for lora in loras if lora is not None for p in lora.parameters()])
    assert len(outs[0]) == len(outs[1])
    for a, b in zip(*outs):
        assert (a is None and b is None) or (a.dtype == b.dtype and torch.equal(a, b))
    assert sum(g is not None and g.any().item() for g in outs[1][2:]) == 5 * sum(use)   # A and B of both maps, w0


def test_other_maps_and_adapters_are_composed():
    """A weight that trains, a bias, a wrapped module or an adapter known only by its ``delta``: same values, composed."""
    m1, m2 = positions()
    x = torch.randn(3, 32, C)
    ctx = ImageContext(mask=m1, lora=adapter(4, 1), mask2=m2, lora2=adapter(6, 2))
    base = torch.nn.Linear(C, C, bias=False).requires_grad_(False)
    y = ctx.project('k', 1, x, base)
    assert type(y.grad_fn).__name__ == '_AdaptedLinearBackward' and torch.equal(y, ctx.linear('k', 1, x, base(x)))
    base.requires_grad_(True)
    z, tapped = ctx.project('k', 1, x, base, tap=True)
    assert torch.equal(y, z) and tapped is x
    z.sum().backward()
    assert base.weight.grad is not None
    assert torch.equal(ctx.project('k', 1, x, torch.nn.Sequential(base)), y)
    biased = torch.nn.Linear(C, C)
    assert torch.equal(ctx.project('k', 1, x, biased), ctx.linear('k', 1, x, biased(x)))

    class Only(torch.nn.Module):   # the least an adapter has to offer
        scale = 1.0

        def __init__(self):
            super().__init__()
            self.w0, self.a0 = torch.randn(L, C), torch.randn(L, C)

        def delta(self, name, i, x):
            return x * (i + 2)
    base.requires_grad_(False)
    only = ImageContext(mask=m1, lora=Only())
    assert torch.equal(only.project('k', 1, x, base), torch.where(m1[..., None], base(x) + x * 3, base(x)))
    assert torch.equal(only.offset('w0', 1, x), torch.where(m1[..., None], x + only.lora.w0[1], x))


def test_only_the_tapped_input_is_used():
    m1, m2 = positions()
    x = torch.randn(3, 32, C, requires_grad=True)
    lora = adapter(4, 1)
    _, tapped = ImageContext(mask=m1, lora=lora).project('v', 1, x, torch.nn.Linear(C, C, bias=False).requires_grad_(False), tap=True)
    (tapped * 2).sum().backward()
    assert torch.equal(x.grad, torch.full_like(x, 2)) and lora.A_v.grad is None


def test_the_backward_builds_each_stack_once():
    """The gradients of the L layers' slices come out of one stack per parameter: with a select per layer every layer
    filled and added a zero tensor of the whole [n_layer, ...] stack."""
    from torch.utils._python_dispatch import TorchDispatchMode
    m1, m2 = positions()
    loras = [adapter(4, 1), adapter(6, 2)]
    stacks = {tuple(p.shape) for lora in loras for n, p in lora.named_parameters()}
    seen = []

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and tuple(out.shape) in stacks and not func.is_view:
                seen.append(func.overloadpacket.__name__)
            return out

    rwkv = tiny_rwkv()
    x = torch.randn(3, 32, C, requires_grad=True)
    h = rwkv.forward_from_embeddings(x, img=ImageContext(mask=m1, lora=loras[0], mask2=m2, lora2=loras[1]), return_hidden=True)
    with Watch():
        h.sum().backward()
    n = sum(len(list(lora.parameters())) for lora in loras)
    assert seen.count('stack') == n and not {'zeros', 'new_zeros', 'add', 'add_', 'fill_'} & set(seen), sorted(set(seen))


def test_slices_of_a_stage():
    lora = adapter(4, 1)
    whole = _Layers(lora)
    lora.lo = 5   # the layers [5, 5 + L) of a larger model
    part = _Layers(lora)
    for layer in range(L):
        for dtype in (torch.float32, torch.bfloat16):
            assert torch.equal(part('w0', 5 + layer, dtype), whole('w0', layer, dtype))
            assert torch.equal(whole('w0', layer, dtype), lora.w0[layer].to(dtype))
