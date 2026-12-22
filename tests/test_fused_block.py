"""A block as one autograd node (operators/fused_block.py) against the module code: the output and every gradient, bit for
bit, with frozen weights, training weights, LoRA layers and image-position adapters; and what the node keeps in memory.

GPU tests (skipped without CUDA/ROCm). CPU tests: the switch leaves CPU models on the module code."""
import pytest
import torch

from rwkvtune.models.configuration import RWKVConfig
from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.models.rwkv7.model import RWKV7Block, RWKV7Model
from rwkvtune.models.rwkv7.operators import fused_block, fused_tmix, wkv_loader
from rwkvtune.peft.lora.layer import LoraLinear
from rwkvtune.vision.reader.modules import ImageLoRA

from test_image_context import adapter, positions
from test_vision_reader import C, L, tiny_rwkv

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA/ROCm GPU')
BF = torch.bfloat16


@pytest.fixture(autouse=True)
def restore(monkeypatch):
    calls = []
    for name in ('forward', 'backward'):
        f = getattr(fused_block._Block, name)
        monkeypatch.setattr(fused_block._Block, name, staticmethod(lambda *a, f=f, name=name: (calls.append(name), f(*a))[1]))
    yield calls
    RWKV7Block.fused_block = None


def test_switch_keeps_cpu_on_the_module_code():
    assert wkv_loader.extension_name('block') == 'rwkvtune_block'
    model, x = tiny_rwkv(), torch.randn(2, 32, C)
    ref = model.forward_from_embeddings(x)
    RWKV7Block.fused_block = True
    assert torch.equal(ref, model.forward_from_embeddings(x))


def add_lora(model, maps, rank=4, scaling=2.0, dropout=0.0):
    torch.manual_seed(7)
    for block in model.blocks:
        for name in maps:
            half, name = name.split('.')
            lora = LoraLinear(getattr(getattr(block, half), name), r=rank, lora_alpha=int(rank * scaling), lora_dropout=dropout)
            lora.lora_B.data.normal_(std=0.1)
            setattr(getattr(block, half), name, lora)
    return model


def run(model, x, fused, masks=None, loras=(None, None), ckpt=False, x_grad=True):
    RWKV7Block.fused_block = fused
    x = x.clone().requires_grad_(x_grad)
    for m in (model, *loras):
        if m is not None:
            m.zero_grad(set_to_none=True)
    img = None if masks is None else ImageContext(mask=masks[0], lora=loras[0], mask2=masks[1], lora2=loras[1])
    h = model.forward_from_embeddings(x, img=img, return_hidden=True, grad_ckpt=ckpt)
    (h.float() * torch.randn(h.shape, generator=torch.Generator().manual_seed(6)).to(h.device)).sum().backward()
    grads = {'x': x.grad} if x_grad else {}
    for k, m in enumerate((model, *loras)):
        if m is not None:
            grads.update({f'{k}.{n}': p.grad for n, p in m.named_parameters() if p.grad is not None})
    return h.detach(), {n: g.clone() for n, g in grads.items()}


ALL = ('att.receptance', 'att.key', 'att.value', 'att.output', 'ffn.key', 'ffn.value')
KINDS = {'frozen': {}, 'weights': {'train': ''}, 'some weights': {'train': ('x_k', 'w1', 'v2', 'value.weight', 'ln_x.bias', 'ln1.weight')},
         'both adapters': {'img': (4, 6)}, 'first adapter': {'img': (4, 0)}, 'second adapter': {'img': (0, 6)},
         'lora': {'lora': ALL}, 'lora on some maps': {'lora': ('att.value', 'ffn.key')},
         'lora and weights': {'lora': ALL[1:3], 'train': ('ln2.weight', 'g1', 'receptance.weight')}}


def setup(kind, B=3, T=32):
    k = KINDS[kind]
    model = tiny_rwkv()
    if 'lora' in k:
        add_lora(model, k['lora'])
    model.to(BF).cuda()
    for n, p in model.named_parameters():
        p.requires_grad_('lora_' in n or ('train' in k and n.endswith(k['train'])))
    masks, loras = None, (None, None)
    if 'img' in k:
        masks = tuple(m.cuda() for m in positions(B, T))
        loras = tuple(adapter(r, i, s).cuda() if r else None for i, (r, s) in enumerate(zip(k['img'], (1.0, 0.5))))
    x = (torch.randn(B, T, C, generator=torch.Generator().manual_seed(3)) * 0.5).to('cuda', BF)
    return model, x, masks, loras


def same(a, b):
    (h0, g0), (h1, g1) = a, b
    assert torch.equal(h0, h1) and g0.keys() == g1.keys() and len(g0)
    assert [n for n in g0 if not (g0[n].dtype == g1[n].dtype and torch.equal(g0[n], g1[n]))] == []


@gpu
@pytest.mark.parametrize('T', [32, 45])
@pytest.mark.parametrize('kind', list(KINDS))
def test_models_are_bit_identical(kind, T, restore):
    model, x, masks, loras = setup(kind, T=T)
    ref = run(model, x, False, masks, loras)
    assert not restore
    same(ref, run(model, x, True, masks, loras))
    assert restore == ['forward'] * L + ['backward'] * L
    same(ref, run(model, x, True, masks, loras, ckpt=True))
    if KINDS[kind]:   # an input that needs no gradient, as frozen embeddings
        same(run(model, x, False, masks, loras, x_grad=False), run(model, x, True, masks, loras, x_grad=False))


@gpu
@pytest.mark.parametrize('kind', ['weights', 'both adapters'])
def test_kept_states(kind, monkeypatch):
    model, x, masks, loras = setup(kind)
    ref = run(model, x, False, masks, loras)
    monkeypatch.setattr(fused_tmix, 'KEEP_STATES', True)
    for ckpt in (False, True):
        same(ref, run(model, x, True, masks, loras, ckpt=ckpt))


@gpu
def test_no_grad(restore):
    for kind in ('frozen', 'both adapters', 'lora'):
        model, x, masks, loras = setup(kind)
        img = lambda: None if masks is None else ImageContext(mask=masks[0], lora=loras[0], mask2=masks[1], lora2=loras[1])
        with torch.no_grad():
            RWKV7Block.fused_block = False
            ref = model.forward_from_embeddings(x, img=img())
            RWKV7Block.fused_block = True
            assert torch.equal(ref, model.forward_from_embeddings(x, img=img()))
    assert not restore   # no autograd node


@gpu
def test_what_it_does_not_compute_runs_the_module_code(restore):
    model, x, _, _ = setup('frozen')
    with torch.autocast('cuda', dtype=BF):
        run(model, x, True)
    seen = []
    hook = model.blocks[1].att.key.register_forward_hook(lambda *a: seen.append(1))
    run(model, x, True)
    assert seen and restore.count('forward') == L - 1   # that block only
    hook.remove()
    restore.clear()
    model, x, _, _ = setup('frozen')
    add_lora(model, ('att.key',), dropout=0.5).to(BF).cuda()
    model.train()
    run(model, x, True)
    assert not restore
    model.eval()
    run(model, x, True)
    assert restore.count('forward') == L


@gpu
def test_changed_weights_are_noticed():
    model, x, _, _ = setup('weights')
    RWKV7Block.fused_block = True
    h = model.forward_from_embeddings(x.requires_grad_(True), return_hidden=True)
    with torch.no_grad():
        model.blocks[1].att.key.weight.mul_(2)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        h.float().sum().backward()


@gpu
@pytest.mark.parametrize('kind', ['frozen', 'weights', 'both adapters', 'lora'])
def test_memory_kept_for_backward(kind):
    """Per block, in [B, T, C] tensors: x_mid, r, k, v, h (4) and the low-rank activations; its output is counted too, its
    input is the previous block's."""
    c, T = 512, 512
    model = RWKV7Model(RWKVConfig(n_layer=2, n_embd=c, vocab_size=64, head_size_a=64, dim_ffn=4 * c)).requires_grad_(kind == 'weights')
    if kind == 'lora':
        add_lora(model, ALL)
    model.to(BF).cuda()
    x, img = torch.randn(2, T, c, device='cuda').to(BF).requires_grad_(True), None
    if kind == 'both adapters':
        loras, at = [ImageLoRA(2, c, 4 * c, 4).cuda() for _ in range(2)], torch.arange(T, device='cuda').expand(2, T) % 4
        img = ImageContext(mask=at == 1, lora=loras[0], mask2=at == 2, lora2=loras[1])
    RWKV7Block.fused_block = True
    model.blocks[0](x, None, img)   # loads the kernels, casts the adapters
    y = x * 1
    before = torch.cuda.memory_allocated()
    h, _ = model.blocks[1](y, y, img)
    kept = (torch.cuda.memory_allocated() - before) / (2 * 2 * T * c)
    assert 9 < kept < 9.7, kept
    h.float().sum().backward()
