"""The frozen Qwen3.5 vision tower with its positions worked out on the host and one kernel for the rotary embedding
(vision/qwen_tower.py) against transformers' own forward, bit for bit."""
import copy

import pytest
import torch

pytest.importorskip('transformers.models.qwen3_5.modeling_qwen3_5')
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionAttention, Qwen3_5VisionModel, apply_rotary_pos_emb_vision

from rwkvtune.vision import qwen_tower
from rwkvtune.vision.qwen_tower import fuse_rotary, positions

BF = torch.bfloat16
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA/ROCm GPU')
GRIDS = [[1, 28, 30], [1, 2, 2], [1, 14, 46], [1, 28, 30], [1, 60, 34]]


def tower(device='cpu', dtype=torch.float32, heads=2):
    torch.manual_seed(0)
    cfg = Qwen3_5VisionConfig(depth=3, hidden_size=64 * heads, num_heads=heads, intermediate_size=96, out_hidden_size=40,
                              num_position_embeddings=256)
    return Qwen3_5VisionModel._from_config(cfg, torch_dtype=dtype).to(device).requires_grad_(False).eval()


def pixels(model, grid, seed=1):
    c = model.config
    n, size = sum(t * h * w for t, h, w in grid), c.in_channels * c.temporal_patch_size * c.patch_size ** 2
    p = next(model.parameters())
    return torch.randn(n, size, generator=torch.Generator().manual_seed(seed)).to(p.device, p.dtype)


@pytest.mark.parametrize('dtype', (torch.float32, BF))
def test_same_bits_on_the_host(dtype):
    model, grid = tower(dtype=dtype), torch.tensor(GRIDS)
    x = pixels(model, GRIDS)
    with torch.no_grad():
        ref = model(x, grid_thw=grid).pooler_output
        new = fuse_rotary(copy.deepcopy(model))
        assert all(isinstance(b.attn, Qwen3_5VisionAttention) and type(b.attn) is not Qwen3_5VisionAttention for b in new.blocks)
        assert new.state_dict().keys() == model.state_dict().keys()
        assert torch.equal(new(x, **positions(new, grid)).pooler_output, ref)


def test_a_library_without_the_helpers_gets_the_plain_grid(monkeypatch):
    model, grid = tower(), torch.tensor(GRIDS)
    monkeypatch.delattr('transformers.vision_utils.get_vision_position_ids')
    assert list(positions(model, grid)) == ['grid_thw']


def test_a_trained_tower_keeps_its_gradients():
    model, grid = tower(), torch.tensor(GRIDS[:2])
    x, grads = pixels(model, GRIDS[:2]), []
    for m in (copy.deepcopy(model), fuse_rotary(copy.deepcopy(model))):
        m.requires_grad_(True)
        m(x, **(positions(m, grid) if grads else {'grid_thw': grid})).pooler_output.square().sum().backward()
        grads.append([p.grad for p in m.parameters() if p.grad is not None])
    assert len(grads[0]) == len(grads[1]) > 20 and all(torch.equal(a, b) for a, b in zip(*grads))


@gpu
def test_positions_are_what_the_library_works_out_on_the_gpu():
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids
    model = tower('cuda', BF)
    sizes = [[1, h, w] for h in range(2, 86, 6) for w in range(2, 86, 6)] + [[1, h, 300 - h] for h in range(2, 300, 14)]
    grid = torch.tensor(sizes)
    new, side = positions(model, grid), model.num_grid_per_side
    indices, weights = get_vision_interpolation_indices_and_weights(
        grid.cuda(), side, mode=model.interpolation_mode, align_corners=model.interpolation_align_corners,
        spatial_merge_size=model.config.spatial_merge_size)
    ids = get_vision_position_ids(grid.cuda(), model.spatial_merge_size)
    for name, ref in (('interp_indices', indices), ('interp_weights', weights), ('position_ids', ids)):
        assert new[name].is_cuda and new[name].dtype == ref.dtype and torch.equal(new[name], ref), name
    assert not new['grid_thw'].is_cuda


@gpu
@pytest.mark.parametrize('autocast', (False, True))
def test_same_bits_on_the_gpu(autocast):
    model, grid = tower('cuda', BF, heads=6), torch.tensor(GRIDS)
    fused, calls = fuse_rotary(copy.deepcopy(model)), []
    kernel = qwen_tower._rotary_kernel()
    assert kernel is not None
    with torch.no_grad(), torch.autocast('cuda', BF, enabled=autocast):
        for grids in (GRIDS, GRIDS[:1]):   # several images, one image
            x, grid = pixels(model, grids), torch.tensor(grids)
            out = fused(x, **positions(fused, grid)).pooler_output
            assert torch.isfinite(out).all() and torch.equal(out, model(x, grid_thw=grid.cuda()).pooler_output)


@gpu
@pytest.mark.parametrize('size', (64, 24, 12, 6))   # a thread rotates 8, 4, 2 or 1 pairs
def test_rotary_kernel(size):
    N, G, rng = 700, 5, torch.Generator('cuda').manual_seed(0)
    n = lambda *shape: torch.randn(*shape, generator=rng, device='cuda')
    x = (n(N, G, size) * torch.exp(4 * n(N, G, size))).to(BF)
    special = torch.tensor([0., -0., 1e-40, -1e-40, 3e38, -3e38, float('inf'), float('-inf'), float('nan'), 1.17e-38], device='cuda')
    x[0] = special[torch.randint(len(special), (G, size), generator=rng, device='cuda')].to(BF)
    angle = 50 * n(N, size)
    cos, sin = angle.cos(), angle.sin()
    q, k = apply_rotary_pos_emb_vision(x[:, :2], x[:, 2:4], cos, sin)
    new = x.clone()
    qwen_tower._rotary_kernel()(new, cos, sin, 4)
    bits = lambda t: torch.where(t.isnan(), 0x7fc0, t.view(torch.int16).int())
    assert torch.equal(bits(new), bits(torch.cat([q, k, x[:, 4:]], 1)))   # the fifth vector stays as it is
    assert qwen_tower._rotary_kernel()(new[:0], cos[:0], sin[:0], 4) is None
