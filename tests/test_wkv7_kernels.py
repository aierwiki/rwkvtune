"""The training kernels as arranged for NVIDIA (operators/cuda/wkv7_cuda.cu) against the plain ones of the same file: the
outputs, the kept states and every gradient, bit for bit, for each of the shapes a kernel is chosen by.

GPU tests (skipped without CUDA/ROCm; on ROCm both builds are the plain kernels)."""
import os

import pytest
import torch
import torch.nn.functional as F

from rwkvtune.models.rwkv7.operators import wkv_loader

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA/ROCm GPU')
BF, CHUNK = torch.bfloat16, 16


def plain_kernels(head_size):
    name = f'rwkvtune_wkv7_plain_h{head_size}'
    folder, ns = os.path.join(os.path.dirname(wkv_loader.__file__), 'cuda'), wkv_loader._namespace_define(name)
    wkv_loader._load_extension(name, [os.path.join(folder, f) for f in ('wkv7_cuda.cu', 'wkv7_op.cpp')], extra_cflags=[ns],
                               extra_cuda_cflags=wkv_loader._kernel_cflags([f'-D_C_={head_size}', f'-D_CHUNK_LEN_={CHUNK}', '-DWKV7_PLAIN', ns]))
    return getattr(torch.ops, name)


def inputs(B, T, H, N, seed=0):
    """What time mix feeds the recurrence (w, q, k, v, -kk, kk * a, and a gradient of y), with a padded tail in the first row."""
    rng = torch.Generator('cuda').manual_seed(seed)
    n = lambda: torch.randn(B, T, H, N, generator=rng, device='cuda')
    kk, a = F.normalize(n(), dim=-1), torch.sigmoid(2 * n())
    x = [-F.softplus(3 - 3 * n()) - 0.5, 2 * n(), kk * (0.3 + a), 2 * n(), -kk, kk * a, 0.02 * n()]
    x[0][0, -5:] = -20.0
    for t in x[1:]:
        t[0, -5:] = 0
    return [t.to(BF) for t in x]


def run(ops, x, keep=True):
    *x, dy = x
    B, T, H, N = dy.shape
    y = torch.empty_like(dy)
    if not keep:
        ops.forward(*x, y, x[0].new_empty(0, dtype=torch.float32), x[0].new_empty(0, dtype=torch.float32))
        return [y]
    s, sa = dy.new_empty(B, H, T // CHUNK, N, N, dtype=torch.float32), dy.new_empty(B, T, H, N, dtype=torch.float32)
    ops.forward(*x, y, s, sa)
    grads = [torch.empty_like(t) for t in x]
    ops.backward(*x, dy, s, sa, *grads)
    return [y, s, sa, *grads]


@pytest.mark.parametrize('head_size', (64, 32))
def test_same_bits_as_the_plain_kernels(head_size):
    new, plain = wkv_loader.load_cuda_train_kernels(head_size), plain_kernels(head_size)
    half = max(torch.cuda.get_device_properties(0).multi_processor_count // 2, 1)
    names = ('y', 's', 'sa', 'dw', 'dq', 'dk', 'dv', 'da', 'db')
    # heads per SM: 1, 1.5, 2.5, 6; one chunk, an odd number of chunks, many
    for B, H, T in ((1, 5, CHUNK), (2, half, 3 * CHUNK), (3, half, 8 * CHUNK), (5, half, 5 * CHUNK), (12, half, 2 * CHUNK), (1, 32, 64 * CHUNK)):
        x = inputs(B, T, H, head_size, seed=T)
        for keep in (True, False):
            for name, a, b in zip(names, run(new, x, keep), run(plain, x, keep)):
                assert torch.isfinite(b).all(), (name, B, H, T)
                assert torch.equal(a, b), (name, B, H, T, keep, (a != b).sum().item())
