"""The stateful kernel as arranged for NVIDIA and for AMD (operators/cuda/wkv7s.cu) against the plain one of the same file: the outputs and
the state left behind, bit for bit, for each of the shapes a kernel is chosen by.

GPU tests (skipped without CUDA/ROCm). On ROCm the arranged and the plain kernel agree up to rounding (``same``)."""
import os

import pytest
import torch
import torch.nn.functional as F

from rwkvtune.models.rwkv7.operators import wkv_loader

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA/ROCm GPU')
BF = torch.bfloat16


def same(a, b):
    """The same bits. On ROCm, whose compiler may take a step's sums in another order in another program, the same but for rounding."""
    if torch.version.hip is None:
        return torch.equal(a, b)
    a, b, allowed = a.float(), b.float(), 1e-3 if b.dtype == BF else 5e-5
    return ((a - b).pow(2).mean().sqrt() <= allowed * b.pow(2).mean().sqrt()).item()


def plain_kernel(head_size):
    name = f'rwkvtune_wkv7s_plain_h{head_size}'
    folder, ns = os.path.join(os.path.dirname(wkv_loader.__file__), 'cuda'), wkv_loader._namespace_define(name)
    wkv_loader._load_extension(name, [os.path.join(folder, f) for f in ('wkv7s_op.cpp', 'wkv7s.cu')], extra_cflags=[ns],
                               extra_cuda_cflags=wkv_loader._kernel_cflags([f'-D_N_={head_size}', '-DWKV7S_PLAIN', ns]))
    return getattr(torch.ops, name).forward_bf16


def kernel(head_size):
    wkv_loader.load_cuda_operator_inference(head_size)
    return getattr(torch.ops, f'rwkvtune_wkv7s_h{head_size}').forward_bf16


def inputs(B, T, H, N, seed=0):
    """What time mix feeds the recurrence (r, w, k, v, -kk, kk * a) and a state."""
    rng = torch.Generator('cuda').manual_seed(seed)
    n = lambda *shape: torch.randn(*shape, generator=rng, device='cuda')
    kk, a = F.normalize(n(B, T, H, N), dim=-1), torch.sigmoid(2 * n(B, T, H, N))
    x = [2 * n(B, T, H, N), -F.softplus(3 - 3 * n(B, T, H, N)) - 0.5, kk * (0.3 + a), 2 * n(B, T, H, N), -kk, kk * a]
    return [t.to(BF).reshape(B, T, H * N) for t in x], 0.5 * n(B, H, N, N)


def run(op, x, state):
    B, T, C = x[0].shape
    y = torch.full((B, T + 1, C), 7.0, dtype=BF, device='cuda')   # one step more: nothing is written past the end
    if B == 1:
        op(B, T, C, state.shape[1], state, *x, y)
    else:
        y = torch.full_like(x[0], 7.0)
        op(B, T, C, state.shape[1], state, *x, y)
    return y, state


@pytest.mark.parametrize('head_size', (64, 32))
def test_same_bits_as_the_plain_kernel(head_size):
    new, plain = kernel(head_size), plain_kernel(head_size)
    half = max(torch.cuda.get_device_properties(0).multi_processor_count // 2, 1)
    # heads per SM: below 1, 1.5, 2.5, 6; one step, less and more than a group of four, long
    for B, H in ((1, 5), (3, half), (5, half), (12, half)):
        for T in (1, 2, 3, 4, 5, 8, 11, 130):
            x, state = inputs(B, T, H, head_size, seed=T)
            for name, a, b in zip(('y', 'state'), run(new, x, state.clone()), run(plain, x, state.clone())):
                assert torch.isfinite(b).all(), (name, B, H, T)
                assert same(a, b), (name, B, H, T, (a != b).sum().item())


def test_a_chunk_after_another_is_one_pass():
    op = wkv_loader.load_cuda_operator_inference(64)
    x, state = inputs(2, 70, 32, 64)
    y, end = op(*x, state=state, return_state=True)
    parts, s = [], state
    for a, b in ((0, 1), (1, 33), (33, 40), (40, 70)):
        out, s = op(*[t[:, a:b] for t in x], state=s, return_state=True)
        parts.append(out)
    assert torch.equal(torch.cat(parts, 1), y) and torch.equal(s, end)


def test_a_state_anywhere_in_memory():
    new = kernel(64)
    x, state = inputs(1, 6, 32, 64)
    expected = run(new, x, state.clone())
    shifted = torch.zeros(state.numel() + 1, device='cuda')[1:].view_as(state).copy_(state)   # not on a 16-byte boundary: the plain kernel
    for a, b in zip(run(new, x, shifted), expected):
        assert same(a, b)
