"""The training kernels as arranged for NVIDIA and for AMD (operators/cuda/wkv7_cuda.cu) against the plain ones of the same file, and the
kernels for sequences given as lists of rows against those for padded sequences: the outputs, the kept states and every
gradient, bit for bit, for each of the shapes a kernel is chosen by.

GPU tests (skipped without CUDA/ROCm). On ROCm the arranged and the plain kernels agree up to rounding (``same``)."""
import os

import pytest
import torch
import torch.nn.functional as F

from rwkvtune.models.rwkv7.operators import wkv_loader

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA/ROCm GPU')
BF, CHUNK = torch.bfloat16, 16


def same(a, b):
    """The same bits. On ROCm, whose compiler may take a step's sums in another order in another program, the same but for rounding."""
    if torch.version.hip is None:
        return torch.equal(a, b)
    a, b, allowed = a.float(), b.float(), 1e-3 if b.dtype == BF else 5e-5
    return ((a - b).pow(2).mean().sqrt() <= allowed * b.pow(2).mean().sqrt()).item()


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
                assert same(a, b), (name, B, H, T, keep, (a != b).sum().item())


def run_rows(ops, x, lengths, keep=True):
    """``run`` for the first lengths[b] steps of every sequence b as rows in a random order, longest sequence first; the results
    put back in place ([B, T, ...], zeros behind the lengths; the states [B, H, chunks, C, C])."""
    *x, dy = x
    B, T, H, N = dy.shape
    i32 = lambda t: torch.as_tensor(t, dtype=torch.int32, device='cuda')
    by_length = sorted(range(B), key=lambda b: -lengths[b])
    flat = torch.cat([torch.arange(lengths[b]) + b * T for b in by_length])        # in time order, sequence after sequence
    time = torch.randperm(len(flat), generator=torch.Generator().manual_seed(1))   # where each of them is
    start, chunk, listed = [0], [0], []
    for part in time.split([lengths[b] for b in by_length]):   # -1 fills up groups of four steps
        listed += part.tolist() + [-1] * (-len(part) % 4)
        start.append(len(listed))
        chunk.append(chunk[-1] + -(-len(part) // CHUNK))
    lists = (i32(listed), i32(start), i32(chunk[:-1]), max(lengths))
    order = torch.empty_like(flat)
    order[time] = flat
    order = order.cuda()
    pick = lambda t: t.flatten(0, 1)[order].contiguous()
    put = lambda t: t.new_zeros(B * T, H, N).index_copy_(0, order, t).view(B, T, H, N)
    x, dy = [pick(t) for t in x], pick(dy)
    y, none = torch.empty_like(dy), dy.new_empty(0, dtype=torch.float32)
    if not keep:
        ops.forward_rows(*x, y, none, none, *lists)
        return [put(y)]
    s, sa = dy.new_empty(chunk[-1] * H, N, N, dtype=torch.float32), torch.empty_like(dy, dtype=torch.float32)
    ops.forward_rows(*x, y, s, sa, *lists)
    grads = [torch.empty_like(t) for t in x]
    ops.backward_rows(*x, dy, s, sa, *grads, *lists)
    states = s.new_zeros(B, H, T // CHUNK, N, N)
    for i, b in enumerate(by_length):
        n = chunk[i + 1] - chunk[i]
        states[b, :, :n] = s[chunk[i] * H:chunk[i + 1] * H].view(H, n, N, N)
    return [put(y), states, put(sa), *[put(g) for g in grads]]


@pytest.mark.parametrize('plain', (False, True))
def test_rows_give_the_bits_of_padded_sequences(plain):
    ops = plain_kernels(64) if plain else wkv_loader.load_cuda_train_kernels(64)
    half = max(torch.cuda.get_device_properties(0).multi_processor_count // 2, 1)
    names = ('y', 's', 'sa', 'dw', 'dq', 'dk', 'dv', 'da', 'db')
    for H, lengths in ((5, [16]), (5, [1]), (half, [37, 48]), (half, [3, 128, 65, 127]), (half, [80, 79, 78, 77, 5]),
                       (half, [30, 32, 2, 17, 25, 9, 31, 16, 1, 32]), (32, [1021]), (32, [700, 20])):
        B, T = len(lengths), -(-max(lengths) // CHUNK) * CHUNK
        x = inputs(B, T, H, 64, seed=T)
        for b, n in enumerate(lengths):   # padding as time mix has it
            x[0][b, n:] = -20.0
            for t in x[1:]:
                t[b, n:] = 0
        real = (torch.arange(T)[None] < torch.tensor(lengths)[:, None]).cuda()[..., None, None]
        for keep in (True, False):
            for name, a, b in zip(names, run_rows(ops, x, lengths, keep), run(ops, x, keep)):
                if name == 's':   # chunks that begin behind a sequence's end are not kept
                    b = b * (torch.arange(T // CHUNK)[None] * CHUNK < torch.tensor(lengths)[:, None]).cuda()[:, None, :, None, None]
                else:
                    b = b * real
                assert torch.isfinite(b).all() and torch.equal(a, b), (name, H, lengths, keep, (a != b).sum().item())
