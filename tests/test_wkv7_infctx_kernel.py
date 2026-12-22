"""The CUDA kernel of infinite-context training against the PyTorch recurrence it stands for: the outputs, the state it
hands to the next chunk, and every gradient, the one of the state it was given included. (GPU; no test ran this kernel.)

Before 2026-12-23 it was not built where the compiler is CUDA 13 (see ``wkv_loader._infctx_cuda_cflags``): training went on
with the PyTorch recurrence, which this test would have shown as a kernel that does not load."""
import pytest
import torch
import torch.nn.functional as F

from rwkvtune.models.rwkv7.operators import wkv_infctx, wkv_loader

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA/ROCm GPU')


def inputs(B, T, H, C, dtype, seed=0):
    """What time mix feeds the recurrence (w, q, k, v, -kk, kk * a), a state from an earlier chunk, and gradients of the
    output and of the state that goes on."""
    rng = torch.Generator('cuda').manual_seed(seed)
    n = lambda *shape: torch.randn(*(shape or (B, T, H, C)), generator=rng, device='cuda')   # noqa: E731
    kk, a = F.normalize(n(), dim=-1), torch.sigmoid(2 * n())
    x = [-F.softplus(3 - 3 * n()) - 0.5, n(), kk * (0.3 + a), n(), -kk, kk * a]
    return [t.to(dtype) for t in x], 0.3 * n(B, H, C, C), 0.1 * n().to(dtype), 0.1 * n(B, H, C, C)


def run(x, state, dy, dstate):
    x, state = [t.clone().requires_grad_(True) for t in x], state.clone().requires_grad_(True)
    y, new_state = wkv_infctx.rwkv7_wkv_infctx(*x, state)
    grads = torch.autograd.grad([y, new_state], x + [state], [dy.to(y.dtype), dstate])
    return [t.detach() for t in (y, new_state, *grads)]


@pytest.mark.parametrize('dtype, tolerance', [(torch.float32, 2e-4), (torch.bfloat16, 3e-2)])
def test_the_kernel_is_the_pytorch_recurrence(monkeypatch, dtype, tolerance):
    assert wkv_loader.load_cuda_operator_infctx() is not None   # it is built and loaded on this machine
    names = ('y', 'state', 'dw', 'dq', 'dk', 'dv', 'da', 'db', 'dstate')
    for B, T, H, C in ((1, 16, 2, 64), (2, 40, 3, 64), (3, 7, 1, 32)):
        case = inputs(B, T, H, C, dtype, seed=T)
        kernel = run(*case)
        with monkeypatch.context() as m:
            m.setattr(wkv_infctx, 'load_cuda_operator_infctx', lambda: None)
            reference = run(*[[u.float() for u in t] if isinstance(t, list) else t.float() for t in case])
        for name, got, want in zip(names, kernel, reference):
            assert got.shape == want.shape, name
            error = float((got.float() - want).abs().max() / want.abs().max().clamp_min(1e-6))
            assert error < tolerance, (name, (B, T, H, C), error)
