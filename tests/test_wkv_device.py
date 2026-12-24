"""The device of the tensors selects the WKV operator. The variable RWKV_DEVICE used to, which a trainer sets for its whole
process: after a run on the CPU, every later model of the process had the CPU's operator, one on a GPU as well. CPU; the last
test needs a GPU."""
import types

import pytest
import torch

from rwkvtune.models.configuration import RWKVConfig
from rwkvtune.models.rwkv7.model import RWKV7Model
from rwkvtune.models.rwkv7.operators import wkv_loader

LOADERS = ('load_cpu_operator', 'load_cuda_operator_train', 'load_cuda_operator_inference')


@pytest.fixture
def names(monkeypatch):
    """Operators that only say which one they are."""
    for name in LOADERS:
        monkeypatch.setattr(wkv_loader, name, lambda head_size=64, name=name: lambda *args, **options: name)


def variable(monkeypatch, value):
    monkeypatch.delenv('RWKV_DEVICE', raising=False) if value is None else monkeypatch.setenv('RWKV_DEVICE', value)


@pytest.mark.parametrize('value', [None, 'auto', 'cpu', 'cuda', 'npu'])
@pytest.mark.parametrize('stateful', [False, True])
def test_the_tensors_select_the_operator(monkeypatch, names, value, stateful):
    variable(monkeypatch, value)

    def chosen(kind):
        q = types.SimpleNamespace(device=types.SimpleNamespace(type=kind), is_cuda=kind == 'cuda')
        return wkv_loader.rwkv7_wkv(q, *[None] * 5, return_state=stateful)
    kernel = LOADERS[2 if stateful else 1]
    assert [chosen(kind) for kind in ('cpu', 'cuda', 'mps', 'npu')] == [LOADERS[0], kernel, LOADERS[0], LOADERS[0]]


@pytest.mark.parametrize('value, there_is_a_gpu, want', [
    (None, True, 1), (None, False, 0), ('auto', True, 1), ('cpu', True, 0), ('cuda', False, 1), ('npu', True, 0)])
def test_the_variable_is_the_default_of_a_loader_that_is_given_no_device(monkeypatch, names, value, there_is_a_gpu, want):
    variable(monkeypatch, value)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: there_is_a_gpu)
    assert wkv_loader.load_wkv_operator()() == LOADERS[want]
    assert wkv_loader.load_wkv_operator('cpu')() == LOADERS[0] and wkv_loader.load_wkv_operator('cuda')() == LOADERS[1]


def tiny():
    torch.manual_seed(0)
    model = RWKV7Model(RWKVConfig(n_layer=2, n_embd=64, vocab_size=32, head_size_a=64))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model.eval()


def test_a_model_on_the_cpu_in_a_process_set_up_for_a_gpu(monkeypatch):
    ids = torch.arange(20).view(1, 20)
    variable(monkeypatch, None)
    with torch.no_grad():
        want = tiny()(ids)
        monkeypatch.setenv('RWKV_DEVICE', 'cuda')
        assert torch.equal(tiny()(ids), want)


@pytest.mark.parametrize('stateful', [False, True])
def test_the_portable_recurrence_runs_a_model_in_bf16(stateful):
    """What a GPU falls back to without a compiler. It gave fp32 back, and the layer after it took only bf16."""
    ids = torch.arange(20).view(1, 20)

    def run(model):
        with torch.no_grad():
            return model.forward_with_state(ids)[0] if stateful else model(ids)
    want, got = run(tiny()), run(tiny().to(torch.bfloat16))
    assert (got.float() - want).abs().max() < 0.05 * want.abs().max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_a_model_on_a_gpu_after_training_on_the_cpu(monkeypatch):
    def portable(head_size=64):
        raise AssertionError('the PyTorch recurrence on a GPU')
    model, ids = tiny().to('cuda', torch.bfloat16), torch.arange(16, device='cuda').view(1, 16)
    monkeypatch.setenv('RWKV_DEVICE', 'cpu')
    monkeypatch.setattr(wkv_loader, 'load_cpu_operator', portable)
    with torch.no_grad():
        model(ids)
