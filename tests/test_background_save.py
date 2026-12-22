"""Checkpoints written by a thread (utils/background_save.py): what the file holds, when, and what an error does."""
import collections
import os
import threading

import pytest
import torch

from rwkvtune.utils import background_save
from rwkvtune.utils.background_save import BackgroundSaver, save_whole, snapshot

DEVICES = ['cpu'] + ['cuda'] * torch.cuda.is_available()
Pair = collections.namedtuple('Pair', 'a b')


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def training_state(device):
    """A model, an optimizer after a step, and a dict as a trainer saves it: the weights twice (one memory)."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.BatchNorm1d(64)).to(device)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.randn(8, 64, device=device)).square().sum().backward()
    opt.step()
    return model, opt, lambda: {'model': model.state_dict(), 'again': dict(model.state_dict()), 'opt': opt.state_dict(),
                                'half': model[0].weight.detach()[:, ::2], 'pair': Pair([1, 'x'], (torch.ones(3, device=device),)), 'step': 7}


def same(a, b):
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return type(a) is type(b) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(same, a, b))
    return a == b


@pytest.mark.parametrize('device', DEVICES)
def test_the_file_holds_the_moment_of_the_call(device, tmp_path, monkeypatch):
    model, opt, state = training_state(device)
    save_whole(state(), tmp_path / 'sync.pt')
    go = threading.Event()
    monkeypatch.setattr(background_save, 'save_whole', lambda *a: (go.wait(20), save_whole(*a)))
    saver = BackgroundSaver()
    saver.save(state(), tmp_path / 'thread.pt')
    model(torch.randn(8, 64, device=device)).sum().backward()   # training goes on before a byte is written
    opt.step()
    assert not (tmp_path / 'thread.pt').exists()
    go.set()
    saver.wait()
    a, b = load(tmp_path / 'sync.pt'), load(tmp_path / 'thread.pt')
    assert same(a, b) and not same(b['model'], model.state_dict())
    assert b['model']._metadata == a['model']._metadata
    assert b['again']['0.weight'].data_ptr() == b['model']['0.weight'].data_ptr()   # still one memory, once in the file
    assert abs(os.path.getsize(tmp_path / 'thread.pt') - os.path.getsize(tmp_path / 'sync.pt')) < 20000
    assert sorted(os.listdir(tmp_path)) == ['sync.pt', 'thread.pt']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA/ROCm GPU')
def test_the_call_does_not_wait_for_the_gpu(tmp_path):
    x, busy = torch.ones(1000, device='cuda'), torch.randn(4096, 4096, device='cuda')
    saver = BackgroundSaver()
    saver.save({'x': x}, tmp_path / 'last.pt')   # pinned memory is there
    saver.wait()
    for _ in range(200):
        busy = busy @ busy / 64
    x += 1
    saver.save({'x': x}, tmp_path / 'last.pt')
    waiting = not torch.cuda.current_stream().query()
    x += 1
    saver.wait()
    assert waiting and load(tmp_path / 'last.pt')['x'].unique().tolist() == [2]


def test_the_old_file_stays_until_the_new_one_is_whole(tmp_path, monkeypatch):
    path, seen = tmp_path / 'last.pt', []
    replace = os.replace
    monkeypatch.setattr(background_save.os, 'replace', lambda a, b: (seen.append(load(b) if os.path.exists(b) else None), replace(a, b)))
    saver = BackgroundSaver()
    for i in range(3):
        saver.save({'x': torch.full((1000,), i)}, path)
    saver.wait()
    assert [None if s is None else s['x'][0].item() for s in seen] == [None, 0, 1] and load(path)['x'][0] == 2


def test_an_error_reaches_the_trainer(tmp_path):
    saver = BackgroundSaver()
    saver.save({'x': torch.ones(1)}, tmp_path / 'missing' / 'last.pt')
    with pytest.raises((RuntimeError, OSError)):
        saver.save({'x': torch.ones(1)}, tmp_path / 'last.pt')
    saver.wait()   # raised once
    saver.save({'x': torch.ones(1)}, tmp_path / 'last.pt')
    saver.wait()
    assert load(tmp_path / 'last.pt')['x'] == 1


def test_snapshot_leaves_other_values_alone():
    d = collections.OrderedDict(a=torch.arange(4), b={'c': (1, None)})
    s = snapshot(d)
    d['a'] += 1
    assert s['a'].tolist() == [0, 1, 2, 3] and s['b'] == {'c': (1, None)} and type(s) is collections.OrderedDict
