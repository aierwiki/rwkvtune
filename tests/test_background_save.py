"""Checkpoints written by a thread (utils/background_save.py): what the file holds, when, and what an error does."""
import collections
import os
import signal
import subprocess
import sys
import threading
import types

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


def test_files_of_one_checkpoint(tmp_path, monkeypatch):
    """Taken in the order of the calls, written the other way round, then done(); an error leaves out the rest."""
    written, x = [], torch.zeros(3)
    monkeypatch.setattr(background_save, 'save_whole', lambda obj, path: (written.append(path), save_whole(obj, path)))
    saver = BackgroundSaver()
    with saver.files(lambda: written.append('done')) as add:
        add({'x': x}, tmp_path / 'marker.pt')
        x += 1   # the second file holds something else than the first
        add({'x': x}, tmp_path / 'weights.pt')
        x += 1
    saver.wait()
    assert written == [tmp_path / 'weights.pt', tmp_path / 'marker.pt', 'done']
    assert load(tmp_path / 'marker.pt')['x'].tolist() == [0] * 3 and load(tmp_path / 'weights.pt')['x'].tolist() == [1] * 3
    with pytest.raises(KeyError):
        with saver.files(lambda: written.append('done')) as add:
            add({'x': x}, tmp_path / 'never.pt')
            raise KeyError('x')
    saver.wait()
    with saver.files(lambda: written.append('done')) as add:
        add({'x': x}, tmp_path / 'marker2.pt')
        add({'x': x}, tmp_path / 'missing' / 'weights.pt')
    with pytest.raises((RuntimeError, OSError)):
        saver.wait()
    assert written.count('done') == 1 and sorted(os.listdir(tmp_path)) == ['marker.pt', 'weights.pt']


# ---------------------------------------------------------------------------------------- the text trainers' checkpoints
def fit(out, background, lora=False, epochs=3, limit=2, resume=None, callbacks=()):
    """A tiny SFT run on the CPU that saves after every epoch."""
    from datasets import Dataset
    from test_training_fixes import tiny_rwkv, token_rows
    from rwkvtune.training.sft_config import SFTConfig
    from rwkvtune.training.sft_trainer import SFTTrainer

    config = SFTConfig(accelerator='cpu', precision='fp32', ctx_len=16, micro_bsz=1, epoch_count=epochs, lr_init=1e-3, lr_final=1e-4,
                       warmup_steps=0, grad_cp=0, dataloader_shuffle=False, epoch_save=1, save_total_limit=limit,
                       proj_dir=str(out), background_save=background, resume_from_checkpoint=resume)
    model = tiny_rwkv()
    if lora:
        from rwkvtune import LoraConfig, get_peft_model
        torch.manual_seed(0)
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=['receptance', 'key', 'value', 'output']))
        config.use_lora, config.lora_save_mode = True, 'both'
    trainer = SFTTrainer(model=model, args=config, train_dataset=Dataset.from_list(token_rows(4)),
                         processing_class=types.SimpleNamespace())
    trainer.trainer.callbacks.extend(callbacks)
    trainer.train()
    return trainer


def tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())


@pytest.mark.parametrize('lora', (False, True))
def test_a_run_leaves_the_checkpoints_of_one_that_waits(lora, tmp_path):
    for background in (False, True):
        fit(tmp_path / str(background), background, lora)
    a, b = tmp_path / 'False', tmp_path / 'True'
    assert tree(a) == tree(b) and not any(f.endswith('.tmp') for f in tree(b))
    kept = {f.split('/')[0] for f in tree(b) if '/' in f}
    assert {'rwkv7-epoch2', 'rwkv7-epoch3'} <= kept and 'rwkv7-epoch1' not in kept   # rotated
    files = [f for f in tree(b) if f.endswith(('.ckpt', '.pth', '.bin'))]
    assert len(files) == (6 if lora else 4)
    for f in files:
        x, y = load(a / f), load(b / f)
        for s in (x, y):
            s.pop('hyper_parameters', None)   # the run's options: its folder, and background_save itself
        assert same(x, y), f


def test_training_goes_on_while_a_checkpoint_is_written(tmp_path, monkeypatch):
    """Nothing is written until the third epoch has begun; the older checkpoint goes only once the new one is whole."""
    from lightning.pytorch.callbacks import Callback
    go, events = threading.Event(), []

    class Watch(Callback):
        def on_train_epoch_start(self, trainer, pl_module):
            if trainer.current_epoch == 1:   # epoch 1's checkpoint is still to be written
                events.append(tree(tmp_path / 'run'))
                go.set()
    monkeypatch.setattr(background_save, 'save_whole', lambda *a: (go.wait(20), save_whole(*a)))
    fit(tmp_path / 'run', True, limit=1, callbacks=[Watch()])
    assert not any(f.endswith(('.ckpt', '.pth')) for f in events[0])
    assert [f for f in tree(tmp_path / 'run') if f.endswith('.ckpt')] == ['rwkv7-epoch3/trainer_state.ckpt']


def cut_short(end):
    """What ``save_whole`` does on a run whose second checkpoint stops in the middle of its last file, the marker."""
    writes = []

    def write(obj, path):
        writes.append(path)
        if len(writes) == 4:
            with open(f'{path}.tmp', 'wb') as f:
                f.write(b'half')
            end()
        save_whole(obj, path)
    return write


def killed_run(out):
    """In a process of its own: a run that is killed (SIGKILL) while it writes."""
    background_save.save_whole = cut_short(lambda: os.kill(os.getpid(), signal.SIGKILL))
    fit(out, True, epochs=2, limit=1)


@pytest.mark.parametrize('how', ('disk full', 'killed'))
def test_a_checkpoint_cut_short_is_not_one(how, tmp_path, monkeypatch):
    """The disk fills up during the second checkpoint, or the process is killed: the first one stays, and resuming takes it."""
    if how == 'killed':
        code = f'import sys; sys.path.insert(0, {os.path.dirname(__file__)!r}); import test_background_save as t; t.killed_run({str(tmp_path / "run")!r})'
        assert subprocess.run([sys.executable, '-c', code], capture_output=True).returncode == -signal.SIGKILL
    else:
        def full():
            raise OSError('no space left on device')
        monkeypatch.setattr(background_save, 'save_whole', cut_short(full))
        with pytest.raises(OSError, match='no space'):
            fit(tmp_path / 'run', True, epochs=2, limit=1)
        monkeypatch.undo()
    assert [f for f in tree(tmp_path / 'run') if f.endswith('.ckpt')] == ['rwkv7-epoch1/trainer_state.ckpt']
    assert {'rwkv7-epoch1/model.pth', 'rwkv7-epoch2/model.pth', 'rwkv7-epoch2/trainer_state.ckpt.tmp'} <= set(tree(tmp_path / 'run'))
    fit(tmp_path / 'whole', False, epochs=2)
    fit(tmp_path / 'run', True, epochs=2, resume=str(tmp_path / 'run'))
    a, b = (load(tmp_path / d / 'rwkv7-epoch2' / 'model.pth') for d in ('whole', 'run'))
    assert same(dict(a), dict(b))


def test_strategies_that_write_their_own_files_are_left_alone(tmp_path):
    from lightning.pytorch.strategies import SingleDeviceStrategy
    from rwkvtune.training.callbacks import TrainingCallback
    from rwkvtune.training.sft_config import SFTConfig

    class Own(SingleDeviceStrategy):
        def save_checkpoint(self, *a, **k): pass
    callback = TrainingCallback(SFTConfig(proj_dir=str(tmp_path), background_save=True))
    trainer = lambda s: types.SimpleNamespace(strategy=s, is_global_zero=True)
    assert callback._writes_in_background(trainer(SingleDeviceStrategy('cpu')))
    assert not callback._writes_in_background(trainer(Own('cpu')))
    assert TrainingCallback(SFTConfig(proj_dir=str(tmp_path))).saver is None   # off unless asked for


def test_snapshot_leaves_other_values_alone():
    d = collections.OrderedDict(a=torch.arange(4), b={'c': (1, None)})
    s = snapshot(d)
    d['a'] += 1
    assert s['a'].tolist() == [0, 1, 2, 3] and s['b'] == {'c': (1, None)} and type(s) is collections.OrderedDict
