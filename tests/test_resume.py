"""A resumed run is the run that was never interrupted, bit for bit, and leaves the checkpoint it came from alone (CPU).

Before 2026-12-22 a run resumed from an epoch's checkpoint wrote that checkpoint again when it had skipped to the end of that
epoch, with the optimizer of the skipped steps, and then restored its optimizer from there: all moments were lost, in the run
and in the file, without a word. Where the moments were restored, the first step used the learning rate of the step before.
And every skipped step put a loss of 0 into the records.

A run of infinite-context training could not be resumed at all before 2026-12-23: its module lacked two of the hooks that
the trainers call, and the steps it passes over have no loss for the callback."""
import json
import shutil
import types

import pytest
import torch
from datasets import Dataset
from lightning.pytorch import LightningModule
from lightning.pytorch.strategies import SingleDeviceStrategy

from rwkvtune.training.pretrain_config import PretrainConfig
from rwkvtune.training.pretrain_trainer import PretrainTrainer
from rwkvtune.training.resume import nothing_trained_since_resume, restore_optimizer_state
from rwkvtune.training.sft_config import SFTConfig
from rwkvtune.training.sft_trainer import SFTTrainer
from test_training_fixes import tiny_rwkv, token_rows

TRAINERS = {'sft': (SFTTrainer, SFTConfig), 'pretrain': (PretrainTrainer, PretrainConfig)}
MODES = {'standard': {}, 'infctx': dict(train_type='infctx', chunk_ctx=8)}


def fit(kind, out, resume=None, **options):
    Trainer, Config = TRAINERS[kind]
    config = Config(accelerator='cpu', precision='fp32', ctx_len=16, micro_bsz=1, epoch_count=2, lr_init=1e-3, lr_final=1e-4,
                    warmup_steps=0, weight_decay=0.01, grad_cp=0, dataloader_shuffle=False, save_total_limit=0, proj_dir=str(out),
                    resume_from_checkpoint=resume, **options)
    Trainer(model=tiny_rwkv(), args=config, train_dataset=Dataset.from_list(token_rows(6)),
            processing_class=types.SimpleNamespace()).train()


def state(directory):
    s = torch.load(directory / 'trainer_state.ckpt', map_location='cpu', weights_only=False)
    moments = {(i, k): v for i, p in s['optimizer_states'][0]['state'].items() for k, v in p.items()}
    return s['global_step'], {**s['state_dict'], **moments}, [g['lr'] for g in s['optimizer_states'][0]['param_groups']]


def losses(directory):
    return [json.loads(line)['loss'] for line in (directory / 'loss_data.jsonl').read_text().splitlines()]


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('kind', TRAINERS)
@pytest.mark.parametrize('options, at, end', [
    (dict(epoch_save=1), 'rwkv7-epoch1', 'rwkv7-epoch2'),
    (dict(epoch_save=1, background_save=True), 'rwkv7-epoch1', 'rwkv7-epoch2'),
    (dict(epoch_save=1, accumulate_grad_batches=2), 'rwkv7-epoch1', 'rwkv7-epoch2'),
    (dict(epoch_save=0, save_every_n_batches=4), 'rwkv7-batch4', 'rwkv7-batch12'),     # inside the first epoch
    (dict(epoch_save=1, save_every_n_batches=3), 'rwkv7-batch6', 'rwkv7-epoch2'),      # a batch's name for the epoch's end
])
def test_a_resumed_run_is_the_uninterrupted_one(kind, mode, options, at, end, tmp_path):
    if mode == 'infctx' and 'accumulate_grad_batches' in options:
        pytest.skip('infinite-context training steps its optimizer itself: Lightning does not accumulate for it')
    options = {**options, **MODES[mode]}
    whole, resumed = tmp_path / 'whole', tmp_path / 'resumed'
    fit(kind, whole, **options)
    shutil.copytree(whole / at, resumed / at)
    before = {f.name: f.read_bytes() for f in (resumed / at).iterdir()}
    fit(kind, resumed, resume=str(resumed / at), **options)
    assert {f.name: f.read_bytes() for f in (resumed / at).iterdir()} == before
    (steps, a, lr), (steps_r, b, lr_r) = state(whole / end), state(resumed / end)
    assert (steps, lr) == (steps_r, lr_r) and a.keys() == b.keys()
    different = [k for k in a if not torch.equal(torch.as_tensor(a[k]), torch.as_tensor(b[k]))]
    assert not different, (len(different), different[:4])
    record, again = losses(whole), losses(resumed)   # of the steps it trained, none of those it skipped
    assert again == record[state(whole / at)[0]:] and 0 < len(again) < len(record)


def test_no_checkpoint_before_the_first_step_after_resuming():
    at = lambda step, skipped: nothing_trained_since_resume(types.SimpleNamespace(global_step=step),
                                                            types.SimpleNamespace(skip_until_step=skipped))
    assert at(1, 4) and at(4, 4) and not at(5, 4)
    assert not at(0, 0) and not nothing_trained_since_resume(types.SimpleNamespace(global_step=0), object())   # not resumed


def trained(steps, lr=1e-2):
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.AdamW([p], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        (p * torch.arange(4.)).sum().backward()
        opt.step()
    return opt


def modules():
    from rwkvtune.training.grpo.lightning_module import GRPOLightningModule
    from rwkvtune.training.lightning_module import RWKV7LightningModule
    from rwkvtune.training.lightning_module_infctx import RWKV7InfctxLightningModule
    return RWKV7LightningModule, RWKV7InfctxLightningModule, GRPOLightningModule


@pytest.mark.parametrize('which', range(3))
def test_every_trainer_restores_moments_and_keeps_the_scheduled_rate(which, tmp_path):
    cls = modules()[which]
    torch.save({'optimizer_states': [trained(3).state_dict()], 'config': SFTConfig()}, tmp_path / 'trainer_state.ckpt')
    opt, strategy = trained(1, lr=5e-3), SingleDeviceStrategy('cpu')
    strategy.optimizers = [opt]
    module = cls.__new__(cls)
    LightningModule.__init__(module)   # only what every module has
    module._trainer = types.SimpleNamespace(strategy=strategy, optimizers=[opt])
    module.disable_optimizer_resume, module.resume_checkpoint_path = False, str(tmp_path / 'trainer_state.ckpt')
    module._reload_optimizer_state()
    (s,), (want,) = opt.state.values(), trained(3).state.values()
    assert float(s['step']) == 3 and torch.equal(s['exp_avg'], want['exp_avg']) and opt.param_groups[0]['lr'] == 5e-3
    assert module.resume_checkpoint_path is None   # once


def test_what_cannot_be_restored_is_said(tmp_path, capsys):
    opt, strategy = trained(1), SingleDeviceStrategy('cpu')
    strategy.optimizers = [opt]
    trainer = types.SimpleNamespace(strategy=strategy, optimizers=[opt])
    torch.save({'state_dict': {}}, tmp_path / 'weights.bin')
    assert not restore_optimizer_state(trainer, tmp_path / 'weights.bin') and 'weights only' in capsys.readouterr().out
    assert not restore_optimizer_state(trainer, tmp_path / 'missing.ckpt') and 'NOT restored' in capsys.readouterr().out

    class Engine(SingleDeviceStrategy):   # restores by itself, as DeepSpeed does, the learning rate included
        def load_checkpoint(self, path, weights_only=None):
            self.path = path
            opt.param_groups[0]['lr'] = 7.
    trainer.strategy = Engine('cpu')
    assert restore_optimizer_state(trainer, 'folder') and trainer.strategy.path == 'folder' and opt.param_groups[0]['lr'] == 1e-2


@pytest.mark.parametrize('infctx', [False, True])
def test_the_steps_passed_over_where_deepspeed_holds_the_parameters(infctx, tmp_path):
    """DeepSpeed stage 3 keeps the parameters to itself: outside a forward pass they are empty. A step that is passed over
    read one element of a parameter for its zero, so such a run could not be resumed (IndexError). The zero comes from a
    small forward pass there; the steps go by and leave the weights as they are; and the weights are not loaded a second
    time at the first step that trains (they went in before DeepSpeed took the parameters, which a load cannot reach).
    With DeepSpeed itself: tests/test_deepspeed.py."""
    from test_starting_weights import infctx_module
    from test_training_fixes import fit_module
    from rwkvtune.training.lightning_module import RWKV7LightningModule
    if infctx:
        module = infctx_module(tiny_rwkv())
    else:
        module = RWKV7LightningModule(SFTConfig(accelerator='cpu', precision='fp32', lr_init=1e-2, weight_decay=0.1, grad_cp=0),
                                      model=tiny_rwkv())
    for p in module.parameters():
        p.ds_tensor = None   # as DeepSpeed marks the parameters it holds
    seen, name = [], 'forward_infctx' if infctx else 'forward'
    inner = getattr(module.model, name)
    setattr(module.model, name, lambda idx, *args, **kwargs: (seen.append(tuple(idx.shape)), inner(idx, *args, **kwargs))[1])
    module.set_skip_steps(2)
    module.set_disable_optimizer_resume(True)
    module.set_resume_checkpoint_path(str(tmp_path / 'trainer_state.ckpt'))
    module.set_resume_model_weights_path(str(tmp_path / 'model.pth'))   # not there: reading it would be an error
    before = {n: p.detach().clone() for n, p in module.named_parameters()}
    trainer = fit_module(module, token_rows(2), max_steps=2)
    assert trainer.global_step == 2 and seen == [(1, 16), (1, 16)]   # one small forward pass a step, none of the batch
    assert all(torch.equal(p, before[n]) for n, p in module.named_parameters())
    module._resume_before_first_trained_step()
    assert module.resume_model_weights_path is None and module.resume_checkpoint_path is None
    for p in module.parameters():
        del p.ds_tensor
    module.set_resume_checkpoint_path(str(tmp_path / 'trainer_state.ckpt'))
    module.set_resume_model_weights_path(str(tmp_path / 'model.pth'))
    with pytest.raises(FileNotFoundError):   # elsewhere the weights are loaded once more
        module._resume_before_first_trained_step()


def test_the_steps_passed_over_with_an_optimizer_that_clears_its_gradients_its_own_way():
    """Where DeepSpeed is installed a GPU gets its FusedAdam, whose ``zero_grad`` takes no arguments: the steps that a
    resumed run of infinite-context training passes over called it with one, and the run stopped there."""
    from test_starting_weights import infctx_module
    from test_training_fixes import fit_module

    class Fused(torch.optim.Adam):
        def zero_grad(self):
            super().zero_grad()
    module = infctx_module(tiny_rwkv())
    module.configure_optimizers = lambda: Fused(module.parameters(), lr=1e-2)
    module.set_skip_steps(2)
    assert fit_module(module, token_rows(3), max_steps=3).global_step == 3


def test_infinite_context_training_on_the_cpu_where_deepspeed_is_installed(monkeypatch):
    """Its module took the FusedAdam of DeepSpeed whatever the device, where the other modules ask for a GPU: on the CPU
    that optimizer stops at its first step (``expected input to be on cuda``)."""
    from test_starting_weights import infctx_module
    from test_training_fixes import fit_module
    from rwkvtune.training import lightning_module_infctx

    class Fused:
        def __init__(self, *args, **kwargs):
            raise AssertionError('the optimizer of a GPU, for a run on the CPU')
    monkeypatch.setattr(lightning_module_infctx, 'DEEPSPEED_AVAILABLE', True)
    monkeypatch.setattr(lightning_module_infctx, 'FusedAdam', Fused)
    assert fit_module(infctx_module(tiny_rwkv()), token_rows(2), max_steps=2).global_step == 2
