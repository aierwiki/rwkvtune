"""A run that resumes takes every tensor of its checkpoint, and what goes wrong is an error (CPU).

Before 2026-12-23:
- a run resumed from an adapter file, or from the ``model.pth`` beside a DeepSpeed checkpoint, took not one tensor of it
  (their names are the model's, the module's begin with ``model.``) and said that its weights were loaded;
- whatever went wrong was printed, and the run passed over the steps of the checkpoint and went on from the weights it was
  created with."""
import shutil
import types

import pytest
import torch

from rwkvtune.peft import LoraConfig, get_peft_model
from test_lora_checkpoints import LORA, SOME, Stop, at_start, outputs, run, same, trained
from test_starting_weights import grpo
from test_training_fixes import tiny_rwkv


def test_a_run_resumed_from_an_adapter_alone_takes_it(tmp_path):
    """Not one tensor of it was taken (its names are the model's, the module's begin with ``model.``), and the run said:
    Model weights loaded."""
    module, folder = trained(tmp_path / 'first', LORA)
    only = tmp_path / 'only'
    only.mkdir()
    shutil.copy(folder / 'adapter_model.bin', only)
    adapter = torch.load(only / 'adapter_model.bin')
    resumed, state = at_start(run(tmp_path / 'second', LORA, resume=str(only)))
    assert len(adapter) == 40 and all(torch.equal(state[f'model.{k}'], v) for k, v in adapter.items())
    assert torch.equal(outputs(resumed.model), outputs(module.model))


def deepspeed_folder(folder, devices=2, **files):
    """A checkpoint as a run with DeepSpeed leaves it: its directory, and the files of the weights beside it."""
    (folder / 'trainer_state.ckpt' / 'checkpoint').mkdir(parents=True)
    torch.save(dict(devices=devices, micro_bsz=1, accumulate_grad_batches=1, samples_seen=2, global_step=1),
               folder / 'trainer_state.ckpt' / 'checkpoint' / 'mp_rank_00_model_states.pt')
    for name, source in files.items():
        shutil.copy(source, folder / name.replace('_pth', '.pth').replace('_bin', '.bin'))
    return str(folder)


def test_a_run_resumed_on_another_number_of_devices_takes_the_weights_beside_the_checkpoint(tmp_path):
    """DeepSpeed cannot restore them then. ``model.pth`` gave the run not one tensor (same names, same message)."""
    module, folder = trained(tmp_path / 'first')
    saved = torch.load(folder / 'model.pth')
    resumed, state = at_start(run(tmp_path / 'second', resume=deepspeed_folder(tmp_path / 'ds', model_pth=folder / 'model.pth')))
    assert len(saved) == 69 and same(state, {f'model.{k}': v for k, v in saved.items()})
    assert resumed.disable_optimizer_resume and resumed.resume_model_weights_path.endswith('model.pth')


def test_a_lora_run_resumed_on_another_number_of_devices(tmp_path):
    module, folder = trained(tmp_path / 'first', LORA, 'both')
    adapter, merged, base = torch.load(folder / 'adapter_model.bin'), torch.load(folder / 'model.pth'), tiny_rwkv().state_dict()
    # its adapter, where there is one: what it trains, on the weights of the base model
    both = deepspeed_folder(tmp_path / 'both', adapter_model_bin=folder / 'adapter_model.bin', model_pth=folder / 'model.pth')
    resumed, state = at_start(run(tmp_path / 'second', LORA, resume=both))
    assert all(torch.equal(state[f'model.{k}'], v) for k, v in adapter.items())
    assert torch.equal(state['model.blocks.1.att.key.base_layer.weight'], base['blocks.1.att.key.weight'])
    assert torch.equal(outputs(resumed.model), outputs(module.model))
    # the whole model with the LoRA merged: the LoRA starts from nothing on top of it
    whole = deepspeed_folder(tmp_path / 'whole', model_pth=folder / 'model.pth')
    resumed, state = at_start(run(tmp_path / 'third', LORA, resume=whole))
    assert torch.equal(state['model.blocks.1.att.key.base_layer.weight'], merged['blocks.1.att.key.weight'])
    assert not state['model.blocks.1.att.key.lora_B'].any() and torch.equal(state['model.blocks.1.ln1.weight'], merged['blocks.1.ln1.weight'])
    assert torch.allclose(outputs(resumed.model), outputs(module.model), atol=1e-5)
    # a model.pth of an earlier version: the names of the LoRA layers, the LoRA merged into the weights and beside them
    old = tmp_path / 'old.pth'
    torch.save({k[len('model.'):]: v for k, v in module.state_dict().items()}, old)
    with pytest.raises(ValueError, match='earlier version'):
        run(tmp_path / 'fourth', LORA, resume=deepspeed_folder(tmp_path / 'older', model_pth=old)).train()
    # no file of the weights at all
    with pytest.raises(FileNotFoundError, match='another number of devices'):
        run(tmp_path / 'fifth', LORA, resume=deepspeed_folder(tmp_path / 'none')).train()
    # on the same number of devices DeepSpeed restores the weights with its optimizer state: it has to, then
    resumed, _ = at_start(run(tmp_path / 'sixth', LORA, resume=deepspeed_folder(tmp_path / 'same', devices=1)))
    assert resumed.resume_weights_too and not resumed.disable_optimizer_resume


def changed(folder, change):
    """The checkpoint in the folder with its weights changed."""
    checkpoint = torch.load(folder / 'trainer_state.ckpt', map_location='cpu', weights_only=False)
    change(checkpoint['state_dict'])
    torch.save(checkpoint, folder / 'trainer_state.ckpt')
    return str(folder)


@pytest.mark.parametrize('kind', ['sft', 'pretrain'])
def test_what_goes_wrong_when_a_run_resumes_is_an_error(tmp_path, kind, capsys):
    """It was printed, and the run passed over the steps of the checkpoint and went on from the weights it was created
    with. Only a directory that holds no checkpoint yet is none: the run then starts from the beginning."""
    module, folder = trained(tmp_path / 'first', kind=kind)
    for i, (change, error, named) in enumerate((
            (lambda s: s.update({'model.other': torch.zeros(1)}), ValueError, 'model.other'),
            (lambda s: s.pop('model.head.weight'), ValueError, 'model.head.weight'),
            (lambda s: s.update({'model.head.weight': torch.zeros(3, 3)}), ValueError, 'model.head.weight'))):
        copy = tmp_path / f'copy{i}'
        shutil.copytree(folder, copy)
        with pytest.raises(error, match=named):
            run(tmp_path / f'again{i}', resume=changed(copy, change), kind=kind).train()
    (tmp_path / 'broken').mkdir()
    (tmp_path / 'broken' / 'trainer_state.ckpt').write_bytes(b'not a checkpoint')
    with pytest.raises(Exception):
        run(tmp_path / 'again', resume=str(tmp_path / 'broken'), kind=kind).train()
    (tmp_path / 'empty').mkdir()
    capsys.readouterr()
    run(tmp_path / 'fresh', resume=str(tmp_path / 'empty'), kind=kind).train()
    assert 'training starts from the beginning' in capsys.readouterr().out
    fresh, first = torch.load(tmp_path / 'fresh' / 'rwkv7-epoch1' / 'model.pth'), torch.load(folder / 'model.pth')
    assert same(fresh, first)   # the run it is without resuming


def test_the_rules_of_what_a_checkpoint_has_to_hold(capsys):
    from rwkvtune.training.resume import load_run_weights
    whole = types.SimpleNamespace(model=tiny_rwkv(seed=1))
    whole.state_dict, whole.named_parameters, whole.parameters = None, None, None   # only its model is used here
    other = tiny_rwkv(seed=2).state_dict()
    load_run_weights(whole, other, 'weights')
    assert same(whole.model.state_dict(), other)
    with pytest.raises(ValueError, match=r'lacks 1 of the model.s tensors: blocks.1.att.w0'):
        load_run_weights(whole, {k: v for k, v in other.items() if k != 'blocks.1.att.w0'}, 'weights')
    part = types.SimpleNamespace(model=get_peft_model(tiny_rwkv(seed=1), LoraConfig(**SOME)))
    capsys.readouterr()
    load_run_weights(part, {'blocks.1.att.key.lora_A': torch.ones(4, 64), 'blocks.1.att.key.lora_B': torch.ones(64, 4)}, 'an adapter')
    said = capsys.readouterr().out
    assert 'Not in an adapter, left as they are: 30 of the tensors that the run trains' in said
    assert bool((part.model.blocks[1].att.key.lora_B == 1).all()) and not part.model.blocks[0].att.key.lora_B.any()
    with pytest.raises(ValueError, match='blocks.1.att.receptance.lora_A'):   # the model has no LoRA there
        load_run_weights(part, {'blocks.1.att.receptance.lora_A': torch.ones(4, 64)}, 'an adapter')


def test_what_deepspeed_cannot_restore_is_an_error_where_the_weights_come_from_it(tmp_path):
    from lightning.pytorch.strategies import SingleDeviceStrategy
    from rwkvtune.training.resume import restore_optimizer_state

    class Engine(SingleDeviceStrategy):
        def load_checkpoint(self, path, weights_only=None):
            raise IndexError('the shards of 2 devices')
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(2))])
    trainer = types.SimpleNamespace(strategy=Engine('cpu'), optimizers=[opt])
    assert not restore_optimizer_state(trainer, 'folder')   # the weights were loaded from a file: said, and the run goes on
    with pytest.raises(RuntimeError, match='neither the weights nor the optimizer'):
        restore_optimizer_state(trainer, 'folder', weights_too=True)


def test_grpo_resumed_from_an_adapter_takes_it_or_fails(tmp_path, monkeypatch):
    from rwkvtune.training.grpo_trainer import GRPOTrainer

    def stop(*args, **kwargs):
        raise Stop
    monkeypatch.setattr(GRPOTrainer, '_create_trainer', lambda self: types.SimpleNamespace(fit=stop))
    source = get_peft_model(tiny_rwkv(), LoraConfig(**SOME))
    with torch.no_grad():
        source.blocks[1].att.key.lora_B.normal_()
    adapter = {k: v for k, v in source.state_dict().items() if 'lora_' in k}
    (tmp_path / 'a').mkdir()
    torch.save(adapter, tmp_path / 'a' / 'adapter_model.bin')
    trainer = grpo(tmp_path / 'run', tiny_rwkv(), resume=str(tmp_path / 'a'), peft_config=LoraConfig(**SOME))
    with pytest.raises(Stop):
        trainer.train()
    own = trainer.lightning_module.model.state_dict()
    assert len(adapter) == 16 and all(torch.equal(own[k], v) for k, v in adapter.items())
    torch.save({f'net.{k}': v for k, v in adapter.items()}, tmp_path / 'a' / 'adapter_model.bin')
    with pytest.raises(ValueError, match='net.blocks.0.att.key.lora_A'):
        grpo(tmp_path / 'run2', tiny_rwkv(), resume=str(tmp_path / 'a'), peft_config=LoraConfig(**SOME)).train()
    (tmp_path / 'empty').mkdir()
    with pytest.raises(Stop):   # nothing to resume from: the run starts
        grpo(tmp_path / 'run3', tiny_rwkv(), resume=str(tmp_path / 'empty')).train()
