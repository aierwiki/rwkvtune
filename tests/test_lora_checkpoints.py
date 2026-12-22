"""What a LoRA run saves, and what reads it back: an adapter with the base model is the trained model, a model saved whole
is the model that was trained, and a tensor that does not fit is an error (CPU).

Before 2026-12-23, each without a word:
- an adapter held the LoRA matrices and not the LayerNorms that were trained along with them;
- its settings were the ones the trainer was given, a second copy: none, or another rank, and it was merged wrongly;
- a model saved whole with its LoRA had the names of the LoRA layers, and the weights in training were changed by the saving;
- tensors of an adapter that are not the model's were left out, a matrix of rank 1 was spread over all ranks."""
import json
import types

import pytest
import torch
from datasets import Dataset

from rwkvtune.models.auto_model import AutoModel
from rwkvtune.models.rwkv7.model import RWKV7Model
from rwkvtune.peft import LoraConfig, get_peft_model, load_peft_model
from rwkvtune.training.pretrain_config import PretrainConfig
from rwkvtune.training.pretrain_trainer import PretrainTrainer
from rwkvtune.training.sft_config import SFTConfig
from rwkvtune.training.sft_trainer import SFTTrainer
from test_training_fixes import tiny_rwkv, token_rows

LORA = dict(r=4, lora_alpha=8)   # the rest as it comes: every linear layer, and the LayerNorms train along
SOME = dict(r=4, lora_alpha=8, target_modules=['key', 'value'])
TRAINERS = {'sft': (SFTTrainer, SFTConfig, {}), 'pretrain': (PretrainTrainer, PretrainConfig, {}),
            'sft-infctx': (SFTTrainer, SFTConfig, dict(train_type='infctx', chunk_ctx=8)),
            'pretrain-infctx': (PretrainTrainer, PretrainConfig, dict(train_type='infctx', chunk_ctx=8))}
X = torch.arange(32).view(2, 16) * 7 % 64


def run(out, lora=None, mode='lora_only', resume=None, kind='sft', model=None, settings=None, **options):
    """A trainer for a tiny run on the CPU that saves when its one epoch ends."""
    Trainer, Config, more = TRAINERS[kind]
    config = Config(accelerator='cpu', precision='fp32', ctx_len=16, micro_bsz=1, epoch_count=1, lr_init=1e-2, lr_final=1e-2,
                    warmup_steps=0, grad_cp=0, dataloader_shuffle=False, epoch_save=1, save_total_limit=0, proj_dir=str(out),
                    resume_from_checkpoint=resume, **more, **options)
    model = tiny_rwkv() if model is None else model
    if lora:
        torch.manual_seed(1)
        model = get_peft_model(model, LoraConfig(**lora))
        config.use_lora, config.lora_save_mode = True, mode
    return Trainer(model=model, args=config, train_dataset=Dataset.from_list(token_rows(4)),
                   processing_class=types.SimpleNamespace(), lora_config=settings)


def trained(out, lora=None, mode='lora_only', **options):
    trainer = run(out, lora, mode, **options)
    trainer.train()
    return trainer.lightning_module, out / 'rwkv7-epoch1'


class Stop(Exception):
    pass


def at_start(trainer):
    """The module of the run and its state when training begins: after what the trainer loads to resume."""
    state = {}

    def fit(module, *args, **kwargs):
        state.update({k: v.clone() for k, v in module.state_dict().items()})
        raise Stop
    trainer.trainer.fit = fit
    with pytest.raises(Stop):
        trainer.train()
    return trainer.lightning_module, state


def outputs(model):
    model.eval()
    with torch.no_grad():
        return model(X)


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def by_base_names(model):
    return {k.replace('.base_layer.', '.'): v for k, v in model.state_dict().items() if 'lora_' not in k}



def test_an_adapter_and_the_base_model_are_the_trained_model(tmp_path):
    module, folder = trained(tmp_path / 'run', LORA)
    state, base = torch.load(folder / 'adapter_model.bin'), tiny_rwkv().state_dict()
    along = {k for k, v in by_base_names(module.model).items() if not torch.equal(v, base[k])}
    assert len(along) >= 8 and along <= set(state)   # what was trained besides the LoRA (the file held LoRA matrices only)
    back = load_peft_model(tiny_rwkv(), str(folder))
    assert same(back.state_dict(), module.model.state_dict()) and torch.equal(outputs(back), outputs(module.model))
    back.merge_adapter()   # as the merging tool does
    merged = RWKV7Model(tiny_rwkv().config)
    merged.load_state_dict(back.get_merged_state_dict())
    assert torch.allclose(outputs(merged), outputs(module.model), atol=1e-5)


def test_the_settings_of_an_adapter_are_those_of_the_lora_the_model_has(tmp_path):
    """The trainer wrote the ones it was given, a second copy: with none, or with another rank in it, the adapter was merged
    with the scaling of the defaults, or could not be read back."""
    for i, given in enumerate((None, dict(r=64, lora_alpha=128))):
        module, folder = trained(tmp_path / str(i), SOME, settings=given)
        settings = json.loads((folder / 'adapter_config.json').read_text())
        assert (settings['r'], settings['lora_alpha'], settings['target_modules']) == (4, 8, ['key', 'value'])
        assert settings['modules_to_save'] == ['ln', 'time'] and settings['use_rslora'] is False
        assert torch.equal(outputs(load_peft_model(tiny_rwkv(), str(folder))), outputs(module.model))


def test_an_adapter_of_an_earlier_version_is_read_and_what_it_lacks_is_said(tmp_path, capsys):
    module, folder = trained(tmp_path / 'run', LORA)
    state = torch.load(folder / 'adapter_model.bin')
    only = {k: v for k, v in state.items() if 'lora_' in k}
    torch.save(only, folder / 'adapter_model.bin')
    capsys.readouterr()
    back = load_peft_model(tiny_rwkv(), str(folder))
    assert 'left as in the base model: 16 of the 16' in capsys.readouterr().out
    assert all(torch.equal(back.state_dict()[k], v) for k, v in only.items())
    assert same(by_base_names(back), tiny_rwkv().state_dict())


@pytest.mark.parametrize('wrong, named', [
    (lambda s: {**s, 'blocks.9.att.key.lora_A': s['blocks.1.att.key.lora_A']}, 'blocks.9.att.key.lora_A'),
    (lambda s: {f'model.{k}': v for k, v in s.items()}, 'model.blocks.0.att.receptance.lora_A'),
    (lambda s: {**s, 'blocks.1.att.key.lora_A': s['blocks.1.att.key.lora_A'][:1]}, 'blocks.1.att.key.lora_A'),   # rank 1
    (lambda s: {**s, 'blocks.1.ln1.weight': torch.ones(3)}, 'blocks.1.ln1.weight'),
])
def test_an_adapter_that_does_not_fit_is_an_error_that_names_the_tensors(tmp_path, wrong, named):
    """They were left out without a word, and a matrix of rank 1 was spread over all the ranks of the model's."""
    module, folder = trained(tmp_path / 'run', LORA)
    torch.save(wrong(torch.load(folder / 'adapter_model.bin')), folder / 'adapter_model.bin')
    base = get_peft_model(tiny_rwkv(), LoraConfig(**LORA))
    before = {k: v.clone() for k, v in base.state_dict().items()}
    with pytest.raises(ValueError, match=named):
        base.load_lora_weights(str(folder / 'adapter_model.bin'))
    assert same(base.state_dict(), before)   # nothing of it is loaded


def test_a_model_with_buffers(tmp_path):
    """Any module may be given LoRA layers. Its buffers are tensors of its state and not parameters."""
    def wrapped():
        torch.manual_seed(0)
        layers = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.BatchNorm1d(8))
        return get_peft_model(layers, LoraConfig(r=2, lora_alpha=4, target_modules=['0']))
    a = wrapped()
    with torch.no_grad():
        a[0].lora_B.normal_()
        a[1].running_mean.fill_(3.)
    a.save_lora_weights(str(tmp_path / 'lora_weights.pth'))
    b = wrapped()
    b.load_lora_weights(str(tmp_path / 'lora_weights.pth'))
    assert torch.equal(b[0].lora_B, a[0].lora_B) and not b[1].running_mean.any()   # the buffer is not what was trained


def test_an_adapter_as_safetensors(tmp_path):
    from safetensors.torch import save_file
    module, folder = trained(tmp_path / 'run', SOME)
    save_file(torch.load(folder / 'adapter_model.bin'), str(folder / 'adapter_model.safetensors'))
    (folder / 'adapter_model.bin').unlink()
    assert torch.equal(outputs(load_peft_model(tiny_rwkv(), str(folder))), outputs(module.model))


@pytest.mark.parametrize('mode', ['full', 'both'])
def test_a_model_saved_whole_with_its_lora_is_read_back(tmp_path, mode):
    module, folder = trained(tmp_path / 'run', LORA, mode)
    assert set(torch.load(folder / 'model.pth')) == set(tiny_rwkv().state_dict())   # the names of the base model
    back = AutoModel.from_pretrained(str(folder))
    assert torch.allclose(outputs(back), outputs(module.model), atol=1e-5)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_saving_a_model_whole_leaves_it_as_it_is(tmp_path, dtype):
    """The LoRA was added to the weights of the model in training, and taken off again after the save: not the same weights
    to the last bit, every time a checkpoint was written."""
    from rwkvtune.training.model_save_utils import save_checkpoint_with_lora_support
    model = get_peft_model(tiny_rwkv(), LoraConfig(**LORA)).to(dtype)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith('lora_B'):
                p.normal_(std=0.05)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    save_checkpoint_with_lora_support(types.SimpleNamespace(model=model, state_dict=model.state_dict,
                                                            named_modules=model.named_modules), str(tmp_path), 'x',
                                      use_lora=True, lora_save_mode='full')
    assert same(model.state_dict(), before)
    saved = torch.load(tmp_path / 'x' / 'model.pth')
    key = 'blocks.1.att.key'
    want = before[f'{key}.base_layer.weight'] + (before[f'{key}.lora_B'] @ before[f'{key}.lora_A']) * 2
    assert torch.equal(saved[f'{key}.weight'], want) and saved[f'{key}.weight'].dtype == dtype


def test_the_lora_of_a_state_dict_is_merged_by_the_names_of_the_base_model():
    """What the export of a DeepSpeed checkpoint uses: the tensors come from the checkpoint, the scaling from the model."""
    from rwkvtune.peft.peft_model import merge_lora, merged_state_dict
    model = get_peft_model(tiny_rwkv(), LoraConfig(**SOME))
    with torch.no_grad():
        model.blocks[1].att.key.lora_B.normal_()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    merged = merge_lora(state, model)
    assert set(merged) == set(tiny_rwkv().state_dict()) and same(model.state_dict(), state)
    delta = (state['blocks.1.att.key.lora_B'] @ state['blocks.1.att.key.lora_A']) * 2
    assert torch.equal(merged['blocks.1.att.key.weight'], state['blocks.1.att.key.base_layer.weight'] + delta)
    assert delta.abs().max() > 0.01 and torch.equal(merged['blocks.0.att.key.weight'], state['blocks.0.att.key.base_layer.weight'])
    assert torch.equal(merged['head.weight'], state['head.weight']) and same(merged_state_dict(model), merged)
    model.merge_adapter()   # merged in place already: not twice
    assert torch.equal(merged_state_dict(model)['blocks.1.att.key.weight'], merged['blocks.1.att.key.weight'])
    plain = tiny_rwkv()
    assert same(merge_lora(plain.state_dict(), plain), plain.state_dict())
