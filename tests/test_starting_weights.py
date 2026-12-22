"""A trainer trains the model it is given, from every tensor of it (CPU).

Before 2026-12-23, each without a word:
- pretraining trained a new model of the same shape from random values: the weights given were never used;
- infinite-context training of a model with LoRA left the layers that the LoRA wraps at random values, and replaced its LoRA;
- GRPO given a model with LoRA layers and no ``peft_config`` left those layers at random values."""
import types

import pytest
import torch
from datasets import Dataset

from rwkvtune.models.auto_model import AutoModel
from rwkvtune.models.rwkv7.model import RWKV7Model
from rwkvtune.peft import LoraConfig, get_peft_model
from rwkvtune.training.sft_config import SFTConfig
from test_lora_checkpoints import SOME, TRAINERS, run, same
from test_training_fixes import tiny_rwkv, token_rows


@pytest.mark.parametrize('kind', ['pretrain', 'pretrain-infctx'])
def test_pretraining_trains_the_model_it_is_given(tmp_path, kind):
    """It trained a new model of the same shape from random values: 53 of the 69 tensors of the tiny model."""
    given = tiny_rwkv(seed=3)
    want = {k: v.clone() for k, v in given.state_dict().items()}
    AutoModel.save_pretrained(given, str(tmp_path / 'model'))
    for i, model in enumerate((given, str(tmp_path / 'model'))):
        module = run(tmp_path / str(i), kind=kind, model=model).lightning_module
        assert same({k[len('model.'):]: v for k, v in module.state_dict().items()}, want)


def test_weights_named_in_the_settings_of_pretraining_are_read_whole(tmp_path):
    """``load_model``: a file that was not there, or a tensor that was missing, was passed over."""
    other = tiny_rwkv(seed=4).state_dict()

    def start(weights):
        Trainer, Config, _ = TRAINERS['pretrain']
        config = Config(accelerator='cpu', precision='fp32', ctx_len=16, micro_bsz=1, proj_dir=str(tmp_path / 'out'))
        config.load_model = str(tmp_path / 'weights.pth')
        if weights is not None:
            torch.save(weights, config.load_model)
        return Trainer(model=tiny_rwkv(), args=config, train_dataset=Dataset.from_list(token_rows(2)),
                       processing_class=types.SimpleNamespace()).lightning_module
    with pytest.raises(FileNotFoundError):
        start(None)
    assert same(start(other).model.state_dict(), other)
    assert same(start({f'model.{k}': v for k, v in other.items()}).model.state_dict(), other)
    with pytest.raises(RuntimeError, match='blocks.1.att.w0'):
        start({k: v for k, v in other.items() if k != 'blocks.1.att.w0'})


def infctx_module(model, lora_config=None):
    from rwkvtune.training.lightning_module_infctx import RWKV7InfctxLightningModule
    config = SFTConfig(accelerator='cpu', precision='fp32', ctx_len=16, chunk_ctx=8, micro_bsz=1, train_type='infctx')
    for name in ('n_layer', 'n_embd', 'vocab_size', 'head_size_a', 'dim_ffn', 'dim_att_lora', 'dim_gate_lora', 'dim_mv_lora'):
        setattr(config, name, getattr(model.config, name))
    config.dim_att = model.config.n_embd
    return RWKV7InfctxLightningModule(config, model=model, lora_config=lora_config)


def test_infinite_context_training_takes_every_tensor_of_the_model_given():
    """Of a model with LoRA, the layers that the LoRA wraps kept random values (8 of the 69 tensors of the base model), and
    the LoRA it had was replaced by a new one."""
    plain = tiny_rwkv(seed=5)
    assert same(infctx_module(plain).model.state_dict(), plain.state_dict())
    source = get_peft_model(tiny_rwkv(seed=5), LoraConfig(**SOME))
    with torch.no_grad():
        for name, p in source.named_parameters():
            if name.endswith('lora_B'):
                p.normal_(std=0.05)   # a LoRA that has been trained
    for settings in (None, SOME, LoraConfig(**SOME)):
        model = infctx_module(source, settings).model
        assert same(model.state_dict(), source.state_dict())
        assert [n for n, p in model.named_parameters() if p.requires_grad] == [n for n, p in source.named_parameters() if p.requires_grad]
    with pytest.raises(ValueError, match='blocks.0.att.key.lora_A'):   # a LoRA elsewhere than the model's
        infctx_module(source, dict(r=4, lora_alpha=8, target_modules=['receptance']))
    normalized = RWKV7Model(plain.config)
    normalized.load_state_dict({k: v for k, v in plain.state_dict().items() if '.ln0.' not in k})
    model = infctx_module(normalized).model
    assert model.blocks[0].skip_ln0 and same(model.state_dict(), normalized.state_dict())


def grpo(out, model, resume=None, **options):
    from rwkvtune.training.grpo_config import GRPOConfig
    from rwkvtune.training.grpo_trainer import GRPOTrainer
    config = GRPOConfig(accelerator='cpu', precision='fp32', devices=1, proj_dir=str(out), resume_from_checkpoint=resume)
    tokenizer = types.SimpleNamespace(encode=lambda text: [1, 2], decode=lambda ids: 'x', eos_token_id=0, pad_token_id=0)
    return GRPOTrainer(model=model, reward_funcs=lambda prompts, completions, **more: [0.0] * len(completions), args=config,
                       train_dataset=Dataset.from_list([{'prompt': 'a', 'input_ids': [1, 2, 3]}] * 4),
                       processing_class=tokenizer, **options)


def test_grpo_takes_every_tensor_of_the_model_given(tmp_path):
    """A model with LoRA layers given without ``peft_config``: the layers they wrap kept random values in the module."""
    given = tiny_rwkv(seed=3)
    assert same(grpo(tmp_path, given).lightning_module.model.state_dict(), given.state_dict())
    with pytest.raises(RuntimeError, match='blocks.0.att.key.weight'):
        grpo(tmp_path, get_peft_model(tiny_rwkv(), LoraConfig(**SOME)))
