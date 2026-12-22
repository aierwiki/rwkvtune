"""Runs with DeepSpeed itself on one GPU (skipped without a GPU or without DeepSpeed): a run resumed from its checkpoint is
the run that was not interrupted, bit for bit, in stage 2 and in stage 3, where DeepSpeed keeps the parameters to itself.

Before 2026-12-23 a run in stage 3 could not be resumed (tests/test_resume.py says why), and what it exported for a model
with LoRA layers had the names of those layers, which nothing reads back.

Run as a script, this file is one such run: test_deepspeed.py OUT STRATEGY RESUME LORA INFCTX."""
import importlib.util
import pathlib
import shutil
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec('deepspeed') is None,
                                reason='needs a GPU and DeepSpeed')


def train(out, strategy, resume='', lora=False, infctx=False):
    """A run in a process of its own, as DeepSpeed wants it: two epochs of four steps, a checkpoint after each."""
    done = subprocess.run([sys.executable, __file__, str(out), strategy, str(resume), str(int(lora)), str(int(infctx))],
                          capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]


def weights(folder):
    """What the run trains, as its checkpoint holds it."""
    name = 'adapter_model.bin' if (folder / 'adapter_model.bin').is_file() else 'model.pth'
    return torch.load(folder / name, map_location='cpu')


@pytest.mark.parametrize('strategy, lora, infctx', [
    ('deepspeed_stage_2', False, False), ('deepspeed_stage_2', True, False),
    ('deepspeed_stage_3', False, False), ('deepspeed_stage_3', True, False), ('deepspeed_stage_3', False, True)])
def test_a_resumed_run_is_the_uninterrupted_one(tmp_path, strategy, lora, infctx):
    whole, resumed = tmp_path / 'whole', tmp_path / 'resumed'
    train(whole, strategy, lora=lora, infctx=infctx)
    shutil.copytree(whole / 'rwkv7-epoch1', resumed / 'rwkv7-epoch1')
    train(resumed, strategy, resumed / 'rwkv7-epoch1', lora, infctx)
    first, a, b = weights(whole / 'rwkv7-epoch1'), weights(whole / 'rwkv7-epoch2'), weights(resumed / 'rwkv7-epoch2')
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], first[k]) for k in a)   # the second epoch trained
    if lora and strategy == 'deepspeed_stage_3':   # the whole model that is exported there: the LoRA merged, the base model's names
        from test_training_fixes import tiny_rwkv
        from rwkvtune.models.auto_model import AutoModel
        assert set(torch.load(whole / 'rwkv7-epoch2' / 'model.pth', map_location='cpu')) == set(tiny_rwkv().state_dict())
        AutoModel.from_pretrained(str(whole / 'rwkv7-epoch2' / 'model.pth'))


if __name__ == '__main__':
    import types

    from datasets import Dataset

    from rwkvtune.peft import LoraConfig, get_peft_model
    from rwkvtune.training.sft_config import SFTConfig
    from rwkvtune.training.sft_trainer import SFTTrainer
    from test_training_fixes import tiny_rwkv, token_rows

    out, strategy, resume, lora, infctx = sys.argv[1], sys.argv[2], sys.argv[3] or None, sys.argv[4] == '1', sys.argv[5] == '1'
    config = SFTConfig(accelerator='gpu', devices=1, strategy=strategy, precision='bf16', ctx_len=16, micro_bsz=1, epoch_count=2,
                       lr_init=1e-2, lr_final=1e-2, warmup_steps=0, grad_cp=0, dataloader_shuffle=False, epoch_save=1,
                       save_total_limit=0, proj_dir=out, resume_from_checkpoint=resume,
                       **(dict(train_type='infctx', chunk_ctx=8) if infctx else {}))
    model = tiny_rwkv()
    if lora:
        torch.manual_seed(1)
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8))
        config.use_lora = True
    SFTTrainer(model=model, args=config, train_dataset=Dataset.from_list(token_rows(4)),
               processing_class=types.SimpleNamespace()).train()
    assert pathlib.Path(out, 'rwkv7-epoch2').is_dir()
