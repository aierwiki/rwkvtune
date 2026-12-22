"""Gradient checkpointing of some blocks (``grad_ckpt_layers``, ``config.grad_cp_layers``): the same loss and gradients, bit for
bit, whatever is recomputed; the first blocks are the recomputed ones; the budget rule keeps as much as fits."""
import pytest
import torch

from rwkvtune.models.rwkv7 import model as rwkv7_model
from rwkvtune.models.rwkv7.model import blocks_to_recompute

from test_vision_reader import C, L, tiny_rwkv


def test_budget_rule_keeps_as_many_blocks_as_fit():
    for n_layer in (1, 12, 24, 61):
        for keep in (0, 1, 1500, 3400, 9000):
            last = 0
            for tokens in list(range(1, 60)) + list(range(100, 12000, 37)):
                n = blocks_to_recompute(tokens, keep, n_layer)
                assert 0 <= n <= n_layer and (n == 0) == (tokens <= keep) and n >= last
                assert (n_layer - n) * tokens <= keep * n_layer                       # what is kept fits the budget
                assert n == 0 or (n_layer - n + 1) * tokens > keep * n_layer          # and one block more would not
                last = n
    assert blocks_to_recompute(4000, 0, 24) == 24   # nothing fits: all of them


def run(monkeypatch, train=False, **kw):
    """(hidden states, gradients, layers recomputed) of one forward and backward."""
    rwkv, seen = tiny_rwkv(), []
    checkpoint = rwkv7_model.torch_checkpoint
    monkeypatch.setattr(rwkv7_model, 'torch_checkpoint',
                        lambda block, *a, **k: (seen.append(block.layer_id), checkpoint(block, *a, **k))[1])
    rwkv.requires_grad_(True).train(train)
    for k, v in kw.pop('config', {}).items():
        setattr(rwkv.config, k, v)
    x = torch.randn(2, 32, C, generator=torch.Generator().manual_seed(1)).requires_grad_(True)
    h = rwkv.forward_from_embeddings(x, return_hidden=True, **kw)
    (h * torch.randn(h.shape, generator=torch.Generator().manual_seed(2))).sum().backward()
    monkeypatch.setattr(rwkv7_model, 'torch_checkpoint', checkpoint)
    return h.detach(), {'x': x.grad, **{n: p.grad for n, p in rwkv.named_parameters() if p.grad is not None}}, seen


def test_recomputing_some_blocks_changes_no_bit(monkeypatch):
    h0, g0, seen = run(monkeypatch, grad_ckpt=False)
    assert seen == [] and len(g0) > 40
    for n in (-1, 0, 1, L - 1, L):
        h, g, seen = run(monkeypatch, grad_ckpt=True, grad_ckpt_layers=n)
        assert seen == list(range(L if n < 0 else n))   # the first blocks: backward has freed the kept ones by then
        assert torch.equal(h, h0) and g.keys() == g0.keys() and all(torch.equal(g[k], g0[k]) for k in g0)
    assert run(monkeypatch, grad_ckpt=True)[2] == list(range(L))    # as before: all
    assert run(monkeypatch, grad_ckpt=False, grad_ckpt_layers=1)[2] == []


@pytest.mark.parametrize('config,train,want', [
    ({'grad_cp': 1}, True, L), ({'grad_cp': 1, 'grad_cp_layers': 1}, True, 1), ({'grad_cp': 1, 'grad_cp_layers': 1}, False, 0),
    ({'grad_cp': 0, 'grad_cp_layers': 1}, True, 0), ({'grad_cp': 1, 'grad_cp_layers': -1}, True, L)])
def test_the_model_config_sets_it_for_training(monkeypatch, config, train, want):
    assert run(monkeypatch, train=train, config=config)[2] == list(range(want))


def test_trainer_configs_carry_it():
    from rwkvtune.models.rwkv7.config import SimpleTrainConfig
    from rwkvtune.training.grpo_config import GRPOConfig
    from rwkvtune.training.pretrain_config import PretrainConfig
    from rwkvtune.training.sft_config import SFTConfig
    for cls in (SimpleTrainConfig, SFTConfig, PretrainConfig, GRPOConfig):
        assert cls.__dataclass_fields__['grad_cp_layers'].default == -1


def test_pipeline_stages_follow_the_budget():
    from types import SimpleNamespace

    from rwkvtune.vision.reader.pipeline import Pipeline
    stages = SimpleNamespace(P=2, bounds=[(0, 10), (10, 24)], inflight=1)
    on, off = SimpleNamespace(grad_ckpt=True), SimpleNamespace(grad_ckpt=False)
    count = Pipeline.recompute
    assert count(stages, off, 4000, 1500) == [0, 0]
    assert count(stages, on, 1500, 1500) == [0, 0]
    assert count(stages, on, 4000, 1500) == [10 - 3, 14 - 5]
    stages.inflight = 4   # several micro-batches wait for their backward on stage 0: all of its blocks
    assert count(stages, on, 1000, 1500) == [10, 0] and count(stages, on, 4000, 1500) == [10, 9]
