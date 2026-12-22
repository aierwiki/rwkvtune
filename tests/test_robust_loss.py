"""Cross-entropy with a bounded tail (utils/robust_loss.py): values, gradients, and the trainers that take it."""
import math

import pytest
import torch
import torch.nn.functional as F

from rwkvtune.training.pretrain_config import PretrainConfig
from rwkvtune.training.sft_config import SFTConfig
from rwkvtune.utils.robust_loss import RobustCrossEntropy, criterion, parse, robust
from rwkvtune.vision.reader.model import answer_loss
from rwkvtune.vision.reader.train import parse_args

READER = ['--data', 'x', '--out', 'y', '--rwkv', 'r', '--qwen', 'q']
P = torch.tensor([1e-6, 1e-3, 0.01, 0.049, 0.05, 0.2, 0.7, 1.0], dtype=torch.float64)


def share(spec):
    """The gradient of every token as a share of cross-entropy's."""
    ce = (-P.log()).requires_grad_()
    robust(ce, spec).sum().backward()
    return ce.grad


def test_values_and_gradients():
    ce = -P.log()
    assert robust(ce, None) is ce and robust(ce, '') is ce
    h = robust(ce, 'huber:0.05')
    assert torch.equal(h[4:], ce[4:]) and torch.allclose(h[:4], -math.log(0.05) + 1 - P[:4] / 0.05)
    assert torch.allclose(share('huber:0.05'), (P / 0.05).clamp(max=1))
    assert torch.allclose(robust(ce, 'gce:0.5'), (1 - P ** 0.5) / 0.5)
    assert torch.allclose(share('gce:0.5'), P ** 0.5) and torch.allclose(share('gce:1'), P)
    assert torch.allclose(robust(ce, 'gce:1e-9'), ce, atol=1e-6)          # Q -> 0: cross-entropy
    big = robust(torch.tensor([200.0, 1e4], requires_grad=True), 'huber:0.05')
    assert torch.isfinite(big).all() and float(big.max()) < 4.0           # a probability of 0 costs a finite amount
    big.sum().backward()


@pytest.mark.parametrize('spec', ['huber', 'huber:0', 'huber:x', 'gce:-1', 'gce:1.5', 'mae:1', ('gce', 2)])
def test_bad_options(spec):
    with pytest.raises(ValueError):
        parse(spec)
    if isinstance(spec, str):
        for config in (SFTConfig, PretrainConfig):
            with pytest.raises(ValueError):
                config(robust_loss=spec)
        with pytest.raises(SystemExit):
            parse_args([*READER, '--robust-loss', spec])


def test_options():
    assert parse_args(READER).robust_loss is None and SFTConfig().robust_loss is None and PretrainConfig().robust_loss is None
    assert parse(parse_args([*READER, '--robust-loss', 'huber:0.05']).robust_loss) == ('huber', 0.05) == parse(('huber', 0.05))


def test_text_criterion():
    torch.manual_seed(0)
    logits, labels = torch.randn(9, 11, requires_grad=True), torch.randint(0, 11, (9,))
    labels[[0, 4]] = -100
    assert type(criterion(None)) is torch.nn.CrossEntropyLoss and criterion(None).ignore_index == -100
    ce = F.cross_entropy(logits, labels, ignore_index=-100)
    assert torch.allclose(RobustCrossEntropy('gce:1e-6')(logits, labels), ce, atol=1e-4)
    p = logits.softmax(-1)[torch.arange(9), labels.clamp(min=0)][labels != -100]
    assert torch.allclose(criterion('gce:0.5')(logits, labels), ((1 - p ** 0.5) / 0.5).mean())
    grad, = torch.autograd.grad(criterion('huber:0.1')(logits, labels), logits)
    assert not grad[[0, 4]].any() and grad[1].any()


@pytest.mark.parametrize('turn_power', [None, 0.5])
def test_answer_loss(turn_power):
    """The reader's loss: per answer the sum over its tokens, in one answer and in several of a row."""
    torch.manual_seed(1)
    W = torch.randn(7, 13, dtype=torch.float64)
    h, idx = torch.randn(2, 10, 7, dtype=torch.float64), torch.randint(0, 13, (2, 10))
    tgt, masks = [(3, 4), (2, 7)], [None, [1, 1, 0, 0, 1, 1, 1]]
    run = lambda spec: answer_loss(lambda x: x @ W, h, tgt, idx, masks, 0.5, turn_power, spec)[0]
    assert torch.equal(run(None), answer_loss(lambda x: x @ W, h, tgt, idx, masks, 0.5, turn_power)[0])
    assert torch.allclose(run('gce:1e-9'), run(None), atol=1e-5)
    for spec in ('huber:0.05', 'gce:0.5'):
        ce = [robust(F.cross_entropy((h[i, s - 1:s - 1 + n] @ W).float(), idx[i, s:s + n], reduction='none'), spec) for i, (s, n) in enumerate(tgt)]
        many = ce[1][:2].sum() + ce[1][4:].sum() if turn_power is None else None
        second = many / 5 ** 0.5 if turn_power is None else (ce[1][:2].sum() / 2 ** 0.5 + ce[1][4:].sum() / 3 ** 0.5) / 2 ** 0.5
        assert torch.allclose(run(spec), (ce[0].sum() / 2 + second) / 2)
