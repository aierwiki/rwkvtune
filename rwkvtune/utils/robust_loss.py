"""Cross-entropy that does not chase the targets a model finds nearly impossible.

Plain cross-entropy grows without bound as the probability p of a target token goes to 0, so the few targets that are
wrong, ambiguous or out of reach take most of the gradient. Two published losses keep it for the rest and bound that tail
(per token; a gradient is given as a share of cross-entropy's):

    huber:K   -log p for p >= K, below K the tangent -log K + 1 - p / K: gradient min(1, p / K).
              (partially Huberised cross-entropy, Menon et al., ICLR 2020; K = 1 / tau)
    gce:Q     (1 - p ** Q) / Q: gradient p ** Q. Q -> 0 is cross-entropy, Q = 1 is 1 - p.
              (generalised cross-entropy, Zhang and Sabuncu, NeurIPS 2018)

Their values are smaller than cross-entropy's and compare only with each other. For late fine-tuning on data with noisy
labels; from scratch, where every target starts out improbable, they learn slowly.
"""
import math

import torch
import torch.nn.functional as F

NAMES = ('huber', 'gce')


def parse(spec):
    """"huber:0.05" / "gce:0.5" -> (name, value); None, "" -> None (cross-entropy). Also takes a parsed pair."""
    if not spec:
        return None
    if isinstance(spec, tuple):
        name, value = spec
    else:
        name, _, value = str(spec).partition(':')
    try:
        value = float(value)
    except ValueError:
        value = 0.0
    if name not in NAMES or not 0 < value <= 1:
        raise ValueError(f'robust loss {spec!r}: "huber:K" or "gce:Q" with a number above 0, at most 1')
    return name, value


def robust(ce, spec):
    """The robust loss of every token from its cross-entropy ``ce`` (any shape). spec: as ``parse`` takes it."""
    spec = parse(spec)
    if spec is None:
        return ce
    name, value = spec
    if name == 'gce':
        return -torch.expm1(-value * ce) / value
    edge = -math.log(value)
    return torch.where(ce <= edge, ce, edge + 1 - torch.exp(edge - ce))   # p / K = exp(edge - ce)


class RobustCrossEntropy(torch.nn.Module):
    """``nn.CrossEntropyLoss(ignore_index=...)`` (the mean over the counted tokens) with the robust loss of each."""

    def __init__(self, spec, ignore_index=-100):
        super().__init__()
        self.spec, self.ignore_index = parse(spec), ignore_index

    def forward(self, logits, labels):
        ce = F.cross_entropy(logits, labels, ignore_index=self.ignore_index, reduction='none')
        return robust(ce, self.spec).sum() / (labels != self.ignore_index).sum()


def criterion(spec, ignore_index=-100):
    """The mean loss of a text trainer: torch's own cross-entropy when spec is None."""
    return RobustCrossEntropy(spec, ignore_index) if parse(spec) else torch.nn.CrossEntropyLoss(ignore_index=ignore_index)
