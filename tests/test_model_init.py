"""The initial values of an RWKV-7 are those of the element-by-element loops of the official code, and building a model
does not take a call into PyTorch per element: a pretrained 1.5B spent 27 of its 33 s of loading there (2026-12-22). CPU."""
import pytest
import torch
from torch.overrides import TorchFunctionMode

from rwkvtune.models.configuration import RWKVConfig
from rwkvtune.models.rwkv7.model import RWKV7Model


def build(C, layers=3, head=32):
    return RWKV7Model(RWKVConfig(n_layer=layers, n_embd=C, vocab_size=32, head_size_a=head))


def loops(C, N, layer, layers):
    """The official loops."""
    ratio_0_to_1, ratio_1_to_almost0 = layer / (layers - 1), 1.0 - (layer / layers)
    ddd = torch.ones(1, 1, C)
    for i in range(C):
        ddd[0, 0, i] = i / C
    www, zigzag, linear = torch.zeros(C), torch.zeros(C), torch.zeros(C)
    for n in range(C):
        linear[n] = n / (C - 1) - 0.5
        zigzag[n] = ((n % N) - ((N - 1) / 2)) / ((N - 1) / 2)
        zigzag[n] = zigzag[n] * abs(zigzag[n])
        www[n] = -6 + 6 * (n / (C - 1)) ** (1 + 1 * ratio_0_to_1 ** 0.3)
    att = {f'x_{n}': 1.0 - torch.pow(ddd, p * ratio_1_to_almost0)
           for n, p in (('r', 0.2), ('w', 0.9), ('k', 0.7), ('v', 0.7), ('a', 0.9), ('g', 0.2))}
    att['w0'] = www.reshape(1, 1, C) + 0.5 + zigzag * 2.5
    att['a0'] = torch.zeros(1, 1, C) - 0.19 + zigzag * 0.3 + linear * 0.4
    att['k_k'] = torch.zeros(1, 1, C) + 0.71 - linear * 0.1
    if layer:
        att['v0'] = torch.zeros(1, 1, C) + 0.73 - linear * 0.4
    return {**{f'att.{k}': v for k, v in att.items()}, 'ffn.x_k': 1.0 - torch.pow(ddd, ratio_1_to_almost0 ** 4)}


@pytest.mark.parametrize('C, head', [(64, 32), (192, 64), (768, 64)])
def test_initial_values_are_those_of_the_loops(C, head):
    for i, block in enumerate(build(C, head=head).blocks):
        have = dict(block.named_parameters())
        for name, want in loops(C, head, i, 3).items():
            assert torch.equal(have[name], want) and have[name].dtype == want.dtype, (i, name)


def test_building_a_wide_model_takes_no_more_calls():
    class Count(TorchFunctionMode):
        n = 0

        def __torch_function__(self, func, types, args=(), kwargs=None):
            self.n += 1
            return func(*args, **(kwargs or {}))
    calls = []
    for C in (64, 512):
        with Count() as count:
            build(C)
        calls.append(count.n)
    assert calls[1] < calls[0] + 64 and calls[0] < 1000, calls   # a loop over the 448 more channels would show
