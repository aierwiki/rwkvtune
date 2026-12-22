"""Loading a model: the parameters are the tensors of the file, bit for bit, whichever way it is read, and nothing of the
model depends on the file afterwards. CPU; the last test needs a GPU."""
import os
import random

import pytest
import torch

from rwkvtune.data.tokenizers import rwkv_tokenizer
from rwkvtune.models import auto_model
from rwkvtune.models.auto_model import AutoModel, read_pth
from rwkvtune.models.configuration import RWKVConfig
from rwkvtune.models.rwkv7.model import RWKV7Model

CONFIG = dict(n_layer=2, n_embd=64, vocab_size=96, head_size_a=32)
FORMATS = ['pth', 'safetensors']
DTYPES = {'fp32': torch.float32, 'bf16': torch.bfloat16}
OPTIONS = [{}, {'low_cpu_mem_usage': True}]


@pytest.fixture
def model():
    torch.manual_seed(3)
    m = RWKV7Model(RWKVConfig(**CONFIG))
    with torch.no_grad():
        for p in m.parameters():
            p.normal_()
    return m


def directory(path, model, fmt, leave_out=()):
    model.config.save_pretrained(str(path))
    state = {k: v.clone() for k, v in model.state_dict().items() if k not in leave_out}
    if fmt == 'pth':
        torch.save(state, path / 'model.pth')
    else:
        from safetensors.torch import save_file
        save_file(state, str(path / 'model.safetensors'))
    return path


def same(model, state, dtype):
    own = model.state_dict()
    return own.keys() == state.keys() and all(torch.equal(own[k], v.to(dtype)) and own[k].dtype == dtype
                                              for k, v in state.items())


def zero(path):
    """Write zeros over a file, in place."""
    n = os.path.getsize(path)
    with open(path, 'r+b') as f:
        f.write(bytes(n))


@pytest.mark.parametrize('fmt', FORMATS)
@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('options', OPTIONS)
def test_a_directory(tmp_path, model, fmt, dtype, options):
    want = model.state_dict()
    path = directory(tmp_path, model, fmt)
    m = AutoModel.from_pretrained(str(path), dtype=dtype, **options)
    zero(path / f'model.{fmt}')   # the parameters are the model's own
    assert same(m, want, DTYPES[dtype])
    assert all(p.requires_grad and p.is_contiguous() for p in m.parameters())


@pytest.mark.parametrize('dtype', DTYPES)
def test_an_official_file(tmp_path, model, dtype):
    torch.save(model.state_dict(), tmp_path / 'rwkv.pth')
    m = AutoModel.from_pretrained(str(tmp_path / 'rwkv.pth'), dtype=dtype)
    zero(tmp_path / 'rwkv.pth')
    assert same(m, model.state_dict(), DTYPES[dtype])


@pytest.mark.parametrize('options', OPTIONS)
def test_what_a_file_does_not_hold_keeps_its_initial_value(tmp_path, model, options):
    gone = 'blocks.1.att.w0'
    path = str(directory(tmp_path, model, 'pth', leave_out=(gone,)))
    m = AutoModel.from_pretrained(path, **options)
    want = {**model.state_dict(), gone: RWKV7Model(RWKVConfig(**CONFIG)).blocks[1].att.w0.data}
    assert same(m, want, torch.float32)


@pytest.mark.parametrize('options', OPTIONS)
def test_the_other_ways_weights_are_stored(tmp_path, model, options):
    """What RWKV7Model.load_state_dict sorts out: an embedding stored normalized (no ``ln0``), a flat ``r_k``, the ``v``
    parameters of the first layer that official files have and no model uses."""
    state = model.state_dict()
    normalized = {k: v for k, v in state.items() if '.ln0.' not in k}
    flat = {k: v.flatten() if k.endswith('.r_k') else v for k, v in state.items()}
    more = {**state, **{f'blocks.0.att.v{i}': torch.zeros(2, 2) for i in range(3)}}
    initial = RWKV7Model(RWKVConfig(**CONFIG)).state_dict()
    model.config.save_pretrained(str(tmp_path))
    for stored, skips in ((normalized, True), (flat, False), (more, False)):
        torch.save(stored, tmp_path / 'model.pth')
        m = AutoModel.from_pretrained(str(tmp_path), **options)
        assert m.blocks[0].skip_ln0 is skips and m._emb_preprocessed is skips
        unused = {k: v for k, v in initial.items() if skips and '.ln0.' in k}
        assert same(m, {**state, **unused}, torch.float32)


@pytest.mark.parametrize('options', OPTIONS)
def test_a_tensor_of_another_shape_is_an_error(tmp_path, model, options):
    state = model.state_dict()
    state['head.weight'] = state['head.weight'][:-1].clone()
    model.config.save_pretrained(str(tmp_path))
    torch.save(state, tmp_path / 'model.pth')
    with pytest.raises(RuntimeError, match='head.weight'):
        AutoModel.from_pretrained(str(tmp_path), **options)


@pytest.mark.parametrize('zipped', [True, False])
def test_reading_mapped_and_copied(tmp_path, model, zipped):
    torch.save(model.state_dict(), tmp_path / 'm.pth', _use_new_zipfile_serialization=zipped)
    a, b = (read_pth(str(tmp_path / 'm.pth'), mapped=mapped, weights_only=True) for mapped in (True, False))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_what_is_drawn_after_loading(tmp_path, model):
    """LoRA weights and the order of the data are drawn after a model was loaded: for the same seed they stay the same
    from version to version, so loading a directory draws the initial values it does not need unless told not to."""
    path = str(directory(tmp_path, model, 'pth'))

    def drawn(make):
        torch.manual_seed(11)
        make()
        return torch.rand(4)
    assert torch.equal(drawn(lambda: AutoModel.from_pretrained(path)), drawn(lambda: RWKV7Model(RWKVConfig(**CONFIG))))
    assert torch.equal(drawn(lambda: AutoModel.from_pretrained(path, low_cpu_mem_usage=True)), drawn(lambda: None))


def test_the_tokenizer_takes_the_longest_match_and_tokens_can_be_added():
    vocab = os.path.join(os.path.dirname(rwkv_tokenizer.__file__), 'vocab', 'rwkv_vocab_v20230424.txt')
    tok = rwkv_tokenizer.TRIE_TOKENIZER(vocab)

    def longest(src):
        out, i = [], 0
        while i < len(src):
            n = next(n for n in range(min(len(src) - i, 128), 0, -1) if src[i:i + n] in tok.token2idx)
            out.append(tok.token2idx[src[i:i + n]])
            i += n
        return out
    rng = random.Random(5)
    words = list(tok.token2idx)
    texts = [b''.join(rng.choice(words) for _ in range(40)) for _ in range(40)] + [bytes(range(256))]
    assert all(tok.encodeBytes(s) == longest(s) for s in texts)
    node = tok.root
    for ch in b'<|':
        node = node.to[ch]
    leaf = next(w for w in words if tok.root.find_longest(w)[1].to is rwkv_tokenizer.NO_CHILD)
    for i, new in enumerate((b'<|im_start|>', leaf + b'\x00<new>')):   # below a node with children, below one without
        tok.token2idx[new] = 70000 + i
        tok.root.add(new, val=(new, 70000 + i))
        assert tok.encodeBytes(b'a' + new + b'a') == longest(b'a' + new + b'a') and 70000 + i in tok.encodeBytes(new)
    assert all(tok.encodeBytes(s) == longest(s) for s in texts)


def test_only_an_nvidia_gpu_gets_weights_from_the_pages_of_the_file(monkeypatch):
    monkeypatch.setattr(torch.version, 'hip', None)
    assert [auto_model._straight_to(d) for d in ('cuda', torch.device('cuda', 1), 'cpu', None, 'mps', 'npu:0')] == [
        True, True, False, False, False, False]
    monkeypatch.setattr(torch.version, 'hip', '6.4')
    assert not auto_model._straight_to('cuda')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
@pytest.mark.parametrize('fmt', ['official'] + FORMATS)
@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('options', OPTIONS)
def test_onto_a_gpu(tmp_path, model, fmt, dtype, options):
    if fmt == 'official':
        path = tmp_path / 'rwkv.pth'
        torch.save(model.state_dict(), path)
    else:
        path = directory(tmp_path, model, fmt)
    m = AutoModel.from_pretrained(str(path), device='cuda', dtype=dtype, **options)
    assert all(p.is_cuda for p in m.parameters())
    assert same(m.cpu(), model.state_dict(), DTYPES[dtype])
