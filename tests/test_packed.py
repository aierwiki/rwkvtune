"""Batches without their padding (models/rwkv7/packed.py): the lists the kernels work from; on a GPU, that every kind of block
computes what it computes with padding, up to rounding, which is judged by the distance to the same pass in fp32."""
import copy
import random

import pytest
import torch

from rwkvtune.models.rwkv7 import model as rwkv7_model
from rwkvtune.models.rwkv7 import packed
from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.models.rwkv7.model import RWKV7Block, RWKV7Model
from rwkvtune.models.rwkv7.operators import fused_block, fused_tmix
from rwkvtune.models.rwkv7.packed import PackedRows

from test_fused_block import KINDS, add_lora
from test_image_context import adapter
from test_vision_reader import C, FakeTower, L, tiny_rwkv

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA/ROCm GPU')
BF = torch.bfloat16


@pytest.fixture(autouse=True)
def restore():
    yield
    RWKV7Model.packed_rows = RWKV7Block.fused_block = None


# ------------------------------------------------------------------------------------------------ the lists
def check_lists(lengths, T, adapters):
    """PackedRows against its definition, position by position."""
    p = PackedRows(lengths, T, [torch.tensor(at, dtype=torch.long) for at in adapters])
    owner = {q: j for j, at in enumerate(adapters) for q in at}
    real = [i * T + t for i, n in enumerate(lengths) for t in range(n)]
    order = sorted(real, key=lambda q: owner.get(q, len(adapters)))   # stable: each group in the batch's order
    row = {q: r for r, q in enumerate(order)}
    assert p.order.tolist() == order
    prev, after, time, start, chunk = (t.tolist() for t in p.lists)
    assert all(t.dtype == torch.int32 for t in (*p.lists, p.slot))
    assert prev == [row[q - 1] if q % T else -1 for q in order]
    assert after == [row.get(q + 1, -1) if (q + 1) % T else -1 for q in order]
    assert p.cuts == [sum(map(len, adapters[:j])) for j in range(len(adapters) + 1)]
    assert p.slot.tolist() == [r if r < p.cuts[-1] else -1 for r in range(len(order))]
    seqs, chunks = [time[a:b] for a, b in zip(start, start[1:])], 0
    assert all(len(rows) % 4 == 0 and rows[-4] >= 0 for rows in seqs) and start[-1] == len(time)
    seqs = [[r for r in rows if r >= 0] for rows in seqs]
    for rows, c in zip(seqs, chunk):
        i = order[rows[0]] // T
        assert [order[r] for r in rows] == [i * T + t for t in range(lengths[i])]
        assert c == chunks
        chunks += -(-len(rows) // 16)
    assert sorted(map(len, seqs), reverse=True) == [len(s) for s in seqs] and sum(map(len, seqs)) == len(order)
    assert len(chunk) == len(seqs) == sum(n > 0 for n in lengths) and p.sizes == [max(lengths), chunks]
    x = torch.randn(len(lengths), T, 3)
    back = p.unpack(p.pack(x))
    real = torch.arange(T) < torch.tensor(lengths)[:, None]
    assert torch.equal(back[real], x[real]) and not back[~real].any()


def test_lists():
    check_lists([5, 2, 7], 8, [[2, 3, 17, 18, 19], [8]])
    check_lists([8, 8], 8, [])
    check_lists([1], 1, [[0]])
    check_lists([0, 33, 0, 16], 48, [[48, 49, 50]])
    rng = random.Random(0)
    for _ in range(50):
        T = rng.randint(1, 70)
        lengths = [rng.randint(0, T) for _ in range(rng.randint(1, 6))]
        lengths[rng.randrange(len(lengths))] = rng.randint(1, T)
        kind = {i * T + t: rng.choice((0, 1, 2)) for i, n in enumerate(lengths) for t in range(n)}
        check_lists(lengths, T, [[q for q in kind if kind[q] == j] for j in range(rng.randint(0, 2))])


def test_positions_behind_the_end_are_refused():
    with pytest.raises(AssertionError, match='works on padding'):
        PackedRows([3, 8], 8, [torch.tensor([2, 3])])


def test_the_switch_leaves_cpu_models_alone(monkeypatch):
    model, x = tiny_rwkv(), torch.randn(2, 32, C)
    ref = model.forward_from_embeddings(x)
    monkeypatch.setattr(packed, 'PackedRows', None)
    assert not packed.packing(model) and not packed.packing(object())
    for on in (False, True):
        RWKV7Model.packed_rows = on
        assert packed.packing(model) == on
        assert torch.equal(ref, model.forward_from_embeddings(x, lengths=[7, 32]))
    RWKV7Model.packed_rows = None
    monkeypatch.setenv('RWKVTUNE_PACKED', '1')
    assert packed.packing(model) and not packed.packing(object())


def test_collators_hand_over_the_lengths():
    from types import SimpleNamespace
    from rwkvtune.training.pretrain_trainer import PretrainTrainer
    from rwkvtune.training.sft_trainer import SFTTrainer
    rows = [{'input_ids': list(range(1, n + 1)), 'labels': list(range(1, n + 1))} for n in (5, 40, 23)]
    this = SimpleNamespace(config=SimpleNamespace(ctx_len=32), model=RWKV7Model, vision_model=False, vision_recipe=None)
    for cls, want, T in ((SFTTrainer, [5, 32, 23], 32), (PretrainTrainer, [5, 40, 23], 48)):
        RWKV7Model.packed_rows = False
        off = cls._collate_fn(this, rows)
        RWKV7Model.packed_rows = True
        on = cls._collate_fn(this, rows)
        assert 'lengths' not in off and on.pop('lengths') == want and off.keys() == on.keys()
        assert on['input_ids'].shape == (3, T) and all(torch.equal(on[k], off[k]) for k in on)


# ------------------------------------------------------------------------------------------------ whole passes
LENGTHS, T = [30, 21, 48, 7], 48
AT = [[(0, 3, 15), (1, 2, 9), (2, 20, 44)], [(0, 15, 20), (1, 9, 11), (2, 44, 47), (3, 0, 7)]]   # (row, from, to) per adapter


@pytest.fixture
def seen(monkeypatch):
    """The shapes of the inputs that blocks are computed for in one call."""
    shapes, f = [], fused_block._Block.forward
    monkeypatch.setattr(fused_block._Block, 'forward', staticmethod(lambda ctx, c, keep, x, *a: (shapes.append(tuple(x.shape)), f(ctx, c, keep, x, *a))[1]))
    return shapes


def setup(kind):
    k, model = KINDS[kind], tiny_rwkv()
    if 'lora' in k:
        add_lora(model, k['lora'])
    model.to(BF)
    for n, p in model.named_parameters():
        p.requires_grad_('lora_' in n or ('train' in k and n.endswith(k['train'])))
    masks, loras = [None, None], [None, None]
    for j, rank in enumerate(k.get('img', ())):
        if rank:
            masks[j], loras[j] = torch.zeros(len(LENGTHS), T, dtype=torch.bool), adapter(rank, j, (1.0, 0.5)[j])
            for i, a, b in AT[j]:
                masks[j][i, a:b] = True
    x = (torch.randn(len(LENGTHS), T, C, generator=torch.Generator().manual_seed(3)) * 0.5).to(BF)
    return model, x, masks, loras


def run(case, on, device='cuda', dtype=BF, ckpt=False, x_grad=True, lengths=LENGTHS, **kw):
    """(output, {name: gradient}, the context) of a loss over the positions that exist."""
    model, x, masks, loras = copy.deepcopy(case)
    model, loras = model.to(device, dtype), [None if m is None else m.to(device) for m in loras]
    x = x.to(device, dtype).requires_grad_(x_grad)
    img = None
    if any(m is not None for m in loras) or kw:
        img = ImageContext(mask=masks[0], lora=loras[0], mask2=masks[1], lora2=loras[1], device=device, **kw)
    RWKV7Model.packed_rows, RWKV7Block.fused_block = on, device == 'cuda'
    h = model.forward_from_embeddings(x, img=img, return_hidden=True, grad_ckpt=ckpt, lengths=lengths)
    real = (torch.arange(T) < torch.tensor(lengths)[:, None])[..., None]
    weight = torch.randn(h.shape, generator=torch.Generator().manual_seed(6)) * real
    (h.float() * weight.to(device)).sum().backward()
    grads = {'x': x.grad} if x_grad else {}
    for k, m in enumerate((model, *loras)):
        if m is not None:
            grads.update({f'{k}.{n}': p.grad for n, p in m.named_parameters() if p.grad is not None})
    return h.detach(), grads, img


def errors(got, ref):
    """Relative distance of the output (where there are positions) and of every gradient."""
    real = torch.arange(T) < torch.tensor(LENGTHS)[:, None]
    a, b = {'h': got[0].cpu()[real], **got[1]}, {'h': ref[0][real], **ref[1]}
    assert a.keys() == b.keys() and len(a) > 1
    return {n: ((a[n].float().cpu() - b[n]).norm() / b[n].norm()).item() for n in a}


def same(a, b):
    assert torch.equal(a[0], b[0]) and a[1].keys() == b[1].keys()
    assert [n for n in a[1] if not torch.equal(a[1][n], b[1][n])] == []


@gpu
@pytest.mark.parametrize('kind', list(KINDS))
def test_as_close_to_fp32_as_the_padded_batch(kind, seen):
    case = setup(kind)
    ref = run(case, False, 'cpu', torch.float32)
    padded = errors(run(case, False), ref)
    assert seen == [(len(LENGTHS), T, C)] * L
    seen.clear()
    got = run(case, True)
    assert seen == [(1, sum(LENGTHS), C)] * L
    assert not got[0][torch.arange(T) >= torch.tensor(LENGTHS)[:, None]].any()
    rows = errors(got, ref)
    mean = lambda e: sum(e.values()) / len(e)
    print(kind, f'mean error: padded {mean(padded):.5f}, without padding {mean(rows):.5f}')
    assert mean(rows) < 1.15 * mean(padded) and mean(padded) < 0.05
    assert {n: (rows[n], padded[n]) for n in rows if rows[n] > 2 * padded[n] + 1e-3} == {}
    # and the same bits, whatever is kept or computed again
    same(got, run(case, True, ckpt=True))
    if len(ref[1]) > 1:
        a, b = run(case, True, x_grad=False), run(case, True, ckpt=True, x_grad=False)
        same(a, b)
        assert torch.equal(a[0], got[0]) and all(torch.equal(g, got[1][n]) for n, g in a[1].items())


@gpu
def test_kept_states(monkeypatch):
    case = setup('both adapters')
    got = run(case, True)
    monkeypatch.setattr(fused_tmix, 'KEEP_STATES', True)
    same(got, run(case, True))


@gpu
@pytest.mark.parametrize('kind', ['frozen', 'weights'])
def test_full_sequences_are_the_padded_batch_bit_for_bit(kind):
    """Products of the same shape, rows in the same order: nothing can differ but the gradients, which are added up in
    another way. The last chunk is padding: a batch without any is not packed."""
    case, n = setup(kind), [32] * len(LENGTHS)
    model, x = case[0].cuda(), case[1].cuda()
    with torch.no_grad():
        RWKV7Block.fused_block, RWKV7Model.packed_rows = True, False
        ref = model.forward_from_embeddings(x[:, :32], return_hidden=True)
        RWKV7Model.packed_rows = True
        h = model.forward_from_embeddings(x, return_hidden=True, lengths=n)
        assert torch.equal(h[:, :32], ref) and not h[:, 32:].any()


@gpu
def test_what_an_image_context_adds_and_keeps():
    case = setup('both adapters')
    vec = torch.randn(len(LENGTHS), T, C, generator=torch.Generator().manual_seed(5)) * (torch.arange(T) < 7)[:, None]
    out = {}
    for name, on, device, dtype in (('ref', False, 'cpu', torch.float32), ('padded', False, 'cuda', BF), ('rows', True, 'cuda', BF)):
        v = vec.to(device, dtype, copy=True).requires_grad_(True)
        h, g, img = run(case, on, device, dtype, inject={1: v}, collect=True)
        assert len(img.hidden) == L and torch.equal(img.hidden[-1], h) and all(t.shape == h.shape for t in img.hidden)
        out[name] = h, {**g, 'v': v.grad, **{f'h{i}': t for i, t in enumerate(img.hidden[:-1])}}
    real = (torch.arange(T) < torch.tensor(LENGTHS)[:, None])[..., None]
    for h, g in out.values():
        for i in range(L - 1):
            g[f'h{i}'] = g[f'h{i}'].detach().cpu() * real
    padded, rows = errors(out['padded'], out['ref']), errors(out['rows'], out['ref'])
    assert {n: (rows[n], padded[n]) for n in rows if rows[n] > 2 * padded[n] + 1e-3} == {}
    # some of the blocks only: the same pass
    h, _, img = run(case, True, inject={1: vec.to('cuda', BF)}, collect=[1])
    assert torch.equal(h, out['rows'][0]) and [t is None for t in img.hidden] == [i != 1 for i in range(L)]
    assert torch.equal(img.hidden[1].cpu() * real, out['rows'][1]['h1'])


class Hook:
    calls = 0   # of all copies

    def __call__(self, *a):
        Hook.calls += 1


@gpu
def test_a_block_with_a_hook_brings_back_the_padding(seen):
    case = setup('both adapters')
    ref = run(case, False)
    seen.clear()
    case[0].blocks[1].att.key.register_forward_hook(Hook())
    got = run(case, True)
    assert Hook.calls == 1 and seen == [(len(LENGTHS), T, C)] * (L - 1)
    assert torch.equal(got[0], ref[0])


@gpu
def test_logits_and_their_selectors():
    model, x = tiny_rwkv().to(BF).cuda(), (torch.randn(len(LENGTHS), T, C) * 0.5).to(BF).cuda()
    RWKV7Block.fused_block, RWKV7Model.packed_rows = True, True
    real = (torch.arange(T) < torch.tensor(LENGTHS)[:, None]).cuda()
    close = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item() < 0.02
    with torch.no_grad():
        h = model.forward_from_embeddings(x, return_hidden=True, lengths=LENGTHS)
        want = model.head(model.ln_out(h))
        y = model.forward_from_embeddings(x, lengths=LENGTHS)
        assert y.shape == want.shape and close(y[real], want[real]) and not y[~real].any()
        last = torch.tensor(LENGTHS).cuda() - 1
        for kw, w in (({'logit_mask': real}, want[real]), ({'logit_positions': last}, want[torch.arange(4), last]),
                      ({'logits_to_keep': 8}, want[:, -8:])):
            assert close(model.forward_from_embeddings(x, lengths=LENGTHS, **kw), w)


@gpu
@pytest.mark.parametrize('places', [False, True])
def test_reader_training_step(seen, places):
    from rwkvtune.data.tokenizers.rwkv_tokenizer import TRIE_TOKENIZER   # noqa: F401 (the reader's tokenizer needs it)
    from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV
    from rwkvtune.vision.reader.modules import Reader
    from rwkvtune.vision.reader.train import official_tokenizer
    batch = [{'question': 'What is on the left side of the picture?', 'image': 0, 'answer': 'a red box', 'K': 24},
             {'question': 'Count.', 'image': 1, 'answer': 'three', 'K': 12, 'turns': [('And the colour?', 'blue and green')]},
             {'question': 'What is 2 + 2?', 'answer': '4'}]
    if places:      # where the answers stand, and those cells once more (rwkvtune.vision.reader, the trainer's --places and --recall)
        batch[0]['boxes'], batch[1]['boxes'] = [[0.1, 0.1, 0.4, 0.5]], [[0.5, 0.5, 0.9, 0.9], [0, 0, 0.2, 0.2]]
    grads = {}
    for on in (False, True):
        torch.manual_seed(0)
        reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
        model = VisionReaderRWKV(tiny_rwkv().to('cuda', BF), FakeTower(), official_tokenizer(), reader,
                                 ReaderRecipe(two_look_k=4, look2_pass=True, lora_skip_second=True))
        model.enable_lora(4)
        model.enable_prefix(3)
        with torch.no_grad():
            torch.manual_seed(1)
            for n, p in reader.lora.named_parameters():
                p.normal_(std=0.05)
        if places:
            head = reader.enable_places([2], C, 32)
            head.fit(0, torch.randn(500, C))
            torch.nn.init.normal_(head.w, std=0.3)
            model.recipe.recall, model.recipe.look2_state = 3, True
        reader.cuda()
        model.grad_ckpt_tokens = 0
        RWKV7Block.fused_block, RWKV7Model.packed_rows = True, on
        seen.clear()
        with torch.autocast('cuda', dtype=BF):
            loss, info = model.loss(batch, grad_ckpt='auto', grids=[g.cuda() for g in model.tower([0, 1])], place_weight=0.5)
        loss.backward()
        shapes = set(seen)
        assert len(shapes) == 1 and all((s[0] == 1 and s[1] < info['seq_tokens']) if on else s[0] == 3 for s in shapes)
        grads[on] = loss.item(), {n: p.grad.float() for n, p in reader.named_parameters() if p.grad is not None}
        assert ('places.w' in grads[on][1]) == places and (not places or model.place_log[-1] == 2)
    (l0, g0), (l1, g1) = grads[False], grads[True]
    assert abs(l0 - l1) < 2e-3 * abs(l0) and g0.keys() == g1.keys() and len(g0) > 40
    far = {n: ((g1[n] - g0[n]).norm() / g0[n].norm()).item() for n in g0 if g0[n].norm() > 0}
    assert sum(far.values()) / len(far) < 0.05, far
