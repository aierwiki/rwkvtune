"""Where the answer stands, told to the RWKV's states at the picture's cells (rwkvtune.vision.reader, the trainer's --places;
2026-12-23), CPU, tiny RWKV-7.

- off: a reader without it holds and saves nothing new, a sample gets no boxes, no pass keeps a state;
- the loss is its definition: per sample with boxes the cross-entropy between the head's scores of the first look's cells, read
  off the block's output, and the boxes, in the answer pass and in the second look's; beside an unchanged answer loss;
- which samples count: one picture, read with the question; not image first, not several pictures, not a second reading in
  strips; a re-read sample's second reading;
- who learns: the head from the first step, the reader and the LoRA below the block once the head is not zero, nothing
  above the block, never the RWKV; on a toy the best cell becomes the right one;
- the file: found by the picture's bytes and the question's text, whatever order or options the sample is asked with;
- the second look's pass with the state channel: only the second look changes;
- recall: the N cells the head scores best in the second look's pass, once more after the first look, with the LoRA; none in a
  blind reading; as many as ``image_tokens`` says; in strips too; the same in an exported directory;
- marks: every cell of the first look carries its share on the log scale times the learned vectors, nothing in a blind reading
  or a 'plain' sample; from zero nothing changes; who has marks is not asked for the place in the answer pass;
- a closer look: a sample with a known place gets a part of its picture as a second one, near the place or away from every box;
  the page keeps its own K, the part all its cells; the loss asks for the place on the page;
- the trainer: a new head is fitted, saved, resumed bit for bit; the recipe carries the recall; the export leaves the head out
  where nothing is recalled.

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_places.py
"""
import hashlib
import json
import math
import random

import pytest
import torch

from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV, export, load_reader, train
from rwkvtune.vision.reader.data import Places, SampleFormat, prefetcher, zoom_draw, zoom_window
from rwkvtune.vision.reader.modules import Reader, box_cells, grid_for

import test_vision_reader_max_pixels as tiny
from test_vision_reader import C, L, ComputeTower, tiny_rwkv
from test_vision_reader_boundary import log_of
from test_vision_reader_max_pixels import load, same, tiny_qwen_dir, tiny_trainer   # noqa: F401
from test_vision_reader_multi_question import png

AT = 2
BOX = [[0.5, 0.2, 0.8, 0.5]]
BATCH = [{'question': 'How many?', 'image': 0, 'answer': '3', 'K': 16, 'boxes': BOX},
         {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first', 'boxes': BOX},
         {'question': 'Which one?', 'images': [0, 1, 2], 'answer': '2', 'K': [16, 9, 12], 'boxes': BOX},
         {'question': 'And again?', 'image': 2, 'answer': 'left', 'K': 12, 'fmt': 'reread', 'boxes': BOX},
         {'question': 'Unknown place', 'image': 0, 'answer': '4', 'K': 16},
         {'question': 'Text only', 'image': None, 'answer': 'yes', 'boxes': BOX}]


@pytest.fixture(scope='module')
def rwkv():
    return tiny_rwkv()


@pytest.fixture(scope='module')
def tok():
    return train.official_tokenizer()


def make_model(rwkv, tok, places=(), w=0.0, strip=0, recall=0, state=False, prefix=0, marks=None):
    torch.manual_seed(0)
    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    recipe = ReaderRecipe(two_look_k=6, k_small=16, k_large=16, reread_strip=strip)
    model = VisionReaderRWKV(rwkv, ComputeTower(), tok, reader, recipe)
    model.enable_lora(4)
    if prefix:
        model.enable_prefix(prefix)
    with torch.no_grad():
        for p in model.reader.parameters():
            p.add_(0.02 * torch.randn_like(p))
    if places:
        head = model.reader.enable_places(places, C, 32)
        model.fit_places([(BATCH, None, None)])
        with torch.no_grad():
            head.w.add_(w * torch.randn_like(head.w))
    if marks is not None:
        vectors = model.reader.enable_marks(C)
        with torch.no_grad():
            vectors.add_(marks * torch.randn_like(vectors))
    recipe.recall, recipe.look2_state, recipe.mark_places = recall, state, marks is not None
    return model


def scores_by_hand(head, states):
    """The head's scores, summed over its blocks, of cells' states [cells, C] per block."""
    return [((torch.nn.functional.layer_norm(h.float(), (C,)) - head.mean[j]) @ head.white[j]) @ head.w[j] for j, h in enumerate(states)]


def grads(model, **kw):
    model.reader.zero_grad(set_to_none=True)
    loss, _ = model.loss(BATCH, grad_ckpt=False, **kw)
    loss.backward()
    return loss.detach(), {n: None if p.grad is None else p.grad.clone() for n, p in model.reader.named_parameters()}


def test_off_is_the_model_before(rwkv, tok):
    a, b = make_model(rwkv, tok), make_model(rwkv, tok, (AT,), w=0.5)
    assert not any('places' in k for k in a.reader.state_dict())
    (x, ga), (y, gb) = grads(a, place_weight=0.2), grads(b)   # no head; a head and no weight
    assert torch.equal(x, y) and all(same(ga[n], gb[n]) for n in ga) and gb['places.w'] is None
    assert ImageContext().hidden is None and not ImageContext().wants()


def test_some_blocks_are_kept(rwkv, tok):
    model = make_model(rwkv, tok)
    x = torch.randn(2, 16, C)
    every, some = ImageContext(collect=True), ImageContext(collect=[1])
    a, b = (model.run_rwkv(x, ctx) for ctx in (every, some))
    assert torch.equal(a, b) and len(every.hidden) == len(some.hidden) == L
    assert torch.equal(some.hidden[1], every.hidden[1]) and all(h is None for i, h in enumerate(some.hidden) if i != 1)


def test_box_cells():
    t = box_cells([[0, 0, 0.5, 0.5]], 2, 2)
    assert t.tolist() == [1, 0, 0, 0]
    t = box_cells([[0.25, 0, 0.75, 1], [0.99, 0.99, 1.0, 1.0]], 2, 4).view(2, 4)     # every box has the same weight
    assert t.sum() == pytest.approx(1) and t[1, 3] == pytest.approx(0.5) and t[0].tolist() == pytest.approx([0, 0.125, 0.125, 0])
    assert not box_cells([[0.3, 0.3, 0.3, 0.6]], 4, 4).any()     # no area


@pytest.mark.parametrize('blocks', [(AT,), (1, L)])
@pytest.mark.parametrize('strip,state', [(0, False), (2, False), (0, True)])
def test_the_loss_is_its_definition(rwkv, tok, blocks, strip, state):
    model = make_model(rwkv, tok, blocks, w=0.5, strip=strip, state=state)
    head = model.reader.places
    plain, with_places = (model.loss(BATCH, place_weight=v)[0].detach() for v in (0.0, 0.3))
    # by hand: the answer pass once more, every state kept
    imgs = [b for b in BATCH if b.get('image') is not None or b.get('images')]
    embeds, state = model.read_samples(imgs, model.tower_grids(BATCH))
    x, ctx, _, lengths, _ = model.assemble(model.loss_items(BATCH), embeds, state)
    ctx.collect()
    model.run_rwkv(x, ctx, dtype=torch.bfloat16, lengths=lengths)
    total, choosing, counted = 0, 0, [0] if strip else [0, 3]   # question first; the re-read sample unless its second reading is in strips
    for i in counted:
        q, grid = BATCH[i]['question'], model.tower([BATCH[i]['image']])[0]
        gh, gw = grid_for(BATCH[i]['K'], *grid.shape[:2])
        s = model._img_pos[i][-1][0]
        want = box_cells(BOX, gh, gw)
        ce = lambda states: -sum((want * torch.log_softmax(x, 0)).sum() for x in scores_by_hand(head, states)) / len(blocks)
        total += ce([ctx.hidden[b - 1][i, s:s + gh * gw] for b in head.at])
        # and in the second look's pass: question and first look alone
        choosing += ce(second_pass(model, q, grid, BATCH[i]['K'])[1])
    assert float(with_places - plain) == pytest.approx(0.3 * float(total + choosing) / len(BATCH), rel=1e-4)
    ce, hit, share, n = model.place_log.tolist()
    assert n == len(counted) and ce == pytest.approx(float(choosing), rel=1e-4) and 0 <= hit <= n and share == pytest.approx(n)


def second_pass(model, question, grid, K):
    """One reading by hand: (the first look [cells, C], per block of the head the states of its cells in the second look's pass)."""
    with torch.no_grad():
        ids = model._question_ids([question])
        idx, mask = model.question_batch(ids)
        ctx = ImageContext(collect=True)
        model.run_rwkv(model.embed(idx), ctx, lengths=[len(ids[0])])
        first, state = model.reader([grid], [K], *model.reader.question(ctx.hidden, mask))
        x, img, _ = model.second_look_inputs(ids, first)
        at = int(img[0].int().argmax())
        assert torch.equal(x[0, at:at + first[0].shape[0]], first[0].to(x.dtype)) and int(img.sum()) == first[0].shape[0]
        inject = {layer: torch.zeros_like(x) for layer in model.reader.state_layers} if model.recipe.look2_state else None
        for layer, vecs in zip(inject or (), state):
            inject[layer][0, at:at + first[0].shape[0]] = vecs[0].to(x.dtype)
        ctx = ImageContext(mask=img, lora=model.reader.lora, inject=inject, collect=True, device=model.device)
        model.run_rwkv(x, ctx, lengths=[x.shape[1]])
        return first[0], [ctx.hidden[b - 1][0, at:at + first[0].shape[0]] for b in model.reader.places.at]


@pytest.mark.parametrize('blocks', [(AT,), (1, L)])
@pytest.mark.parametrize('recall,state', [(1, False), (3, False), (3, True), (100, False)])
def test_recall_is_the_best_cells_once_more(rwkv, tok, blocks, recall, state):
    old, new = make_model(rwkv, tok, blocks, w=0.5, state=state), make_model(rwkv, tok, blocks, w=0.5, recall=recall, state=state)
    grids, Ks = new.tower([0, 1, 2, 0]), [16, 9, 12, 16]
    questions, blind = ['How many?', 'Read it.', 'And again?', 'What is on the left side of it?'], [False, True, False, False]
    (a, sa), (b, sb) = (m.read_images(questions, grids, Ks, blind=blind) for m in (old, new))
    for i, (x, y) in enumerate(zip(a, b)):
        n, k2 = x.shape[0] - x.k2, x.k2
        r = 0 if blind[i] else min(recall, n // 4)
        assert (y.k2, y.recalled, y.shape[0]) == (k2, r, n + r + k2) and x.recalled == 0
        assert (n + r, k2) == new.image_tokens(*grids[i].shape[:2], K=Ks[i], blind=blind[i])
        assert torch.equal(y[:n], x[:n]) and torch.equal(y[n + r:], x[n:])      # both looks as they were
        assert all(torch.equal(torch.cat([w[i][:n], w[i][n + r:]]), v[i]) for v, w in zip(sa, sb))
        if r:
            first, states = second_pass(new, questions[i], grids[i], Ks[i])
            best = sorted(sum(scores_by_hand(new.reader.places, states)).argsort(descending=True)[:r].tolist())
            assert torch.allclose(first, y[:n], atol=1e-5)
            assert torch.equal(y[n:n + r], x[best]) and all(torch.equal(w[i][n:n + r], v[i][best]) for v, w in zip(sa, sb))


def test_recall_in_the_answer_pass(rwkv, tok):
    model = make_model(rwkv, tok, (AT,), w=0.5, recall=3)
    imgs = [b for b in BATCH if b.get('image') is not None or b.get('images')]
    embeds, state = model.read_samples(imgs, model.tower_grids(BATCH))
    read = [(0, 16), (1, 0), (0, 16), (1, 9), (2, 12), (2, 0), (2, 12), (0, 16)]      # 0: image first and a re-read's first reading are blind
    cells = [K and grid_for(K, *model.tower.inputs[i].shape[:2]) for i, K in read]
    assert [e.recalled for e in embeds] == [min(3, c[0] * c[1] // 4) if c else 0 for c in cells] and embeds[0].recalled == 3
    _, ctx, _, _, _ = model.assemble(model.loss_items(BATCH), embeds, state)
    segs = [(i, s, e) for (i, s), e in zip(((i, s) for i, segs in enumerate(model._img_pos) for s, _ in segs), embeds)]
    for i, s, e in segs:      # the LoRA is on for both, off for the second look
        n = e.shape[0] - e.k2
        assert ctx.mask[i, s:s + n].all() and not ctx.mask[i, s + n:s + n + e.k2].any()
    g = grads(model, place_weight=1.0)[1]      # what is recalled carries gradients of its own
    assert g['places.w'].abs().sum() > 0 and g['out.0.weight'].abs().sum() > 0


def test_recall_with_a_second_reading_in_strips(rwkv, tok):
    row, strip = (make_model(rwkv, tok, (AT,), w=0.5, strip=v, recall=3) for v in (0, 2))
    batch = [dict(BATCH[3], K=16)]
    (a, _), (b, _) = (m.read_samples(batch, m.tower([2])) for m in (row, strip))
    n = a[1].shape[0] - a[1].k2 - 3
    assert torch.equal(a[0], b[0]) and not torch.equal(a[1][:n], b[1][:n])
    assert torch.equal(a[1][:n].sort(0).values, b[1][:n].sort(0).values) and torch.equal(a[1][n:], b[1][n:]) and b[1].recalled == 3


@pytest.mark.parametrize('prefix', [0, 3])
def test_the_state_channel_in_the_second_looks_pass(rwkv, tok, prefix):
    """Only the second look changes; its pass is the beginning of the answer pass."""
    old, new = (make_model(rwkv, tok, (AT,), w=0.5, state=v, prefix=prefix) for v in (False, True))
    grids, Ks = new.tower([0, 1, 2]), [16, 9, 12]
    (a, sa), (b, sb) = (m.read_images(['How many?', 'Read it.', 'And again?'], grids, Ks, blind=[False, True, False]) for m in (old, new))
    for i, (x, y) in enumerate(zip(a, b)):
        n = x.shape[0] - x.k2
        assert torch.equal(x[:n], y[:n]) and all(torch.equal(v[i][:n], w[i][:n]) for v, w in zip(sa, sb))
        assert not torch.allclose(x[n:], y[n:], atol=1e-6)
    batch = [BATCH[0]]
    embeds, state = new.read_samples(batch, new.tower([0]))
    x, ctx, _, lengths, _ = new.assemble(new.loss_items(batch), embeds, state)
    ctx.collect()
    new.run_rwkv(x, ctx, lengths=lengths)
    (row, first, k), = new._look[0]
    s = new._img_pos[0][0][0]
    assert (row, first) == (0, s) and torch.allclose(new._look[1][0][0, s:s + k], ctx.hidden[AT - 1][0, s:s + k], atol=1e-4)
    assert 'look2_state' not in ReaderRecipe().to_dict() and ReaderRecipe(**ReaderRecipe(look2_state=True).to_dict()).look2_state


def test_recall_needs_the_head(rwkv, tok):
    model = make_model(rwkv, tok, recall=3)
    with pytest.raises(ValueError, match='need the head'):
        model.read_images(['How many?'], model.tower([0]), [16])
    assert 'recall' not in ReaderRecipe().to_dict() and ReaderRecipe(**ReaderRecipe(recall=3).to_dict()).recall == 3


def marks_by_hand(model, question, grid, K):
    """How much of the marks each cell of a reading carries [cells, 1]."""
    share = torch.softmax(sum(scores_by_hand(model.reader.places, second_pass(model, question, grid, K)[1])).double(), 0)
    return (torch.log(share * len(share)) / math.log(len(share))).clamp(min=0)[:, None].float()


@pytest.mark.parametrize('recall,state,strip', [(0, True, 0), (3, False, 0), (0, False, 2)])
def test_marks_are_the_shares_times_the_vectors(rwkv, tok, recall, state, strip):
    old, zero, new = (make_model(rwkv, tok, (AT,), w=8.0, recall=recall, state=state, strip=strip, marks=v) for v in (None, 0.0, 0.3))
    grids, Ks = new.tower([0, 1, 2, 0]), [16, 9, 12, 16]
    questions, blind = ['How many?', 'Read it.', 'And again?', 'What is on the left side of it?'], [False, True, False, False]
    (a, sa), (z, sz), (b, sb) = (m.read_images(questions, grids, Ks, blind=blind) for m in (old, zero, new))
    assert all(torch.equal(x, y) for x, y in zip(a, z)) and all(torch.equal(x, y) for v, w in zip(sa, sz) for x, y in zip(v, w))
    V, seen = new.reader.marks, 0
    for i, (x, y) in enumerate(zip(a, b)):
        n = x.shape[0] - x.k2 - x.recalled
        assert (y.k2, y.recalled, y.shape) == (x.k2, x.recalled, x.shape) and torch.equal(y[n + x.recalled:], x[n + x.recalled:])
        if blind[i]:
            assert torch.equal(x, y) and all(torch.equal(v[i], w[i]) for v, w in zip(sa, sb))
            continue
        how = marks_by_hand(new, questions[i], grids[i], Ks[i])
        assert 0 < int((how > 0).sum()) < n and how.max() <= 1
        assert torch.allclose(y[:n] - x[:n], how * V[0], atol=1e-4)
        assert all(torch.allclose(w[i][:n] - v[i][:n], how * V[j + 1], atol=1e-4) for j, (v, w) in enumerate(zip(sa, sb)))
        seen += float(how.max()) > 0.2
    assert seen


def test_marks_in_training(rwkv, tok):
    kw = dict(places=(AT,), w=8.0)
    plain, marked = make_model(rwkv, tok, **kw), make_model(rwkv, tok, marks=0.3, **kw)
    batch = [dict(b, plain=True) for b in BATCH]
    # every sample plain: the loss without marks, both parts of the place's, no gradient to the vectors
    assert torch.equal(plain.loss(BATCH, place_weight=0.3)[0], marked.loss(batch, place_weight=0.3)[0])
    marked.reader.zero_grad(set_to_none=True)
    marked.loss(batch, grad_ckpt=False, place_weight=0.3)[0].backward()
    assert marked.reader.marks.grad is None or not marked.reader.marks.grad.any()
    # one plain sample of two: the marked one's place counts in the second look's pass only
    two = [dict(BATCH[0], plain=True), dict(BATCH[0], question='Where is it?')]
    off, on = (marked.loss(two, place_weight=v)[0].detach() for v in (0.0, 1.0))
    grid = marked.tower([0])[0]
    gh, gw = grid_for(16, *grid.shape[:2])
    want = box_cells(BOX, gh, gw)
    ce = lambda states: -(want * torch.log_softmax(scores_by_hand(marked.reader.places, states)[0], 0)).sum()   # noqa: E731
    choosing = [ce(second_pass(marked, b['question'], grid, 16)[1]) for b in two]
    embeds, state = plain.read_samples(two[:1], [grid])
    x, ctx, _, lengths, _ = plain.assemble(plain.loss_items(two[:1]), embeds, state)
    ctx.collect()
    plain.run_rwkv(x, ctx, dtype=torch.bfloat16, lengths=lengths)
    s = plain._img_pos[0][0][0]
    answering = ce([ctx.hidden[AT - 1][0, s:s + gh * gw]])
    assert float(on - off) == pytest.approx(float(sum(choosing) + answering) / 2, rel=2e-3)
    g = grads(marked, place_weight=1.0)[1]
    assert g['marks'].abs().sum(1).gt(0).all() and g['places.w'].abs().sum() > 0      # the embedding's vector and every layer's


def test_marks_need_the_head_and_come_with_a_checkpoint(rwkv, tok):
    with pytest.raises(ValueError, match='need the head'):
        make_model(rwkv, tok, marks=0.1).read_images(['How many?'], ComputeTower()([0]), [16])
    a, b = make_model(rwkv, tok, (AT,), w=0.5, marks=0.3), make_model(rwkv, tok)
    load_reader(b, {'reader': a.reader.state_dict()})
    b.recipe.mark_places = True
    assert torch.equal(a.reader.marks, b.reader.marks) and torch.equal(a.loss(BATCH)[0], b.loss(BATCH)[0])
    assert 'mark_places' not in ReaderRecipe().to_dict() and ReaderRecipe(**ReaderRecipe(mark_places=True).to_dict()).mark_places


def test_who_learns(rwkv, tok):
    before = {n: p.clone() for n, p in rwkv.named_parameters()}
    answers = grads(make_model(rwkv, tok))[1]
    zero = grads(make_model(rwkv, tok, (AT,)), place_weight=1.0)[1]      # a new head: itself only
    assert zero['places.w'].abs().sum() > 0 and all(same(answers[n], zero[n]) for n in answers)
    moved = grads(make_model(rwkv, tok, (AT,), w=0.5), place_weight=1.0)[1]
    lora = [n for n in answers if n.startswith('lora.')]
    for n in lora:      # stacked by block: those up to the head's block learn from it, those above only from the answers
        assert not torch.allclose(moved[n][:AT], answers[n][:AT], atol=1e-9) or not answers[n][:AT].any(), n
        assert torch.allclose(moved[n][AT:], answers[n][AT:], rtol=1e-3, atol=1e-7), n
    assert not torch.allclose(moved['out.0.weight'], answers['out.0.weight'])
    assert all(p.grad is None and torch.equal(p, before[n]) for n, p in rwkv.named_parameters())


def test_the_place_is_learned(rwkv, tok):
    model = make_model(rwkv, tok, (AT,))
    batch = [dict(BATCH[0], boxes=[[x, y, x + 0.25, y + 0.25]], question=q)
             for q, x, y in (('left?', 0, 0), ('right?', 0.75, 0.25), ('below?', 0.25, 0.75))]
    head = model.reader.places
    opt = torch.optim.Adam([{'params': [head.w], 'lr': 3e-2}, {'params': [p for n, p in model.reader.named_parameters() if n != 'places.w'], 'lr': 1e-3}])
    seen = []
    for _ in range(80):
        model.place_log = 0.0
        opt.zero_grad()
        model.loss(batch, grad_ckpt=False, place_weight=1.0)[0].backward()
        opt.step()
        seen.append(model.place_log.tolist())
    assert seen[-1][0] < 0.5 * seen[0][0] and seen[-1][1] == 3, (seen[0], seen[-1])


def test_a_checkpoint_brings_its_head(rwkv, tok):
    a, b = make_model(rwkv, tok, (AT,), w=0.5), make_model(rwkv, tok)
    load_reader(b, {'reader': a.reader.state_dict()})
    assert b.reader.places.at == (AT,) and b.reader.places.fitted
    assert torch.equal(a.loss(BATCH, place_weight=1.0)[0], b.loss(BATCH, place_weight=1.0)[0])


def test_places_file(tmp_path):
    blob, other = png(), png() + b' '
    rows = [('What is it?', [[0, 0, 0.1, 0.1]]), ('Second?', [[0.5, 0.5, 0.6, 0.6]]), ('Which?\nA. one\nB. two\nC. three', [[0.2, 0.2, 0.3, 0.3]])]
    f = tmp_path / 'places.jsonl'
    f.write_text(''.join(json.dumps({'image': hashlib.md5(blob).hexdigest(), 'question': q, 'boxes': b}) + '\n' for q, b in rows))
    places = Places(str(f))
    known = dict(rows)
    assert len(places) == 3 and places(blob, 'What is it?') == known['What is it?']
    assert places(blob, 'Another?') is None and places(other, 'What is it?') is None
    with pytest.raises(FileNotFoundError):
        Places(str(tmp_path / 'none*.jsonl'))
    fmt, rng = SampleFormat(1.0, places=places), random.Random(0)
    row = dict(image=blob, question='What is it?', answer='x', kind='short')
    assert fmt(row, rng)['boxes'] == known['What is it?'] and 'boxes' not in SampleFormat(1.0)(row, rng)
    assert 'boxes' not in fmt(dict(row, image=other), rng) and 'boxes' not in fmt(dict(row, image=None, images=[blob, blob]), rng)
    assert fmt(dict(row, image=None, images=[blob]), rng)['boxes'] == known['What is it?']
    mc = dict(row, question=rows[2][0], answer='B', kind='mc')
    asked = [fmt(mc, rng) for _ in range(20)]
    assert len({a['question'] for a in asked}) > 1 and all(a['boxes'] == known[rows[2][0]] for a in asked)
    multi = dict(row, kind='multi', turns=json.dumps([['Second?', 'y'], ['Third?', 'z']]))
    asked = [fmt(multi, rng) for _ in range(30)]
    assert {a['question'] for a in asked} == {'What is it?', 'Second?', 'Third?'}
    assert all(a.get('boxes') == known.get(a['question']) for a in asked)      # the first question is the one the picture is read with
    # nothing else about the samples or the draws changes
    def drawn(places):
        random.seed(1)      # the options are shuffled with the module's generator
        rng, fmt = random.Random(1), SampleFormat(0.5, 0.3, places=places)
        return [fmt(r, rng) for r in (row, mc, multi) * 5]
    a, b = drawn(None), drawn(places)
    assert [{k: v for k, v in x.items() if k not in ('boxes', 'image')} for x in b] == [{k: v for k, v in x.items() if k != 'image'} for x in a]
    # a share of those with a place goes without marks
    fmt = SampleFormat(1.0, places=places, mark_plain=0.5)
    asked = [fmt(row, rng) for _ in range(60)]
    assert 10 < sum(bool(a.get('plain')) for a in asked) < 50 and not any('plain' in fmt(dict(row, image=other), rng) for _ in range(20))


# ---------------------------------------------------------------------------------------------- the trainer's main()
def test_the_window_of_a_closer_look():
    assert zoom_window((0.4, 0.4, 0.6, 0.6), 2000, 1000) == (680, 340, 1320, 660)            # 30 % more on every side
    assert zoom_window((0.5, 0.5, 0.51, 0.51), 1000, 1000) == (393, 393, 617, 617)          # at least 224 pixels a side
    assert zoom_window((0, 0.95, 0.02, 1), 1000, 1000) == (0, 776, 224, 1000)               # moved inside the picture
    assert zoom_window((0.1, 0.1, 0.9, 0.9), 1000, 1000) is None                            # more than half of it
    assert zoom_window((0.4, 0.4, 0.5, 0.5), 300, 200) is None                              # a small picture
    assert zoom_window((0, 0.5, 1, 0.55), 1000, 1000) == (0, 413, 1000, 637)                # a whole line


def test_the_place_a_closer_look_shows():
    rng, boxes = random.Random(0), [(0.1, 0.1, 0.15, 0.12), (0.6, 0.7, 0.7, 0.8)]
    inside = lambda b, c: c[0] <= b[0] * 1600 and b[2] * 1600 <= c[2] and c[1] <= b[1] * 1200 and b[3] * 1200 <= c[3]
    apart = lambda b, c: b[2] * 1600 <= c[0] or c[2] <= b[0] * 1600 or b[3] * 1200 <= c[1] or c[3] <= b[1] * 1200
    cuts = [zoom_draw(boxes[:1], 1600, 1200, rng) for _ in range(2000)]
    assert all(c and 0 <= c[0] < c[2] <= 1600 and 0 <= c[1] < c[3] <= 1200 for c in cuts)
    away = sum(apart(boxes[0], c) for c in cuts) / len(cuts)
    assert 0.22 < away < 0.28 and sum(inside(boxes[0], c) for c in cuts) / len(cuts) > 0.7          # a quarter elsewhere, the rest shows it
    cuts = [zoom_draw(boxes, 1600, 1200, rng) for _ in range(2000)]
    seen = [sum(not apart(b, c) for b in boxes) for c in cuts if c]
    assert len(seen) > 1950 and max(seen) == 1 and 0.2 < seen.count(0) / len(seen) < 0.3             # one of them or none: both are too much of the page
    near = [(0.1, 0.1, 0.15, 0.12), (0.2, 0.15, 0.3, 0.2)]
    cuts = [zoom_draw(near, 1600, 1200, rng) for _ in range(2000)]
    assert sum(all(inside(b, c) for b in near) for c in cuts if c) / len(cuts) > 0.3                  # often both


def test_samples_with_a_closer_look(tmp_path):
    from PIL import Image
    import io
    im = Image.effect_noise((900, 700), 80).convert('RGB')
    blob = io.BytesIO(); im.save(blob, 'PNG'); blob = blob.getvalue()
    (tmp_path / 'p.jsonl').write_text(json.dumps({'image': hashlib.md5(blob).hexdigest(), 'question': 'Where?', 'boxes': [[0.5, 0.5, 0.6, 0.55]]}) + '\n')
    places = Places(str(tmp_path / 'p.jsonl'))
    known, unknown = ({'image': blob, 'question': q, 'answer': 'there', 'kind': 'short'} for q in ('Where?', 'Who?'))
    fmt = SampleFormat(places=places, blind_frac=0.5, zoom_frac=0.5)
    items = [fmt(dict(known), random.Random(s)) for s in range(400)]
    plain = [SampleFormat(places=places, blind_frac=0.5)(dict(known), random.Random(s)) for s in range(400)]
    assert [i.get('fmt') for i in items] == [i.get('fmt') for i in plain]                             # no other draw changes
    zoomed = [i for i in items if i.get('zoom')]
    assert 70 < len(zoomed) < 130 and not any(i.get('fmt') or 'image' in i for i in zoomed)           # half of the question-first half
    for i in zoomed:
        page, part = i['images']
        assert i['boxes'] == [[0.5, 0.5, 0.6, 0.55]] and page.size == (900, 700) and part.size[0] * part.size[1] <= 0.5 * 900 * 700
    assert not any(fmt(dict(unknown), random.Random(s)).get('zoom') for s in range(50))

    class Tower:
        merge = 2

        def prepare(self, ims):
            thw = [(1, 2 * max(1, i.size[1] // 32), 2 * max(1, i.size[0] // 32)) for i in ims]
            return {'pixel_values': torch.zeros(sum(h * w for _, h, w in thw), 1), 'image_grid_thw': torch.tensor(thw)}

    fmt = SampleFormat(places=places, zoom_frac=1.0)
    feed = prefetcher(iter(lambda: dict(known), None), Tower(), fmt, 4000, workers=1, pool=8)
    for item in (i for _ in range(3) for i in next(feed)[0]):
        if item.get('zoom'):
            part = item['images'][1].size
            assert item['K'][1] == (part[0] // 32) * (part[1] // 32) and 64 <= item['K'][0] <= 28 * 21      # the page's as a single picture's


@pytest.mark.parametrize('strip,fmt', [(0, None), (0, 'reread'), (2, None), (2, 'reread')])
def test_the_place_on_the_page_beside_a_closer_look(rwkv, tok, strip, fmt):
    model = make_model(rwkv, tok, (AT,), strip=strip, state=True)
    batch = [{'question': 'Which one?', 'images': [0, 1], 'answer': '2', 'K': [16, 9], 'boxes': BOX, 'zoom': True, **({'fmt': fmt} if fmt else {})}, BATCH[0], BATCH[4]]
    grids = model.tower_grids(batch)
    embeds, state = model.read_samples(batch, grids)
    model.assemble(model.loss_items(batch), embeds, state)
    placed = model.placed(batch)
    want = [(0, model._img_pos[0][2 if fmt else 0][0], tuple(grid_for(16, *grids[0].shape[:2])), 2 if fmt else 0)] if not (strip and fmt) else []
    n = 4 if fmt else 2
    want.append((1, model._img_pos[1][0][0], tuple(grid_for(16, *grids[2].shape[:2])), n))
    assert [(i, p, tuple(c), j) for i, p, c, j, _ in placed] == want and all(b == BOX for *_, b in placed)


def micro_batches(step):
    return [[{'question': f'How many? {step}', 'image': 0, 'answer': str(3 + step % 5), 'K': 16, 'boxes': BOX},
             {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9}],
            [{'question': 'Text only', 'image': None, 'answer': 'yes'},
             {'question': f'Where is it? {step}', 'image': 1, 'answer': 'left', 'K': 25, 'boxes': [[0, 0, 0.3, 0.3]]}]]


@pytest.fixture
def trainer(tiny_trainer, monkeypatch, tmp_path):   # noqa: F811
    monkeypatch.setattr(tiny, 'micro_batches', micro_batches)
    (tmp_path / 'places.jsonl').write_text(json.dumps({'image': '0' * 32, 'question': 'q', 'boxes': BOX}) + '\n')
    return tiny_trainer, ('--places', str(tmp_path / 'places.jsonl'), '--place-blocks', str(AT), '--place-weight', '0.5', '--place-lr', '1e-2')


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_fits_saves_and_resumes_bit_identically(trainer, tmp_path, capsys, monkeypatch):
    run, on = trainer
    run(tmp_path / 'before', '--steps', '4', '--stop-at', '1')                      # a run without it
    old = load(tmp_path / 'before' / 'last.pt')
    assert not any('places' in k for k in old['reader']) and 'place' not in log_of(tmp_path / 'before')[1]
    capsys.readouterr()
    model, _ = run(tmp_path / 'before', '--steps', '4', '--stop-at', '2', '--resume', *on)      # goes on with it
    out = capsys.readouterr().out
    assert f'places: read off the states after block {AT} of {L}, weight 0.5' in out and 'places: 1 questions about 1 pictures' in out
    first = load(tmp_path / 'before' / 'last.pt')
    assert model.reader.places.fitted and first['reader']['places.w'].abs().sum() > 0
    assert [(len(g['params']), g['lr_mult']) for g in first['opt']['param_groups'][-1:]] == [(1, pytest.approx(10))]
    assert len(log_of(tmp_path / 'before')[2]['place']) == 4 and log_of(tmp_path / 'before')[2]['place'][3] == 2
    for name in ('whole', 'parts'):
        (tmp_path / name).mkdir()
        torch.save(first, tmp_path / name / 'last.pt')
    run(tmp_path / 'whole', '--steps', '4', '--resume', *on)
    run(tmp_path / 'parts', '--steps', '4', '--stop-at', '3', '--resume', *on)
    run(tmp_path / 'parts', '--steps', '4', '--resume', *on)
    whole, parts = (load(tmp_path / name / 'last.pt') for name in ('whole', 'parts'))
    assert whole['step'] == parts['step'] == 4 and all(same(whole[k], parts[k]) for k in ('reader', 'reader_ema', 'opt'))
    assert not torch.equal(whole['reader']['places.w'], first['reader']['places.w'])
    assert torch.equal(whole['reader']['places.white'], first['reader']['places.white'])      # fitted once
    assert same(dict(model.rwkv.state_dict()), dict(tiny_rwkv().state_dict()))


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_recalls_and_the_recipe_carries_it(trainer, tmp_path, capsys):
    run, on = trainer
    with pytest.raises(ValueError, match='--recall needs the head'):
        run(tmp_path / 'none', '--steps', '1', '--recall', '3')
    run(tmp_path / 'first', '--steps', '3', '--stop-at', '1', '--recall', '3', '--look2-state', '1', *on)
    first = load(tmp_path / 'first' / 'last.pt')
    for name in ('whole', 'parts'):
        (tmp_path / name).mkdir()
        torch.save(first, tmp_path / name / 'last.pt')
    run(tmp_path / 'whole', '--steps', '3', '--resume', '--recall', '3', *on)
    run(tmp_path / 'parts', '--steps', '3', '--stop-at', '2', '--resume', '--recall', '3', *on)
    capsys.readouterr()
    model, _ = run(tmp_path / 'parts', '--steps', '3', '--resume', *on)      # not said again: the checkpoint's
    out = capsys.readouterr().out
    assert 'recall of the checkpoint kept: 3 cells' in out and 'its pass has the state channel' in out
    assert model.recipe.recall == 3 and model.recipe.look2_state
    whole, parts = (load(tmp_path / name / 'last.pt') for name in ('whole', 'parts'))
    assert whole['recipe'] == parts['recipe'] and whole['recipe']['recall'] == 3
    assert all(same(whole[k], parts[k]) for k in ('reader', 'reader_ema', 'opt'))
    run(tmp_path / 'parts', '--steps', '4', '--resume', '--recall', '0', *on)      # and off again
    assert 'recall' not in load(tmp_path / 'parts' / 'last.pt')['recipe']


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_marks_and_the_recipe_carries_it(trainer, tmp_path, capsys):
    run, on = trainer
    with pytest.raises(ValueError, match='--mark-places needs the head'):
        run(tmp_path / 'none', '--steps', '1', '--mark-places', '1')
    run(tmp_path / 'first', '--steps', '4', '--stop-at', '1', *on)      # a run with the head goes on with marks
    run(tmp_path / 'first', '--steps', '4', '--stop-at', '2', '--resume', '--mark-places', '1', '--mark-lr', '1e-2', *on)
    assert 'marks: 3 vectors' in capsys.readouterr().out
    first = load(tmp_path / 'first' / 'last.pt')
    assert first['reader']['marks'].shape == (3, C) and first['recipe']['mark_places'] is True
    for name in ('whole', 'parts'):
        (tmp_path / name).mkdir()
        torch.save(first, tmp_path / name / 'last.pt')
    more = ('--mark-lr', '1e-2', *on)
    run(tmp_path / 'whole', '--steps', '4', '--resume', '--mark-places', '1', *more)
    run(tmp_path / 'parts', '--steps', '4', '--stop-at', '3', '--resume', '--mark-places', '1', *more)
    capsys.readouterr()
    model, _ = run(tmp_path / 'parts', '--steps', '4', '--resume', *more)      # not said again: the checkpoint's
    assert 'marks of the checkpoint kept' in capsys.readouterr().out and model.recipe.mark_places
    whole, parts = (load(tmp_path / name / 'last.pt') for name in ('whole', 'parts'))
    assert whole['reader']['marks'].abs().sum() > 0 and whole['recipe'] == parts['recipe']
    assert all(same(whole[k], parts[k]) for k in ('reader', 'reader_ema', 'opt'))
    run(tmp_path / 'parts', '--steps', '5', '--resume', '--mark-places', '0', *more)      # and off again: they stay as they are
    off = load(tmp_path / 'parts' / 'last.pt')
    assert 'mark_places' not in off['recipe'] and torch.equal(off['reader']['marks'], parts['reader']['marks'])


@pytest.mark.filterwarnings('ignore:CUDA is not available')
@pytest.mark.parametrize('recall,marks', [(0, 0), (3, 0), (0, 1)])
def test_the_export_has_the_head_only_where_it_is_used(trainer, tmp_path, recall, marks):
    from safetensors.torch import load_file
    run, on = trainer
    run(tmp_path / 'run', '--steps', '2', '--recall', str(recall), '--mark-places', str(marks), *on)
    torch.save(tiny_rwkv().state_dict(), tmp_path / 'rwkv.pth')
    tiny_qwen_dir(tmp_path / 'qwen')
    export.export(tmp_path / 'run' / 'last.pt', tmp_path / 'rwkv.pth', tmp_path / 'qwen', tmp_path / 'out', state_layers=(1, 2))
    sd = load_file(tmp_path / 'out' / 'reader.safetensors')
    assert sd and any('places' in k for k in sd) == bool(recall or marks) and ('marks' in sd) == bool(marks)
    cfg, reader, recipe, *_ = export.load_reader_parts(tmp_path / 'out')
    assert recipe.recall == recall and recipe.mark_places == bool(marks) and (reader.places is None) == (not (recall or marks))
    if marks:
        assert torch.equal(reader.marks, load(tmp_path / 'run' / 'last.pt')['reader_ema']['marks'].float())
    if recall or marks:
        saved = load(tmp_path / 'run' / 'last.pt')['reader_ema']
        assert reader.places.at == (AT,) and all(torch.equal(getattr(reader.places, k), saved[f'places.{k}'].float()) for k in ('w', 'mean', 'white'))
        ck = load(tmp_path / 'run' / 'last.pt')
        for part in ('reader', 'reader_ema'):
            ck[part] = {k: v for k, v in ck[part].items() if not k.startswith('places.')}
        torch.save(ck, tmp_path / 'headless.pt')
        with pytest.raises(ValueError, match='no head'):
            export.export(tmp_path / 'headless.pt', tmp_path / 'rwkv.pth', tmp_path / 'qwen', tmp_path / 'out2', state_layers=(1, 2))
