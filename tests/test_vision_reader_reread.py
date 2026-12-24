"""The re-read format in the reader trainer (--reread-frac, 2026-12-21), on the tiny random RWKV-7 of
test_vision_reader, CPU.

A re-read sample (fmt 'reread') is an image-first sample whose images are read twice: blind where they stand, and
once more, with the question, after it:
  [P] "User:" ("\\n<image>" [blind read] "</image>")... "\\n{q}" ("\\n<image>" [read with q] "</image>")... "\\n{q}"
  "\\n\\nAssistant: ..."
(no "\\n{q}" at the end with the recipe's question_after off). Pinned down here:

- the option off (the default, 0) changes nothing: ``SampleFormat`` makes the same items from the same random draws,
  and ``read_args`` / ``assemble`` / ``loss`` give the same sequences and losses, bit for bit, as the code before it
  (spelled out below) for every other format, with and without learned boundary vectors;
- the layout: the image-first sequence up to its assistant marker, then the question-first one after "User: {q}";
  every image segment of both readings has the boundary vectors, the LoRA on its first look and the state channel at
  all its positions; the targets are the answer's (and the thinking's) as in any other format; a multi-turn row's
  later turns follow it;
- the readings: the tower runs once per image, the reader twice (blind, then with the question), both readings with
  the image's one K and grid; the loss reaches every reader tensor and the second reading counts;
- the data path: the share of re-read samples, which rows can be (several images up to 8, turns, thinking; not more
  images, not an empty question), the token estimate that counts both readings, micro-batches under the budget;
- the trainer: the flag, its checks, the log line, the checkpoint's arguments, a run with re-read rows.
The token-for-token check against rwkvserve's ``render(reread=True)`` (and the state at the end of the prompt) is in
rwkvserve's tests/test_vision_reader_reread_training.py; the pipeline-parallel path is in test_vision_reader_pp (its
micro-batches have a re-read sample).

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_reread.py
"""
import io
import json
import random

import pytest
import torch
from PIL import Image

from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV, train
from rwkvtune.vision.reader.data import (REREAD_MAX_IMAGES, SampleFormat, inline_options, prefetcher, reclean,
                                        shuffle_options, text_tokens)
from rwkvtune.vision.reader.model import CHUNK, clean_question, sample_images
from rwkvtune.vision.reader.modules import Reader

import test_vision_reader_max_pixels as tiny
from test_vision_reader import C, L, ComputeTower, tiny_rwkv
from test_vision_reader_max_pixels import load, tiny_trainer   # noqa: F401
from test_vision_reader_think import THINK, PrepTower, comparable, png

Q = 'Which box is red?\nA. the left one\nB. the right one\nAnswer with the option\'s letter from the given choices ' \
    'directly.'
BATCH = [{'question': 'How many?', 'image': 0, 'answer': '3', 'K': 16},
         {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first',
          'turns': [('And the colour?', 'red')]},
         {'question': 'Which one?', 'images': [0, 1, 2], 'answer': '2', 'K': [16, 9, 12]},
         {'question': 'What changed?', 'images': [1, 2], 'answer': 'x', 'fmt': 'image_first', 'K': [9, 12]},
         {'question': 'Plain one', 'image': 2, 'answer': 'left', 'K': 12, 'fmt': 'plain'},
         {'question': 'Think', 'image': 0, 'answer': '4', 'K': 16, 'think': 'Two and two.'},
         {'question': 'Think first', 'image': 1, 'answer': '5', 'K': 25, 'think': 'Five dots.', 'fmt': 'image_first'},
         {'question': 'Text only', 'image': None, 'answer': 'yes'}]


@pytest.fixture(scope='module')
def rwkv():
    return tiny_rwkv()


@pytest.fixture(scope='module')
def tok():
    return train.official_tokenizer()


def make_model(rwkv, tok, boundary=True, question_after=True):
    """Prefix, LoRA, second look, state channel; boundary: learned boundary vectors moved away from the delimiters'
    embeddings (as trained)."""
    torch.manual_seed(0)
    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    model = VisionReaderRWKV(rwkv, ComputeTower(), tok, reader,
                             ReaderRecipe(two_look_k=6, k_small=16, k_large=16, question_after=question_after))
    model.enable_prefix(3)
    model.enable_lora(4)
    with torch.no_grad():
        for p in model.reader.parameters():
            p.add_(0.02 * torch.randn_like(p))
    if boundary:
        model.enable_boundary()
        with torch.no_grad():
            for p in model.reader.boundary.parameters():
                p.add_(torch.randn_like(p))
    return model


def assembled(model, batch):
    """(x, ctx, tgt, lens, idx), embeds, target masks, image segments of a training batch, as ``loss`` builds them."""
    imgs = [b for b in batch if sample_images(b)]
    embeds, state = [], None
    if imgs:
        with torch.no_grad():
            embeds, state = model.read_samples(imgs, model.tower_grids(batch))
    out = model.assemble(model.loss_items(batch), embeds, state)
    return out, embeds, model._tgt_masks, model._img_pos


# ---------------------------------------------------------------------------------------------- the code before
def old_prompt_parts(self, question, has_image, fmt=None, think=False):
    """``VisionReaderRWKV.prompt_parts`` before the option (2026-12-21)."""
    q = self.tok.encode('User: ' + clean_question(question))
    asst = self.ids_asst_think if think else self.ids_asst
    if not has_image:
        return q, None, asst
    if fmt is None:
        fmt = 'qiq' if self.recipe.question_after else 'plain'
    if fmt == 'image_first':
        return (self.tok.encode('User:'), self.ids_open,
                self.ids_close + self.tok.encode('\n' + clean_question(question)) + asst)
    if fmt == 'qiq':
        return (q, self.ids_open,
                self.ids_close + self.tok.encode('\n' + clean_question(question)) + asst)
    return q, self.ids_open, self.ids_close + asst


def old_read_samples(self, samples, grids, train=True):
    """``read_args`` + ``read_samples`` before the option."""
    reps = [len(sample_images(b)) for b in samples]
    assert len(grids) == sum(reps), (len(grids), sum(reps))
    rep = lambda vals: [v for v, n in zip(vals, reps) for _ in range(n)]   # noqa: E731
    questions, Ks, blind = (rep([b['question'] for b in samples]), self.image_ks(samples, grids, train),
                            rep([b.get('fmt') == 'image_first' for b in samples]))
    return self.read_images(questions, grids, Ks, blind=blind)


def old_assemble(self, items, embeds, state, pad=True):
    """``VisionReaderRWKV.assemble`` before the option."""
    dev = self.device
    C = self.rwkv.config.n_embd
    seqs, img_pos, tgt, masks = [], [], [], []
    opens, closes = [], []
    P = 0 if self.reader.prefix is None else self.reader.prefix.shape[0]
    j = 0
    for it in items:
        pre, op, post = old_prompt_parts(self, it['question'], it['has_image'], it.get('fmt'), bool(it.get('think')))
        ids = ([0] * P if it['has_image'] else []) + list(pre)
        pos = []
        if it['has_image']:
            for m in range(it.get('n_images', 1)):
                if m:
                    closes.append((len(seqs), len(ids)))
                    ids += self.ids_close
                opens.append((len(seqs), len(ids)))
                ids += op
                k = embeds[j].shape[0]
                pos.append((len(ids), k))
                ids += [0] * k
                j += 1
            closes.append((len(seqs), len(ids)))
            ids += post
        else:
            ids += post
        t = list(it.get('target') or [])
        cont, cmask = it.get('cont') or [], it.get('cont_mask') or []
        tgt.append((len(ids), len(t) + len(cont)))
        masks.append([1] * len(t) + list(cmask) if cont else None)
        seqs.append(ids + t + list(cont))
        img_pos.append(pos)
    self._tgt_masks = masks
    self._img_pos = img_pos
    T = max(map(len, seqs))
    if pad:
        T += (-T) % CHUNK
    idx = torch.zeros(len(seqs), T, dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        idx[i, :len(s)] = torch.tensor(s, device=dev)
    x = self.embed(idx)
    if P:
        rows = [i for i, p in enumerate(img_pos) if p]
        if rows:
            bi_p = torch.tensor(rows, device=dev).repeat_interleave(P)
            ti_p = torch.arange(P, device=dev).repeat(len(rows))
            x = x.index_put((bi_p, ti_p), self.reader.prefix.to(x.dtype).repeat(len(rows), 1))
    if self.reader.boundary is not None and opens:
        x = self.put_boundary(x, opens, closes)
    ctx = None
    if any(img_pos):
        bi, ti = [], []
        for i, segs in enumerate(img_pos):
            for s, k in segs:
                bi += [i] * k
                ti += list(range(s, s + k))
        bi = torch.tensor(bi, device=dev)
        ti = torch.tensor(ti, device=dev)
        x = x.index_put((bi, ti), torch.cat(embeds).to(x.dtype))
        lora_mask = torch.zeros(len(seqs), T, dtype=torch.bool, device=dev).index_put(
            (bi, ti), torch.ones(len(bi), dtype=torch.bool, device=dev))
        if self.recipe.lora_skip_second and self.two_look_k:
            j = 0
            for i, segs in enumerate(img_pos):
                for s, k in segs:
                    k2 = embeds[j].k2
                    lora_mask[i, s + k - k2:s + k] = False
                    j += 1
        inject = None
        if state is not None:
            inject = {}
            for layer, vecs in zip(self.reader.state_layers, state):
                z = torch.zeros(len(seqs), T, C, dtype=x.dtype, device=dev)
                inject[layer] = z.index_put((bi, ti), torch.cat(vecs).to(x.dtype))
        ctx = ImageContext(mask=lora_mask, lora=self.reader.lora, inject=inject)
    return x, ctx, tgt, [len(s) for s in seqs], idx


class OldSampleFormat:
    """``data.SampleFormat`` before the option."""

    def __init__(self, mc_shuffle=0.5, blind_frac=0.0, max_answer_chars=2000):
        self.mc_shuffle, self.blind_frac, self.max_answer_chars = mc_shuffle, blind_frac, max_answer_chars

    def __call__(self, r, rng=random):
        try:
            blobs = r.get('images')
            ims = [Image.open(io.BytesIO(b)).convert('RGB') for b in (blobs if blobs else [r['image']])]
        except Exception:
            return None
        im = ims[0]
        q, a = reclean(r['question']), r['answer'][:self.max_answer_chars]
        think = (r.get('think') or '').strip()[:self.max_answer_chars]
        if r.get('kind') == 'mc':
            if not think and rng.random() < self.mc_shuffle:
                q, a = shuffle_options(q, a)
            if rng.random() < 0.3:
                q = inline_options(q)
        item = {'question': q, 'answer': a, 'image': im}
        if len(ims) > 1:
            del item['image']
            item['images'] = ims
        if r.get('turns'):
            item['turns'] = [(reclean(q2), a2[:self.max_answer_chars]) for q2, a2 in json.loads(r['turns'])]
        if think:
            item['think'] = think
        if self.blind_frac and rng.random() < self.blind_frac:
            item['fmt'] = 'image_first'
        return item


def old_est(item, extra_k):
    """``prefetcher``'s token estimate before the option."""
    n = len(sample_images(item))
    turns = item.get('turns') or []
    k_tokens = item['K'] if n == 1 else sum(item['K']) + 4 * n
    return (len(item['question']) // 3 + k_tokens + extra_k * n + len(item['answer']) // 3 + 24
            + sum(len(q2) + len(a2) for q2, a2 in turns) // 3 + 16 * len(turns) + len(item.get('think', '')) // 3)


MC = 'Which is larger?\nA. the red bar\nB. the blue bar\nC. the green bar\nAnswer with the option\'s letter from ' \
     'the given choices directly.'


def rows():
    """Rows of every kind: one image, multiple choice (shuffled and inlined), turns, several images, thinking."""
    return [{'image': png(160, 128, 1), 'question': 'How many bars?', 'answer': '4', 'kind': 'short'},
            {'image': png(96, 64, 2), 'question': MC, 'answer': 'B', 'kind': 'mc'},
            {'image': png(64, 64, 3), 'question': 'Describe.', 'answer': 'x' * 30, 'kind': 'long',
             'turns': json.dumps([['Why?', 'Because.']])},
            {'image': None, 'images': [png(64, 64, 4), png(32, 64, 5)], 'question': 'Same?', 'answer': 'no',
             'kind': 'short'},
            {'image': png(128, 96, 6), 'question': 'What is the sum?', 'answer': '27', 'kind': 'short',
             'think': THINK}]


# ---------------------------------------------------------------------------------------------- off: as before
@pytest.mark.parametrize('blind_frac', [0.0, 0.4])
def test_default_sample_stream_is_the_old_one(blind_frac):
    """--reread-frac 0 (the default): the same items from the same random draws as before the option."""
    for new in (SampleFormat(1.0, blind_frac), SampleFormat(1.0, blind_frac, 2000, 0.0)):
        old = OldSampleFormat(1.0, blind_frac)
        a, b = random.Random(5), random.Random(5)
        random.seed(7)   # (shuffle_options permutes with the module's generator)
        got = [comparable(new(r, a)) for r in rows() * 20]
        state = random.getstate()
        random.seed(7)
        want = [comparable(old(r, b)) for r in rows() * 20]
        assert got == want and a.random() == b.random() and random.getstate() == state
        assert not any(g.get('fmt') == 'reread' for g in got)
        assert any(g.get('fmt') == 'image_first' for g in got) == bool(blind_frac)


@pytest.mark.parametrize('boundary', [False, True])
def test_default_sequences_and_loss_are_the_old_ones(rwkv, tok, monkeypatch, boundary):
    """Every format but the new one: the same reads, token ids, inputs, image segments, LoRA mask, state channel,
    targets and loss, bit for bit, as the code before the option."""
    model = make_model(rwkv, tok, boundary=boundary)
    random.seed(0)
    (x, ctx, tgt, lens, idx), embeds, masks, pos = assembled(model, BATCH)
    random.seed(0)
    new_loss, new_info = model.loss(BATCH, grad_ckpt=False, len_power=0.75)
    monkeypatch.setattr(model, 'read_samples', lambda s, g, train=True: old_read_samples(model, s, g, train))
    monkeypatch.setattr(model, 'assemble', lambda *a, **k: old_assemble(model, *a, **k))
    random.seed(0)
    (x0, ctx0, tgt0, lens0, idx0), embeds0, masks0, pos0 = assembled(model, BATCH)
    random.seed(0)
    old_loss, old_info = model.loss(BATCH, grad_ckpt=False, len_power=0.75)
    assert all(torch.equal(a, b) and a.k2 == b.k2 for a, b in zip(embeds, embeds0)) and len(embeds) == 10
    assert torch.equal(idx, idx0) and torch.equal(x, x0) and (tgt, lens, masks, pos) == (tgt0, lens0, masks0, pos0)
    assert torch.equal(ctx.mask, ctx0.mask) and ctx.inject.keys() == ctx0.inject.keys()
    assert all(torch.equal(ctx.inject[k], ctx0.inject[k]) for k in ctx.inject)
    assert torch.equal(new_loss, old_loss) and new_info == old_info
    for b in BATCH:   # and the prompt pieces of every format
        for fmt in (None, 'qiq', 'image_first', 'plain'):
            for think in (False, True):
                assert model.prompt_parts(b['question'], bool(sample_images(b)), fmt, think) == old_prompt_parts(
                    model, b['question'], bool(sample_images(b)), fmt, think)


def test_default_token_estimate_is_the_old_one():
    random.seed(0)
    feed = prefetcher(iter(rows() * 30), PrepTower(), SampleFormat(blind_frac=0.5), token_budget=4000, workers=1,
                      pool=10, extra_k=144)
    got = []
    while len(got) < 30:
        got += next(feed)[0]
    assert {x.get('fmt') for x in got} == {None, 'image_first'}
    assert all(x['est'] == old_est(x, 144) for x in got)


# ---------------------------------------------------------------------------------------------- the layout
def text_of(tok, ids):
    return tok.decode([t for t in ids if t])   # (prefix and image positions are 0)


@pytest.mark.parametrize('images', [[0], [1, 2, 1]])
@pytest.mark.parametrize('think', [False, True])
@pytest.mark.parametrize('question_after', [True, False])
@pytest.mark.parametrize('boundary', [False, True])
def test_reread_layout(rwkv, tok, images, think, question_after, boundary):
    model = make_model(rwkv, tok, boundary=boundary, question_after=question_after)
    n = len(images)
    K = 16 if n == 1 else [16, 12, 16]
    row = {'question': Q, 'answer': 'B', 'K': K, 'fmt': 'reread', **({'image': 0} if n == 1 else {'images': images})}
    if think:
        row['think'] = 'The left box is blue.'
    first, qfirst = dict(row, fmt='image_first'), dict(row, fmt=None)

    # the readings: every image blind, then every image with the question; one K and one grid per image
    grids = model.tower_grids([row])
    questions, Ks, blind, reads = model.read_args([row], grids)
    ks = [K] if n == 1 else K
    assert questions == [Q] * (2 * n) and Ks == ks * 2 and blind == [True] * n + [False] * n
    assert len(grids) == n and all(a is b for a, b in zip(reads, list(grids) * 2))
    q1, k1, b1, g1 = model.read_args([first], grids)   # image_first: one reading
    assert (q1, k1, b1) == ([Q] * n, ks, [True] * n) and all(a is b for a, b in zip(g1, grids)) and len(g1) == n

    (x, ctx, tgt, lens, idx), embeds, masks, pos = assembled(model, [row])
    (_, ctx1, tgt1, lens1, idx1), embeds1, _, pos1 = assembled(model, [first])
    (_, ctx2, tgt2, lens2, idx2), embeds2, _, pos2 = assembled(model, [qfirst])
    (s, m), = tgt
    assert len(embeds) == 2 * n and len(pos[0]) == 2 * n
    assert [e.shape[0] for e in embeds] == [e.shape[0] for e in embeds1] * 2 == [k for _, k in pos[0]]

    # the text: "User:" (segments) "\n{q}" (segments) ["\n{q}"] "\n\nAssistant: ..." and the targets
    seg, q = '\n<image></image>' * n, clean_question(Q)
    asst = '\n\nAssistant: <think' + ('' if think else '></think')
    assert text_of(tok, idx[0, :s].tolist()) == 'User:' + seg + '\n' + q + seg + ('\n' + q if question_after
                                                                                   else '') + asst
    # = the image-first sequence up to its assistant marker, then the question-first one after "User: {q}"
    marker = len(model.ids_asst_think if think else model.ids_asst)
    head = 3 + len(tok.encode('User: ' + q))
    assert idx[0, :s].tolist() == idx1[0, :tgt1[0][0] - marker].tolist() + idx2[0, head:tgt2[0][0]].tolist()
    # the targets are those of the same row in the other formats (the answer, and the thinking)
    assert idx[0, s:s + m].tolist() == idx1[0, tgt1[0][0]:sum(tgt1[0])].tolist() == model.target_ids(
        'B', row.get('think')) and masks == [None]

    # every segment: boundary vectors at its delimiters, LoRA on its first look, the state channel at all positions
    mask = ctx.mask[0, :, 0]
    want = torch.zeros_like(mask)
    for (p, k), e in zip(pos[0], embeds):
        want[p:p + k - e.k2] = True
        for layer in ctx.inject:
            assert (ctx.inject[layer][0, p:p + k].abs().sum(-1) > 0).all()
        if boundary:
            b = model.reader.boundary
            assert torch.equal(x[0, p - b.open.shape[0]:p], b.open.to(x.dtype))
            assert torch.equal(x[0, p + k:p + k + b.close.shape[0]], b.close.to(x.dtype))
    assert torch.equal(mask, want) and int(mask.sum()) == sum(e.shape[0] - e.k2 for e in embeds)
    image = torch.zeros_like(mask)
    for p, k in pos[0]:
        image[p:p + k] = True
    for layer in ctx.inject:
        assert not ctx.inject[layer][0, ~image].any()
    assert torch.equal(x[0, :3], model.reader.prefix.to(x.dtype))   # the prefix once
    # the blind readings are image_first's, the readings with the question qiq's (one batch, so up to rounding)
    for j in range(n):
        torch.testing.assert_close(embeds[j], embeds1[j], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(embeds[n + j], embeds2[j], rtol=1e-5, atol=1e-6)
        assert (embeds[j] - embeds[n + j]).abs().max() > 1e-3


def test_reread_in_a_multi_turn_row(rwkv, tok):
    """The later turns follow the re-read first turn; only the answers count."""
    model = make_model(rwkv, tok)
    row = {'question': 'What is shown?', 'images': [0, 2], 'K': [16, 12], 'answer': 'two charts', 'fmt': 'reread',
           'turns': [('Which is larger?', 'the first'), ('By how much?', 'twice')], 'think': 'Twice as tall.'}
    (_, _, tgt, _, idx), embeds, masks, _ = assembled(model, [row])
    (s, m), mask = tgt[0], masks[0]
    text = text_of(tok, idx[0, :s + m].tolist())
    seg = '\n<image></image>' * 2
    assert text == ('User:' + seg + '\nWhat is shown?' + seg + '\nWhat is shown?\n\nAssistant: <think></think>'
                    + 'two charts\n\nUser: Which is larger?\n\nAssistant: <think></think>the first\n\n'
                    + 'User: By how much?\n\nAssistant: <think>Twice as tall.</think>twice\n\n')
    ids = idx[0, s:s + m].tolist()
    assert tok.decode([t for t, k in zip(ids, mask) if k]) == ('>two charts\n\n>the first\n\n>Twice as tall.'
                                                               '</think>twice\n\n')
    assert len(embeds) == 4


# ---------------------------------------------------------------------------------------------- the loss
class CountingTower(ComputeTower):
    def __init__(self):
        super().__init__()
        self.calls = []

    def __call__(self, images, prepared=None):
        self.calls.append(list(images))
        return super().__call__(images, prepared)


def test_reread_loss(rwkv, tok):
    model = make_model(rwkv, tok)
    model.tower = CountingTower()
    row = {'question': 'Which one?', 'images': [1, 2], 'K': [9, 12], 'answer': 'the second', 'fmt': 'reread'}
    batch = BATCH[:2] + [row] + BATCH[2:]
    random.seed(0)
    loss, info = model.loss(batch, grad_ckpt=False, len_power=0.75)
    assert model.tower.calls == [[im for b in batch for im in sample_images(b)]]   # once per image of the batch
    assert model.tower.calls[0][2:4] == [1, 2]                                   # (the re-read row's: once each)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and p.grad.abs().sum() > 0
                                        for p in model.reader.parameters())
    # the other rows keep their sequences and targets
    random.seed(0)
    (_, _, tgt0, _, idx0), _, masks0, _ = assembled(model, BATCH)
    random.seed(0)
    (_, _, tgt, _, idx), _, masks, _ = assembled(model, batch)
    keep = [0, 1] + list(range(3, len(batch)))
    assert [tgt[i] for i in keep] == tgt0 and [masks[i] for i in keep] == masks0
    for i, i0 in zip(keep, range(len(BATCH))):
        s, n = tgt0[i0]
        assert idx[i, :s + n].tolist() == idx0[i0, :s + n].tolist()
    # the same answer tokens as image first; the second reading changes what the answer is predicted from (the tiny
    # model's loss barely moves with any image: compared at the last block's outputs), and it is trained
    with torch.no_grad():
        _, i_re = model.loss([row], grad_ckpt=False)
        _, i_first = model.loss([dict(row, fmt='image_first')], grad_ckpt=False)
        outs = []
        for b in (row, dict(row, fmt='image_first')):
            (x, ctx, ((s, n),), _, _), _, _, _ = assembled(model, [b])
            outs.append(model.run_rwkv(x, ctx, dtype=torch.float32)[0, s - 1:s - 1 + n])
    assert i_re['tokens'] == i_first['tokens'] == len(model.target_ids('the second'))
    assert i_re['seq_tokens'] > i_first['seq_tokens'] and (outs[0] - outs[1]).abs().max() > 1e-6
    model.reader.zero_grad()
    model.loss([row], grad_ckpt=False)[0].backward()
    g_re = [p.grad.clone() for p in model.reader.parameters()]
    model.reader.zero_grad()
    model.loss([dict(row, fmt='image_first')], grad_ckpt=False)[0].backward()
    assert any(not torch.allclose(a, p.grad) for a, p in zip(g_re, model.reader.parameters()))


def test_reread_generation_is_the_prefix_rerun(rwkv, tok):
    """``generate`` of re-read samples (several readings per sample) = greedy decoding by re-assembling the prompt."""
    model = make_model(rwkv, tok)
    batch = [{'question': 'Which one?', 'images': [1, 2], 'fmt': 'reread'}, {'question': 'Plain', 'image': None},
             {'question': 'One', 'image': 0, 'fmt': 'reread'}, {'question': 'Two', 'image': 1, 'fmt': 'image_first'}]
    with torch.no_grad():
        fast = model.generate(batch, max_new=6)
        samples = [b for b in batch if sample_images(b)]
        embeds, state = model.read_samples(samples, model.tower([im for b in samples for im in sample_images(b)]),
                                           train=False)
        assert len(embeds) == 4 + 2 + 1
        slow, j = [], 0
        for b in batch:
            n = len(sample_images(b))
            r = n * (2 if b.get('fmt') == 'reread' else 1)
            out = []
            for _ in range(6):
                item = {'question': b['question'], 'has_image': n > 0, 'n_images': n, 'fmt': b.get('fmt'),
                        'target': tok.encode('>') + out}
                x, ctx, _, lens, _ = model.assemble([item], embeds[j:j + r], [layer[j:j + r] for layer in state]
                                                    if n else None)
                h = model.run_rwkv(x, ctx, dtype=torch.bfloat16)
                t = int(model.logits(h[0, lens[0] - 1]).argmax())
                if t == 0:
                    break
                out.append(t)
                if tok.decode(out).endswith('\n\n'):
                    break
            slow.append(tok.decode(out).split('\n\n')[0].strip())
            j += r
    assert fast == slow


# ---------------------------------------------------------------------------------------------- the data path
def test_sample_format_reread_share_and_rows():
    fmt = SampleFormat(1.0, 0.4, 2000, 0.5)
    rng = random.Random(3)
    row = rows()[0]
    counts = {}
    for _ in range(3000):
        f = fmt(row, rng).get('fmt')
        counts[f] = counts.get(f, 0) + 1
    assert abs(counts['reread'] / 3000 - 0.2) < 0.03 and abs(counts['image_first'] / 3000 - 0.2) < 0.03
    # every kind of row can be re-read: several images, turns, thinking, multiple choice; the item is the image-first
    # one with the other format (the draw comes last)
    always, first = SampleFormat(1.0, 1.0, 2000, 1.0), SampleFormat(1.0, 1.0)
    for i, r in enumerate(rows()):
        random.seed(i)   # (shuffle_options permutes with the module's generator)
        a = always(r, random.Random(i))
        random.seed(i)
        b = first(r, random.Random(i))
        assert a['fmt'] == 'reread' and b['fmt'] == 'image_first'
        assert comparable(dict(a, fmt=None)) == comparable(dict(b, fmt=None))
    # at most REREAD_MAX_IMAGES images (each read twice); a question to read with
    many = lambda k: {'image': None, 'images': [png(32, 32, 40 + i) for i in range(k)], 'question': 'Which?',   # noqa
                      'answer': '1', 'kind': 'short'}
    assert REREAD_MAX_IMAGES == 8
    assert always(many(8))['fmt'] == 'reread' and always(many(9))['fmt'] == 'image_first'
    assert always(dict(rows()[0], question=' \n\n '))['fmt'] == 'image_first'
    # the option needs image-first samples to choose from
    assert SampleFormat(1.0, 0.0, 2000, 1.0)(rows()[0]).get('fmt') is None


def test_text_tokens_count_chinese_in_full():
    """The token estimate that fills a micro-batch: a third of the characters, but a token for every Chinese one (a page of
    small type written out was taken for a third of its size)."""
    assert text_tokens('How many people are there?') == 26 // 3 and text_tokens() == 0
    assert text_tokens('ab', 'cd') == 4 // 3   # added up first, as before
    assert text_tokens('把这一段抄下来。') == 8 and text_tokens('订单 A-1024 已发货') == 5 + 8 // 3


def test_reread_share_by_shard():
    """--reread-by: pages to be copied are never read only before the question; the others keep --reread-frac, draw for draw."""
    by = train.parse_multi_single(['1:^letters', '0:^photo'])
    fmt, plain = SampleFormat(1.0, 0.4, 2000, 0.5, reread_by=by), SampleFormat(1.0, 0.4, 2000, 0.5)
    seen = {}
    for name in ('letters-00003.parquet', 'photo-1.parquet', 'office-2.parquet', None):
        row, a, b = dict(rows()[0], **({'_file': f'/data/{name}'} if name else {})), random.Random(5), random.Random(5)
        seen[name] = got = [fmt(row, a).get('fmt') for _ in range(2000)]
        if name in ('office-2.parquet', None):
            assert got == [plain(row, b).get('fmt') for _ in range(2000)]
    share = lambda name, f: seen[name].count(f) / 2000   # noqa: E731
    assert abs(share('letters-00003.parquet', 'reread') - 0.4) < 0.04 and share('letters-00003.parquet', 'image_first') == 0
    assert abs(share('photo-1.parquet', 'image_first') - 0.4) < 0.04 and share('photo-1.parquet', 'reread') == 0


def test_token_estimate_counts_both_readings():
    random.seed(1)
    budget = 900
    feed = prefetcher(iter(rows() * 40), PrepTower(), SampleFormat(1.0, 1.0, 2000, 0.5), token_budget=budget,
                      workers=1, pool=12, extra_k=144)
    got, mbs = [], []
    while len(got) < 60:
        mb = next(feed)[0]
        mbs.append(mb)
        got += mb
    assert {x['fmt'] for x in got} == {'image_first', 'reread'}
    for x in got:
        n = len(sample_images(x))
        again = (x['K'] if n == 1 else sum(x['K'])) + (144 + 7) * n + len(x['question']) // 3
        assert x['est'] == old_est(x, 144) + (again if x['fmt'] == 'reread' else 0)
    for mb in mbs:   # micro-batches under the budget (a sample above it alone)
        assert len(mb) == 1 or len(mb) * max(x['est'] for x in mb) <= budget
    assert any(len(mb) > 1 for mb in mbs) and any(x['est'] > budget // 2 for x in got if x['fmt'] == 'reread')


# ---------------------------------------------------------------------------------------------- the trainer
def test_flag_checks_and_log_line(capsys):
    base = ['--data', 'x', '--out', 'y', '--rwkv', 'r', '--qwen', 'q']
    assert train.parse_args(base).reread_frac == 0.0
    args = train.parse_args(base + ['--blind-frac', '0.4', '--reread-frac', '0.5'])
    assert args.reread_frac == 0.5
    assert train.format_note(args) == ('sample formats: mc-shuffle 0.5 | image first (reader blind) 0.4 of image '
                                       'samples | reread 0.5 of those (20.0% of image samples; both readings of an '
                                       'image use its one K)')
    assert train.format_note(train.parse_args(base + ['--blind-frac', '0.4'])).endswith('| reread 0 of those')
    by = train.parse_args(base + ['--blind-frac', '0.4', '--reread-frac', '0.5', '--reread-by', '1:^letters', '0.8:^web'])
    assert train.format_note(by) == train.format_note(args) + ' | reread share by shard: 1:^letters, 0.8:^web'
    for bad in (['--reread-frac', '0.5'], ['--blind-frac', '0.4', '--reread-frac', '1.5'], ['--reread-by', '1:^letters'],
                ['--blind-frac', '0.4', '--reread-by', '1.2:^letters'], ['--blind-frac', '0.4', '--reread-by', 'letters']):
        with pytest.raises(SystemExit):
            train.parse_args(base + bad)
    assert '--reread-frac' in capsys.readouterr().err


def micro_batches(step):
    """A step of the tiny trainer with re-read rows: one image, several, a multi-turn one with thinking."""
    return [[{'question': f'How many? {step}', 'image': 0, 'answer': str(3 + step), 'K': 16, 'fmt': 'reread'},
             {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first',
              'turns': [('And the colour?', 'red')]}],
            [{'question': 'Text only', 'image': None, 'answer': 'yes'},
             {'question': f'Which one? {step}', 'images': [1, 0], 'answer': 'left', 'K': [9, 16], 'fmt': 'reread',
              'turns': [('Sure?', 'yes')], 'think': 'The left one is larger.'}]]


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_runs_reread_rows(tiny_trainer, tmp_path, monkeypatch, capsys):   # noqa: F811
    monkeypatch.setattr(tiny, 'micro_batches', micro_batches)
    seen, stub = {}, train.prefetcher   # the fixture's, which records the other arguments

    def feed(rows, tower, fmt, token_budget, **kw):
        seen['fmt'] = fmt
        return stub(rows, tower, fmt, token_budget, **kw)
    monkeypatch.setattr(train, 'prefetcher', feed)
    tiny_trainer(tmp_path / 'r', '--steps', '2', '--blind-frac', '0.4', '--reread-frac', '0.5')
    out = capsys.readouterr().out
    assert 'sample formats: mc-shuffle 0.5 | image first (reader blind) 0.4 of image samples | reread 0.5 of those ' \
           '(20.0% of image samples' in out
    assert (seen['fmt'].blind_frac, seen['fmt'].reread_frac) == (0.4, 0.5)
    ck = load(tmp_path / 'r' / 'last.pt')
    assert ck['step'] == 2 and ck['args']['reread_frac'] == 0.5
    with open(tmp_path / 'r' / 'log.jsonl') as f:
        log = [json.loads(line) for line in f]
    assert [r['step'] for r in log] == [1, 2] and all(r['loss'] == r['loss'] and r['loss'] > 0 for r in log)
    tiny_trainer(tmp_path / 'd', '--steps', '1')
    assert seen['fmt'].reread_frac == 0.0 and 'reread 0 of those' in capsys.readouterr().out
