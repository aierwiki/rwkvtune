"""Rows that carry thinking (rwkvtune.vision.reader, 2026-12-20), on the tiny random RWKV-7 of test_vision_reader.

A sample with ``think`` is laid out with the think block open and its thinking, the closing tag and the answer as
targets, all counted by the loss; in a multi-turn sample the thinking belongs to the last answer. A sample without it
is assembled, and loses, exactly as before the option existed (the old ``loss_items`` / ``SampleFormat`` are spelled
out here).
"""
import collections
import io
import json
import random
import re

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV, train
from rwkvtune.vision.reader.data import (SampleFormat, inline_options, parse_think_open, prefetcher, reclean,
                                         shuffle_options)
from rwkvtune.vision.reader.model import ASSISTANT, ASSISTANT_THINK, STOP, THINK_CLOSE, clean_question, sample_images
from rwkvtune.vision.reader.modules import Reader
from rwkvtune.vision.reader.train import official_tokenizer

from test_vision_reader import C, L, FakeTower, tiny_rwkv

THINK = 'The bar for 2018 is at 12 and the bar for 2019 is at 15. 12 + 15 = 27, so the answer is 27.'


@pytest.fixture(scope='module')
def rwkv():
    return tiny_rwkv()


@pytest.fixture(scope='module')
def tok():
    return official_tokenizer()


def make_model(rwkv, tok, prefix=3, question_after=True):
    torch.manual_seed(0)
    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    model = VisionReaderRWKV(rwkv, FakeTower(), tok, reader,
                             ReaderRecipe(two_look_k=6, k_small=16, k_large=16, question_after=question_after))
    if prefix:
        model.enable_prefix(prefix)
    model.enable_lora(4)
    with torch.no_grad():
        for p in model.reader.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return model


def assembled(model, batch):
    """(items, x, ctx, tgt, idx, target masks) of a training batch, as ``loss`` assembles it."""
    imgs = [b for b in batch if sample_images(b)]
    embeds, state = [], None
    if imgs:
        with torch.no_grad():
            embeds, state = model.read_samples(imgs, model.tower_grids(batch))
    items = model.loss_items(batch)
    x, ctx, tgt, _, idx = model.assemble(items, embeds, state)
    return items, x, ctx, tgt, idx, model._tgt_masks


def text_of(tok, ids):
    return tok.decode([t for t in ids if t])   # (prefix and image positions are 0)


# ---------------------------------------------------------------------------------------------- the format
@pytest.mark.parametrize('fmt', [None, 'image_first', 'plain'])
@pytest.mark.parametrize('image', [0, None])
def test_think_row_layout_and_targets(rwkv, tok, fmt, image):
    model = make_model(rwkv, tok)
    q = 'What is the sum of 2018 and 2019?\nAnswer the question with a single word.'
    row = {'question': q, 'image': image, 'answer': '27', 'K': 16, 'fmt': fmt, 'think': THINK}
    direct = {k: v for k, v in row.items() if k != 'think'}
    items, _, _, tgt, idx, masks = assembled(model, [row, direct])
    (s, n), (s0, n0) = tgt
    target = tok.encode('>') + tok.encode(THINK + '</think>') + tok.encode('27\n\n')
    assert items[0]['think'] is True and 'think' not in items[1] and masks == [None, None]   # every target counts
    assert idx[0, s:s + n].tolist() == target == items[0]['target']
    assert tok.decode(target) == '>' + THINK + THINK_CLOSE + '27' + STOP
    # the prompt: the direct row's, with the think block left open instead of closed empty
    head, head0 = idx[0, :s].tolist(), idx[1, :s0].tolist()
    open_ids, closed_ids = tok.encode(ASSISTANT_THINK), tok.encode(ASSISTANT)
    assert head[-len(open_ids):] == open_ids and head0[-len(closed_ids):] == closed_ids
    assert head[:-len(open_ids)] == head0[:-len(closed_ids)]
    assert text_of(tok, head).endswith('\n\nAssistant: <think') and not text_of(tok, head).endswith('</think')
    assert text_of(tok, idx[0, :s + n].tolist()).endswith(
        '\n\nAssistant: <think>' + THINK + '</think>27\n\n')
    # the same image positions and LoRA mask as the direct row (the thinking is text: original weights)
    assert model._img_pos[0] == model._img_pos[1]
    assert idx[1, s0:s0 + n0].tolist() == tok.encode('>') + tok.encode('27\n\n')
    # the closing tag after a full stop is the base model's own tokenization of it (".</" "think" ">"); the answer
    # after it is the direct row's answer after its forced ">", token for token
    assert [tok.decode([t]) for t in target[-5:]] == ['.</', 'think', '>', '27', '\n\n']
    assert target[-3:] == idx[1, s0:s0 + n0].tolist() == tok.encode('>') + tok.encode('27\n\n')


@pytest.mark.parametrize('answer', ['-5', '(3, 4)', '"OPEN"', '.5', '=x'])
def test_answer_tokens_after_the_closing_tag_are_the_direct_ones(rwkv, tok, answer):
    """An answer that starts with punctuation is not merged into the closing tag (one string would give ">-" "5")."""
    model = make_model(rwkv, tok)
    direct, think = model.target_ids(answer), model.target_ids(answer, 'It is below zero')
    assert tok.encode('It is below zero</think>' + answer)[-len(tok.encode(answer)):] != tok.encode(answer)
    assert think == tok.encode('>') + tok.encode('It is below zero</think>') + tok.encode(answer + STOP)
    assert think[-len(direct):] == direct and tok.decode(think) == '>It is below zero</think>' + answer + STOP


def test_an_answer_cut_at_the_limit_is_not_ended(rwkv, tok):
    """A long answer is cut at --max-answer-chars. What is left goes on, so the target has no stop: with one, whole screens written
    out ended in the middle of a line. Where something follows it (a later turn, the message a picture is read again for), and in
    an answer within the limit, the stop stays."""
    model, long = make_model(rwkv, tok), 'def area(width, height):\n    return width * height\n'
    fmt = SampleFormat(mc_shuffle=0.0, max_answer_chars=30)
    row = dict(rows()[0], answer=long, kind='long')
    item = fmt(row)
    assert item['answer'] == long[:30]
    assert model.loss_items([item])[0]['target'] == tok.encode('>') + tok.encode(long[:30])
    assert model.loss_items([fmt(dict(row, answer='42'))])[0]['target'] == tok.encode('>') + tok.encode('42' + STOP)
    assert model.loss_items([fmt(dict(row, think=THINK))])[0]['target'][-len(tok.encode(long[:30])):] == tok.encode(long[:30])
    ends = tok.encode(long[:30] + STOP)
    talk = model.loss_items([fmt(dict(row, turns=json.dumps([['And then?', long], ['And after that?', long]])))])[0]
    assert talk['target'][1:] == ends and [talk['cont'][i:i + len(ends)] for i in range(len(talk['cont']))].count(ends) == 1
    assert talk['cont'][-len(tok.encode(long[:30])):] == tok.encode(long[:30])
    again = fmt(dict(row, history=json.dumps([['What is this?', long]])))
    assert again['history'] == [('What is this?', long[:30])] and tok.decode(model.turn_ids(*again['history'][0])).endswith(long[:30].rstrip() + STOP)


def test_think_prompt_is_the_generation_prompt(rwkv, tok):
    """What ``generate(think=True)`` prefills (the open block and the forced prefix) is the head of the training
    sequence of a row with thinking."""
    model = make_model(rwkv, tok)
    q = 'How many?'
    asst = list(model.ids_asst)
    with torch.no_grad():
        embeds, state = model.read_samples([{'question': q, 'image': 0, 'K': 16}], model.tower([0]))
    forced = tok.encode('>')
    gen, _, _, lens, gidx = model.assemble([{'question': q, 'has_image': True, 'think': True, 'target': forced}],
                                           embeds, state, pad=False)
    _, _, tgt, _, idx = model.assemble(model.loss_items([{'question': q, 'image': 0, 'answer': '3', 'think': THINK}]),
                                       embeds, state)
    s = tgt[0][0]
    assert gidx[0].tolist() == idx[0, :s + len(forced)].tolist() and lens == [s + len(forced)]
    with torch.no_grad():
        out = model.generate([{'question': q, 'image': 0, 'K': 16}], think=True, think_new=5)
    assert out == [''] and len(model.last_thoughts) == 1 and model.ids_asst == asst   # (a random model never closes)


# ---------------------------------------------------------------------------------------------- nothing to think
@pytest.mark.parametrize('fmt', [None, 'image_first', 'plain'])
@pytest.mark.parametrize('answer', ['27', '-5', '(3, 4)', '.5', '=x', 'think', '>3', '图'])
def test_think_open_row_closes_the_open_block_at_once(rwkv, tok, fmt, answer):
    """think_open without a thinking text: the prompt of a row with thinking (what rwkvserve renders with thinking on),
    and the closing tag as the first target after the forced ">", encoded on its own."""
    model = make_model(rwkv, tok)
    row = {'question': 'Read the title.', 'image': 0, 'answer': answer, 'K': 16, 'fmt': fmt}
    items, _, _, tgt, idx, masks = assembled(model, [dict(row, think_open=True), dict(row, think=THINK), row])
    (s, n), (s1, n1), (s0, n0) = tgt
    assert masks == [None] * 3 and items[0]['think'] is True
    ids = idx[0, s:s + n].tolist()
    assert s == s1 and torch.equal(idx[0, :s], idx[1, :s])                 # the prompt: thinking on
    close = tok.encode('</think>')
    assert [tok.decode([t]) for t in close] == ['</', 'think', '>']
    assert ids == tok.encode('>') + close + tok.encode(answer + STOP)
    assert ids[1 + len(close):] == idx[0 + 2, s0 + 1:s0 + n0].tolist() == idx[1, s1 + n1 - (n0 - 1):s1 + n1].tolist()
    assert text_of(tok, idx[0, :s + n].tolist()).endswith('\n\nAssistant: <think></think>' + answer + STOP)
    # the same text as the direct row's, but not its tokens: "><" + "/think" of one string never appears after the prompt
    whole = idx[0, :s + n].tolist()
    merged = tok.encode(ASSISTANT)
    assert tok.encode('></')[0] in merged and tok.encode('></')[0] not in whole[s - len(model.ids_asst_think):s + 4]


def test_think_open_loss_multi_turn_and_reread(rwkv, tok):
    model = make_model(rwkv, tok)
    row = {'question': 'What is shown?', 'image': 0, 'answer': 'a bar chart', 'K': 16, 'think_open': True,
           'turns': [('Which year is highest?', '2019')]}
    items, _, _, tgt, idx, masks = assembled(model, [row])
    (s, n), mask = tgt[0], masks[0]
    ids = idx[0, s:s + n].tolist()
    assert 'think' not in items[0]                                         # the earlier answer is direct
    assert tok.decode([t for t, m in zip(ids, mask) if m]) == '>a bar chart\n\n></think>2019\n\n'
    assert tok.decode([t for t, m in zip(ids, mask) if not m]) == 'User: Which year is highest?\n\nAssistant: <think'
    one = {'question': 'Read it.', 'image': 0, 'answer': '27', 'K': 16, 'think_open': True}
    for fmt in (None, 'image_first', 'reread'):
        loss, info = model.loss([dict(one, fmt=fmt)], grad_ckpt=False, len_power=0.75)
        assert info['tokens'] == 1 + 3 + len(tok.encode('27\n\n')) and torch.isfinite(loss)
    two = {'question': 'Same?', 'images': [0, 1], 'answer': 'no', 'K': [9, 9], 'think_open': True, 'fmt': 'reread'}
    assert model.loss([two], grad_ckpt=False)[1]['tokens'] == 1 + 3 + len(tok.encode('no\n\n'))


@pytest.mark.parametrize('off', [False, None])
def test_think_open_off_changes_nothing(rwkv, tok, off):
    """A false / null think_open, and one next to a thinking text: the rows without the column."""
    model = make_model(rwkv, tok)
    batch = plain_batch()
    assert model.loss_items([dict(b, think_open=off) for b in batch]) == old_loss_items(model, batch)
    think = [dict(b, think=THINK) for b in batch]
    assert model.loss_items([dict(b, think_open=True) for b in think]) == model.loss_items(think)


# ---------------------------------------------------------------------------------------------- the loss
def test_loss_counts_thinking_closing_tag_and_answer(rwkv, tok):
    model = make_model(rwkv, tok)
    row = {'question': 'What is the sum?', 'image': 0, 'answer': '27', 'K': 16, 'think': THINK}
    direct = {k: v for k, v in row.items() if k != 'think'}
    loss, info = model.loss([row], grad_ckpt=False, len_power=0.75)
    n_think = 1 + len(tok.encode(THINK + '</think>')) + len(tok.encode('27\n\n'))
    assert info['tokens'] == n_think > 20
    assert model.loss([direct], grad_ckpt=False, len_power=0.75)[1]['tokens'] == 1 + len(tok.encode('27\n\n')) == 3
    # the loss is the summed cross-entropy over the forced ">", every thinking token, "</think>", the answer and
    # the stop, over n ** 0.75
    _, x, ctx, tgt, idx, _ = assembled(model, [row])
    (s, n), = tgt
    with torch.no_grad():
        h = model.run_rwkv(x, ctx, dtype=torch.bfloat16)
        ce = F.cross_entropy(model.logits(h[0, s - 1:s - 1 + n]).float(), idx[0, s:s + n], reduction='none')
    assert n == n_think and tok.decode(idx[0, s:s + n].tolist()) == '>' + THINK + '</think>27\n\n'
    torch.testing.assert_close(loss.detach(), ce.sum() / n ** 0.75, rtol=1e-5, atol=1e-6)
    close = [tok.decode([t]) for t in idx[0, s:s + n].tolist()].index('.</')
    assert ce[close:close + 3].min() > 0   # the closing tag is in the sum
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.reader.parameters())


def test_multi_turn_thinking_belongs_to_the_last_answer(rwkv, tok):
    """Earlier answers stay direct (a served conversation carries its earlier replies without their thinking); the
    last one is thought through, and its thinking counts like its answer."""
    model = make_model(rwkv, tok)
    row = {'question': 'What is shown?', 'image': 0, 'answer': 'a bar chart', 'K': 16, 'think': THINK,
           'turns': [('Which year is highest?', '2019'), ('What is the sum of 2018 and 2019?', '27')]}
    items, _, _, tgt, idx, masks = assembled(model, [row])
    (s, n), mask = tgt[0], masks[0]
    assert 'think' not in items[0]   # the first answer is direct
    text = text_of(tok, idx[0, :s + n].tolist())
    assert text.endswith(
        '\n\nAssistant: <think></think>a bar chart\n\n'
        'User: Which year is highest?\n\nAssistant: <think></think>2019\n\n'
        'User: What is the sum of 2018 and 2019?\n\nAssistant: <think>' + THINK + '</think>27\n\n')
    assert text.count('<think>') == 3 and text.count('</think>') == 3
    ids = idx[0, s:s + n].tolist()
    counted = tok.decode([t for t, m in zip(ids, mask) if m])
    skipped = tok.decode([t for t, m in zip(ids, mask) if not m])
    assert counted == '>a bar chart\n\n>2019\n\n>' + THINK + '</think>27\n\n'
    assert skipped == ('User: Which year is highest?\n\nAssistant: <think></think'
                       'User: What is the sum of 2018 and 2019?\n\nAssistant: <think')
    loss, info = model.loss([row], grad_ckpt=False)
    assert info['tokens'] == sum(mask) and torch.isfinite(loss)


# ---------------------------------------------------------------------------------------------- rows without thinking
def old_loss_items(model, batch):
    """``VisionReaderRWKV.loss_items`` before rows could carry thinking."""
    items = [{'question': b['question'], 'has_image': bool(sample_images(b)), 'n_images': len(sample_images(b)),
              'target': model.tok.encode(model.recipe.answer_prefix) + model.tok.encode(b['answer'] + STOP),
              'fmt': b.get('fmt')} for b in batch]
    for it, b in zip(items, batch):
        if b.get('turns'):
            cont, cmask = [], []
            for q2, a2 in b['turns']:
                u = model.tok.encode('User: ' + clean_question(q2)) + list(model.ids_asst)
                a = model.tok.encode(model.recipe.answer_prefix) + model.tok.encode(a2 + STOP)
                cont += u + a
                cmask += [0] * len(u) + [1] * len(a)
            it['cont'], it['cont_mask'] = cont, cmask
    return items


def plain_batch():
    return [{'question': 'How many?', 'image': 0, 'answer': '3', 'K': 16},
            {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first',
             'turns': [('And the colour?', 'red'), ('Sure?', 'yes')]},
            {'question': 'Two images', 'images': [0, 1], 'answer': 'the first', 'K': [9, 9]},
            {'question': 'Text only', 'image': None, 'answer': 'yes'},
            {'question': 'Plain\n\n\nformat ', 'image': 1, 'answer': 'a long answer, with words', 'K': 16, 'fmt': 'plain'}]


@pytest.mark.parametrize('empty', ['absent', '', None])
def test_rows_without_thinking_are_assembled_and_lose_as_before(rwkv, tok, monkeypatch, empty):
    model = make_model(rwkv, tok)
    batch = plain_batch()
    if empty != 'absent':   # an empty column value is no thinking
        batch = [dict(b, think=empty) for b in batch]
    assert model.loss_items(batch) == old_loss_items(model, batch)
    _, x, ctx, tgt, idx, masks = assembled(model, batch)
    new_loss, new_info = model.loss(batch, grad_ckpt=False, len_power=0.75)
    monkeypatch.setattr(model, 'loss_items', lambda b: old_loss_items(model, b))
    _, x0, ctx0, tgt0, idx0, masks0 = assembled(model, batch)
    old_loss, old_info = model.loss(batch, grad_ckpt=False, len_power=0.75)
    assert torch.equal(idx, idx0) and torch.equal(x, x0) and tgt == tgt0 and masks == masks0
    assert torch.equal(ctx.mask, ctx0.mask) and all(torch.equal(ctx.inject[k], ctx0.inject[k]) for k in ctx.inject)
    assert torch.equal(new_loss, old_loss) and new_info == old_info      # bit for bit


def test_thinking_rows_leave_the_other_rows_of_a_batch_alone(rwkv, tok):
    """A row with thinking next to rows without: their token ids, targets and masks are the ones they have alone."""
    model = make_model(rwkv, tok)
    batch = plain_batch()
    think = {'question': 'What is the sum?', 'image': 0, 'answer': '27', 'K': 16, 'think': THINK}
    _, _, _, tgt0, idx0, masks0 = assembled(model, batch)
    _, _, _, tgt, idx, masks = assembled(model, batch[:2] + [think] + batch[2:])
    keep = [0, 1, 3, 4, 5]
    assert [tgt[i] for i in keep] == tgt0 and [masks[i] for i in keep] == masks0
    for i, i0 in zip(keep, range(5)):
        s, n = tgt0[i0]
        assert idx[i, :s + n].tolist() == idx0[i0, :s + n].tolist()


# ---------------------------------------------------------------------------------------------- the data path
def png(w, h, seed):
    g = torch.Generator().manual_seed(seed)
    px = torch.randint(0, 256, (h, w, 3), generator=g, dtype=torch.uint8)
    buf = io.BytesIO()
    Image.frombytes('RGB', (w, h), bytes(px.flatten().tolist())).save(buf, 'PNG')
    return buf.getvalue()


class OldSampleFormat:
    """``data.SampleFormat`` before rows could carry thinking."""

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
        if r.get('kind') == 'mc':
            if rng.random() < self.mc_shuffle:
                q, a = shuffle_options(q, a)
            if rng.random() < 0.3:
                q = inline_options(q)
        item = {'question': q, 'answer': a, 'image': im}
        if len(ims) > 1:
            del item['image']
            item['images'] = ims
        if r.get('turns'):
            item['turns'] = [(reclean(q2), a2[:self.max_answer_chars]) for q2, a2 in json.loads(r['turns'])]
        if self.blind_frac and rng.random() < self.blind_frac:
            item['fmt'] = 'image_first'
        return item


MC = 'Which is larger?\nA. the red bar\nB. the blue bar\nC. the green bar\nAnswer with the option\'s letter from ' \
     'the given choices directly.'


def rows():
    return [{'image': png(160, 128, 1), 'question': 'How many bars?', 'answer': '4', 'kind': 'short'},
            {'image': png(96, 64, 2), 'question': MC, 'answer': 'B', 'kind': 'mc'},
            {'image': png(64, 64, 3), 'question': 'Describe.', 'answer': 'x' * 30, 'kind': 'long',
             'turns': json.dumps([['Why?', 'Because.']])},
            {'image': None, 'images': [png(64, 64, 4), png(32, 64, 5)], 'question': 'Same?', 'answer': 'no',
             'kind': 'short'}]


def comparable(item):
    out = dict(item)
    for k in ('image', 'images'):
        if k in out:
            ims = out[k] if k == 'images' else [out[k]]
            out[k] = [(im.size, im.tobytes()) for im in ims]
    return out


@pytest.mark.parametrize('column', ['absent', '', None, '   '])
def test_sample_format_without_thinking_is_the_old_one(column):
    """Shards without the column, and rows whose think is empty: the same items from the same random draws."""
    data = rows() if column == 'absent' else [dict(r, think=column) for r in rows()]
    new, old = SampleFormat(blind_frac=0.3), OldSampleFormat(blind_frac=0.3)
    a, b = random.Random(5), random.Random(5)
    random.seed(7)   # (shuffle_options permutes with the module's generator)
    got = [comparable(new(r, a)) for r in data * 12]
    state = random.getstate()
    random.seed(7)
    want = [comparable(old(r, b)) for r in data * 12]
    assert got == want and a.random() == b.random() and random.getstate() == state
    assert not any('think' in g for g in got)
    assert len({g['question'] for g in got if 'red bar' in g['question']}) > 2   # options were shuffled and inlined


def test_sample_format_reads_thinking():
    fmt = SampleFormat(mc_shuffle=1.0, max_answer_chars=40)
    row = dict(rows()[0], think='  ' + THINK + '\n')
    assert fmt(row)['think'] == THINK[:40]                       # stripped, capped like the answer
    assert fmt(dict(rows()[2], think=THINK))['turns'] == [('Why?', 'Because.')]
    # a multiple-choice row with thinking keeps its options where they are (the thinking names the letter)
    rng = random.Random(1)
    mc = [fmt(dict(rows()[1], think='The blue bar is the tallest, so the answer is B.'), rng) for _ in range(20)]
    assert {m['answer'] for m in mc} == {'B'} and all('B. the blue bar' in m['question'] or 'B: the blue bar' in
                                                       m['question'] for m in mc)
    assert {fmt(rows()[1], rng)['answer'] for _ in range(40)} == {'A', 'B', 'C'}   # without: shuffled


def test_sample_format_reads_think_open():
    """think_open: the direct row's item from the same draws (its options shuffled and inlined, formats drawn), plus
    the mark; a thinking text wins over it, false / null / absent is no mark."""
    fmt = SampleFormat(mc_shuffle=1.0, blind_frac=0.5, reread_frac=0.5)
    for r in rows():
        for seed in range(12):
            got = []
            for row in (dict(r, think_open=True), dict(r, think='', think_open=True), dict(r, think_open=False),
                        dict(r, think_open=None), r):
                random.seed(seed)
                got.append(comparable(fmt(row, random.Random(seed))))
            assert got[0] == got[1] == dict(got[4], think_open=True) and got[2] == got[3] == got[4]
    item = fmt(dict(rows()[0], think=THINK, think_open=True))
    assert item['think'] == THINK and 'think_open' not in item
    assert {fmt(dict(rows()[1], think_open=True))['answer'] for _ in range(40)} == {'A', 'B', 'C'}
    assert {fmt(dict(rows()[0], think_open=True)).get('fmt') for _ in range(60)} == {None, 'image_first', 'reread'}


def test_think_open_share_of_the_direct_rows_of_a_source():
    """--think-open: a share of the direct rows of matching shards is asked with thinking on. Everything else of the
    row, and every draw before it, is what it was; rows of other shards draw nothing more."""
    old = SampleFormat(mc_shuffle=1.0, blind_frac=0.5, reread_frac=0.5)
    new = SampleFormat(1.0, 0.5, 2000, 0.5, parse_think_open(['0.4:^multi', '1:^ui_(?!old)', '0.01:^ui_']))
    count = collections.Counter()
    for n in range(300):
        r = rows()[n % len(rows())]
        for name in ('multi_w4-00001.parquet', 'ui_marks-00000.parquet', 'ui_old-00000.parquet', 'chartqa-00000.parquet', None):
            row = dict(r, _file=f'/data/multi/{name}') if name else r
            a, b = random.Random(n), random.Random(n)
            random.seed(n)
            x = comparable(old(row, a))
            random.seed(n)
            y = comparable(new(row, b))
            opened = y.pop('think_open', False)
            assert x == y
            count[name] += opened
            if name in (None, 'chartqa-00000.parquet'):
                assert a.random() == b.random() and not opened
    assert 95 < count['multi_w4-00001.parquet'] < 145 and count['ui_marks-00000.parquet'] == 300
    assert count['ui_old-00000.parquet'] < 15
    every = SampleFormat(think_open=parse_think_open(['1:.']))
    item = every(dict(rows()[0], think=THINK, _file='a.parquet'))
    assert item['think'] == THINK and 'think_open' not in item          # a row that thinks keeps its thinking
    assert every(dict(rows()[0], _file='a.parquet'))['think_open'] is True


@pytest.mark.parametrize('spec', ['0.4', 'x:^multi', '0:^multi', '1.2:^multi', '0.4:', '0.4:('])
def test_think_open_specs(spec):
    with pytest.raises((ValueError, re.error)):
        parse_think_open([spec])
    with pytest.raises(SystemExit):
        train.parse_args(['--rwkv', 'r', '--qwen', 'q', '--data', 'd', '--out', 'o', '--think-open', spec])


def test_think_open_option_reaches_the_log_line():
    args = train.parse_args(['--rwkv', 'r', '--qwen', 'q', '--data', 'd', '--out', 'o', '--think-open', '0.4:^multi',
                             '0.1:^(?!.*chart)', '--mc-shuffle', '1'])
    assert args.think_open == ['0.4:^multi', '0.1:^(?!.*chart)'] and args.mc_shuffle == 1
    assert '0.4:^multi, 0.1:^(?!.*chart)' in train.format_note(args)
    args.think_open = []
    assert 'thinking' not in train.format_note(args)


class PrepTower:
    merge, out_dim = 2, 32

    def prepare(self, images):
        thw = torch.tensor([[1, 2 * max(1, im.height // 32), 2 * max(1, im.width // 32)] for im in images])
        return {'pixel_values': torch.zeros(len(images), 1), 'image_grid_thw': thw}


def test_prefetcher_carries_thinking_and_counts_its_length():
    plain = {'image': png(160, 128, 1), 'question': 'How many bars are there?', 'answer': '4', 'kind': 'short'}
    data = [plain, dict(plain, think=THINK)]
    random.seed(0)
    feed = prefetcher(iter(data * 40), PrepTower(), SampleFormat(), token_budget=4000, workers=1, pool=8, extra_k=144)
    got, batches = [], []
    while len(got) < 16:
        mb, batch, _ = next(feed)
        got += mb
        batches += batch
    with_think = [x for x in got if 'think' in x]
    without = [x for x in got if 'think' not in x]
    assert with_think and without and all(x['think'] == THINK for x in with_think)
    for x in without:   # the estimate of a row without thinking is the old formula
        assert x['est'] == len(x['question']) // 3 + x['K'] + 144 + len(x['answer']) // 3 + 24
    for x in with_think:
        assert x['est'] == len(x['question']) // 3 + x['K'] + 144 + len(x['answer']) // 3 + 24 + len(THINK) // 3
    assert sum('think' in b for b in batches) == len(with_think)       # the loss gets the thinking
    assert all('est' not in b and 'prep' not in b for b in batches)
