"""Learning more per image reading (rwkvtune.vision.reader, 2026-12-22), CPU, tiny RWKV-7.

- --look2-pass 0 (recipe ``look2_pass`` False): the second look is conditioned on the question pass instead of an RWKV
  pass over question + first look. It is the reader's second call with the first call's question vectors; that pass is
  gone; everything after it is the same; the recipe says so only when it is off; training resumes with it, export and
  pipeline parallel carry it.
- rows of kind 'multi': every draw asks the row's questions in a new order, none lost, options shuffled with their
  letters; other rows draw exactly what they drew before.
- --multi-single: a share of these rows, by the shard's name, asks one of its questions alone, every one as often, unless the
  image comes first; without the option nothing is drawn; other rows are untouched.
- --turn-power: every answer of a multi-turn sample is weighed on its own; the default is the old loss.

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_multi_question.py
"""
import collections
import inspect
import io
import json
import random
import re

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from rwkvtune.vision.reader import ReaderRecipe, profile, train
from rwkvtune.vision.reader.data import MC_SUFFIX, SampleFormat, parse_multi_single
from rwkvtune.vision.reader.model import answer_loss, turn_spans

from test_vision_reader import tiny_rwkv
from test_vision_reader_boundary import BATCH, assembled, log_of, make_model, trainer   # noqa: F401
from test_vision_reader_max_pixels import load, same, tiny_trainer   # noqa: F401


@pytest.fixture(scope='module')
def rwkv():
    return tiny_rwkv()


@pytest.fixture(scope='module')
def tok():
    return train.official_tokenizer()


# ------------------------------------------------------------------------------------------- the second-look pass
def test_recipe_names_it_only_when_off():
    assert 'look2_pass' not in ReaderRecipe().to_dict()
    assert ReaderRecipe(look2_pass=False).to_dict() == dict(ReaderRecipe().to_dict(), look2_pass=False)
    assert ReaderRecipe(**ReaderRecipe(look2_pass=False).to_dict()).look2_pass is False


def test_second_look_from_the_question_pass(rwkv, tok, monkeypatch):
    model = make_model(rwkv, tok, boundary=True, moved=True)
    passes = []
    run = model.run_rwkv
    monkeypatch.setattr(model, 'run_rwkv', lambda x, *a, **k: passes.append(x.shape) or run(x, *a, **k))
    (x1, ctx1, tgt1, _, idx1), e1, s1 = assembled(model, BATCH)
    assert len(passes) == 2
    passes.clear()
    model.recipe.look2_pass = False
    (x0, ctx0, tgt0, _, idx0), e0, s0 = assembled(model, BATCH)
    assert len(passes) == 1
    assert torch.equal(idx0, idx1) and tgt0 == tgt1 and torch.equal(ctx0.mask, ctx1.mask)

    imgs = [b for b in BATCH if b.get('image') is not None or b.get('images')]
    grids = model.tower_grids(BATCH)
    questions, Ks, blind, grids = model.read_args(imgs, grids)
    ids, mask = model.question_batch(model._question_ids(['' if b else q for q, b in zip(questions, blind)]))
    from rwkvtune.models.rwkv7.image_context import ImageContext
    with torch.no_grad():
        ctx = ImageContext(collect=True)
        run(model.embed(ids), ctx)
        q, m = model.reader.question(ctx.hidden, mask)
        want, wants = model.reader(grids, model.second_look_ks(grids), q, m)
    differs = 0
    for j, (a, b) in enumerate(zip(e0, e1)):
        k2 = a.k2
        assert k2 == b.k2 and torch.equal(a[:-k2], b[:-k2]) and torch.equal(a[-k2:], want[j])
        assert all(torch.equal(l0[j][-k2:], w[j]) and torch.equal(l0[j][:-k2], l1[j][:-k2])
                   for l0, l1, w in zip(s0, s1, wants))
        differs += not torch.equal(a[-k2:], b[-k2:])
    assert differs == len(e0)   # and it is a different conditioning


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_switches_it_off_and_keeps_it(trainer, tmp_path, capsys):   # noqa: F811
    trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '1')
    assert 'look2_pass' not in load(tmp_path / 'a' / 'last.pt')['recipe']
    trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '2', '--resume', '--look2-pass', '0')
    assert load(tmp_path / 'a' / 'last.pt')['recipe']['look2_pass'] is False
    capsys.readouterr()
    model, _ = trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '3', '--resume')   # not repeated: kept
    assert model.recipe.look2_pass is False and 'second look of the checkpoint kept' in capsys.readouterr().out
    model, _ = trainer(tmp_path / 'a', '--steps', '4', '--resume', '--look2-pass', '1')
    assert model.recipe.look2_pass is True and 'look2_pass' not in load(tmp_path / 'a' / 'last.pt')['recipe']


# ------------------------------------------------------------------------------------------- several questions
def png():
    b = io.BytesIO()
    Image.new('RGB', (64, 64), (200, 30, 30)).save(b, 'PNG')
    return b.getvalue()


def row(n, kind='multi', **kw):
    return dict(image=png(), question='Q0?', answer='a0', kind=kind, source='s',
                turns=json.dumps([[f'Q{i}?', f'a{i}'] for i in range(1, n)]), **kw)


def test_multi_rows_are_asked_in_a_new_order_every_time():
    fmt, rng = SampleFormat(0.0), random.Random(3)
    first, r = collections.Counter(), row(5)
    for _ in range(400):
        it = fmt(r, rng)
        qas = [(it['question'], it['answer'])] + it['turns']
        assert sorted(qas) == [(f'Q{i}?', f'a{i}') for i in range(5)]
        first[it['question']] += 1
    assert set(first) == {f'Q{i}?' for i in range(5)} and min(first.values()) > 50
    assert r['question'] == 'Q0?'   # the row itself is untouched
    it = fmt(row(3, kind='short'), rng)   # a conversation keeps its order
    assert it['question'] == 'Q0?' and it['turns'] == [('Q1?', 'a1'), ('Q2?', 'a2')]


def test_a_share_of_the_multi_rows_asks_one_question_alone():
    fmt, rng = SampleFormat(0.0, blind_frac=0.5, reread_frac=0.5, multi_single=parse_multi_single(['0.7'])), random.Random(4)
    alone, asked, r = collections.Counter(), collections.Counter(), row(5)
    for _ in range(2000):
        it = fmt(r, rng)
        f = it.get('fmt') or 'question_first'
        asked[f] += 1
        if 'turns' not in it:
            alone[f, it['question']] += 1
        else:
            assert len(it['turns']) == 4
    n = {f: sum(v for (g, _), v in alone.items() if g == f) / asked[f] for f in asked}
    assert set(n) == {'question_first', 'image_first', 'reread'} and n['image_first'] == 0
    assert abs(n['question_first'] - 0.7) < 0.05 and abs(n['reread'] - 0.7) < 0.08
    each = [sum(v for (_, q), v in alone.items() if q == f'Q{i}?') for i in range(5)]
    assert max(each) < 1.4 * min(each)
    it = SampleFormat(0.0, multi_single=parse_multi_single(['1']))(row(3, kind='short'), rng)      # a conversation stays whole
    assert len(it['turns']) == 2
    for r, more in ((row(4), 1), (row(4, kind='short'), 0), (dict(row(1), turns=''), 0)):      # one draw more, for such rows only
        a, b = random.Random(5), random.Random(5)
        SampleFormat(1.0, multi_single=parse_multi_single(['0.5']))(r, a)
        SampleFormat(1.0)(r, b)
        [b.random() for _ in range(more)]
        assert a.getstate() == b.getstate()


def test_the_share_goes_by_the_shards_name():
    fmt, rng = SampleFormat(0.0, multi_single=parse_multi_single(['1:fintab|docqa', '0:web', '0.5'])), random.Random(4)
    alone = {f: sum('turns' not in fmt(dict(row(4), _file=f'/data/{f}-00001.parquet'), rng) for _ in range(400)) / 400 for f in ('fintab', 'docqa_idl', 'web', 'gqa')}
    assert alone['fintab'] == alone['docqa_idl'] == 1 and alone['web'] == 0 and abs(alone['gqa'] - 0.5) < 0.08


def test_the_option_of_the_trainer_and_the_profiler():
    must = ['--data', 'd', '--rwkv', 'r', '--qwen', 'q', '--out', 'o']
    args = train.parse_args(must + ['--multi-single', '1:fintab', '0.5'])
    assert 'one question alone, unless the image comes first: 1:fintab, 0.5' in train.format_note(args)
    assert train.parse_args(must).multi_single == [] and 'alone' not in train.format_note(train.parse_args(must))
    for bad in ('-1', '1.5', 'x', '0.5:('):
        with pytest.raises(SystemExit):
            train.parse_args(must + ['--multi-single', bad])
    text = inspect.getsource(profile)      # every option of the sample formats that it reads is one of its own
    assert {o for o in re.findall(r'args\.(\w+)', text) if o.startswith(('multi_', 'think_', 'blind_', 'reread_', 'mc_'))} <= \
        {o.replace('-', '_') for o in re.findall(r"add_argument\('--([\w-]+)'", text)}


def test_other_rows_draw_what_they_drew():
    """A row without the kind consumes the generator exactly as before the option."""
    for r in (row(4, kind='short'), dict(row(1), turns='', kind='multi'), dict(row(1), turns=None, kind='short')):
        a, b = random.Random(5), random.Random(5)
        SampleFormat(1.0, blind_frac=0.4, reread_frac=0.5)(r, a)
        b.random()   # the image-first draw
        if a.getstate() != b.getstate():
            b.random()   # and, for an image-first sample, the re-read draw
        assert a.getstate() == b.getstate()


def test_multi_rows_shuffle_options_with_their_letters():
    q = 'Which colour?\nA. red\nB. green\nC. blue' + MC_SUFFIX
    r = dict(image=png(), question='How many?', answer='3', kind='multi', turns=json.dumps([[q, 'B'], ['Is it?', 'I']]))
    fmt, rng, letters = SampleFormat(1.0), random.Random(0), collections.Counter()
    for _ in range(300):
        it = fmt(r, rng)
        qas = dict([(it['question'], it['answer'])] + it['turns'])
        (mq, ma), = [(a, b) for a, b in qas.items() if a.startswith('Which colour')]
        assert f'{ma}. green' in mq or f'{ma}: green' in mq
        assert qas['How many?'] == '3' and qas['Is it?'] == 'I'   # one capital letter, but no options
        letters[ma] += 1
    assert set(letters) == {'A', 'B', 'C'}


# ------------------------------------------------------------------------------------------- the loss
def test_turn_spans():
    assert turn_spans([1, 1, 0, 0, 1, 0, 1, 1]) == [(0, 2), (4, 5), (6, 8)]
    assert turn_spans([1, 1]) == [(0, 2)] and turn_spans([0, 1]) == [(1, 2)] and turn_spans([0]) == []


def test_turn_power_weighs_answers_one_by_one():
    torch.manual_seed(0)
    h, idx = torch.randn(3, 12, 7), torch.randint(0, 7, (3, 12))
    tgt = [(2, 8), (3, 4), (1, 9)]
    masks = [[1, 1, 0, 0, 1, 1, 1, 0], None, [1, 0, 1, 0, 0, 0, 0, 1, 1]]
    ce = [F.cross_entropy(h[i, s - 1:s - 1 + n], idx[i, s:s + n], reduction='none') for i, (s, n) in enumerate(tgt)]
    p = 0.75
    a = [ce[0][0:2].sum() / 2 ** p, ce[0][4:7].sum() / 3 ** p]
    b = ce[1].sum() / 4 ** p
    c = [ce[2][0:1].sum(), ce[2][2:3].sum(), ce[2][7:9].sum() / 2 ** p]
    for q in (0.0, 0.5, 1.0):
        loss, n = answer_loss(lambda x: x, h, tgt, idx, masks, p, q)
        want = (sum(a) / 2 ** q + b + sum(c) / 3 ** q) / 3
        assert torch.allclose(loss, want, atol=1e-6) and n == 5 + 4 + 4
    old, n = answer_loss(lambda x: x, h, tgt, idx, masks, p)   # the default: all answer tokens as one answer
    want = ((ce[0] * torch.tensor(masks[0])).sum() / 5 ** p + b + (ce[2] * torch.tensor(masks[2])).sum() / 4 ** p) / 3
    assert torch.allclose(old, want, atol=1e-6) and n == 13


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_takes_turn_power(trainer, tmp_path):   # noqa: F811
    trainer(tmp_path / 'a', '--steps', '2')
    trainer(tmp_path / 'b', '--steps', '2', '--turn-power', '0')   # (0.5 is --len-power's default: equal lengths would tie)
    a, b = log_of(tmp_path / 'a'), log_of(tmp_path / 'b')
    assert a[2]['loss'] != b[2]['loss'] or a[1]['loss'] != b[1]['loss']   # the fixed micro-batches have multi-turn rows
    assert not same(load(tmp_path / 'a' / 'last.pt')['reader'], load(tmp_path / 'b' / 'last.pt')['reader'])
