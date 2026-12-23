"""One image asked about among others (rwkvtune.vision.reader, 2026-12-23), CPU, tiny RWKV-7.

- --among: a share of the one-image rows comes among images of other rows; the image at the place the question names is the
  row's own, in every wording, English and Chinese, for later questions too; numbers and places of images are drawn evenly;
  rows of several images and other shards are left alone; without the option nothing is drawn.
- --among-unnamed: that share keeps its question and has images of other sources only around its own, which is the last one the
  more often the less the question says what it is about (``tells``); the other samples are those of --among alone.
- --image-numbers (recipe ``image_numbers``): the reader's question of every reading of a message with several images starts
  with the image's place, a blind reading's is that alone; one image and RWKV's own sequence are as without it; the recipe
  names it only when it is on, training resumes with it, pipeline parallel gives the same losses (test_vision_reader_pp).

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_among.py
"""
import collections
import io
import json
import random
import re

import pytest
import torch
from PIL import Image

from rwkvtune.vision.reader import ReaderRecipe, train
from rwkvtune.vision.reader.data import ORDINALS, Among, SampleFormat, name_image, parse_among, prefetcher, tells
from rwkvtune.vision.reader.model import image_places

from test_vision_reader import tiny_rwkv
from test_vision_reader_boundary import BATCH, assembled, make_model, trainer   # noqa: F401
from test_vision_reader_max_pixels import BASE, GridOnly, load, qwen_tower, take, tiny_trainer   # noqa: F401


@pytest.fixture(scope='module')
def rwkv():
    return tiny_rwkv()


@pytest.fixture(scope='module')
def tok():
    return train.official_tokenizer()


# ------------------------------------------------------------------------------------------- the data
def row(k, source='a', **kw):
    """Row k: an image of colour k, a question that says k."""
    b = io.BytesIO()
    Image.new('RGB', (64, 48), (k % 256, k // 256, 7)).save(b, 'PNG')
    return dict({'image': b.getvalue(), 'question': f'What is row {k}?', 'answer': str(k), 'kind': 'short', '_file': f'/d/{source}-0001{k % 10}.parquet'}, **kw)


def colour(im):
    r, g, _ = im.getpixel((0, 0))
    return r + 256 * g


def place_of(q, n):
    """The place (from 1) a question of name_image names."""
    m = re.search(r'(?:[Ii]mage|picture) (\d)', q) or re.search(r'(?:问的是)?第(\d)张', q) or re.search(r'图(\d)', q)
    if m:
        return int(m.group(1))
    m = re.search(r'\b(' + '|'.join(ORDINALS) + r')\b', q)
    if m:
        return ORDINALS.index(m.group(1)) + 1
    m = re.search('第([一二三四五六七八])张', q)
    if m:
        return '一二三四五六七八'.index(m.group(1)) + 1
    assert 'last' in q or '最后' in q, q
    return n


@pytest.mark.parametrize('q', ['What is it?\nAnswer the question with a single word.', '这张表的合计是多少？', 'Read {this} line'])
def test_wordings(q):
    rng, seen = random.Random(0), set()
    for _ in range(600):
        n = rng.randint(2, 8)
        i = rng.randint(1, n)
        got = name_image(q, i, n, rng)
        assert q in got and place_of(got.replace(q, ''), n) == i
        assert ('张' in got.replace(q, '') or '图' in got.replace(q, '')) == ('这' in q)
        seen.add(re.sub(r'\d|' + '|'.join(ORDINALS) + '|[一二三四五六七八](?=张)', '#', got))
    assert len(seen) == 9


def test_the_named_image_is_the_rows_own():
    fmt, rng = SampleFormat(blind_frac=0.4, reread_frac=0.5, among=parse_among(['0.25:4'])), random.Random(3)
    random.seed(4)
    N, P, F, n_rows = collections.Counter(), collections.Counter(), collections.Counter(), 6000
    for k in range(n_rows):
        chinese = k % 5 == 0
        r = row(k, 'abcdefghij'[k % 10], **({'question': f'第几行？{k}'} if chinese else {}))
        if k % 7 == 0:
            r.update(kind='multi', turns=json.dumps([[f'And row {k}?', str(k)]]))
        item = fmt(r, rng)
        assert ('image' in item) != ('images' in item)
        if 'image' in item:
            assert colour(item['image']) == k and place_free(item['question'])
            continue
        n = len(item['images'])
        for q in [item['question']] + [q for q, _ in item.get('turns', [])]:
            at = place_of(q.replace(str(k), ''), n)
            assert colour(item['images'][at - 1]) == k
        others = [colour(im) for im in item['images'] if colour(im) != k]
        assert len(others) == n - 1 == len(set(others)) and all(k - 256 <= x < k for x in others)
        N[n] += 1
        P[at, n] += 1
        F[item.get('fmt')] += 1
    total = sum(N.values())
    assert abs(total / n_rows - 0.25) < 0.02 and set(N) == {2, 3, 4} and min(N.values()) > 0.28 * total
    assert all(P[a, n] > 0.8 * N[n] / n for n in N for a in range(1, n + 1))
    assert set(F) == {None, 'image_first', 'reread'} and abs(F[None] / total - 0.6) < 0.05


def place_free(q):
    return not re.search('mage|icture|张|图', q)


def test_some_are_of_the_same_source():
    fmt, rng, same = SampleFormat(among=Among([(1, re.compile(''))], 3)), random.Random(5), []
    for k in range(3000):
        item = fmt(row(k, 'abcdefghij'[k % 10]), rng)
        if 'images' in item:
            same.append(all(colour(im) % 10 == k % 10 for im in item['images']))
    assert len(same) > 2990 and 0.30 < sum(same) / len(same) < 0.42   # 0.3, and one other image by chance: 0.7 * 0.5 * 0.1


def test_which_rows():
    fmt, rng = SampleFormat(among=parse_among(['0:3:^b', '1:3'])), random.Random(6)
    two = row(1, 'a')
    for k in range(50):
        item = fmt(row(k, 'ab'[k % 2]), rng)
        assert ('images' in item) == (k % 2 == 0 and k > 1)
        several = fmt(dict(two, image=None, images=[two['image'], row(9)['image']], question='Same?'), rng)
        assert several['question'] == 'Same?' and len(several['images']) == 2
        alone = fmt(dict(two, image=None, images=[row(300 + k)['image']], question='One in a list?'), rng)
        assert k < 3 or len(alone['images']) in (2, 3) and colour(alone['images'][place_of(alone['question'], len(alone['images'])) - 1]) == 300 + k
    twice = SampleFormat(among=parse_among(['1:2']))   # the only other image there is is the same one: it stays alone
    assert all('image' in twice(row(5), rng) for _ in range(10))
    broken = SampleFormat(among=parse_among(['1:2']))   # an image that does not decode among the others
    broken.among.latest.append(('a', b'no image'))
    assert 'image' in broken(row(5), rng) and broken(dict(row(5), image=b'none either'), rng) is None


@pytest.mark.parametrize('q, n', [
    ('What is it?', 0), ('How many people are in the image?', 0), ('Which option is correct?', 0), ('图中有几个人？', 0), ('这是什么？', 0), ('', 0),
    ('What color is the car?', 1), ('What is the invoice number?\nAnswer the question with a single word.', 1), ('这张表的合计是多少？', 1),
    ('What was the total revenue in 2019?', 2), ('What is the man holding in his left hand?', 2), ('第三季度营业收入是多少？', 2), ('发票号码是多少？', 2),
    ('What is the title of the image?\nThe quarterly revenue report', 0),
    ('Note: You only need to respond with A, B, C.\nHow many cars are there?\n(A) 1\n(B) 2', 1), ('Read all the text in the image, line by line.', 0),
    ('读出图中的文字。', 0), ('Transcribe the text.', 0), ('Wie hoch war der Umsatz im Jahr?', 2)])
def test_how_much_a_question_says(q, n):
    assert tells(q) == n


def test_unnamed_ones():
    """Questions of three kinds among images of other sources: as they are, their image last the more often the less they say."""
    ask = ['What is it?', 'What colour is the car?', 'What was the total revenue in 2019?']
    fmt, rng = SampleFormat(among=parse_among(['0.5:4'], 0.6)), random.Random(9)
    last, seen, named = collections.defaultdict(list), collections.Counter(), 0
    for k in range(12000):
        q = ask[k % 3]
        item = fmt(row(k, 'abcdefghij'[k // 3 % 10], question=q, kind='multi', turns=json.dumps([['And that?', str(k)]])), rng)
        if 'images' not in item:
            assert item['question'] in (q, 'And that?')
            continue
        asked = [item['question']] + [t for t, _ in item['turns']]
        where = [colour(im) for im in item['images']].index(k)
        if set(asked) != {q, 'And that?'}:
            named += 1
            assert all(place_of(t.replace('car', ''), len(item['images'])) == where + 1 for t in asked)
            continue
        assert all(colour(im) // 3 % 10 != k // 3 % 10 for i, im in enumerate(item['images']) if i != where)
        n = len(item['images'])
        last[tells(item['question'])].append(where == n - 1)
        seen[n] += 1
        if tells(item['question']) == 2 and where < n - 1:
            seen['before', where, n] += 1
    total = sum(map(len, last.values()))
    assert abs(total / (total + named) - 0.6) < 0.03 and min(seen[n] for n in (2, 3, 4)) > 0.28 * total
    share = {k: sum(v) / len(v) for k, v in last.items()}
    third = (1 / 2 + 1 / 3 + 1 / 4) / 3                      # the last place by chance, over 2 to 4 images
    assert share[0] == 1 and abs(share[1] - (0.6 + 0.4 * third)) < 0.05 and abs(share[2] - (0.25 + 0.75 * third)) < 0.06
    assert all(seen['before', w, n] > 0 for n in (2, 3, 4) for w in range(n - 1))


def test_unnamed_ones_off():
    """A share of 0 draws nothing: the samples of --among as they were."""
    a, b = random.Random(7), random.Random(7)
    x, y = SampleFormat(among=parse_among(['0.5:4'])), SampleFormat(among=parse_among(['0.5:4'], 0.0))
    for k in range(300):
        p, q = x(row(k, 'ab'[k % 2]), a), y(row(k, 'ab'[k % 2]), b)
        assert p['question'] == q['question'] and len(p.get('images', [1])) == len(q.get('images', [1]))
    assert a.getstate() == b.getstate()
    only = SampleFormat(among=parse_among(['1:3'], 1.0))      # images of its own source are no company for an unnamed one
    assert all('image' in only(row(k, 'a'), b) for k in range(20))
    for k, q in enumerate(['Which of the images is the sharpest?', 'Is the left image brighter?', '哪张图最清楚？', '两张有什么不同？'] * 5):
        item = only(row(20 + k, 'b', question=q), b)           # a question about several images itself: named
        assert item['question'] != q and q in item['question'] and colour(item['images'][place_of(item['question'].replace(q, ''), len(item['images'])) - 1]) == 20 + k


def test_off_draws_nothing():
    a, b = random.Random(7), random.Random(7)
    plain, none = SampleFormat(0.5, 0.4, 2000, 0.5), SampleFormat(0.5, 0.4, 2000, 0.5, among=parse_among([]))
    assert none.among is None
    for k in range(200):
        x, y = plain(row(k), a), none(row(k), b)
        assert {i: v for i, v in x.items() if i != 'image'} == {i: v for i, v in y.items() if i != 'image'}
    assert a.getstate() == b.getstate()


def test_feed():
    """Through the workers: K for every image, the estimate covers them all."""
    random.seed(8)
    rows = iter(row(k, 'abc'[k % 3]) for k in range(1000, 10 ** 6))
    feed = prefetcher(rows, GridOnly(qwen_tower(1344 * 1344, 672 * 672)), SampleFormat(among=parse_among(['0.5:4'])), 6000, workers=4,
                      pool=32, extra_k=144)
    items, _ = take(feed, 256)
    feed.close()
    several = [x for x in items if 'images' in x]
    assert 80 < len(several) < 176
    for x in several:
        assert len(x['K']) == len(x['images']) == x['prep']['image_grid_thw'].shape[0] and x['est'] > sum(x['K']) + 144 * len(x['K'])
        assert colour(x['images'][place_of(x['question'].replace(x['answer'], ''), len(x['images'])) - 1]) == int(x['answer'])


# ------------------------------------------------------------------------------------------- which image it is
def test_recipe_names_it_only_when_on():
    assert 'image_numbers' not in ReaderRecipe().to_dict()
    assert ReaderRecipe(image_numbers=True).to_dict() == dict(ReaderRecipe().to_dict(), image_numbers=True)
    assert ReaderRecipe(**ReaderRecipe(image_numbers=True).to_dict()).image_numbers is True
    assert image_places(1) == [''] and image_places(3) == ['[Image 1 of 3]', '[Image 2 of 3]', '[Image 3 of 3]']


def test_the_reader_is_told(rwkv, tok, monkeypatch):
    model = make_model(rwkv, tok, boundary=True, moved=True)
    batch = [{'question': 'What is in the second image?', 'images': [0, 1, 2], 'answer': 'a cat', 'K': [16, 9, 12]},
             {'question': 'One?', 'image': 1, 'answer': 'yes', 'K': 9},
             {'question': 'Before?', 'images': [2, 0], 'answer': 'no', 'K': [12, 16], 'fmt': 'image_first'},
             {'question': 'Again?', 'images': [1, 2], 'answer': 'no', 'K': [9, 12], 'fmt': 'reread'},
             {'question': 'Text only', 'image': None, 'answer': 'yes'}]
    asked = []
    ids = model._question_ids
    monkeypatch.setattr(model, '_question_ids', lambda qs: asked.append(list(qs)) or ids(qs))
    (x0, ctx0, tgt0, _, idx0), e0, s0 = assembled(model, batch)
    assert asked.pop() == ['What is in the second image?'] * 3 + ['One?', '', '', '', '', 'Again?', 'Again?'] and not asked
    model.recipe.image_numbers = True
    (x1, ctx1, tgt1, _, idx1), e1, s1 = assembled(model, batch)
    assert asked.pop() == ['[Image 1 of 3] What is in the second image?', '[Image 2 of 3] What is in the second image?',
                           '[Image 3 of 3] What is in the second image?', 'One?', '[Image 1 of 2]', '[Image 2 of 2]',
                           '[Image 1 of 2]', '[Image 2 of 2]', '[Image 1 of 2] Again?', '[Image 2 of 2] Again?'] and not asked
    assert torch.equal(idx0, idx1) and tgt0 == tgt1 and torch.equal(ctx0.mask, ctx1.mask)   # RWKV's sequence is the same
    for j, (a, b) in enumerate(zip(e0, e1)):
        assert a.shape == b.shape and torch.allclose(a, b, atol=1e-6) == (j == 3)   # only the image on its own reads the same
    assert model.sample_places(batch[1:2]) is None
    model.loss(batch)[0].backward()


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_keeps_it(trainer, tmp_path, capsys):   # noqa: F811
    trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '1')
    assert 'image_numbers' not in load(tmp_path / 'a' / 'last.pt')['recipe']
    trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '2', '--resume', '--image-numbers', '1')
    assert load(tmp_path / 'a' / 'last.pt')['recipe']['image_numbers'] is True
    capsys.readouterr()
    model, _ = trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '3', '--resume')   # not repeated: kept
    said = capsys.readouterr().out
    assert model.recipe.image_numbers is True and 'image numbers of the checkpoint kept' in said and 'told which image' in said
    model, _ = trainer(tmp_path / 'a', '--steps', '4', '--resume', '--image-numbers', '0')
    assert model.recipe.image_numbers is False and 'image_numbers' not in load(tmp_path / 'a' / 'last.pt')['recipe']


def test_options():
    args = train.parse_args(BASE)
    assert args.among == [] and args.image_numbers is None and parse_among(args.among) is None
    assert 'among' not in train.format_note(args) and 'told' not in train.format_note(args)
    args = train.parse_args(BASE + ['--among', '0.1:3:^doc', '0.05:3', '--image-numbers', '1'])
    got = parse_among(args.among)
    assert got.most == 3 and [(s, p.pattern) for s, p in got.shares] == [(0.1, '^doc'), (0.05, '')]
    assert train.format_note(args).endswith('one image asked about among images of other rows: 0.1:3:^doc, 0.05:3 | the reader told which image of several it reads')
    assert args.among_unnamed == got.unnamed == 0
    args = train.parse_args(BASE + ['--among', '0.1:3', '--among-unnamed', '0.5'])
    assert parse_among(args.among, args.among_unnamed).unnamed == 0.5
    assert train.format_note(args).endswith('one image asked about among images of other rows: 0.1:3, 0.5 of them without saying which')
    for bad in (['--among', '0.1:3', '--among-unnamed', '1.5'], ['--among', '0.1:3', '--among-unnamed', '-1'], ['--among-unnamed', '0.5']):
        with pytest.raises(SystemExit):
            train.parse_args(BASE + bad)
    for bad in (['0.1'], ['0.1:1'], ['0.1:9'], ['2:3'], ['x:3'], ['0.1:3:('], ['0.1:3', '0.1:4'], ['']):
        with pytest.raises(SystemExit):
            train.parse_args(BASE + ['--among', *bad])
