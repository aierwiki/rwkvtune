"""--size-jitter (rwkvtune.vision.reader.data.other_size): a share of the training pictures at another size, CPU.

- the size drawn is a whole number of features a side, inside the tower's pixel budget and the asked range, with the
  picture's shape to within a feature; the real processor leaves it as it is; every size of the range comes up;
- places relative to the picture stay right;
- off, no size is drawn; on, the share of changed pictures is the asked one, for
  rows of several images too, and K and the token estimate follow the new size;
- the option's text, the trainer hands it to the feed, the recipe (inference) does not know it.

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_size_jitter.py
"""
import itertools
import random

import pytest
import torch
from PIL import Image, ImageDraw

from rwkvtune.vision.reader import train
from rwkvtune.vision.reader.data import SampleFormat, other_size, other_sizes, parse_size_jitter, prefetcher

from test_vision_reader_max_pixels import BASE, GridOnly, load, png, qwen_tower, take, tiny_trainer   # noqa: F401

LO, HI = 672 * 672, 1344 * 1344


@pytest.mark.parametrize('size', [(300, 200), (640, 427), (1000, 900), (1700, 2200), (2400, 300), (90, 1500)])
def test_sizes_are_features_inside_the_budget(size):
    tower, im, rng = qwen_tower(HI, LO), Image.new('RGB', size), random.Random(0)
    h, w = tower.grid_size(im)
    seen = set()
    for _ in range(400):
        new = other_size(im, tower, 0.25, rng)
        a, b = tower.grid_size(new)
        assert new is im and (a, b) == (h, w) or new.size == (32 * b, 32 * a) != (32 * w, 32 * h)
        assert LO <= a * b * 1024 <= HI and abs(a - h) <= h / 4 and abs(b - w) <= w / 4
        assert abs(a / h - b / w) <= max(1 / h, 1 / w) + 1e-9
        seen.add((a, b))
        if len(seen) < 4:   # the processor itself takes it as it is
            assert tower.prepare([new])['image_grid_thw'].tolist() == [[1, 2 * a, 2 * b]]
    assert len(seen) > 8
    areas = [a * b for a, b in seen]
    if h * w * 1024 > HI * 0.97:
        assert max(areas) <= HI / 1024 and min(areas) < 0.75 * h * w       # a full page only shrinks
    if size == (300, 200):
        assert min(areas) >= LO / 1024 and max(areas) > 1.4 * h * w        # a small picture only grows


def test_relative_places_stay():
    tower, im, rng = qwen_tower(HI, LO), Image.new('RGB', (1000, 800), 'white'), random.Random(1)
    ImageDraw.Draw(im).rectangle((600, 200, 700, 300), fill='black')   # its middle: 0.65, 0.3125
    for _ in range(20):
        new = other_size(im, tower, 0.3, rng).convert('L')
        x0, y0, x1, y1 = new.point(lambda v: 255 * (v < 128)).getbbox()
        assert abs((x0 + x1) / 2 / new.width - 0.65) < 0.003 and abs((y0 + y1) / 2 / new.height - 0.3125) < 0.003


def test_no_other_size_fits():
    tower, im = qwen_tower(700 * 700, 690 * 690), Image.new('RGB', (690, 690))
    assert all(other_size(im, tower, 0.1) is im for _ in range(20))


def rows():
    one = {'image': png((640, 480)), 'question': 'What is it?', 'answer': 'a wall', 'kind': 'short'}
    return [one, {'image': None, 'images': [png((640, 480)), png((900, 700))], 'question': 'Same?', 'answer': 'no', 'kind': 'short'}]


class Grids(GridOnly):
    def __init__(self, tower):
        super().__init__(tower)
        self.proc, self.min_pixels, self.max_pixels, self.grid_size = tower.proc, tower.min_pixels, tower.max_pixels, tower.grid_size


def feed_of(n, seed=0, **kw):
    random.seed(seed)
    feed = prefetcher(itertools.cycle(rows()), Grids(qwen_tower(HI, LO)), SampleFormat(blind_frac=0.5), 4000, workers=1,
                      pool=8, extra_k=144, **kw)
    return take(feed, n)[0]


def grids(items):
    return [tuple(map(tuple, x['prep']['image_grid_thw'].tolist())) for x in items]


def test_share_of_the_pictures():
    items = feed_of(1200, size_jitter=(0.5, 0.25))
    usual = {1: {g for g in grids(feed_of(16)) if len(g) == 1}, 2: {g for g in grids(feed_of(16)) if len(g) == 2}}
    assert len(usual[1]) == len(usual[2]) == 1
    (one,), (two,) = usual[1], usual[2]
    single, several = ([g for g in grids(items) if len(g) == n] for n in (1, 2))
    changed = [g != one for g in single] + [x != y for g in several for x, y in zip(g, two)]
    # half of the pictures draw another size; the usual one is among the sizes drawn from (one of 13 to 60)
    assert 0.40 < sum(changed) / len(changed) < 0.53
    assert len({g for g in single}) > 5 and {x != two[0] and y != two[1] for x, y in several} == {True, False}
    for x in items:
        n = sum(h * w // 4 for _, h, w in x['prep']['image_grid_thw'].tolist())
        k = x['K'] if isinstance(x['K'], int) else sum(x['K'])
        assert k <= n and x['est'] >= k


def test_pictures_of_one_size_stay_so():
    """Screenshots before and after an action, with an unrelated picture between them."""
    tower, rng = qwen_tower(HI, LO), random.Random(3)
    a = Image.new('RGB', (640, 480), 'white')
    ImageDraw.Draw(a).rectangle((100, 100, 300, 200), fill='red')
    b, c = a.copy(), Image.new('RGB', (900, 700))
    ImageDraw.Draw(b).rectangle((500, 400, 600, 440), fill='blue')
    moved, apart = 0, 0
    for _ in range(300):
        x, y, z = other_sizes([a, c, b], tower, 0.5, 0.25, rng)
        assert x.size == z.size
        moved += x is not a
        apart += (x is a) != (y is c)
        assert x.crop((0, 0, x.width // 2, x.height // 2)).tobytes() == z.crop((0, 0, x.width // 2, x.height // 2)).tobytes()
        assert x.tobytes() != z.tobytes()
    assert 100 < moved < 170 and 100 < apart < 200          # half of them another size, pictures of other sizes on their own


def test_one_picture_draws_as_before():
    tower, im = qwen_tower(HI, LO), Image.new('RGB', (640, 480))
    r, s = random.Random(5), random.Random(5)
    for _ in range(50):
        old = other_size(im, tower, 0.25, r) if r.random() < 0.5 else im
        assert other_sizes([im], tower, 0.5, 0.25, s)[0].size == old.size and r.getstate() == s.getstate()


def test_off(monkeypatch):
    """Without the option no size is drawn: every picture is the tower's usual one."""
    from rwkvtune.vision.reader import data
    monkeypatch.setattr(data, 'other_size', None)
    usual = set(grids(feed_of(64)))
    assert len(usual) == 2 and sorted(map(len, usual)) == [1, 2]


def test_option(tiny_trainer, tmp_path):   # noqa: F811
    assert parse_size_jitter('0.5:0.25') == (0.5, 0.25) and train.parse_args(BASE).size_jitter is None
    args = train.parse_args(BASE + ['--size-jitter', '0.5:0.25'])
    assert args.size_jitter == (0.5, 0.25) and train.format_note(args).endswith('| 0.5 of the images up to 25% larger or smaller a side')
    assert 'larger or smaller' not in train.format_note(train.parse_args(BASE))
    for bad in ('0.5', '0:0.2', '1.5:0.2', '0.5:1', '0.5:0', 'a:b', '0.5:0.2:1', ''):
        with pytest.raises(SystemExit):
            train.parse_args(BASE + ['--size-jitter', bad])
    _, pre = tiny_trainer(tmp_path / 'on', '--steps', '1', '--size-jitter', '0.5:0.25')
    assert pre['size_jitter'] == (0.5, 0.25)
    on = load(tmp_path / 'on' / 'last.pt')
    _, pre = tiny_trainer(tmp_path / 'off', '--steps', '1')
    assert pre['size_jitter'] is None
    off = load(tmp_path / 'off' / 'last.pt')
    assert on['recipe'] == off['recipe'] and all(torch.equal(on['reader'][k], off['reader'][k]) for k in on['reader'])
