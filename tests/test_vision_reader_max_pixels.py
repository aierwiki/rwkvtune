"""The tower's pixel budget follows the recipe (the trainer's --max-pixels, 2026-12-20), CPU.

Why: reading document pages at 1792 x 1792 instead of 1344 x 1344 gave +3.4 DocVQA points at inference, and training at
that budget needed two constants out of the way: the trainer had no option for ``ReaderRecipe.max_pixels``, and
``LARGEST_IMAGE_FEATURES`` (1764) was tied to its default. Checked here:

- the option parses (a pixel count, or a product; a side length is refused) and reaches the recipe with the k_large
  that keeps large images unpooled; without it the recipe is the default one, field for field;
- the Qwen processor, set up as ``Tower`` sets it up, tokenises a page above 1344 x 1344 into at most 1764 features
  by default and into up to 3136 at 1792 x 1792, never above ``largest_image_features`` of the budget;
- the data path: K, the token estimate and the micro-batches follow the image's grid under the budget, the shared K
  budget of multi-image samples follows ``largest`` (default: exactly the old rule);
- the trainer's own main(): the checkpoint's recipe carries the budget, a resumed run keeps it without the option,
  the option wins when given, and a run with the default budget spelled out is bit-identical to one without it;
- --min-pixels (2026-12-22), the size smaller images are enlarged to: the same path, each end of the budget kept or
  overridden on its own.

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_max_pixels.py
"""
import itertools
import random
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV, data, multi_k, pick_k
from rwkvtune.vision.reader import model as M
from rwkvtune.vision.reader import train
from rwkvtune.vision.reader.model import LARGEST_IMAGE_FEATURES, largest_image_features, pixel_budget, split_k
from rwkvtune.vision.reader.modules import Reader
from rwkvtune.vision.reader.tower import MAX_PIXELS, MIN_PIXELS, Tower

from test_vision_reader import C, L, FakeTower, tiny_rwkv

LO, HI = 1344 * 1344, 1792 * 1792
PAGE = (1700, 2200)            # a scanned letter page, 3.74 M pixels: above both budgets
BASE = ['--rwkv', 'x', '--qwen', 'y', '--data', 'z', '--out', 'o']


# ---------------------------------------------------------------------------------------------- the option, the recipe
def test_option_is_a_pixel_count_or_a_product():
    assert train.parse_args(BASE).max_pixels is None
    assert train.parse_args(BASE + ['--max-pixels', '3211264']).max_pixels == HI
    assert train.parse_args(BASE + ['--max-pixels', '1792x1792']).max_pixels == HI
    assert train.parse_args(BASE + ['--max-pixels', '1792*1792']).max_pixels == HI
    assert train.parse_args(BASE + ['--max-pixels', '1344X1344']).max_pixels == LO == MAX_PIXELS
    assert train.parse_args(BASE + ['--max-pixels', '2240x1792']).max_pixels == 2240 * 1792
    for bad in ('1792', 'big', '1792x', '2x1792x1792', '100x100', ''):   # 1792: a side length is not a pixel count
        with pytest.raises(SystemExit):
            train.parse_args(BASE + ['--max-pixels', bad])
    from rwkvtune.vision.reader import profile
    args = profile.parse_args(['--rwkv', 'x', '--qwen', 'y', '--data', 'z', '--max-pixels', '1792x1792'])
    assert args.max_pixels == HI and profile.parse_args(['--rwkv', 'x', '--qwen', 'y', '--data', 'z']).max_pixels is None


def test_recipe_fields_of_a_budget():
    assert pixel_budget(None) == {} and ReaderRecipe(**pixel_budget(None)) == ReaderRecipe()
    assert pixel_budget(HI) == {'max_pixels': HI, 'k_large': 3136}
    assert ReaderRecipe(**pixel_budget(LO)) == ReaderRecipe()                 # the default budget spelled out
    assert (ReaderRecipe().max_pixels, ReaderRecipe().min_pixels, ReaderRecipe().k_large) == (MAX_PIXELS, MIN_PIXELS, 1764)
    assert largest_image_features(LO) == LARGEST_IMAGE_FEATURES == 1764 == ReaderRecipe().largest_image_features
    assert largest_image_features(HI) == 3136 == ReaderRecipe(**pixel_budget(HI)).largest_image_features
    assert largest_image_features(2016 * 2016) == 63 * 63 and largest_image_features(LO + 1023) == 1764
    r = ReaderRecipe(two_look_k=6, **pixel_budget(HI))
    assert ReaderRecipe(**r.to_dict()) == r and 'largest_image_features' not in r.to_dict()
    # the recipe alone decides the inference K: a large page stays unpooled under the raised budget
    assert pick_k(3087, train=False, k_small=r.k_small, k_large=r.k_large) == 3087
    assert pick_k(3087, train=False, k_small=400, k_large=ReaderRecipe().k_large) == 1764


def test_min_pixels_is_its_own_field():
    assert train.parse_args(BASE).min_pixels is None
    assert train.parse_args(BASE + ['--min-pixels', '672x672']).min_pixels == 672 * 672 == 451584
    assert train.parse_args(BASE + ['--min-pixels', '65536']).min_pixels == 256 * 256       # below the default: allowed
    for bad in ('672', 'big', '672x', '2x672x672', '-672x672', '', '1792x1792'):   # the last: above the default maximum
        with pytest.raises(SystemExit):
            train.parse_args(BASE + ['--min-pixels', bad])
    from rwkvtune.vision.reader import profile
    assert profile.parse_args(['--rwkv', 'x', '--qwen', 'y', '--data', 'z', '--min-pixels', '672x672']).min_pixels == 451584
    assert pixel_budget(None, 451584) == {'min_pixels': 451584}
    assert pixel_budget(HI, 451584) == {'max_pixels': HI, 'k_large': 3136, 'min_pixels': 451584}
    assert ReaderRecipe(**pixel_budget(None, MIN_PIXELS)) == ReaderRecipe()                 # the default spelled out


# ---------------------------------------------------------------------------------------------- the processor
def qwen_tower(max_pixels=None, min_pixels=None):
    """``Tower`` with Qwen3.5's image processor (patch 16, merge 2) and no weights, its pixel budget set the way
    ``Tower.__init__`` sets it."""
    try:
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil as Processor
    except ImportError:
        try:
            from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor as Processor
        except ImportError:
            pytest.skip('no Qwen image processor in this transformers')
    tower = Tower.__new__(Tower)
    torch.nn.Module.__init__(tower)
    tower.merge, tower.out_dim = 2, 32
    tower.proc = Processor(patch_size=16, merge_size=2, temporal_patch_size=2)
    r = ReaderRecipe(**pixel_budget(max_pixels, min_pixels))
    tower.set_pixels(r.min_pixels, r.max_pixels)
    return tower


def features(tower, size):
    """Features of a (width, height) image as the tower tokenises it: the processor's patch grid, merged."""
    t, h, w = tower.prepare([Image.new('RGB', size)])['image_grid_thw'][0].tolist()
    assert (h // tower.merge, w // tower.merge) == tower.grid_size(SimpleNamespace(width=size[0], height=size[1]))
    return (h // tower.merge) * (w // tower.merge)


def test_a_large_page_is_tokenised_at_the_budget():
    lo, hi = qwen_tower(), qwen_tower(HI)
    assert (lo.min_pixels, lo.max_pixels, hi.max_pixels) == (MIN_PIXELS, LO, HI)
    assert features(lo, PAGE) == 36 * 47 == 1692           # without the option: inside 1344 x 1344
    assert features(hi, PAGE) == 49 * 63 == 3087           # with it: inside 1792 x 1792
    assert features(lo, (1344, 1344)) == 1764 and features(hi, (1344, 1344)) == 1764     # fits both: its own size
    assert features(lo, (1792, 1792)) == 1764 and features(hi, (1792, 1792)) == 3136
    assert features(lo, (4000, 4000)) == 1764 and features(hi, (4000, 4000)) == 3136
    assert features(lo, (640, 480)) == features(hi, (640, 480)) == 15 * 20                # small images: unchanged
    rng = random.Random(0)
    for _ in range(25):
        size = (rng.randint(200, 3600), rng.randint(200, 3600))
        a, b = features(lo, size), features(hi, size)
        assert a <= largest_image_features(LO) and b <= largest_image_features(HI) and a <= b
        assert (a == b) == (round(size[0] / 32) * round(size[1] / 32) * 1024 <= LO)       # only images above the old cap grow
    lo.set_pixels(MIN_PIXELS, HI)                                                          # as a resumed run does
    assert features(lo, PAGE) == 3087 and (lo.min_pixels, lo.max_pixels) == (MIN_PIXELS, HI)


def test_min_pixels_enlarges_small_images_only():
    lo, up = qwen_tower(), qwen_tower(min_pixels=672 * 672)
    assert features(lo, (640, 480)) == 15 * 20 and features(up, (640, 480)) == 19 * 25 >= 441      # a small photograph
    assert features(lo, (100, 100)) == 196 and features(up, (100, 100)) == 441
    rng = random.Random(0)
    for _ in range(25):
        size = (rng.randint(100, 2600), rng.randint(100, 2600))
        if max(size) / min(size) > 100:
            continue
        a, b = features(lo, size), features(up, size)
        assert 441 <= b <= 1764 and a <= b
        assert (a == b) == (a >= 441)                            # images at or above the new minimum keep their grid


# ---------------------------------------------------------------------------------------------- the data path
class GridOnly:
    """prepare() with the grid the Qwen processor gives under the tower's budget, without the pixel work."""
    merge, out_dim = 2, 32

    def __init__(self, tower):
        self.tower = tower

    def prepare(self, images):
        thw = [[1, 2 * h, 2 * w] for h, w in map(self.tower.grid_size, images)]
        return {'pixel_values': torch.zeros(len(images), 1), 'image_grid_thw': torch.tensor(thw)}


def png(size):
    import io
    buf = io.BytesIO()
    Image.new('RGB', size, (200, 180, 160)).save(buf, 'PNG')
    return buf.getvalue()


def take(feed, n):
    """The first n items of a prefetcher feed, with the micro-batches they came in."""
    items, micro = [], []
    while len(items) < n:
        mb, batch, prepared = next(feed)
        assert prepared['image_grid_thw'].shape[0] == sum(len(M.sample_images(b)) for b in batch)
        micro.append(mb)
        items += mb
    return items, micro


def test_k_token_estimate_and_micro_batches_follow_the_budget(monkeypatch):
    row = {'image': png(PAGE), 'question': 'What is the total?', 'answer': '42', 'kind': 'short'}
    fmt = data.SampleFormat(blind_frac=0.0)
    text = len(row['question']) // 3 + len(row['answer']) // 3 + 24
    # the training draw of a text-dense source: 576, 1024 or every feature of the page
    random.seed(0)
    import re
    dense = re.compile('^docvqa')
    for max_pixels, n in ((None, 1692), (HI, 3087)):
        feed = data.prefetcher(itertools.repeat(dict(row, _file='/d/docvqa-00000.parquet')), GridOnly(qwen_tower(max_pixels)),
                               fmt, token_budget=4000, workers=1, pool=8, extra_k=144, dense_re=dense)
        items, _ = take(feed, 40)
        assert {x['K'] for x in items} == {576, 1024, n}
        assert all(x['est'] == text + x['K'] + 144 for x in items)
    # every page unpooled: at 1344 x 1344 two fit a 4000-token micro-batch, at 1792 x 1792 one
    monkeypatch.setattr(data, 'pick_k', lambda n, *a, **k: n)
    for max_pixels, n, per in ((None, 1692, 2), (HI, 3087, 1)):
        feed = data.prefetcher(itertools.repeat(row), GridOnly(qwen_tower(max_pixels)), fmt, token_budget=4000, workers=1,
                               pool=8, extra_k=144)
        items, micro = take(feed, 16)
        assert all(x['K'] == n and x['est'] == text + n + 144 for x in items)
        assert all(len(mb) == per for mb in micro) and all(len(mb) * mb[0]['est'] <= 4000 for mb in micro)
    # a budget below one sample: still a micro-batch of one, nothing is dropped or split
    feed = data.prefetcher(itertools.repeat(row), GridOnly(qwen_tower(HI)), fmt, token_budget=2000, workers=1, pool=4,
                           extra_k=144)
    items, micro = take(feed, 4)
    assert all(len(mb) == 1 and mb[0]['est'] > 2000 for mb in micro)


def test_multi_image_budget_follows_the_largest_image(monkeypatch):
    feats = [3136, 3136, 900]
    for dense in (False, True):
        for seed in range(40):      # default: the old rule, draw for draw
            assert multi_k(feats, random.Random(seed), dense=dense) == split_k(
                pick_k(min(sum(feats), 1764), random.Random(seed), dense=dense), feats)
            assert multi_k(feats, random.Random(seed), dense=dense, largest=3136) == split_k(
                pick_k(min(sum(feats), 3136), random.Random(seed), dense=dense), feats)
    rng = random.Random(1)
    lo = [sum(multi_k([3136, 3136], rng, dense=True)) for _ in range(200)]
    hi = [sum(multi_k([3136, 3136], rng, dense=True, largest=3136)) for _ in range(200)]
    assert max(lo) == 1764 and max(hi) == 3136 and min(lo) == min(hi) == 576
    # per-image draws (--multi-k-cap) never used the shared budget: unchanged by `largest`
    assert multi_k(feats, random.Random(3), per_image_cap=1024, largest=3136) == multi_k(feats, random.Random(3), per_image_cap=1024)
    # through the data path: `largest` reaches multi_k (every draw unpooled here: the total is the cap, split evenly)
    monkeypatch.setattr(M, 'pick_k', lambda n, *a, **k: n)
    row = {'image': None, 'images': [png((1792, 1792)), png((1792, 1792))], 'question': 'Same?', 'answer': 'no',
           'kind': 'short'}
    fmt = data.SampleFormat(blind_frac=0.0)
    for kw, want in (({}, [882, 882]), ({'largest': 3136}, [1568, 1568])):
        feed = data.prefetcher(itertools.repeat(row), GridOnly(qwen_tower(HI)), fmt, token_budget=4000, workers=1, pool=2,
                               extra_k=144, **kw)
        items, _ = take(feed, 2)
        assert all(x['K'] == want for x in items)
        assert all(x['est'] == len(row['question']) // 3 + sum(want) + 4 * 2 + 144 * 2 + len(row['answer']) // 3 + 24
                   for x in items)


def test_model_draws_multi_image_k_inside_its_recipes_budget(monkeypatch):
    tok = train.official_tokenizer()
    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    grids = [torch.empty(56, 56, 1), torch.empty(56, 56, 1)]      # two 1792 x 1792 images
    sample = [{'question': 'q', 'images': [0, 1], 'answer': 'a'}]
    asked = []
    real = M.multi_k
    monkeypatch.setattr(M, 'multi_k', lambda feats, *a, **kw: asked.append(kw) or real(feats, *a, **kw))
    for recipe, largest in ((ReaderRecipe(), 1764), (ReaderRecipe(**pixel_budget(HI)), 3136)):
        model = VisionReaderRWKV(tiny_rwkv(), FakeTower(), tok, reader, recipe)
        assert model.largest_image_features == largest
        for seed in range(20):
            random.seed(seed)
            got = model.image_ks(sample, grids)                   # a sample without K: the model draws it
            random.seed(seed)
            assert got == real([3136, 3136], largest=largest) and asked[-1] == {'largest': largest}
        assert model.image_ks(sample, grids, train=False) == [largest] * 2     # inference: per image, unpooled
        assert model.image_tokens(56, 56) == (largest, 144)


# ---------------------------------------------------------------------------------------------- the trainer's main()
class BudgetTower(FakeTower):
    """FakeTower that carries a pixel budget like ``Tower`` (the grids of the tiny runs do not depend on it)."""

    def __init__(self, min_pixels, max_pixels):
        super().__init__()
        self.built = (min_pixels, max_pixels)
        self.min_pixels, self.max_pixels, self.calls = min_pixels, max_pixels, []

    def set_pixels(self, min_pixels, max_pixels):
        self.calls.append((min_pixels, max_pixels))
        self.min_pixels, self.max_pixels = min_pixels, max_pixels


def micro_batches(step):
    return [[{'question': f'How many? {step}', 'image': 0, 'answer': str(3 + step), 'K': 16},
             {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'turns': [('And the colour?', 'red')]}],
            [{'question': 'Text only', 'image': None, 'answer': 'yes'},
             {'question': f'Where is it? {step}', 'image': 1, 'answer': 'left', 'K': 25}]]


@pytest.fixture
def tiny_trainer(monkeypatch):
    """train.main(argv) on the tiny model with fixed micro-batches; returns run(argv) -> (model, prefetcher kwargs)."""
    monkeypatch.setenv('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # main() sets it when absent
    rng_state, torch_state = random.getstate(), torch.get_rng_state()
    seen = {}

    def build(rwkv_path, qwen_dir, recipe=None, device='cuda', stage=None):
        torch.manual_seed(0)
        reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
        with torch.no_grad():
            for p in reader.parameters():
                p.add_(0.02 * torch.randn_like(p))
        tower = BudgetTower(recipe.min_pixels, recipe.max_pixels)     # as train.build: the recipe's budget
        seen['model'] = VisionReaderRWKV(tiny_rwkv(), tower, train.official_tokenizer(), reader, recipe)
        return seen['model']

    class Stream:
        def __init__(self, files, seed=0, buffer=2048, rank=0, world=1):
            self.step = seed - 5

        def __iter__(self):
            for step in itertools.count(self.step):
                for mb in micro_batches(step):
                    yield mb, mb, {'pixel_values': None}

    def prefetcher(rows, tower, fmt, token_budget, **kw):
        seen['prefetcher'] = dict(kw, tower=tower, token_budget=token_budget)
        return rows

    monkeypatch.setattr(train, 'build', build)
    monkeypatch.setattr(train, 'ShardStream', Stream)
    monkeypatch.setattr(train, 'expand_mix', lambda spec, log=print: [])
    monkeypatch.setattr(train, 'prefetcher', prefetcher)

    def run(out, *extra):
        train.main(['--data', 'unused', '--rwkv', 'unused', '--qwen', 'unused', '--out', str(out), '--batch', '4',
                    '--lr', '1e-3', '--lora-rank', '4', '--prefix', '3', '--two-look', '6', '--ema', '0.9',
                    '--save-every', '1', '--log-every', '1', '--seed', '5', '--workers', '1', *extra])
        return seen['model'], seen['prefetcher']
    yield run
    random.setstate(rng_state)
    torch.set_rng_state(torch_state)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def same(a, b):
    if torch.is_tensor(a):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_saves_the_budget_and_a_resumed_run_keeps_it(tiny_trainer, tmp_path, capsys):
    hi_recipe = ReaderRecipe(two_look_k=6, **pixel_budget(HI)).to_dict()
    lo_recipe = ReaderRecipe(two_look_k=6).to_dict()
    assert (hi_recipe['max_pixels'], hi_recipe['k_large'], lo_recipe['max_pixels'], lo_recipe['k_large']) == (HI, 3136, LO, 1764)

    # the option: the tower is built at the budget, the K cap follows, the checkpoint's recipe carries both
    model, pre = tiny_trainer(tmp_path / 'hi', '--steps', '2', '--max-pixels', '1792x1792')
    ck = load(tmp_path / 'hi' / 'last.pt')
    assert model.tower.built == (MIN_PIXELS, HI) and model.tower.calls == [] and pre['largest'] == 3136
    assert ck['recipe'] == hi_recipe and ck['args']['max_pixels'] == HI and ck['step'] == 2
    assert load(tmp_path / 'hi' / 'reader-step2.pt')['recipe'] == hi_recipe
    assert f'pixel budget {HI} per image' in capsys.readouterr().out

    # resumed without the option: built at the default, then set to the checkpoint's budget before any data is read
    model, pre = tiny_trainer(tmp_path / 'hi', '--steps', '3', '--resume')
    ck = load(tmp_path / 'hi' / 'last.pt')
    assert model.tower.built == (MIN_PIXELS, LO) and model.tower.calls == [(MIN_PIXELS, HI)]
    assert model.recipe.max_pixels == HI and model.recipe.k_large == 3136 and pre['largest'] == 3136
    assert pre['tower'] is model.tower and pre['tower'].max_pixels == HI
    assert ck['recipe'] == hi_recipe and ck['args']['max_pixels'] is None and ck['step'] == 3
    out = capsys.readouterr().out
    assert f'pixel budget of the checkpoint kept: max_pixels {HI}' in out and 'note: checkpoint recipe' not in out

    # resumed with another budget: the option wins, and says so
    model, pre = tiny_trainer(tmp_path / 'hi', '--steps', '4', '--resume', '--max-pixels', str(LO))
    assert model.tower.built == (MIN_PIXELS, LO) and model.tower.calls == [] and pre['largest'] == 1764
    assert load(tmp_path / 'hi' / 'last.pt')['recipe'] == lo_recipe
    assert 'note: checkpoint recipe' in capsys.readouterr().out


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_without_the_option_is_unchanged(tiny_trainer, tmp_path, capsys):
    lo_recipe = ReaderRecipe(two_look_k=6).to_dict()
    model, pre = tiny_trainer(tmp_path / 'a', '--steps', '2')
    out = capsys.readouterr().out
    a = load(tmp_path / 'a' / 'last.pt')
    assert model.tower.built == (MIN_PIXELS, LO) and model.tower.calls == [] and pre['largest'] == LARGEST_IMAGE_FEATURES
    assert a['recipe'] == lo_recipe and a['args']['max_pixels'] is None and 'pixel budget' not in out
    # the default budget spelled out trains the same weights, moving average and optimizer state, bit for bit
    tiny_trainer(tmp_path / 'b', '--steps', '2', '--max-pixels', '1344x1344')
    b = load(tmp_path / 'b' / 'last.pt')
    assert b['recipe'] == lo_recipe and all(same(a[k], b[k]) for k in ('reader', 'reader_ema', 'opt', 'step'))
    assert 'pixel budget' not in capsys.readouterr().out
    # a default checkpoint resumed without the option: nothing is set, nothing is printed about it
    model, pre = tiny_trainer(tmp_path / 'a', '--steps', '3', '--resume')
    assert model.tower.calls == [] and pre['largest'] == 1764 and load(tmp_path / 'a' / 'last.pt')['recipe'] == lo_recipe
    out = capsys.readouterr().out
    assert 'pixel budget' not in out and 'note: checkpoint recipe' not in out
    # a checkpoint from before the option existed (no max_pixels question to answer): helper is a no-op
    recipe = ReaderRecipe(two_look_k=6)
    assert train.keep_checkpoint_pixels(recipe, None) is False and train.keep_checkpoint_pixels(recipe, {}) is False
    assert train.keep_checkpoint_pixels(recipe, lo_recipe) is False and recipe.to_dict() == lo_recipe
    tower = BudgetTower(MIN_PIXELS, LO)
    assert train.keep_checkpoint_pixels(recipe, {'max_pixels': HI}, tower) is True      # k_large absent: from the budget
    assert (recipe.max_pixels, recipe.k_large, tower.max_pixels) == (HI, 3136, HI)


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_keeps_each_end_of_the_budget(tiny_trainer, tmp_path, capsys):
    small = 672 * 672
    recipe = ReaderRecipe(two_look_k=6, **pixel_budget(HI, small)).to_dict()
    model, _ = tiny_trainer(tmp_path / 'a', '--steps', '1', '--max-pixels', '1792x1792', '--min-pixels', '672x672')
    assert model.tower.built == (small, HI) and load(tmp_path / 'a' / 'last.pt')['recipe'] == recipe
    assert f'images below {small} pixels are enlarged to it' in capsys.readouterr().out
    # resumed without either option: both ends come from the checkpoint, before any data is read
    model, pre = tiny_trainer(tmp_path / 'a', '--steps', '2', '--resume')
    assert model.tower.built == (MIN_PIXELS, LO) and model.tower.calls == [(small, HI)] and pre['largest'] == 3136
    assert load(tmp_path / 'a' / 'last.pt')['recipe'] == recipe
    assert f'max_pixels {HI}, min_pixels {small}' in capsys.readouterr().out
    # one option given: it wins, the other end is still the checkpoint's
    model, _ = tiny_trainer(tmp_path / 'a', '--steps', '3', '--resume', '--min-pixels', '448x448')
    assert model.tower.calls == [(MIN_PIXELS, HI)] and load(tmp_path / 'a' / 'last.pt')['recipe']['k_large'] == 3136
    assert 'min_pixels' in load(tmp_path / 'a' / 'last.pt')['recipe']
    # a checkpoint of the default budget resumed with the option (how a running experiment takes it up)
    tiny_trainer(tmp_path / 'b', '--steps', '1')
    capsys.readouterr()
    model, _ = tiny_trainer(tmp_path / 'b', '--steps', '2', '--resume', '--min-pixels', '672x672')
    ck = load(tmp_path / 'b' / 'last.pt')
    assert model.tower.built == (small, LO) and model.tower.calls == []
    assert ck['recipe'] == ReaderRecipe(two_look_k=6, min_pixels=small).to_dict() and ck['step'] == 2
    assert 'note: checkpoint recipe' in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------- export
def tiny_qwen_dir(path):
    """What export() reads of a Qwen3.5 directory: config.json (vision out width 32), visual weights, processor config."""
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    Qwen3_5Config(vision_config={'depth': 1, 'hidden_size': 64, 'intermediate_size': 128, 'num_heads': 4,
                                 'out_hidden_size': 32}).save_pretrained(str(path))
    save_file({'model.visual.w': torch.zeros(2, 2), 'model.language.w': torch.zeros(1)}, str(path / 'model.safetensors'))
    (path / 'preprocessor_config.json').write_text('{}')
    return str(path)


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_export_writes_the_trained_budget(tiny_trainer, tmp_path):
    """A checkpoint the trainer wrote with --max-pixels, through export(): the directory's recipe has the budget and
    the unpooled k_large; a checkpoint trained without the option exports the default recipe."""
    from rwkvtune.vision.reader import export

    rwkv = str(tmp_path / 'rwkv.pth')
    torch.save(tiny_rwkv().state_dict(), rwkv)
    qwen = tiny_qwen_dir(tmp_path / 'qwen')
    for name, extra, recipe in (('lo', [], ReaderRecipe(two_look_k=6)),
                                ('hi', ['--max-pixels', str(HI)], ReaderRecipe(two_look_k=6, **pixel_budget(HI)))):
        tiny_trainer(tmp_path / name, '--steps', '1', *extra)
        cfg = export.export(str(tmp_path / name / 'last.pt'), rwkv, qwen, str(tmp_path / name / 'model'), link=True,
                            state_layers=(1, 2))
        assert cfg['recipe'] == recipe.to_dict()
        _, _, loaded, _, tower_dir = export.load_reader_parts(str(tmp_path / name / 'model'))
        assert loaded == recipe and (loaded.max_pixels, loaded.k_large) == (recipe.max_pixels, recipe.max_pixels // 1024)


def test_exported_directory_carries_the_budget_to_the_tower(tmp_path, monkeypatch):
    """load_model builds the tower from the directory's recipe (rwkvserve does the same with ``load_reader_parts``'
    recipe)."""
    import json

    from safetensors.torch import save_file

    from rwkvtune.vision.reader import export

    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    sd = {k: v.contiguous() for k, v in reader.state_dict().items()}
    built = []

    class SpyTower(FakeTower):
        def __init__(self, path, min_pixels=None, max_pixels=None):
            super().__init__()
            built.append((min_pixels, max_pixels))

        def to(self, device):
            return self

    monkeypatch.setattr('rwkvtune.vision.reader.tower.Tower', SpyTower)
    monkeypatch.setattr(train, 'load_frozen_rwkv', lambda path, device, dtype: tiny_rwkv())
    for name, recipe in (('lo', ReaderRecipe(two_look_k=6)), ('hi', ReaderRecipe(two_look_k=6, **pixel_budget(HI)))):
        d = tmp_path / name
        d.mkdir()
        save_file(sd, str(d / 'reader.safetensors'))
        (d / 'config.json').write_text(json.dumps({
            'model_type': export.MODEL_TYPE, 'format_version': export.FORMAT_VERSION, 'text_model': 'text_model/model.pth',
            'vision_tower': 'vision_tower', 'reader': 'reader.safetensors', 'recipe': recipe.to_dict(),
            'reader_config': export.reader_config(sd, L, C, 32), 'state_layers': [1, 2]}))
        _, _, loaded, _, _ = export.load_reader_parts(str(d))
        assert loaded == recipe
        model = export.load_model(str(d), device='cpu', dtype=torch.float32)
        assert built[-1] == (MIN_PIXELS, recipe.max_pixels) and model.recipe == recipe
        assert model.largest_image_features == recipe.max_pixels // 1024
    assert built == [(MIN_PIXELS, LO), (MIN_PIXELS, HI)]
