"""Images of one view compared (rwkvtune.vision.reader, the trainer's --image-changes; 2026-12-24), CPU, tiny RWKV-7.

Two screenshots around an action, two versions of a sheet: every image is read on its own, so what is different between them
is nowhere in RWKV's input. With the option the features of an image that shows an earlier one's view again carry a function of
their difference from it (``modules.ImageChanges``). Checked here:

- the comparison: cells that are the same keep their features to the bit, a changed cell gets the function of its difference;
  the earlier image is the one with the most cells alike, the latest of equal ones; images of other sizes, unrelated images,
  the first image and an image on its own are left alone;
- off: a reader without it holds, saves and exports nothing new, the recipe does not name it;
- on, from zero: the same model bit for bit (loss, gradient of every other tensor, generation), and it learns;
- in every layout both readings of an image get it, images of other samples of the batch never do;
- the trainer: checkpoint contents and optimizer group, a resumed run equals the uninterrupted one bit for bit, a checkpoint
  without it resumed with the option takes the same first step on every other tensor; export carries it.

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_changes.py
"""
import shutil

import pytest
import torch
import torch.nn.functional as F

from rwkvtune.vision.reader import ReaderRecipe, export, load_reader, train
from rwkvtune.vision.reader.modules import ImageChanges

import test_vision_reader_max_pixels as tiny
from test_vision_reader import C, L, ComputeTower, tiny_rwkv
from test_vision_reader_boundary import BATCH, groups, log_of, make_model as boundary_model
from test_vision_reader_look2_lora import loss_and_grads
from test_vision_reader_max_pixels import load, same, tiny_qwen_dir, tiny_trainer   # noqa: F401

D = 32


@pytest.fixture(scope='module')
def rwkv():
    return tiny_rwkv()


@pytest.fixture(scope='module')
def tok():
    return train.official_tokenizer()


def edited(grid, *cells):
    """The view again with other content in some cells, the rest hardly touched (what a tower gives for them)."""
    g = torch.Generator().manual_seed(len(cells))
    out = grid + 0.003 * torch.randn(grid.shape, generator=g)
    for i, j in cells:
        out[i, j] = grid.std() * torch.randn(grid.shape[-1], generator=g)
    return out


class ViewTower(ComputeTower):
    """ComputeTower's images 0 to 2 (three sizes) and three more views of image 0: 3 and 4 with other cells changed, 5 unrelated."""

    def __call__(self, images, prepared=None):
        with torch.no_grad():
            g0, = super().__call__([0])
            more = {3: edited(g0, (1, 2), (4, 7)), 4: edited(g0, (1, 2), (4, 7), (0, 0)),
                    5: torch.randn(g0.shape, generator=torch.Generator().manual_seed(9))}
            return [more[i].clone() if i in more else super(ViewTower, self).__call__([i])[0] for i in images]


def make_model(rwkv, tok, on=False, moved=False):
    model = boundary_model(rwkv, tok)
    model.tower = ViewTower()
    if on:
        torch.manual_seed(3)
        model.enable_changes()
    if moved:
        with torch.no_grad():
            model.reader.changes.out.weight.copy_(0.2 * torch.randn(D, D, generator=torch.Generator().manual_seed(4)))
    return model


VIEWS = [{'question': 'What changed?', 'images': [0, 3], 'answer': 'B5', 'K': [16, 16]},
         {'question': 'And here?', 'images': [0, 1, 4], 'answer': 'x', 'K': [16, 9, 16], 'fmt': 'image_first'},
         {'question': 'Once more', 'images': [3, 0], 'answer': 'y', 'K': [48, 48], 'fmt': 'reread'}]


# ------------------------------------------------------------------------------------------------- the comparison
@pytest.fixture
def changes():
    torch.manual_seed(0)
    c = ImageChanges(D)
    with torch.no_grad():
        c.out.weight.copy_(torch.randn(D, D))
    return c


@torch.no_grad()
def test_only_what_changed_is_marked(changes):
    a = torch.randn(6, 8, D)
    b = a.clone()
    b[2, 3], b[5, 0] = torch.randn(D), torch.randn(D)
    out = changes(b, [a])
    moved = (out != b).any(-1)
    assert moved.nonzero().tolist() == [[2, 3], [5, 0]]   # every other cell to the bit
    norm = lambda x: F.layer_norm(x, (D,))   # noqa: E731
    for i, j in ((2, 3), (5, 0)):
        want = b[i, j] + b[i, j].std() * changes.out(F.gelu(changes.inner(norm(b[i, j]) - norm(a[i, j]))))
        assert torch.allclose(out[i, j], want, atol=1e-5)
    # the change back is not the change with the other sign: "different" itself can be seen
    there, back = changes(b, [a])[2, 3] - b[2, 3], changes(a, [b])[2, 3] - a[2, 3]
    assert F.cosine_similarity(there, back, dim=0) > -0.9


@torch.no_grad()
def test_which_image_it_is_compared_with(changes):
    a, other = torch.randn(6, 8, D), torch.randn(6, 8, D)
    b = edited(a, (0, 1))
    c = edited(b, (3, 3), (4, 4))
    assert torch.equal(changes(c, [a, b]), changes(c, [b]))             # b is the nearer one, wherever it stands
    assert torch.equal(changes(c, [b, a]), changes(c, [b]))
    assert torch.equal(changes(c, [b, other]), changes(c, [b]))
    assert torch.equal(changes(c, [b, torch.randn(5, 8, D), a[:, :7]]), changes(c, [b]))   # other sizes are left out
    x, y = edited(a, (0, 1)), edited(a, (2, 2))                         # as many cells alike: the latest
    assert torch.equal(changes(a, [x, y]), changes(a, [y])) and torch.equal(changes(a, [y, x]), changes(a, [x]))
    for earlier in ([], [other], [torch.randn(5, 8, D)], [other, a[:5]]):   # nothing to compare with: the grid itself
        assert torch.equal(changes(c, earlier), c)
    few = other.clone()   # a view again from a tenth of the cells on
    few.view(-1, D)[:4] = c.view(-1, D)[:4]
    assert torch.equal(changes(c, [few]), c)
    few.view(-1, D)[:5] = c.view(-1, D)[:5]
    assert not torch.equal(changes(c, [few]), c)


def test_it_starts_the_same_everywhere():
    torch.manual_seed(1)
    a = ImageChanges(D)
    torch.manual_seed(2)
    b = ImageChanges(D)
    assert torch.equal(a.inner.weight, b.inner.weight) and a.inner.weight.std() > 0 and not a.out.weight.any()


def test_half_precision_grids(changes):
    a = torch.randn(4, 4, D).bfloat16()
    b = a.clone()
    b[0, 0] = torch.randn(D)
    out = changes(b, [a])
    assert out.dtype == torch.bfloat16 and (out != b).any(-1).nonzero().tolist() == [[0, 0]]
    out.float().sum().backward()
    assert changes.inner.weight.grad.any() and changes.out.weight.grad.any()


# ------------------------------------------------------------------------------------------------- the model
def test_from_zero_it_is_the_same_model(rwkv, tok):
    off, on = make_model(rwkv, tok), make_model(rwkv, tok, on=True)
    assert off.reader.changes is None and not any('changes' in k for k in off.reader.state_dict())
    assert 'image_changes' not in off.recipe.to_dict()
    assert on.recipe.to_dict() == dict(off.recipe.to_dict(), image_changes=True)
    assert ReaderRecipe(**on.recipe.to_dict()) == on.recipe
    for batch in (BATCH, VIEWS):
        (l0, g0), (l1, g1) = loss_and_grads(off, batch), loss_and_grads(on, batch)
        assert torch.equal(l0, l1)
        for n, g in g0.items():
            assert (g is None and g1[n] is None) or torch.equal(g, g1[n]), n
        assert (g1['changes.out.weight'] is not None and g1['changes.out.weight'].any()) == (batch is VIEWS)
    batch = [dict(b, answer=None) for b in VIEWS[:2]]
    assert off.generate(batch, max_new=6) == on.generate(batch, max_new=6)


def test_every_reading_of_a_later_view(rwkv, tok):
    model = make_model(rwkv, tok, on=True, moved=True)
    # the views of one sample stand among other samples' images of the same size
    batch = [{'question': 'One', 'image': 0, 'answer': 'a'}, *VIEWS, {'question': 'Last', 'image': 3, 'answer': 'b'},
             {'question': 'Unrelated', 'images': [0, 5, 2], 'answer': 'c'}]
    grids = model.tower_grids(batch)
    _, _, blind, out = model.read_args(batch, grids)
    shown = [0, 0, 3, 0, 1, 4, 3, 0, 3, 0, 3, 0, 5, 2]   # the readings' images, a re-read sample's twice
    marked = [i for i, (g, k) in enumerate(zip(out, shown)) if not torch.equal(g, model.tower([k])[0])]
    assert marked == [2, 5, 7, 9] and blind == [False] * 3 + [True] * 5 + [False] * 6
    assert torch.equal(out[7], out[9])
    cells = (out[2] != model.tower([3])[0]).any(-1)
    assert cells[1, 2] and cells[4, 7]
    size = (out[2] - model.tower([3])[0]).norm(dim=-1)
    assert size.flatten().topk(2).indices.sort().values.tolist() == [1 * 8 + 2, 4 * 8 + 7]
    embeds, _ = model.read_samples(batch, grids)
    plain, _ = make_model(rwkv, tok).read_samples(batch, grids)
    assert [i for i, (a, b) in enumerate(zip(embeds, plain)) if not torch.equal(a, b)] == marked


def test_it_learns_and_the_rwkv_does_not(rwkv, tok):
    before = {k: v.clone() for k, v in rwkv.state_dict().items()}
    model = make_model(rwkv, tok, on=True)
    first, _ = loss_and_grads(model, VIEWS)
    opt = torch.optim.AdamW(model.reader.changes.parameters(), lr=1e-2, weight_decay=0.0)
    for _ in range(8):
        opt.step()
        loss, _ = loss_and_grads(model, VIEWS)
    assert loss < first and all(p.grad is None for p in model.rwkv.parameters()) and same(dict(rwkv.state_dict()), before)


# ------------------------------------------------------------------------------------------------- the trainer
def micro_batches(step):
    """The first micro-batch has no two images of one view: its step's gradient comes from the second alone."""
    return [[{'question': f'How many? {step}', 'image': 0, 'answer': str(3 + step), 'K': 16},
             {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first'}],
            [{'question': 'Text only', 'image': None, 'answer': 'yes'},
             {'question': f'What changed? {step}', 'images': [0, 3], 'answer': 'left', 'K': [16, 16]}]]


@pytest.fixture
def trainer(tiny_trainer, monkeypatch):   # noqa: F811
    monkeypatch.setattr(tiny, 'micro_batches', micro_batches)
    build = train.build

    def with_views(*args, **kw):
        model = build(*args, **kw)
        budget, model.tower = model.tower, ViewTower()
        for name in ('min_pixels', 'max_pixels', 'set_pixels'):
            setattr(model.tower, name, getattr(budget, name))
        return model
    monkeypatch.setattr(train, 'build', with_views)
    return tiny_trainer


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_saves_it_and_resumes_bit_identically(trainer, tmp_path, capsys):
    on = ('--boundary', '--image-changes', '--image-changes-lr-mult', '4')
    model, _ = trainer(tmp_path / 'whole', '--steps', '3', *on)
    said = capsys.readouterr().out
    assert 'comparison of images of one view' in said and 'images compared with the earlier ones' in said
    whole = load(tmp_path / 'whole' / 'last.pt')
    assert whole['recipe']['image_changes'] is True and whole['args']['image_changes'] is True
    assert whole['reader']['changes.out.weight'].any()
    assert not torch.equal(whole['reader']['changes.out.weight'], whole['reader_ema']['changes.out.weight'])   # averaged too
    assert groups(whole) == [(14, 1.0), (1, 1.0), (2, 1.0), (2, 4.0)]   # LoRA, prefix, boundary, comparison
    assert whole['opt']['param_groups'][-1]['weight_decay'] == 0.0
    assert same(dict(model.rwkv.state_dict()), dict(tiny_rwkv().state_dict()))

    trainer(tmp_path / 'parts', '--steps', '3', '--stop-at', '2', *on)
    trainer(tmp_path / 'parts', '--steps', '3', '--resume')   # without repeating the options: the checkpoint's
    parts = load(tmp_path / 'parts' / 'last.pt')
    assert parts['step'] == 3 and all(same(parts[k], whole[k]) for k in ('reader', 'reader_ema', 'opt', 'recipe'))


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_checkpoint_without_it_resumes_with_the_option(trainer, tmp_path):
    trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '2')
    base = load(tmp_path / 'a' / 'last.pt')
    assert not any('changes' in k for k in base['reader']) and 'image_changes' not in base['recipe']
    for name in 'bc':
        shutil.copytree(tmp_path / 'a', tmp_path / name)
    trainer(tmp_path / 'b', '--steps', '3', '--resume')
    trainer(tmp_path / 'c', '--steps', '3', '--resume', '--image-changes')
    b, c = load(tmp_path / 'b' / 'last.pt'), load(tmp_path / 'c' / 'last.pt')
    assert log_of(tmp_path / 'b')[3]['loss'] == log_of(tmp_path / 'c')[3]['loss']   # from zero: the same loss ...
    for k, v in b['reader'].items():   # ... and the same step of every tensor both have
        assert torch.equal(v, c['reader'][k]), k
    assert c['reader']['changes.out.weight'].any() and groups(c) == groups(b) + [(2, 1.0)]

    shutil.copytree(tmp_path / 'c', tmp_path / 'd')   # a group added after it keeps the order
    trainer(tmp_path / 'd', '--steps', '4', '--resume', '--boundary', '--boundary-lr-mult', '7')
    assert [m for _, m in groups(load(tmp_path / 'd' / 'last.pt'))] == [1.0, 1.0, 7.0, 1.0]


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_export_carries_it(trainer, rwkv, tok, tmp_path):
    trainer(tmp_path / 'run', '--steps', '2', '--image-changes')
    ck = load(tmp_path / 'run' / 'last.pt')
    sd = ck['reader_ema']
    cfg = export.reader_config(sd, L, C, D)
    assert cfg['changes'] is True
    assert 'changes' not in export.reader_config({k: v for k, v in sd.items() if 'changes' not in k}, L, C, D)
    model = make_model(rwkv, tok)
    load_reader(model, ck)
    assert model.recipe.image_changes and torch.equal(model.reader.changes.out.weight, sd['changes.out.weight'])

    rwkv_path, qwen = str(tmp_path / 'rwkv.pth'), tiny_qwen_dir(_dir(tmp_path / 'qwen'))
    torch.save(tiny_rwkv().state_dict(), rwkv_path)
    out = str(tmp_path / 'out')
    config = export.export(str(tmp_path / 'run' / 'last.pt'), rwkv_path, qwen, out, state_layers=(1, 2))
    assert config['recipe']['image_changes'] is True
    _, reader, recipe, *_ = export.load_reader_parts(out)
    assert recipe.image_changes and torch.equal(reader.changes.inner.weight, sd['changes.inner.weight'])


def _dir(path):
    path.mkdir()
    return path


def test_parse():
    args = train.parse_args(tiny.BASE)
    assert args.image_changes is False and args.image_changes_lr_mult == 1.0
