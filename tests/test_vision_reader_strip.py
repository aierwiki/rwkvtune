"""Strip order of a re-read's second reading (--reread-strip, the recipe's ``reread_strip``, 2026-12-22), on the tiny
random RWKV-7 of test_vision_reader, CPU.

RWKV reads an image row by row. With ``reread_strip`` W the reading with the question of a re-read sample is laid out in
vertical strips of W columns instead (left to right, each strip row by row). Pinned down here:

- ``strip_order``: the order itself, spelled out and against a plain double loop; no order (None) when off and when one
  strip holds the whole grid;
- off (0, the default) and strips as wide as the grid: the same vectors, sequences, loss and gradients, bit for bit;
  the recipe does not mention the option (test_vision_reader_reread holds "off" to the code before the re-read format);
- on: only the second readings of re-read samples change, every image on its own (pooled or unpooled) grid: the same
  first-look vectors in the new order, embeddings and state-channel vectors alike, the second look where it was, the
  same token sequence, LoRA and state-channel positions; every other format in the batch untouched;
- the trainer: the flag and its checks, the log line, the checkpoint's recipe, --resume (kept, changed, turned off), and
  a pipeline-parallel run = the one-process run.
The check against rwkvserve's rendering and prefill is in rwkvserve's tests/test_vision_reader_strip.py.

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_strip.py
"""
import dataclasses

import pytest
import torch

from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV, train
from rwkvtune.vision.reader.modules import grid_for, strip_order

import test_vision_reader_max_pixels as tiny
from test_vision_reader_dp import assert_equal, train_argv
from test_vision_reader_max_pixels import load, same, tiny_trainer   # noqa: F401
from test_vision_reader_pp import _train_pp
from training_processes import launch_all
from test_vision_reader_reread import BATCH, assembled, make_model, micro_batches, rwkv, tok   # noqa: F401

REREADS = [{'question': 'How many?', 'image': 0, 'answer': '3', 'K': 16, 'fmt': 'reread'},
           {'question': 'Which one?', 'images': [0, 2, 1], 'answer': '2', 'K': [48, 12, 9], 'fmt': 'reread'}]
MIXED = [BATCH[0], REREADS[0], BATCH[3], BATCH[7], REREADS[1], BATCH[1]]


def with_strip(model, W):
    return VisionReaderRWKV(model.rwkv, model.tower, model.tok, model.reader,
                            dataclasses.replace(model.recipe, reread_strip=W))


def naive(gh, gw, W):
    return [y * gw + x for lo in range(0, gw, W) for y in range(gh) for x in range(lo, min(lo + W, gw))]


def test_strip_order():
    assert strip_order(2, 5, 2).tolist() == [0, 1, 5, 6, 2, 3, 7, 8, 4, 9]   # the last strip is narrower
    assert strip_order(3, 4, 2).tolist() == [0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11]
    assert strip_order(3, 4, 1).tolist() == [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]   # column by column
    for gh, gw in ((1, 1), (1, 7), (7, 1), (5, 5), (13, 9), (42, 42), (31, 56)):
        for W in (1, 2, 3, 4, 8, 14, 55, 56, 100):
            got = strip_order(gh, gw, W)
            if W >= gw:
                assert got is None and naive(gh, gw, W) == list(range(gh * gw))   # the row-major order itself
            else:
                assert got.dtype == torch.long and got.tolist() == naive(gh, gw, W)
        assert strip_order(gh, gw, 0) is None
    with pytest.raises(ValueError, match='strip'):
        strip_order(3, 4, -1)


def grads(model, batch):
    model.reader.zero_grad()
    loss, _ = model.loss(batch, grad_ckpt=False)
    loss.backward()
    return loss.detach(), [None if p.grad is None else p.grad.clone() for p in model.reader.parameters()]


@pytest.mark.parametrize('W', [0, 8, 100])
def test_off_and_whole_width_strips_change_nothing(rwkv, tok, W):   # noqa: F811
    """ComputeTower's grids are at most 8 columns wide."""
    model = make_model(rwkv, tok)
    assert model.recipe.reread_strip == 0 and 'reread_strip' not in model.recipe.to_dict()
    other = with_strip(model, W)
    a, b = assembled(model, MIXED), assembled(other, MIXED)
    (xa, ca, *ra), ea, ma, pa = a
    (xb, cb, *rb), eb, mb, pb = b
    assert torch.equal(xa, xb) and torch.equal(ca.mask, cb.mask) and same(ca.inject, cb.inject)
    assert same(ea, eb) and [e.k2 for e in ea] == [e.k2 for e in eb] and same(ra[:2], rb[:2]) and (ma, pa) == (mb, pb)
    assert same(grads(model, MIXED), grads(other, MIXED))


@pytest.mark.parametrize('W', [1, 2, 3])
@pytest.mark.parametrize('two_look', [6, 0])
def test_only_second_readings_are_reordered(rwkv, tok, W, two_look):   # noqa: F811
    model = make_model(rwkv, tok)
    model.recipe = dataclasses.replace(model.recipe, two_look_k=two_look)
    strip = with_strip(model, W)
    samples = [b for b in MIXED if b.get('image') is not None or b.get('images')]
    grids = model.tower_grids(MIXED)
    with torch.no_grad():
        questions, Ks, blind, reads = model.read_args(samples, grids)
        ea, sa = model.read_samples(samples, grids)
        eb, sb = strip.read_samples(samples, grids)
    # readings in order: one, (blind, with q), two image first, (three blind, three with q), one image first
    second = [False] + [False, True] + [False] * 2 + [False] * 3 + [True] * 3 + [False]
    assert len(ea) == len(eb) == len(second)
    widths = set()
    for i, (g, K) in enumerate(zip(reads, Ks)):
        gh, gw = grid_for(K, *g.shape[:2])
        k2 = getattr(ea[i], 'k2', 0)
        assert ea[i].shape[0] == gh * gw + k2 and bool(k2) == bool(two_look) and getattr(eb[i], 'k2', 0) == k2
        order = list(range(gh * gw + k2))
        if second[i]:
            assert not blind[i]
            order[:gh * gw] = naive(gh, gw, W)
            widths.add((gw, gh * gw == g.shape[0] * g.shape[1]))
            assert (gw <= W) == torch.equal(ea[i], eb[i])   # not vacuous
        for a, b in zip([ea[i]] + [layer[i] for layer in sa], [eb[i]] + [layer[i] for layer in sb]):
            assert torch.equal(a[order], b)
    assert len({w for w, _ in widths}) >= 3 and {full for _, full in widths} == {True, False}   # pooled and unpooled

    # the assembled sequences: every position and mask the same, other inputs only inside the second readings
    (xa, ca, ta, la, ia), _, ma, pa = assembled(model, MIXED)
    (xb, cb, tb, lb, ib), _, mb, pb = assembled(strip, MIXED)
    assert torch.equal(ia, ib) and (ta, la, ma, pa) == (tb, lb, mb, pb) and torch.equal(ca.mask, cb.mask)
    inside = torch.zeros(xa.shape[:2], dtype=torch.bool)
    for row, n in ((1, 1), (4, 3)):
        for s, k in pa[row][n:]:
            inside[row, s:s + k] = True
    assert torch.equal(xa[~inside], xb[~inside]) and not torch.equal(xa[inside], xb[inside])
    for layer in ca.inject:
        assert torch.equal(ca.inject[layer][~inside], cb.inject[layer][~inside])
        assert not torch.equal(ca.inject[layer][inside], cb.inject[layer][inside])


def test_loss_generation_and_gradients(rwkv, tok):   # noqa: F811
    model = make_model(rwkv, tok)
    strip = with_strip(model, 2)
    (la, ga), (lb, gb) = grads(model, REREADS), grads(strip, REREADS)
    assert la != lb and all(g is not None and g.isfinite().all() for g in gb)
    assert any(not torch.equal(a, b) for a, b in zip(ga, gb))
    rest = [b for b in MIXED if b.get('fmt') != 'reread']
    assert same(grads(model, rest), grads(strip, rest))
    with torch.no_grad():   # generate reads the samples the same way
        seen, original = [], strip.read_images
        strip.read_images = lambda *a, **k: seen.append(k.get('strips')) or original(*a, **k)
        batch = [dict(REREADS[1], K=None), {'question': 'Plain', 'image': 0}]
        assert len(strip.generate(batch, max_new=3)) == 2 and seen == [[0] * 3 + [2] * 3 + [0]]


def test_recipe_round_trip():
    r = ReaderRecipe(reread_strip=7)
    assert r.to_dict()['reread_strip'] == 7 and ReaderRecipe(**r.to_dict()) == r
    assert ReaderRecipe().to_dict() == {k: v for k, v in r.to_dict().items() if k != 'reread_strip'}


# ---------------------------------------------------------------------------------------------- the trainer
def test_flag_checks_and_log_line(capsys):
    base = ['--data', 'x', '--out', 'y', '--rwkv', 'r', '--qwen', 'q']
    on = base + ['--blind-frac', '0.4', '--reread-frac', '0.5']
    assert train.parse_args(on).reread_strip is None
    plain = train.format_note(train.parse_args(on))
    assert train.format_note(train.parse_args(on + ['--reread-strip', '0'])) == plain and 'strip' not in plain
    assert train.format_note(train.parse_args(on + ['--reread-strip', '7'])) == \
        plain + ' | second reading in strips of 7 columns'
    for bad in (base + ['--reread-strip', '7'], on + ['--reread-strip', '-1']):
        with pytest.raises(SystemExit):
            train.parse_args(bad)
        assert '--reread-strip' in capsys.readouterr().err


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_recipe_and_resume(tiny_trainer, tmp_path, monkeypatch, capsys):   # noqa: F811
    monkeypatch.setattr(tiny, 'micro_batches', micro_batches)
    share = ('--blind-frac', '0.4', '--reread-frac', '0.5')
    out = tmp_path / 'r'
    recipe = lambda: load(out / 'last.pt')['recipe'].get('reread_strip')   # noqa: E731

    tiny_trainer(out, '--steps', '1', *share)
    assert 'strip' not in capsys.readouterr().out
    ck = load(out / 'last.pt')
    assert 'reread_strip' not in ck['recipe'] and ck['args']['reread_strip'] == 0
    model, _ = tiny_trainer(out, '--steps', '2', '--resume', '--reread-strip', '2', *share)   # new on resume
    text = capsys.readouterr().out
    assert 'second reading in strips of 2 columns' in text and 'differs from' in text
    assert model.recipe.reread_strip == recipe() == load(out / 'last.pt')['args']['reread_strip'] == 2
    model, _ = tiny_trainer(out, '--steps', '3', '--resume', *share)                          # kept
    text = capsys.readouterr().out
    assert 'strip order of the checkpoint kept: reread_strip 2' in text and 'in strips of 2 columns' in text
    assert model.recipe.reread_strip == recipe() == 2
    model, _ = tiny_trainer(out, '--steps', '4', '--resume', '--reread-strip', '3', *share)   # changed
    assert model.recipe.reread_strip == recipe() == 3
    model, _ = tiny_trainer(out, '--steps', '5', '--resume', '--reread-strip', '0', *share)   # turned off
    assert model.recipe.reread_strip == 0 and recipe() is None and load(out / 'last.pt')['step'] == 5


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_strips_train_bit_identically_in_a_pipeline(tmp_path):
    """pipeline.py reads the images with its own copy of the read logic: the same gradients, weights and optimizer state
    as one process (plan's third micro-batch has a re-read sample with two images), and not those without strips."""
    share = ('--blind-frac', '0.4', '--reread-frac', '0.5')
    run = lambda name, world, *extra: (_train_pp, world, train_argv(tmp_path / name, 4, *share, *extra), 4,   # noqa
                                       str(tmp_path / name), False)
    pp = ('--pp', '2', '--pp-split', '1,2')
    launch_all(run('off', 1), run('one', 1, '--reread-strip', '2'), run('two', 2, '--reread-strip', '2', *pp))
    off, one, two = (load(tmp_path / f'{n}.rank0.pt') for n in ('off', 'one', 'two'))
    for k in ('grads', 'reader', 'opt'):
        assert_equal(two[k], one[k])
    assert not same(one['grads'][0], off['grads'][0])
    assert load(tmp_path / 'two' / 'last.pt')['recipe']['reread_strip'] == 2
