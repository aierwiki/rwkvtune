"""The second look's own LoRA (rwkvtune.vision.reader, the trainer's --look2-lora-rank; 2026-12-22), CPU, tiny RWKV-7.

The second look is read after the whole image. With ``lora_skip_second`` its positions run the original weights, so
nothing trainable is computed once all of the image has been seen. With the option they get an adapter of their own
(``Reader.look2_lora``, an ``ImageLoRA``), still at image positions only. Checked here:

- off: a reader without it holds, saves and exports nothing new (the other test files compare every path with the code
  before it, and pass unchanged);
- on, from zero: the same model bit for bit (loss, gradient of every other tensor, generation);
- the adapter's positions are exactly the second look's of every image reading, in every layout; none of them has the
  first look's LoRA; nothing before the first second look changes, no text-only row changes, and what comes after it
  does; the RWKV gets no gradient and does not change;
- the positions' arithmetic is the definition: y + B A x there, y elsewhere, the offsets likewise;
- the trainer: checkpoint contents and optimizer group, a resumed run equals the uninterrupted one bit for bit, a
  checkpoint without it resumed with the option takes the same first step on every other tensor; refused where there is
  no second look to adapt; export carries it;
- the learning-rate restart (--lr-from, --lr-floor): the default is the old schedule, a restart is a schedule of its
  own from that step.

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_look2_lora.py
"""
import math
import shutil

import pytest
import torch

from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV, export, load_reader, train
from rwkvtune.vision.reader.modules import ImageLoRA, Reader

from test_vision_reader import C, L, ComputeTower, tiny_rwkv
from test_vision_reader_boundary import BATCH, assembled, groups, log_of, micro_batches, trainer   # noqa: F401
from test_vision_reader_max_pixels import load, same, tiny_qwen_dir, tiny_trainer   # noqa: F401


@pytest.fixture(scope='module')
def rwkv():
    return tiny_rwkv()


@pytest.fixture(scope='module')
def tok():
    return train.official_tokenizer()


def make_model(rwkv, tok, look2=0, moved=False, two_look_k=6):
    """The same reader weights every time (prefix, LoRA, boundary). look2: rank of the second look's LoRA, from zero;
    moved: then moved away from it, as training does."""
    torch.manual_seed(0)
    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    model = VisionReaderRWKV(rwkv, ComputeTower(), tok, reader, ReaderRecipe(two_look_k=two_look_k, k_small=16, k_large=16))
    model.enable_prefix(3)
    model.enable_boundary()
    model.enable_lora(4)
    with torch.no_grad():
        for p in model.reader.parameters():
            p.add_(0.02 * torch.randn_like(p))
    if look2:
        model.enable_look2_lora(look2)
    if moved:
        with torch.no_grad():
            for p in model.reader.look2_lora.parameters():
                p.add_(0.05 * torch.randn_like(p))
    return model


def hidden(model, x, ctx):
    with torch.no_grad():
        return model.run_rwkv(x, img=ctx)


def loss_and_grads(model, batch=BATCH):
    model.reader.zero_grad(set_to_none=True)
    loss = model.loss(batch)
    loss = loss[0] if isinstance(loss, tuple) else loss
    loss.backward()
    return loss.detach(), {n: None if p.grad is None else p.grad.clone() for n, p in model.reader.named_parameters()}


# ------------------------------------------------------------------------------------------------- the adapter
def test_positions_get_the_delta_and_nothing_else_does():
    torch.manual_seed(1)
    a, b = ImageLoRA(2, 8, 12, 3), ImageLoRA(2, 8, 12, 5)
    with torch.no_grad():
        for p in list(a.parameters()) + list(b.parameters()):
            p.copy_(torch.randn_like(p))
    x, y = torch.randn(2, 6, 8), torch.randn(2, 6, 8)
    m1 = torch.tensor([[0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    m2 = torch.tensor([[0, 0, 0, 1, 1, 0], [0, 0, 1, 0, 0, 0]], dtype=torch.bool)
    ctx = ImageContext(mask=m1, lora=a, mask2=m2, lora2=b)
    out, off = ctx.linear('k', 1, x, y), ctx.offset('w0', 1, y)
    for i in range(2):
        for t in range(6):
            lora = a if m1[i, t] else b if m2[i, t] else None
            d = 0 if lora is None else lora.B_k[1] @ (lora.A_k[1] @ x[i, t])
            assert torch.allclose(out[i, t], y[i, t] + d, atol=1e-5)
            assert torch.allclose(off[i, t], y[i, t] + (0 if lora is None else lora.w0[1]), atol=1e-6)
            if lora is None:   # a text position: the very value
                assert torch.equal(out[i, t], y[i, t]) and torch.equal(off[i, t], y[i, t])
    # without positions or without the adapter the context is the one it was
    for ctx in (ImageContext(mask=m1, lora=a, mask2=torch.zeros_like(m2), lora2=b), ImageContext(mask=m1, lora=a, mask2=m2)):
        assert ctx.at is None and torch.equal(ctx.linear('k', 1, x, y), ImageContext(mask=m1, lora=a).linear('k', 1, x, y))
    only2 = ImageContext(mask2=m2, lora2=b)   # no first-look LoRA
    assert only2.mask is None and torch.equal(only2.linear('k', 1, x, y)[~m2], y[~m2])


# ------------------------------------------------------------------------------------------------- the model
def test_from_zero_it_is_the_same_model(rwkv, tok):
    off, on = make_model(rwkv, tok), make_model(rwkv, tok, look2=4)
    assert off.reader.look2_lora is None and not any('look2' in k for k in off.reader.state_dict())
    assert off.recipe.to_dict() == on.recipe.to_dict()
    (l0, g0), (l1, g1) = loss_and_grads(off), loss_and_grads(on)
    assert torch.equal(l0, l1)
    for n, g in g0.items():
        assert (g is None and g1[n] is None) or torch.equal(g, g1[n]), n
    lora = {n: g for n, g in g1.items() if n.startswith('look2_lora.')}
    assert len(lora) == 14
    for n, g in lora.items():   # B and the offsets learn first; A's gradient needs a B that is not zero
        name = n.split('.')[1]
        if name.startswith('A_'):
            assert g is None or not g.any(), n
        else:
            assert g is not None and g.any(), n
    batch = [dict(b, answer=None) for b in BATCH[:5]]
    assert off.generate(batch, max_new=6) == on.generate(batch, max_new=6)


def test_positions_are_the_second_looks_of_every_reading(rwkv, tok):
    model = make_model(rwkv, tok, look2=4, moved=True)
    batch = BATCH + [{'question': 'Again', 'images': [0, 1], 'answer': 'y', 'fmt': 'reread', 'K': [16, 9]}]
    (x, ctx, _, _, idx), embeds, _ = assembled(model, batch)
    want, j = set(), 0
    for i, segs in enumerate(model._img_pos):
        for s, k in segs:
            want |= {(i, t) for t in range(s + k - embeds[j].k2, s + k)}
            assert embeds[j].k2 > 0
            j += 1
    assert j == len(embeds) and set(zip(*(v.tolist() for v in ctx.at))) == want
    assert not ctx.mask[..., 0][ctx.at].any()
    first = {(i, t) for i, segs in enumerate(model._img_pos) for s, k in segs for t in range(s, s + k)} - want
    assert set(zip(*(v.tolist() for v in ctx.mask[..., 0].nonzero(as_tuple=True)))) == first

    # what the adapter changes: nothing before a row's first second look, no text-only row, everything after it
    plain = ImageContext(mask=ctx.mask[..., 0], lora=model.reader.lora, inject=ctx.inject)
    a, b = hidden(model, x, plain), hidden(model, x, ctx)
    for i, segs in enumerate(model._img_pos):
        if not segs:
            assert torch.equal(a[i], b[i])
            continue
        start = min(t for r, t in want if r == i)
        assert torch.equal(a[i, :start], b[i, :start])
        last = max(t for r, t in want if r == i)
        assert (a[i, start:last + 2] != b[i, start:last + 2]).any(-1).all()


def test_it_trains_and_the_rwkv_does_not(rwkv, tok):
    before = {k: v.clone() for k, v in rwkv.state_dict().items()}
    model = make_model(rwkv, tok, look2=4, moved=True)
    loss, grads = loss_and_grads(model)
    lora = {n: g for n, g in grads.items() if n.startswith('look2_lora.')}
    assert len(lora) == 14 and all(g is not None and g.any() for g in lora.values())
    assert all(p.grad is None for p in model.rwkv.parameters())
    opt = torch.optim.AdamW(model.reader.look2_lora.parameters(), lr=1e-2, weight_decay=0.0)
    first = loss
    for _ in range(8):
        opt.step()
        loss, _ = loss_and_grads(model)
    assert loss < first and same(dict(rwkv.state_dict()), before)


def test_refused_without_a_second_look(rwkv, tok):
    with pytest.raises(ValueError, match='second-look LoRA'):
        make_model(rwkv, tok, look2=4, two_look_k=0)


# ------------------------------------------------------------------------------------------------- the trainer
@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_saves_it_and_resumes_bit_identically(trainer, tmp_path, capsys):   # noqa: F811
    on = ('--boundary', '--look2-lora-rank', '5', '--look2-lora-lr-mult', '2', '--lora-lr-mult', '3')
    model, _ = trainer(tmp_path / 'whole', '--steps', '3', *on)
    whole = load(tmp_path / 'whole' / 'last.pt')
    assert 'second-look LoRA: rank 5' in capsys.readouterr().out
    assert whole['reader']['look2_lora.A_r'].shape == (L, 5, C) and whole['reader']['look2_lora.B_r'].any()
    assert not torch.equal(whole['reader']['look2_lora.B_r'], whole['reader_ema']['look2_lora.B_r'])   # averaged too
    assert groups(whole) == [(14, 3.0), (1, 1.0), (2, 1.0), (14, 2.0)]   # LoRA, prefix, boundary, second look
    assert whole['opt']['param_groups'][-1]['weight_decay'] == 0.0
    assert same(dict(model.rwkv.state_dict()), dict(tiny_rwkv().state_dict()))

    trainer(tmp_path / 'parts', '--steps', '3', '--stop-at', '2', *on)
    capsys.readouterr()
    trainer(tmp_path / 'parts', '--steps', '3', '--resume')   # without repeating the options: the checkpoint's
    assert 'second-look LoRA: rank 5' in capsys.readouterr().out
    parts = load(tmp_path / 'parts' / 'last.pt')
    assert parts['step'] == 3 and all(same(parts[k], whole[k]) for k in ('reader', 'reader_ema', 'opt', 'recipe'))


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_checkpoint_without_it_resumes_with_the_option(trainer, tmp_path):   # noqa: F811
    trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '2')
    base = load(tmp_path / 'a' / 'last.pt')
    assert not any('look2' in k for k in base['reader'])
    shutil.copytree(tmp_path / 'a', tmp_path / 'b')
    shutil.copytree(tmp_path / 'a', tmp_path / 'c')
    trainer(tmp_path / 'b', '--steps', '3', '--resume')
    # the boundary group is new in the same resume: the groups keep their fixed order
    trainer(tmp_path / 'c', '--steps', '3', '--resume', '--look2-lora-rank', '4')
    b, c = load(tmp_path / 'b' / 'last.pt'), load(tmp_path / 'c' / 'last.pt')
    assert log_of(tmp_path / 'b')[3]['loss'] == log_of(tmp_path / 'c')[3]['loss']   # from zero: the same loss ...
    for k, v in b['reader'].items():   # ... and the same step of every tensor both have
        assert torch.equal(v, c['reader'][k]), k
    assert c['reader']['look2_lora.B_k'].any() and groups(c)[-1] == (14, 1.0) and len(groups(c)) == len(groups(b)) + 1

    shutil.copytree(tmp_path / 'c', tmp_path / 'd')   # a group added after it keeps the order
    trainer(tmp_path / 'd', '--steps', '4', '--resume', '--boundary', '--boundary-lr-mult', '7')
    assert [m for _, m in groups(load(tmp_path / 'd' / 'last.pt'))] == [1.0, 1.0, 7.0, 1.0]


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_export_carries_it(trainer, rwkv, tok, tmp_path, monkeypatch):   # noqa: F811
    trainer(tmp_path / 'run', '--steps', '2', '--look2-lora-rank', '4')
    ck = load(tmp_path / 'run' / 'last.pt')
    sd = ck['reader_ema']
    cfg = export.reader_config(sd, L, C, 32)
    assert cfg['look2_lora_rank'] == 4 and cfg['lora_rank'] == 4
    without = export.reader_config({k: v for k, v in sd.items() if 'look2' not in k}, L, C, 32)
    assert 'look2_lora_rank' not in without and {k: v for k, v in cfg.items() if k != 'look2_lora_rank'} == without
    model = make_model(rwkv, tok)
    load_reader(model, ck)
    assert model.reader.look2_lora.rank == 4 and torch.equal(model.reader.look2_lora.B_v, sd['look2_lora.B_v'])


# ------------------------------------------------------------------------------------------------- learning rate
def test_schedule_restart():
    def old(step, total, peak, warmup):
        if step < warmup:
            return peak * (step + 1) / warmup
        p = (step - warmup) / max(1, total - warmup)
        return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))
    for step in range(0, 1201, 7):
        assert train.lr_at(step, 1000, 3e-4, 30) == old(step, 1000, 3e-4, 30)
        # a restart at step 500 is the schedule of a 500-step run
        assert train.lr_at(500 + step, 1000, 3e-4, 30, start=500) == old(step, 500, 3e-4, 30)
    assert train.lr_at(400, 1000, 1.0, 10, start=500) == pytest.approx(0.1)
    assert train.lr_at(1000, 1000, 1.0, 10, start=500, floor=0.02) == pytest.approx(0.02)
    assert train.lr_at(510, 1000, 1.0, 10, start=500, floor=0.02) == pytest.approx(1.0)


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_restarts_the_schedule(trainer, tmp_path, capsys):   # noqa: F811
    trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '2')
    trainer(tmp_path / 'a', '--steps', '4', '--resume', '--lr-from', '2', '--warmup', '0.5', '--lr-floor', '0.5')
    assert 'schedule restarted at step 2' in capsys.readouterr().out
    # warm-up 1 step (half of the 2 left): the peak at once, then half-way down the cosine at the last step's start
    assert [log_of(tmp_path / 'a')[s]['lr'] for s in (3, 4)] == [pytest.approx(1e-3), pytest.approx(1e-3)]
