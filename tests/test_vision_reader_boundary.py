"""Learned image boundary vectors (rwkvtune.vision.reader, the trainer's --boundary; 2026-12-21), CPU, tiny RWKV-7.

Models with a trainable vocabulary mark an image with vision_start / vision_end tokens. The RWKV here is frozen, so an
image segment was delimited by the plain text "\\n<image>" ... "</image>" (4 + 3 ordinary tokens). With the option the
inputs at those 7 positions are trained vectors of the reader (``modules.ImageBoundary``), the same for every image
segment, starting as the tokens' own embeddings. Checked here:

- off: the sequence, the second-look input, the recipe and the reader description are the ones of the code before the
  option (frozen copies below; the trainer's checkpoint and the exported directory hold nothing new);
- on, at initialisation: the vectors are the delimiter embeddings and the model is the same one, bit for bit: inputs,
  loss, the gradient of every other reader tensor, generation; for one image, several, image first, plain, thinking;
- every image segment of a row, in every layout, has the same vectors at its delimiters, the second-look pass has the
  opening ones, nothing else moves (token ids, positions, LoRA mask, state-channel vectors: the delimiters stay text
  positions), and the gradient of the vectors is the sum over the segments;
- the vectors train (every one of them gets a gradient and moves in an optimizer step) while the RWKV, its embedding
  table included, does not change;
- the trainer: checkpoint contents, a run resumed with them equals the uninterrupted run bit for bit, a checkpoint
  without them resumed with the option starts them from the embeddings (same loss, same step of every other tensor as
  resuming without it), the optimizer groups keep their order when other groups are added later, the multiplier;
- export: the directory holds them and says so, loads to the same loss, and a recipe that contradicts the weights is
  refused;
- data parallel and pipeline parallel train them bit-identically to one process (local TCP: skipped in sandboxes).

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_boundary.py
"""
import json
import shutil
from types import SimpleNamespace

import pytest
import torch

from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV, export, load_reader, train
from rwkvtune.vision.reader.model import CHUNK
from rwkvtune.vision.reader.modules import ImageBoundary, Reader
from rwkvtune.vision.reader.profile import make_optimizer

import test_vision_reader_max_pixels as tiny
from test_vision_reader import C, L, ComputeTower, FakeTower, tiny_rwkv
from test_vision_reader_max_pixels import load, same, tiny_qwen_dir, tiny_trainer   # noqa: F401

N_OPEN, N_CLOSE = 4, 3   # "\n<image>" = "\n" "<" "image" ">", "</image>" = "</" "image" ">"
KEYS = ('boundary.open', 'boundary.close')
RECIPE_KEYS = ['answer_prefix', 'question_after', 'two_look_k', 'lora_skip_second', 'k_small', 'k_large', 'min_pixels',
               'max_pixels']   # the recipe dict before the option
BATCH = [{'question': 'How many?', 'image': 0, 'answer': '3', 'K': 16},
         {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first',
          'turns': [('And the colour?', 'red')]},
         {'question': 'Which one?', 'images': [0, 1, 2], 'answer': '2', 'K': [16, 9, 12]},
         {'question': 'What changed?', 'images': [1, 2], 'answer': 'x', 'fmt': 'image_first', 'K': [9, 12]},
         {'question': 'Plain one', 'image': 2, 'answer': 'left', 'K': 12, 'fmt': 'plain'},
         {'question': 'Think', 'image': 0, 'answer': '4', 'K': 16, 'think': 'Two and two.'},
         {'question': 'Text only', 'image': None, 'answer': 'yes'}]


@pytest.fixture(scope='module')
def rwkv():
    return tiny_rwkv()


@pytest.fixture(scope='module')
def tok():
    return train.official_tokenizer()


def make_model(rwkv, tok, boundary=False, moved=False):
    """The same reader weights every time (prefix, LoRA, second look). boundary: with the vectors, as enabled (the
    delimiter embeddings); moved: then moved away from them, as training does."""
    torch.manual_seed(0)
    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    model = VisionReaderRWKV(rwkv, ComputeTower(), tok, reader, ReaderRecipe(two_look_k=6, k_small=16, k_large=16))
    model.enable_prefix(3)
    model.enable_lora(4)
    with torch.no_grad():
        for p in model.reader.parameters():
            p.add_(0.02 * torch.randn_like(p))
    if boundary:
        model.enable_boundary()
    if moved:
        with torch.no_grad():
            for p in model.reader.boundary.parameters():
                p.add_(torch.randn_like(p))
    return model


def delimiter_embeddings(model):
    emb = model.rwkv.emb.weight
    return emb[model.ids_open].float(), emb[model.ids_close].float()


def assembled(model, batch):
    imgs = [b for b in batch if b.get('image') is not None or b.get('images')]
    grids = model.tower_grids(batch)
    with torch.no_grad():
        embeds, state = model.read_samples(imgs, grids)
    return model.assemble(model.loss_items(batch), embeds, state), embeds, state


def segments(model, idx):
    """[(row, first position)] of every opening and of every closing delimiter, found in the token ids."""
    def find(ids):
        n = len(ids)
        return [(i, s) for i, row in enumerate(idx.tolist()) for s in range(len(row) - n + 1) if row[s:s + n] == ids]
    return find(model.ids_open), find(model.ids_close)


# ---------------------------------------------------------------------------------------------- off: the old code
def old_assemble(self, items, embeds, state, pad=True):
    """``VisionReaderRWKV.assemble`` before the option (2026-12-20)."""
    dev = self.device
    C = self.rwkv.config.n_embd
    seqs, img_pos, tgt, masks = [], [], [], []
    P = 0 if self.reader.prefix is None else self.reader.prefix.shape[0]
    j = 0
    for it in items:
        pre, op, post = self.prompt_parts(it['question'], it['has_image'], it.get('fmt'), bool(it.get('think')))
        ids = ([0] * P if it['has_image'] else []) + list(pre)
        pos = []
        if it['has_image']:
            for m in range(it.get('n_images', 1)):
                if m:
                    ids += self.ids_close
                ids += op
                k = embeds[j].shape[0]
                pos.append((len(ids), k))
                ids += [0] * k
                j += 1
            ids += post
        else:
            ids += post
        t = list(it.get('target') or [])
        cont, cmask = it.get('cont') or [], it.get('cont_mask') or []
        tgt.append((len(ids), len(t) + len(cont)))
        masks.append([1] * len(t) + list(cmask) if cont else None)
        seqs.append(ids + t + list(cont))
        img_pos.append(pos)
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


def old_second_look_inputs(self, q_ids, embeds):
    """``VisionReaderRWKV.second_look_inputs`` before the option."""
    dev = self.device
    seqs = [list(q) + self.ids_open for q in q_ids]
    L = [len(s) + e.shape[0] for s, e in zip(seqs, embeds)]
    T = max(L)
    T += (-T) % CHUNK
    idx = torch.zeros(len(seqs), T, dtype=torch.long, device=dev)
    mask = torch.zeros(len(seqs), T, dtype=torch.bool, device=dev)
    for i, s in enumerate(seqs):
        idx[i, :len(s)] = torch.tensor(s, device=dev)
        mask[i, :L[i]] = True
    with torch.no_grad():
        x = self.embed(idx)
        img = torch.zeros(len(seqs), T, dtype=torch.bool, device=dev)
        for i, (s, e) in enumerate(zip(seqs, embeds)):
            x[i, len(s):len(s) + e.shape[0]] = e.detach().to(x.dtype)
            img[i, len(s):len(s) + e.shape[0]] = True
    return x, img, mask


def same_assembly(a, b):
    (xa, ca, tgt_a, len_a, idx_a), (xb, cb, tgt_b, len_b, idx_b) = a, b
    return (torch.equal(xa, xb) and torch.equal(idx_a, idx_b) and tgt_a == tgt_b and len_a == len_b
            and torch.equal(ca.mask, cb.mask) and ca.inject.keys() == cb.inject.keys()
            and all(torch.equal(ca.inject[k], cb.inject[k]) for k in ca.inject))


def test_off_is_the_code_before_the_option(rwkv, tok):
    model = make_model(rwkv, tok)
    assert model.reader.boundary is None and model.recipe.boundary is False
    new, embeds, state = assembled(model, BATCH)
    masks, pos = model._tgt_masks, model._img_pos
    with torch.no_grad():
        old = old_assemble(model, model.loss_items(BATCH), embeds, state)
        q_ids = model._question_ids(['How many?', ''])
        first = [e[:e.shape[0] - e.k2] for e in embeds[:2]]
        a, b = model.second_look_inputs(q_ids, first), old_second_look_inputs(model, q_ids, first)
    assert same_assembly(new, old) and len(masks) == len(pos) == len(BATCH)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    # nothing new is written anywhere: the recipe, the reader's weights, its description
    assert list(model.recipe.to_dict()) == RECIPE_KEYS and ReaderRecipe(**model.recipe.to_dict()) == model.recipe
    sd = model.reader.state_dict()
    assert not any(k.startswith('boundary') for k in sd)
    assert list(export.reader_config(sd, L, C, 32)) == ['rwkv_layers', 'd_rwkv', 'd_vis', 'd', 'n_refine',
                                                       'n_state_heads', 'prefix', 'lora_rank', 'ffn_dim']


# ---------------------------------------------------------------------------------------------- on, at initialisation
def test_on_at_initialisation_is_the_same_model(rwkv, tok):
    off, on = make_model(rwkv, tok), make_model(rwkv, tok, boundary=True)
    b = on.reader.boundary
    assert isinstance(b, ImageBoundary) and on.recipe.boundary is True and on.recipe.to_dict()['boundary'] is True
    assert (b.open.shape, b.close.shape) == ((N_OPEN, C), (N_CLOSE, C))
    assert (len(on.ids_open), len(on.ids_close)) == (N_OPEN, N_CLOSE)
    assert b.open.requires_grad and b.close.requires_grad and b.open.dtype == torch.float32
    for vec, e in zip((b.open, b.close), delimiter_embeddings(on)):
        assert torch.equal(vec, e)
    assert tok.decode(on.ids_open) == '\n<image>' and tok.decode(on.ids_close) == '</image>'
    assert sum(p.numel() for p in b.parameters()) == (N_OPEN + N_CLOSE) * C
    assert same_assembly(assembled(off, BATCH)[0], assembled(on, BATCH)[0])
    grads = []
    for model in (off, on):
        loss, info = model.loss(BATCH, grad_ckpt=False, len_power=0.75)
        loss.backward()
        grads.append((loss.detach(), info, {n: p.grad for n, p in model.reader.named_parameters()}))
    (loss_off, info_off, g_off), (loss_on, info_on, g_on) = grads
    assert torch.equal(loss_off, loss_on) and info_off == info_on and torch.isfinite(loss_on)
    assert set(g_on) - set(g_off) == set(KEYS)
    assert all(torch.equal(g_off[n], g_on[n]) for n in g_off)   # the other tensors' first step is unchanged too
    ask = [{k: v for k, v in s.items() if k != 'answer'} for s in BATCH]
    with torch.no_grad():
        assert off.generate(ask, max_new=6) == on.generate(ask, max_new=6)
    with pytest.raises(ValueError, match='image boundary vectors'):   # one vector per delimiter token
        off.enable_boundary((torch.zeros(N_OPEN - 1, C), torch.zeros(N_CLOSE, C)))
    assert off.reader.boundary is None and off.recipe.boundary is False
    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    reader.enable_boundary(torch.zeros(N_OPEN, C), torch.zeros(N_CLOSE + 1, C))
    with pytest.raises(ValueError, match='image boundary vectors'):   # also for a reader that comes with them
        VisionReaderRWKV(rwkv, ComputeTower(), tok, reader, ReaderRecipe())


def test_enabled_vectors_reproduce_a_bf16_embedding_table(tok):
    """The deployed RWKV is bf16. The vectors are fp32 parameters that start as its embeddings and are cast back to
    bf16 in the sequence, so the assembled inputs are still the delimiter embeddings, bit for bit."""
    rwkv16 = tiny_rwkv().to(torch.bfloat16)
    off, on = make_model(rwkv16, tok), make_model(rwkv16, tok, boundary=True)
    g = torch.Generator().manual_seed(1)
    embeds = [torch.randn(k, C, generator=g) for k in (13, 9)]
    for e in embeds:
        e.k2 = 3
    state = [[torch.randn(e.shape[0], C, generator=g) for e in embeds] for _ in off.reader.state_layers]
    items = [{'question': 'Which one?', 'has_image': True, 'n_images': 2, 'fmt': 'image_first',
              'target': tok.encode('>')}]
    a, b = off.assemble(items, embeds, state), on.assemble(items, embeds, state)
    assert a[0].dtype == torch.bfloat16 and on.reader.boundary.open.dtype == torch.float32 and same_assembly(a, b)
    opens, closes = segments(on, b[4])
    assert len(opens) == len(closes) == 2 and b[0].requires_grad


# ---------------------------------------------------------------------------------------------- where the vectors go
@pytest.mark.parametrize('fmt', [None, 'image_first', 'plain'])
@pytest.mark.parametrize('images', [[1], [0, 1, 2]])
def test_every_segment_has_the_same_vectors_and_nothing_else_moves(rwkv, tok, fmt, images):
    plain, model = make_model(rwkv, tok), make_model(rwkv, tok, boundary=True, moved=True)
    b = model.reader.boundary
    batch = [{'question': 'Which screenshot shows an error?', 'images': images, 'answer': '2', 'fmt': fmt,
              'K': [16, 9, 12][:len(images)], 'turns': [('And then?', 'no')]},
             {'question': 'Text only', 'image': None, 'answer': 'yes'},
             {'question': 'Read it.', 'image': 0, 'answer': 'B', 'K': 16, 'fmt': fmt}]
    (x0, c0, tgt0, len0, idx0), embeds0, _ = assembled(plain, batch)
    (x, ctx, tgt, lens, idx), embeds, _ = assembled(model, batch)
    # token ids, positions, targets and the LoRA mask: untouched
    assert torch.equal(idx, idx0) and tgt == tgt0 and lens == len0 and model._img_pos == plain._img_pos
    assert torch.equal(ctx.mask, c0.mask)
    opens, closes = segments(model, idx)
    assert len(opens) == len(closes) == len(images) + 1 and [i for i, _ in opens] == [0] * len(images) + [2]
    delim = torch.zeros(idx.shape, dtype=torch.bool)
    for spans, vec in ((opens, b.open), (closes, b.close)):
        for i, s in spans:
            assert torch.equal(x[i, s:s + vec.shape[0]], vec.to(x.dtype))   # the same vectors at every segment
            delim[i, s:s + vec.shape[0]] = True
    # a segment is opener, image embeddings, closer; the delimiters are text positions (no LoRA, no state vectors)
    for (i, s), (i2, e), (start, k) in zip(opens, closes, [p for row in model._img_pos for p in row]):
        assert i == i2 and s + N_OPEN == start and start + k == e
    assert not ctx.mask[..., 0][delim].any() and not any(v[delim].any() for v in ctx.inject.values())
    assert int(delim.sum()) == (len(images) + 1) * (N_OPEN + N_CLOSE) and not delim[1].any()
    # Everything else is what it is without them, except what the second look reads after the moved opener (the
    # next test): its embeddings and state-channel vectors, the last k2 positions of every segment.
    second = torch.zeros_like(delim)
    for (i, start, k), e in zip([(i, s, k) for i, row in enumerate(model._img_pos) for s, k in row], embeds):
        second[i, start + k - e.k2:start + k] = True
    rest = ~delim & ~second
    assert torch.equal(x[rest], x0[rest]) and not torch.equal(x[second], x0[second])
    assert all(torch.equal(ctx.inject[k][rest], c0.inject[k][rest]) for k in c0.inject)
    # the gradient of a vector is the sum over the segments
    w = torch.randn(x.shape, generator=torch.Generator().manual_seed(7))
    (x * w).sum().backward()
    for spans, vec in ((opens, b.open), (closes, b.close)):
        want = sum(w[i, s:s + vec.shape[0]] for i, s in spans)
        torch.testing.assert_close(vec.grad, want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('blind', [False, True])
def test_second_look_pass_has_the_opening_vectors(rwkv, tok, blind):
    plain, model = make_model(rwkv, tok), make_model(rwkv, tok, boundary=True, moved=True)
    b = model.reader.boundary
    grids = model.tower([0, 1])
    q_ids = model._question_ids(['' if blind else 'How many?', '' if blind else 'A longer question here?'])
    with torch.no_grad():
        first = [torch.randn(k, C) for k in (12, 9)]
        (x0, img0, m0), (x, img, m) = plain.second_look_inputs(q_ids, first), model.second_look_inputs(q_ids, first)
        assert torch.equal(img, img0) and torch.equal(m, m0)
        opener = torch.zeros_like(img)
        for i, q in enumerate(q_ids):
            assert torch.equal(x[i, len(q):len(q) + N_OPEN], b.open.to(x.dtype))
            assert torch.equal(x[i, len(q) + N_OPEN:len(q) + N_OPEN + first[i].shape[0]], first[i])
            opener[i, len(q):len(q) + N_OPEN] = True
        assert torch.equal(x[~opener], x0[~opener]) and not torch.equal(x[opener], x0[opener])
        # so the second look reads the image after the opener the answer pass has
        args = (['How many?', 'Read it.'], grids, [16, 9])
        e0, _ = plain.read_images(*args, blind=[blind, blind])
        e, _ = model.read_images(*args, blind=[blind, blind])
    for a, c in zip(e0, e):
        k1 = a.shape[0] - a.k2
        assert a.k2 == c.k2 == 6 and torch.equal(a[:k1], c[:k1]) and not torch.allclose(a[k1:], c[k1:], atol=1e-6)


# ---------------------------------------------------------------------------------------------- training
def test_vectors_train_and_the_rwkv_does_not(rwkv, tok):
    model = make_model(rwkv, tok, boundary=True)
    b = model.reader.boundary
    frozen = {n: p.detach().clone() for n, p in model.rwkv.named_parameters()}
    before = [p.detach().clone() for p in b.parameters()]
    args = SimpleNamespace(lr=1e-2, wd=0.05, lora_lr_mult=1.0, prefix_lr_mult=1.0, boundary_lr_mult=2.0)
    opt, params = make_optimizer(model, args, fused=False)
    # the trainer's groups: the vectors are a group of their own, without weight decay, outside the clipped params
    assert len(opt.param_groups) == 5 and [len(g['params']) for g in opt.param_groups[2:]] == [14, 1, 2]
    last = opt.param_groups[-1]
    assert last['params'][0] is b.open and last['params'][1] is b.close
    assert (last['weight_decay'], last['lr_mult']) == (0.0, 2.0)
    assert not any(p is b.open or p is b.close for p in params)
    loss, _ = model.loss(BATCH, grad_ckpt=False)
    loss.backward()
    for p in b.parameters():   # every single vector is reached
        assert p.grad is not None and bool((p.grad.abs().sum(-1) > 0).all())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.reader.parameters())
    assert all(not p.requires_grad and p.grad is None for p in model.rwkv.parameters())
    opt.step()
    for p, old in zip(b.parameters(), before):
        assert bool(((p.detach() - old).abs().sum(-1) > 0).all())
    assert all(torch.equal(p, frozen[n]) for n, p in model.rwkv.named_parameters())
    for vec, e in zip(b.parameters(), delimiter_embeddings(model)):   # the table still holds the tokens' embeddings
        assert not torch.equal(vec, e)
    # a row without an image has no delimiter: its inputs are the token embeddings, nothing of the reader
    x, ctx, _, _, idx = model.assemble(model.loss_items([BATCH[-1]]), [], None)
    assert ctx is None and not x.requires_grad and torch.equal(x, model.embed(idx))


def test_load_reader_takes_the_vectors_of_a_checkpoint(rwkv, tok):
    trained = make_model(rwkv, tok, boundary=True, moved=True)
    ck = {'reader': trained.reader.state_dict(), 'step': 1}
    fresh = make_model(rwkv, tok)
    load_reader(fresh, ck)
    assert fresh.recipe.boundary is True and same(dict(fresh.reader.state_dict()), dict(ck['reader']))
    with torch.no_grad():
        a, _ = trained.loss(BATCH, grad_ckpt=False)
        b, _ = fresh.loss(BATCH, grad_ckpt=False)
        c, _ = make_model(rwkv, tok).loss(BATCH, grad_ckpt=False)
    assert torch.equal(a, b) and not torch.equal(a, c)   # moved vectors are another model
    # a checkpoint without them leaves a model without them, and a model that has them keeps its own
    plain = make_model(rwkv, tok)
    load_reader(plain, {'reader': make_model(rwkv, tok).reader.state_dict()})
    assert plain.reader.boundary is None and plain.recipe.boundary is False
    kept = make_model(rwkv, tok, boundary=True)
    load_reader(kept, {'reader': make_model(rwkv, tok).reader.state_dict()})
    assert all(torch.equal(v, e) for v, e in zip(kept.reader.boundary.parameters(), delimiter_embeddings(kept)))


# ---------------------------------------------------------------------------------------------- the trainer's main()
def micro_batches(step):
    """A step of the tiny trainer: one image, image first, several images, a multi-turn row, a text-only row."""
    return [[{'question': f'How many? {step}', 'image': 0, 'answer': str(3 + step), 'K': 16},
             {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first',
              'turns': [('And the colour?', 'red')]}],
            [{'question': 'Text only', 'image': None, 'answer': 'yes'},
             {'question': f'Which one? {step}', 'images': [1, 0], 'answer': 'left', 'K': [9, 16]}]]


@pytest.fixture
def trainer(tiny_trainer, monkeypatch):   # noqa: F811
    monkeypatch.setattr(tiny, 'micro_batches', micro_batches)
    return tiny_trainer


def log_of(out):
    with open(out / 'log.jsonl') as f:
        return {r['step']: r for r in map(json.loads, f)}


def groups(ck):
    return [(len(g['params']), g.get('lr_mult')) for g in ck['opt']['param_groups'][2:]]


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_saves_the_vectors_and_resumes_bit_identically(trainer, tmp_path, capsys):
    on = ('--boundary', '--boundary-lr-mult', '3')
    model, _ = trainer(tmp_path / 'whole', '--steps', '3', *on)
    whole = load(tmp_path / 'whole' / 'last.pt')
    assert 'learned image boundary: 4 + 3 vectors' in capsys.readouterr().out
    emb_open, emb_close = delimiter_embeddings(model)
    for sd in (whole['reader'], whole['reader_ema']):
        assert (sd['boundary.open'].shape, sd['boundary.close'].shape) == ((N_OPEN, C), (N_CLOSE, C))
        assert not torch.equal(sd['boundary.open'], emb_open) and not torch.equal(sd['boundary.close'], emb_close)
    assert not torch.equal(whole['reader']['boundary.open'], whole['reader_ema']['boundary.open'])   # averaged too
    assert whole['recipe'] == dict(ReaderRecipe(two_look_k=6).to_dict(), boundary=True)
    assert whole['args']['boundary'] is True and whole['args']['boundary_lr_mult'] == 3.0
    assert groups(whole) == [(14, 1.0), (1, 1.0), (2, 3.0)]   # LoRA, prefix, boundary
    assert whole['opt']['param_groups'][-1]['weight_decay'] == 0.0
    assert load(tmp_path / 'whole' / 'reader-step3.pt')['recipe']['boundary'] is True
    assert same(dict(model.rwkv.state_dict()), dict(tiny_rwkv().state_dict()))   # the RWKV is what it was

    # stopped at step 2 and resumed, without repeating the option (and with another multiplier: the checkpoint's stays,
    # as the LoRA's and the prefix's do, since the optimizer state holds it)
    trainer(tmp_path / 'parts', '--steps', '3', '--stop-at', '2', *on)
    first = load(tmp_path / 'parts' / 'last.pt')
    assert first['step'] == 2 and 'boundary.open' in first['reader']
    capsys.readouterr()
    model, _ = trainer(tmp_path / 'parts', '--steps', '3', '--resume', '--boundary-lr-mult', '7')
    out = capsys.readouterr().out
    assert 'resumed from step 2' in out and 'note: checkpoint recipe' not in out
    parts = load(tmp_path / 'parts' / 'last.pt')
    assert parts['step'] == 3 and model.recipe.boundary is True and parts['args']['boundary'] is False
    assert all(same(parts[k], whole[k]) for k in ('reader', 'reader_ema', 'opt', 'recipe'))
    assert log_of(tmp_path / 'parts')[3]['loss'] == log_of(tmp_path / 'whole')[3]['loss']


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_checkpoint_without_the_vectors_resumes_with_the_option(trainer, tmp_path, capsys):
    trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '2')
    base = load(tmp_path / 'a' / 'last.pt')
    assert not any(k.startswith('boundary') for k in base['reader']) and list(base['recipe']) == RECIPE_KEYS
    assert not any(k.startswith('boundary') for k in base['reader_ema']) and groups(base) == [(14, 1.0), (1, 1.0)]
    shutil.copytree(tmp_path / 'a', tmp_path / 'b')
    shutil.copytree(tmp_path / 'a', tmp_path / 'c')

    # enabling them without training: the checkpoint gains the delimiter embeddings and nothing else changes
    model, _ = trainer(tmp_path / 'c', '--steps', '2', '--resume', '--boundary')
    c = load(tmp_path / 'c' / 'last.pt')
    for name in ('reader', 'reader_ema'):
        assert all(torch.equal(c[name][k], e) for k, e in zip(KEYS, delimiter_embeddings(model)))
        assert all(torch.equal(c[name][k], v) for k, v in base[name].items())
    assert c['step'] == 2 and c['recipe'] == dict(base['recipe'], boundary=True)
    assert groups(c) == [(14, 1.0), (1, 1.0), (2, 1.0)]
    assert same(c['opt']['state'], base['opt']['state'])   # the new group has no optimizer state yet

    # one more step, without the option (a) and with it (b): the same loss and gradient norm, the same step of every
    # other tensor (the inputs at the first step with the vectors are the ones without them)
    trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '3', '--resume')
    capsys.readouterr()
    trainer(tmp_path / 'b', '--steps', '4', '--stop-at', '3', '--resume', '--boundary', '--boundary-lr-mult', '4')
    out = capsys.readouterr().out
    assert 'learned image boundary: 4 + 3 vectors' in out and 'resumed from step 2' in out
    a, b = load(tmp_path / 'a' / 'last.pt'), load(tmp_path / 'b' / 'last.pt')
    la, lb = log_of(tmp_path / 'a')[3], log_of(tmp_path / 'b')[3]
    assert (la['loss'], la['gn'], la['lr']) == (lb['loss'], lb['gn'], lb['lr'])
    for name in ('reader', 'reader_ema'):
        assert set(b[name]) - set(a[name]) == set(KEYS)
        assert all(torch.equal(a[name][k], b[name][k]) for k in a[name])
    assert groups(b) == [(14, 1.0), (1, 1.0), (2, 4.0)]
    assert b['recipe']['boundary'] is True and 'boundary' not in a['recipe']
    for k, e in zip(KEYS, delimiter_embeddings(model)):
        assert bool(((b['reader'][k] - e).abs().sum(-1) > 0).all())   # every vector moved in that one step
    # and it goes on from there, with or without the option
    trainer(tmp_path / 'b', '--steps', '4', '--resume')
    assert load(tmp_path / 'b' / 'last.pt')['step'] == 4


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_optimizer_groups_keep_their_order_when_others_come_later(trainer, tmp_path):
    """A checkpoint's optimizer state is matched to the groups by position, and a resumed run builds the groups its
    checkpoint has in the order LoRA, prefix, boundary. A LoRA and a prefix enabled after the boundary vectors (and,
    before 12-21, a prefix and a LoRA enabled in one resume) used to be appended behind the existing groups: the next
    resume then loaded each group's state into another group."""
    none = ('--lora-rank', '0', '--prefix', '0')
    trainer(tmp_path / 'r', '--steps', '4', '--stop-at', '1', *none, '--boundary', '--boundary-lr-mult', '3')
    assert groups(load(tmp_path / 'r' / 'last.pt')) == [(2, 3.0)]
    trainer(tmp_path / 'r', '--steps', '4', '--stop-at', '2', '--resume', '--lora-lr-mult', '2',
            '--prefix-lr-mult', '5')
    ck = load(tmp_path / 'r' / 'last.pt')
    assert groups(ck) == [(14, 2.0), (1, 5.0), (2, 3.0)] and ck['step'] == 2
    model, _ = trainer(tmp_path / 'r', '--steps', '4', '--stop-at', '3', '--resume', '--prefix', '5')   # it grows
    ck = load(tmp_path / 'r' / 'last.pt')
    assert groups(ck) == [(14, 2.0), (1, 5.0), (2, 3.0)] and ck['reader']['prefix'].shape[0] == 5 and ck['step'] == 3
    # the state of every group belongs to its own parameters (Adam moments have their parameter's shape)
    shapes = [p.shape for g in (list(model.reader.lora.parameters()), [model.reader.prefix],
                                list(model.reader.boundary.parameters())) for p in g]
    n = sum(len(g['params']) for g in ck['opt']['param_groups']) - len(shapes)
    assert [ck['opt']['state'][n + i]['exp_avg'].shape for i in range(len(shapes))] == shapes

    # order_groups itself: any order of the optional groups comes out as LoRA, prefix, boundary; the first two stay
    reader = model.reader
    opt = torch.optim.AdamW([{'params': [reader.layer_mix]}, {'params': [reader.out[1].bias]}])
    for params in (list(reader.boundary.parameters()), [reader.prefix], list(reader.lora.parameters())):
        opt.add_param_group({'params': params})
    train.order_groups(opt, reader)
    heads = [g['params'][0] for g in opt.param_groups]
    assert [id(p) for p in heads] == [id(p) for p in (reader.layer_mix, reader.out[1].bias, reader.lora.A_r,
                                                      reader.prefix, reader.boundary.open)]


# ---------------------------------------------------------------------------------------------- export
@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_export_carries_the_vectors(trainer, tmp_path, monkeypatch):
    rwkv_path = str(tmp_path / 'rwkv.pth')
    torch.save(tiny_rwkv().state_dict(), rwkv_path)
    qwen = tiny_qwen_dir(tmp_path / 'qwen')
    trainer(tmp_path / 'on', '--steps', '2', '--boundary')
    trainer(tmp_path / 'off', '--steps', '2')
    ck = load(tmp_path / 'on' / 'last.pt')
    for ema in (True, False):
        out = str(tmp_path / f'model-{ema}')
        cfg = export.export(str(tmp_path / 'on' / 'last.pt'), rwkv_path, qwen, out, ema=ema, link=True,
                            state_layers=(1, 2))
        assert cfg['reader_config']['boundary'] == [N_OPEN, N_CLOSE] and cfg['recipe']['boundary'] is True
        _, reader, recipe, _, _ = export.load_reader_parts(out)
        want = ck['reader_ema' if ema else 'reader']
        assert recipe.boundary is True and same(dict(reader.state_dict()), {k: v.float() for k, v in want.items()})
        assert not any(p.requires_grad for p in reader.parameters())
    # without them the directory says nothing about them
    off = str(tmp_path / 'model-off')
    cfg = export.export(str(tmp_path / 'off' / 'last.pt'), rwkv_path, qwen, off, link=True, state_layers=(1, 2))
    assert 'boundary' not in cfg['reader_config'] and list(cfg['recipe']) == RECIPE_KEYS
    assert 'boundary' not in (tmp_path / 'model-off' / 'config.json').read_text()
    _, reader, recipe, _, _ = export.load_reader_parts(off)
    assert reader.boundary is None and recipe.boundary is False

    # a recipe that contradicts the weights (hand-edited, or a recipe override that drops the field) is refused
    for path, flag in ((out, False), (off, True)):
        config = json.loads(open(path + '/config.json').read())
        config['recipe']['boundary'] = flag
        open(path + '/config.json', 'w').write(json.dumps(config))
        with pytest.raises(ValueError, match='image boundary vectors'):
            export.load_reader_parts(path)
        config['recipe']['boundary'] = not flag
        open(path + '/config.json', 'w').write(json.dumps(config))

    # the loaded directory is the checkpoint's model: the same loss as the raw weights loaded into a trainer model
    monkeypatch.setattr('rwkvtune.vision.reader.tower.Tower',
                        lambda path, **k: SimpleNamespace(to=lambda d: FakeTower()))
    monkeypatch.setattr(train, 'load_frozen_rwkv', lambda path, device, dtype: tiny_rwkv())
    served = export.load_model(out, device='cpu', dtype=torch.float32)
    # the reference reader has the attention heads an exported reader is built with (the default)
    ref = VisionReaderRWKV(tiny_rwkv(), FakeTower(), train.official_tokenizer(),
                           Reader(L, C, 32, d=64, n_refine=2, state_layers=(1, 2)), ReaderRecipe(two_look_k=6))
    load_reader(ref, ck, ema=False)
    batch = [s for mb in micro_batches(9) for s in mb]
    with torch.no_grad():
        a, _ = served.loss(batch, grad_ckpt=False)
        b, _ = ref.eval().loss(batch, grad_ckpt=False)
    assert served.recipe.boundary is True and ref.recipe.boundary is True and torch.equal(a, b)


# ---------------------------------------------------------------------------------------------- several GPUs
@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_data_parallel_and_pipeline_train_the_vectors_bit_identically(tmp_path):
    """One process, two data-parallel processes and a two-stage pipeline, each with --boundary: the same gradient of
    the vectors at every step, the same weights and optimizer state. (Processes over local TCP: skipped where that is
    not permitted.)"""
    from test_vision_reader_dp import STEPS, assert_equal, train_argv
    from test_vision_reader_pp import _train_pp
    from training_processes import launch_all

    on = ('--boundary', '--boundary-lr-mult', '2')
    run = lambda name, world, *extra: (_train_pp, world, train_argv(tmp_path / name, 2, *on, *extra), 2,   # noqa: E731
                                       str(tmp_path / name), False)
    launch_all(run('one', 1), run('dp', 2), run('pp', 2, '--pp', '2', '--pp-split', '1,2'))
    one = load(tmp_path / 'one.rank0.pt')
    assert len(one['grads']) == STEPS
    for g in one['grads']:   # the last two tensors of the optimizer are the vectors
        assert g[-2].shape == (N_OPEN, C) and g[-1].shape == (N_CLOSE, C)
        assert all(bool(t.abs().sum() > 0) for t in g[-2:])
    for name, ranks in (('dp', (0, 1)), ('pp', (0,))):
        for r in ranks:
            got = load(tmp_path / f'{name}.rank{r}.pt')
            assert_equal(got['grads'], one['grads'])
            assert_equal(got['reader'], one['reader'])
            assert_equal(got['opt'], one['opt'])
        a, b = load(tmp_path / 'one' / 'last.pt'), load(tmp_path / name / 'last.pt')
        for k in ('reader', 'reader_ema', 'opt', 'recipe'):
            assert_equal(b[k], a[k])
        assert b['recipe']['boundary'] is True and 'boundary.open' in b['reader_ema']
