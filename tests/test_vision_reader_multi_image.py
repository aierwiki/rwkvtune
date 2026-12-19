"""Several images in one user message (rwkvtune.vision.reader), on the tiny random RWKV-7 of test_vision_reader.

The sequence is the one rwkvserve's ReaderRunner.render serves (the token-level cross-check against the server is in
rwkvserve/tests/test_vision_reader_multi_image.py): one "\\n<image>" ... "</image>" segment per image, the prefix
once, the LoRA on each image's first look, state-channel vectors at every image position. Each image is read on its
own with the sample's question; a one-image list is an ordinary one-image sample; the training K rule (multi_k).
"""
import io
import json
import random

import pytest
import torch
from PIL import Image

from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV, multi_k, pick_k, sample_images
from rwkvtune.vision.reader.data import SampleFormat, prefetcher
from rwkvtune.vision.reader.model import LARGEST_IMAGE_FEATURES, MULTI_K_MIN, split_k
from rwkvtune.vision.reader.modules import Reader, grid_for

from test_vision_reader import C, L, ComputeTower, tiny_rwkv
from rwkvtune.vision.reader.train import official_tokenizer


@pytest.fixture(scope='module')
def rwkv():
    return tiny_rwkv()


@pytest.fixture(scope='module')
def tok():
    return official_tokenizer()


def first_look(K, grid):
    gh, gw = grid_for(K, grid.shape[0], grid.shape[1])   # the reader pools to about K cells, aspect kept
    return gh * gw


def make_model(rwkv, tok, two_look=6):
    torch.manual_seed(0)
    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    model = VisionReaderRWKV(rwkv, ComputeTower(), tok, reader,
                             ReaderRecipe(two_look_k=two_look, k_small=16, k_large=16))
    model.enable_prefix(3)
    model.enable_lora(4)
    with torch.no_grad():
        for p in model.reader.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return model


@pytest.mark.parametrize('fmt', [None, 'image_first', 'plain'])
def test_multi_image_layout(rwkv, tok, fmt):
    model = make_model(rwkv, tok)
    q = 'Which screenshot shows an error?'
    grids = model.tower([0, 1, 2])
    with torch.no_grad():
        embeds, state = model.read_samples([{'question': q, 'images': [0, 1, 2], 'fmt': fmt, 'K': [16, 9, 12]}],
                                           grids)
    ks = [e.shape[0] for e in embeds]
    k2 = [e.k2 for e in embeds]
    assert k2 == [6, 6, 6] and ks == [first_look(K, g) + 6 for K, g in zip([16, 9, 12], grids)]
    item = {'question': q, 'has_image': True, 'n_images': 3, 'fmt': fmt, 'target': tok.encode('>')}
    x, ctx, tgt, lens, idx = model.assemble([item], embeds, state, pad=False)
    pre, op, post = model.prompt_parts(q, True, fmt)
    close = model.ids_close
    want = [0] * 3 + pre
    segs = []
    for m, k in enumerate(ks):
        want += (close if m else []) + op
        segs.append((len(want), k))
        want += [0] * k
    want += post + tok.encode('>')
    assert idx[0].tolist() == want and lens == [len(want)]
    assert model._img_pos == [segs]
    # the text around the images: "User: q" (or "User:") ... "</image>\n<image>" ... "\nq" (qiq / image first)
    text = tok.decode([t for t in want if t])
    sep = '</image>\n<image>'
    if fmt == 'image_first':
        assert text == 'User:\n<image>' + sep * 2 + '</image>\n' + q + '\n\nAssistant: <think></think>'
    elif fmt == 'plain':
        assert text == 'User: ' + q + '\n<image>' + sep * 2 + '</image>\n\nAssistant: <think></think>'
    else:
        assert text == 'User: ' + q + '\n<image>' + sep * 2 + '</image>\n' + q + '\n\nAssistant: <think></think>'
    # prefix once, embeddings at each segment, LoRA on each first look only, state vectors at every image position
    torch.testing.assert_close(x[0, :3], model.reader.prefix.to(x.dtype), rtol=0, atol=0)
    mask = ctx.mask[0, :, 0]
    image_pos = torch.zeros_like(mask)
    for (s, k), e, kk in zip(segs, embeds, k2):
        assert torch.equal(x[0, s:s + k], e.to(x.dtype))
        assert mask[s:s + k - kk].all() and not mask[s + k - kk:s + k].any()
        image_pos[s:s + k] = True
    assert not mask[~image_pos].any()
    for layer, vecs in zip(model.reader.state_layers, state):
        add = ctx.inject[layer][0]
        assert not add[~image_pos].any()
        for (s, k), v in zip(segs, vecs):
            assert torch.equal(add[s:s + k], v.to(add.dtype))


def test_each_image_is_read_alone_with_the_question(rwkv, tok):
    """Reading three images in one sample = reading each image alone (same question, same format)."""
    model = make_model(rwkv, tok)
    q = 'What changed?'
    grids = model.tower([0, 1, 2])
    with torch.no_grad():
        together, st = model.read_samples([{'question': q, 'images': [0, 1, 2], 'K': [16, 9, 12]}], grids)
        for i, K in enumerate([16, 9, 12]):
            alone, st1 = model.read_images([q], [grids[i]], [K])
            torch.testing.assert_close(together[i], alone[0], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(st[0][i], st1[0][0], rtol=1e-5, atol=1e-5)
        blind, _ = model.read_samples([{'question': q, 'images': [0, 1], 'fmt': 'image_first', 'K': [16, 9]}],
                                      grids[:2])
        empty, _ = model.read_images(['', ''], grids[:2], [16, 9])
    torch.testing.assert_close(blind[1], empty[1], rtol=1e-5, atol=1e-5)
    assert not torch.allclose(blind[0], together[0], atol=1e-4)


def test_one_image_list_is_a_one_image_sample(rwkv, tok):
    model = make_model(rwkv, tok)
    a = [{'question': 'How many?', 'image': 0, 'answer': '3', 'K': 16, 'turns': [('And?', 'red')]}]
    b = [{'question': 'How many?', 'images': [0], 'answer': '3', 'K': 16, 'turns': [('And?', 'red')]}]
    assert sample_images(b[0]) == [0] and sample_images({'image': None}) == []
    with torch.no_grad():
        la, _ = model.loss(a, grad_ckpt=False)
        lb, _ = model.loss(b, grad_ckpt=False)
    assert torch.equal(la, lb)


def test_multi_image_loss_reaches_every_reader_tensor(rwkv, tok):
    model = make_model(rwkv, tok)
    batch = [{'question': 'Which screenshot shows an error? Answer with its number.', 'images': [0, 1, 2],
              'answer': '2', 'K': [16, 9, 12]},
             {'question': 'What changed between the first and the second screenshot?', 'images': [1, 2],
              'answer': 'Line 3: x = 1 became x = 2.', 'fmt': 'image_first',
              'turns': [('And in which file?', 'main.py')]},                    # K drawn by multi_k
             {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9},
             {'question': 'Text only', 'image': None, 'answer': 'yes'}]
    random.seed(0)
    loss, info = model.loss(batch, grad_ckpt=False, len_power=0.75)
    loss.backward()
    assert torch.isfinite(loss) and info['tokens'] > 0
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.reader.parameters())
    # every image matters: changing the third image of the first sample changes its loss
    with torch.no_grad():
        swap = [dict(batch[0], images=[0, 1, 0])]
        l1, _ = model.loss([batch[0]], grad_ckpt=False)
        l2, _ = model.loss(swap, grad_ckpt=False)
    assert abs(l1.item() - l2.item()) > 1e-6


def test_multi_image_generation_matches_rerunning_the_prefix(rwkv, tok):
    model = make_model(rwkv, tok)
    batch = [{'question': 'Which one shows a terminal?', 'images': [0, 2, 1]}, {'question': 'Plain', 'image': None},
             {'question': 'Compare them', 'images': [1, 0], 'fmt': 'image_first'}, {'question': 'One', 'image': 2}]
    with torch.no_grad():
        fast = model.generate(batch, max_new=8)
        samples = [b for b in batch if sample_images(b)]
        grids = model.tower([im for b in samples for im in sample_images(b)])
        embeds, state = model.read_samples(samples, grids, train=False)
        assert [e.shape[0] for e in embeds] == [first_look(16, g) + 6 for g in grids]   # recipe K, K2 per image
        slow, j = [], 0
        for b in batch:
            n = len(sample_images(b))
            out = []
            for _ in range(8):
                item = {'question': b['question'], 'has_image': n > 0, 'n_images': n, 'fmt': b.get('fmt'),
                        'target': tok.encode('>') + out}
                x, ctx, _, lens, _ = model.assemble([item], embeds[j:j + n], [layer[j:j + n] for layer in state]
                                                    if n else None)
                h = model.run_rwkv(x, ctx, dtype=torch.bfloat16)
                t = int(model.logits(h[0, lens[0] - 1]).argmax())
                if t == 0:
                    break
                out.append(t)
                if tok.decodeBytes(out).endswith(b'\n\n'):
                    break
            j += n
            slow.append(tok.decode(out).split('\n\n')[0].strip())
    assert fast == slow


def test_training_k_rule():
    rng = random.Random(0)
    for n_img in (2, 3, 4):
        for feats in ([300] * n_img, [682] * n_img, [1764] * n_img, [40, 900, 1764, 120][:n_img]):
            for dense in (False, True):
                for _ in range(50):
                    ks = multi_k(feats, rng, dense=dense)
                    assert len(ks) == n_img
                    assert all(min(MULTI_K_MIN, f) <= k <= f for k, f in zip(ks, feats))
                    # the first-look total stays in the single-image range (the floor of 64 per image aside)
                    assert sum(ks) <= max(LARGEST_IMAGE_FEATURES, MULTI_K_MIN * n_img)
    assert split_k(576, [1764, 1764]) == [288, 288]
    assert split_k(64, [500, 500, 500, 30]) == [64, 64, 64, 30]
    assert multi_k([700, 700], random.Random(1), dense=True) == split_k(
        pick_k(1400, random.Random(1), dense=True), [700, 700])


def png(w, h, seed):
    g = torch.Generator().manual_seed(seed)
    px = torch.randint(0, 256, (h, w, 3), generator=g, dtype=torch.uint8)
    buf = io.BytesIO()
    Image.frombytes('RGB', (w, h), bytes(px.flatten().tolist())).save(buf, 'PNG')
    return buf.getvalue()


class PrepTower:
    """prepare() like the Qwen processor: one grid_thw row per image (merge 2, one merged cell per 32 px)."""
    merge, out_dim = 2, 32

    def prepare(self, images):
        thw = torch.tensor([[1, 2 * max(1, im.height // 32), 2 * max(1, im.width // 32)] for im in images])
        return {'pixel_values': torch.zeros(len(images), 1), 'image_grid_thw': thw}


def test_rows_with_several_images_through_the_data_path():
    rows = [{'image': None, 'images': [png(320, 256, 1), png(640, 480, 2), png(96, 64, 3)], 'question': 'Q one?',
             'answer': '2', 'kind': 'short', 'turns': json.dumps([['Why?', 'Because.']])},
            {'image': png(160, 128, 4), 'question': 'Q two?', 'answer': 'x', 'kind': 'short', 'turns': ''},
            {'image': None, 'images': [png(64, 64, 5)], 'question': 'Q three?', 'answer': 'y', 'kind': 'short'}]
    fmt = SampleFormat(blind_frac=0.0)
    items = [fmt(r) for r in rows]
    assert len(items[0]['images']) == 3 and 'image' not in items[0] and items[0]['turns'] == [('Why?', 'Because.')]
    assert items[1]['image'].size == (160, 128) and 'images' not in items[1]
    assert items[2]['image'].size == (64, 64) and 'images' not in items[2]   # a one-image list
    assert fmt({'image': None, 'images': [b'not an image', png(8, 8, 1)], 'question': 'q', 'answer': 'a'}) is None
    random.seed(0)
    feed = prefetcher(iter(rows * 50), PrepTower(), fmt, token_budget=4000, workers=1, pool=6, extra_k=144)
    got = []
    while len(got) < 6:
        mb, batch, prepared = next(feed)
        assert prepared['image_grid_thw'].shape[0] == sum(len(sample_images(b)) for b in batch)
        got += mb
    multi = next(x for x in got if 'images' in x)
    feats = [(h // 2) * (w // 2) for _, h, w in PrepTower().prepare(multi['images'])['image_grid_thw'].tolist()]
    assert isinstance(multi['K'], list) and len(multi['K']) == 3
    assert all(min(MULTI_K_MIN, f) <= k <= f for k, f in zip(multi['K'], feats))
    assert multi['est'] >= sum(multi['K']) + 3 * 144
