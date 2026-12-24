"""Question-first vision reader (rwkvtune.vision.reader) on a tiny random RWKV-7, CPU fp32.

Image context acts at image positions only; stateful prefill equals GPT mode; split prefill equals one pass;
stateful generation equals re-running the prefix; the loss reaches every reader tensor; checkpoints round-trip.
"""
import math
import random
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from rwkvtune.data.tokenizers.rwkv_tokenizer import TRIE_TOKENIZER
from rwkvtune.models.auto_model import AutoModel
from rwkvtune.models.configuration import RWKVConfig
from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.models.rwkv7.model import RWKV7Model
from rwkvtune.utils import overlap
from rwkvtune.utils.overlap import BackwardThread
from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV
from rwkvtune.vision.reader.data import REREAD, pool_order
from rwkvtune.vision.reader.export import build_reader, reader_config
from rwkvtune.vision.reader.modules import Bottleneck, ImageLoRA, Reader, _MixSum, grid_for, mix_sum, size_groups
from rwkvtune.vision.reader.train import accumulate, grow_lora, lr_at, official_tokenizer

L, C, FFN = 3, 128, 256


def tiny_rwkv(seed=0):
    torch.manual_seed(seed)
    src = RWKV7Model(RWKVConfig(n_layer=L, n_embd=C, vocab_size=65536, head_size_a=64, dim_att_lora=32,
                                dim_gate_lora=32, dim_mv_lora=32, dim_ffn=FFN))
    with torch.no_grad():
        for n, p in src.named_parameters():
            if n.endswith(('ln0.weight', 'ln1.weight', 'ln2.weight', 'ln_out.weight', 'ln_x.weight')):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif p.ndim >= 2:
                p.normal_(std=1.0 if n == 'emb.weight' else 0.3 / p.shape[-1] ** 0.5)
            else:
                p.add_(0.1 * torch.randn_like(p))
    sd = src.state_dict()
    model = RWKV7Model(AutoModel.config_from_state_dict(sd))
    model.load_state_dict(sd, strict=True)
    return model.eval().requires_grad_(False)


def random_lora(rank=4):
    lora = ImageLoRA(L, C, FFN, rank)
    with torch.no_grad():
        for n, p in lora.named_parameters():
            if n.startswith('B_') or n in ('w0', 'a0'):
                p.normal_(std=0.05)
    return lora


class FakeTower:
    out_dim, merge = 32, 2

    def __init__(self):
        g = torch.Generator().manual_seed(1)
        self.grids = {0: torch.randn(6, 8, 32, generator=g), 1: torch.randn(5, 5, 32, generator=g)}
        self.grids[2] = self.grids[1].clone()   # image 1 once more, something else in two cells (tests of --image-changes)
        self.grids[2][1:3, 4] = torch.randn(2, 32, generator=g)

    def __call__(self, images, prepared=None):
        return [self.grids[i] for i in images]


@pytest.fixture(scope='module')
def rwkv():
    return tiny_rwkv()


@pytest.fixture(scope='module')
def tok():
    return official_tokenizer()


def context(B=2, T=18, lo=4, hi=11, seed=3):
    torch.manual_seed(seed)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, lo:hi] = True
    inject = {1: torch.zeros(B, T, C)}
    inject[1][:, lo:hi] = torch.randn(B, hi - lo, C)
    return mask, inject, lo, hi


def test_config_from_official_state_dict(rwkv):
    assert (rwkv.config.n_layer, rwkv.config.n_embd, rwkv.config.dim_ffn) == (L, C, FFN)


def test_partial_state_dict_keeps_the_first_layer_norm():
    """RWKV7Model.load_state_dict decided skip_ln0 (pre-normalised embedding) from every dict it loaded: a partial
    dict without blocks.0.ln0 (one layer's weights, an adapter's saved modules) switched the first LayerNorm off and
    changed every output. Only a dict carrying the embedding decides it now (rwkvserve's copy had the same bug)."""
    x = torch.randn(1, 7, C)
    for drop_ln0 in (False, True):   # a checkpoint with blocks.0.ln0, and one with a pre-normalised embedding
        model = tiny_rwkv()
        sd = model.state_dict()
        if drop_ln0:
            sd = {k: v for k, v in sd.items() if not k.startswith('blocks.0.ln0.')}
            model = RWKV7Model(AutoModel.config_from_state_dict(sd)).eval()
            model.load_state_dict(sd)
        assert model.blocks[0].skip_ln0 is drop_ln0
        with torch.no_grad():
            before = model.forward_from_embeddings(x, return_hidden=True)
            partial = {k: v.clone() for k, v in sd.items() if k.startswith('blocks.1.')}   # no emb, no ln0
            model.load_state_dict(partial, strict=False)
            after = model.forward_from_embeddings(x, return_hidden=True)
        assert model.blocks[0].skip_ln0 is drop_ln0 and model._emb_preprocessed is drop_ln0
        assert torch.equal(after, before)


def test_image_context_touches_image_positions_only(rwkv):
    mask, inject, lo, hi = context()
    x = torch.randn(2, 18, C)
    lora = random_lora()
    with torch.no_grad():
        base = rwkv.forward_from_embeddings(x, return_hidden=True)
        empty = rwkv.forward_from_embeddings(x, img=ImageContext(mask=torch.zeros_like(mask), lora=lora),
                                             return_hidden=True)
        h = rwkv.forward_from_embeddings(x, img=ImageContext(mask=mask, lora=lora, inject=inject), return_hidden=True)
    assert torch.equal(empty, base)
    assert torch.equal(h[:, :lo], base[:, :lo])
    assert not torch.allclose(h[:, lo:], base[:, lo:])


def test_stateful_prefill_matches_gpt_mode_and_splits(rwkv):
    mask, inject, lo, hi = context()
    x = torch.randn(2, 18, C)
    lora = random_lora()
    with torch.no_grad():
        h = rwkv.forward_from_embeddings(x, img=ImageContext(mask=mask, lora=lora, inject=inject), return_hidden=True)
        gpt = rwkv.head(rwkv.ln_out(h))
        rnn, st = rwkv.forward_from_embeddings_with_state(x, img=ImageContext(mask=mask, lora=lora, inject=inject))
        cut = hi + 2
        ctx = ImageContext(mask=mask[:, :cut], lora=lora, inject={k: v[:, :cut] for k, v in inject.items()})
        _, s1 = rwkv.forward_from_embeddings_with_state(x[:, :cut], img=ctx)
        tail, s2 = rwkv.forward_from_embeddings_with_state(x[:, cut:], s1)
    torch.testing.assert_close(rnn, gpt, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(tail, gpt[:, cut:], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s2[-1]['att_kv'], st[-1]['att_kv'], atol=1e-4, rtol=1e-4)


def make_model(rwkv, tok):
    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    model = VisionReaderRWKV(rwkv, FakeTower(), tok, reader, ReaderRecipe(two_look_k=6, k_small=16, k_large=16))
    model.enable_prefix(3)
    model.enable_lora(4)
    with torch.no_grad():
        for p in model.reader.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return model


def test_loss_reaches_every_reader_tensor(rwkv, tok):
    model = make_model(rwkv, tok)
    batch = [{'question': 'How many?', 'image': 0, 'answer': '3', 'K': 16},
             {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first',
              'turns': [('And the colour?', 'red')]},
             {'question': 'Text only', 'image': None, 'answer': 'yes'}]
    loss, info = model.loss(batch, grad_ckpt=False, len_power=0.75)
    loss.backward()
    assert torch.isfinite(loss) and info['tokens'] > 0
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.reader.parameters())


def test_stateful_generation_matches_rerunning_the_prefix(rwkv, tok):
    model = make_model(rwkv, tok)
    batch = [{'question': 'How many?', 'image': 0, 'K': 16}, {'question': 'Plain text', 'image': None},
             {'question': 'Read it', 'image': 1, 'K': 9, 'fmt': 'image_first'}]
    with torch.no_grad():
        fast = model.generate(batch, max_new=8)
        grids = model.tower([b['image'] for b in batch if b['image'] is not None])
        embeds, state = model.read_images(['How many?', 'Read it'], grids, [16, 9], blind=[False, True])
        slow, j = [], 0
        for b in batch:
            has = b['image'] is not None
            out = []
            for _ in range(8):
                item = {'question': b['question'], 'has_image': has, 'fmt': b.get('fmt'),
                        'target': tok.encode('>') + out}
                x, ctx, _, lens, _ = model.assemble([item], [embeds[j]] if has else [],
                                                    [[layer[j]] for layer in state] if has else None)
                h = model.run_rwkv(x, ctx, dtype=torch.bfloat16)
                t = int(model.logits(h[0, lens[0] - 1]).argmax())
                if t == 0:
                    break
                out.append(t)
                if tok.decodeBytes(out).endswith(b'\n\n'):
                    break
            j += has
            slow.append(tok.decode(out).split('\n\n')[0].strip())
    assert fast == slow


def test_bottleneck_is_the_plain_convolution_on_each_image():
    """Its 1 x 1 convolutions are matrix products over the cells of all images, its 3 x 3 one runs on sheets with zeros
    around every image: the function and the gradients of the three convolutions on each image by itself."""
    torch.manual_seed(0)
    block, sizes = Bottleneck(12, mid=5).double(), [(3, 5), (4, 2), (1, 6), (4, 5)]
    images = [torch.randn(1, 12, h, w, dtype=torch.float64) for h, w in sizes]
    weight = [torch.randn(1, 12, h, w, dtype=torch.float64) for h, w in sizes]

    def plain(x):
        y = block.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        gelu = torch.nn.functional.gelu
        return x + block.c3(gelu(block.c2(gelu(block.c1(y)))))

    def cells(images):
        return torch.cat([x[0].flatten(1).t() for x in images])

    want = cells([plain(x) for x in images])
    (want * cells(weight)).sum().backward()
    grads = [p.grad.clone() for p in block.parameters()]
    block.zero_grad()
    at = torch.cat([(torch.arange(i * 4, i * 4 + h)[:, None] * 6 + torch.arange(w)).flatten() for i, (h, w) in enumerate(sizes)])
    got = block(cells(images), at, (4, 4, 6))
    (got * cells(weight)).sum().backward()
    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)
    for p, g in zip(block.parameters(), grads):
        torch.testing.assert_close(p.grad, g, rtol=1e-12, atol=1e-12)


def test_size_groups():
    """The cheapest split of all, every sequence once; one group more only where it saves more than its overhead."""
    lengths = [170, 1764, 169, 170, 1700, 170]
    assert size_groups(lengths, 100) == [[1, 4], [0, 2, 3, 5]]
    assert size_groups(lengths, 10 ** 6) == [[0, 1, 2, 3, 4, 5]]
    assert size_groups([5], 100) == [[0]]

    def splits(items):
        if not items:
            yield []
        for rest in splits(items[1:]) if items else ():
            yield [[items[0]], *rest]
            for i, group in enumerate(rest):
                yield [*rest[:i], [items[0], *group], *rest[i + 1:]]

    rng = random.Random(0)
    for _ in range(40):
        lengths, overhead = [rng.randint(1, 60) for _ in range(rng.randint(1, 6))], rng.choice([0, 7, 40])
        cost = lambda groups: sum(len(g) * max(lengths[i] for i in g) + overhead for g in groups)   # noqa: E731, B023
        groups = size_groups(lengths, overhead)
        assert sorted(i for g in groups for i in g) == list(range(len(lengths))) and all(g == sorted(g) for g in groups)
        assert cost(groups) == min(map(cost, splits(list(range(len(lengths))))))


@pytest.mark.parametrize('overhead, n_groups', [(0, 4), (80, 2), (10 ** 6, 1)])
def test_reader_reads_every_image_as_if_it_were_alone(overhead, n_groups):
    """Images of other shapes in the batch change nothing: pooling, position codes, the convolutions' borders, padding,
    which images are padded together."""
    torch.manual_seed(1)
    reader = Reader(rwkv_layers=2, d_rwkv=32, d_vis=16, d=32, n_refine=2, heads=2, state_layers=(1,))
    torch.nn.init.normal_(reader.state_heads[0].weight)
    reader.group_overhead = overhead
    sizes, Ks = [(13, 16), (4, 30), (22, 9), (1, 7)], [64, 1764, 100, 1764]   # 63, 120, 105 and 7 tokens
    assert len(size_groups([math.prod(grid_for(K, *s)) for K, s in zip(Ks, sizes)], overhead)) == n_groups
    grids, q = [torch.randn(h, w, 16) for h, w in sizes], torch.randn(4, 6, 32)
    mask = torch.arange(6)[None] < torch.tensor([6, 3, 1, 5])[:, None]
    out, state = reader(grids, Ks, q, mask)
    for i, (g, K) in enumerate(zip(grids, Ks)):
        one, one_state = reader([g], [K], q[i:i + 1], mask[i:i + 1])
        assert one[0].shape[0] == math.prod(grid_for(K, *g.shape[:2]))
        torch.testing.assert_close(out[i], one[0], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(state[0][i], one_state[0][0], rtol=1e-4, atol=1e-5)


def test_pool_order_puts_images_of_like_sizes_together():
    """Micro-batches are cut from the pool in this order: one image, one image read twice, several images; in each by
    length."""
    shapes = [{'image': 0}, {'images': [0, 1, 2]}, {'image': 0, 'fmt': REREAD}, {'images': [0]}]
    pool = sorted((dict(x, est=est) for est in (30, 10, 20) for x in shapes), key=pool_order)
    assert [(len(x.get('images', [0])), x.get('fmt')) for x in pool] == [(1, None)] * 6 + [(1, REREAD)] * 3 + [(3, None)] * 3
    assert [x['est'] for x in pool] == [10, 10, 20, 20, 30, 30] + [10, 20, 30] * 2


def test_question_mix_keeps_the_hidden_states_alone():
    """The layer mix of the question: autograd's value and gradient, and only the hidden states wait for the backward."""
    torch.manual_seed(0)
    hidden, kept = [torch.randn(2, 5, 16).bfloat16() for _ in range(6)], []
    w = torch.randn(6, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: kept.append(t) or t, lambda t: t):
        mixed = _MixSum.apply(w, *hidden)
    assert [t.data_ptr() for t in kept] == [t.data_ptr() for t in hidden]
    g = torch.randn_like(mixed)
    mixed.backward(g)
    grad, w.grad = w.grad, None
    reference = mix_sum(w, hidden)
    reference.backward(g)
    assert torch.equal(mixed, reference) and torch.equal(grad, w.grad)


def test_image_tokens_are_the_cells_the_reader_returns(rwkv, tok):
    """A look asked for K tokens returns its grid_for cells, about K: a 7 x 3 grid asked 16 / 6 (k_small, two_look_k)
    gives 6 x 3 = 18 / 4 x 2 = 8. ``image_tokens`` (what rwkvserve counts positions with) is that, ``e.k2`` is the
    8 second-look tokens read, and the training LoRA mask (lora_skip_second) covers exactly the 18 first-look tokens.
    Until 12-18 e.k2 was the asked 6 (the LoRA boundary moved by 2) and rwkvserve counted 16 + 6 positions."""
    model = make_model(rwkv, tok)
    model.tower.grids[2] = torch.randn(7, 3, 32, generator=torch.Generator().manual_seed(4))
    sample = {'question': 'How many?', 'image': 2, 'answer': '3'}
    grids = model.tower([2])
    with torch.no_grad():
        embeds, state = model.read_samples([sample], grids, train=False)
    (e,) = embeds
    assert model.image_tokens(7, 3) == (18, 8) and (e.shape[0], e.k2) == (26, 8)
    item = {'question': sample['question'], 'has_image': True, 'target': tok.encode('>')}
    _, ctx, _, _, _ = model.assemble([item], embeds, state, pad=False)
    ((s, k),) = model._img_pos[0]
    mask = ctx.mask[0, :, 0]
    assert k == 26 and mask[s:s + 18].all() and not mask[s + 18:s + 26].any() and int(mask.sum()) == 18


def test_reader_checkpoint_round_trip():
    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2))
    reader.enable_prefix(torch.randn(3, C))
    reader.enable_lora(L, C, FFN, 4)
    sd = reader.state_dict()
    cfg = reader_config(sd, L, C, 32)
    copy = build_reader(cfg, (1, 2))
    copy.load_state_dict(sd, strict=True)
    assert cfg['prefix'] == 3 and cfg['lora_rank'] == 4 and cfg['n_refine'] == 2


def test_lora_rank_growth_keeps_the_function():
    class Holder:
        pass
    m = Holder()
    m.reader = Reader(L, C, 32, d=64, n_refine=1, heads=4, state_layers=(1,))
    m.reader.enable_lora(L, C, FFN, 2)
    m.enable_lora = lambda r: m.reader.enable_lora(L, C, FFN, r)
    with torch.no_grad():
        for n, p in m.reader.lora.named_parameters():
            p.normal_(std=0.05)
    x = torch.randn(5, C)
    before = m.reader.lora.delta('r', 1, x)
    opt = torch.optim.AdamW([{'params': [torch.nn.Parameter(torch.zeros(1))]},
                             {'params': list(m.reader.lora.parameters())}])
    grow_lora(m, opt, 6)
    assert m.reader.lora.rank == 6
    torch.testing.assert_close(m.reader.lora.delta('r', 1, x), before)
    assert opt.param_groups[1]['params'][0] is m.reader.lora.A_r


def test_learning_rate_schedule():
    assert lr_at(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert lr_at(10, 100, 1.0, 10) == pytest.approx(1.0)
    assert lr_at(100, 100, 1.0, 10) == pytest.approx(0.1)


def test_profiler_labels_every_pass_without_changing_the_step(rwkv, tok, capsys):
    import math
    from types import SimpleNamespace

    from rwkvtune.vision.reader import profile

    model = make_model(rwkv, tok)
    tower = model.tower
    batch = [{'question': 'How many?', 'image': 0, 'answer': '3', 'K': 16},
             {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first'},
             {'question': 'Text only', 'image': None, 'answer': 'yes'}]
    reference, _ = model.loss(batch, grad_ckpt=False)
    timer = profile.PhaseTimer(sync=True, device_sync=lambda: None)
    with profile.instrument(model, timer):
        loss, _ = model.loss(batch, grad_ckpt=False)
    assert torch.equal(loss, reference)
    for label in ('tower', 'question pass: RWKV', 'question pass: reader interface', 'reader: first look',
                  'second look: RWKV', 'second look: reader interface', 'second look: reader', 'assemble',
                  'main RWKV forward', 'read_images: glue', 'second look: glue'):
        assert timer.calls[label] == 1, label
    assert model.tower is tower and not {'read_images', '_second_look', 'run_rwkv', 'assemble'} & set(model.__dict__)
    assert not {'question', 'forward'} & set(model.reader.__dict__)

    args = SimpleNamespace(batch=3, lr=1e-3, wd=0.05, lora_lr_mult=1.0, prefix_lr_mult=1.0, no_state=False,
                           grad_ckpt=False, len_power=0.5)
    opt, params = profile.make_optimizer(model, args, fused=False)
    assert len(opt.param_groups) == 4 and opt.param_groups[-1]['params'][0] is model.reader.prefix
    before = model.reader.out[1].weight.detach().clone()
    timer = profile.PhaseTimer(sync=True, device_sync=lambda: None)
    with profile.instrument(model, timer):
        stats = profile.timed_step(model, opt, params, iter([(batch, batch, None)]), args, timer)
    assert stats['samples'] == 3 and stats['micro_batches'] == 1 and math.isfinite(stats['loss'])
    assert not torch.equal(model.reader.out[1].weight, before)          # the optimizer stepped
    rows = profile.breakdown_table(timer, 1, stats['seconds'])
    labels = [row[0] for row in rows]
    assert {'data: prefetch wait', 'backward', 'optimizer: clip + step', 'main RWKV forward'} <= set(labels)
    assert sum(row[1] for row in rows) == pytest.approx(stats['seconds'] * 1e3, rel=0.02)
    profile.print_table(rows, stats['seconds'] * 1e3, stats['seconds'] * 1e3)
    assert 'second look' in capsys.readouterr().out


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA/ROCm GPU')
@pytest.mark.parametrize('look2', [False, True])
def test_a_micro_batch_never_waits_for_the_gpu(tok, look2):
    """Nothing in the loss and its backward asks the GPU for a value or copies from ordinary host memory; either makes the
    host wait for all the work queued before it. Until 2026-12-22 the token ids, positions and masks did, once per
    sample and more, and the GPU sat idle while the host launched the next pass."""
    torch.manual_seed(0)
    reader = Reader(L, C, 32, d=64, n_refine=2, heads=4, state_layers=(1, 2)).cuda()
    model = VisionReaderRWKV(tiny_rwkv().to('cuda', torch.bfloat16), FakeTower(), tok, reader,
                             ReaderRecipe(two_look_k=6, lora_skip_second=True))
    model.enable_lora(4)
    model.enable_prefix(3)
    model.enable_boundary()
    if look2:
        model.enable_look2_lora(4)
    reader.cuda()
    batch = [{'question': 'How many?', 'image': 0, 'answer': '3', 'K': 16, 'turns': [('And the colour?', 'red')]},
             {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first'},
             {'question': 'Text only', 'image': None, 'answer': 'yes'},
             {'question': 'Compare.', 'images': [1, 0], 'answer': 'the left one', 'K': [25, 16], 'fmt': 'reread'}]
    grids = [model.tower.grids[i].cuda() for i in (0, 1, 1, 0)]

    def step(mode):
        reader.zero_grad(set_to_none=True)
        torch.cuda.set_sync_debug_mode(mode)
        try:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = model.loss(batch, grids=grids, len_power=0.75, turn_power=0.5)
            loss.backward()
        finally:
            torch.cuda.set_sync_debug_mode('default')
        return loss.item(), {n: p.grad.clone() for n, p in reader.named_parameters()}

    first, grads = step('default')
    again, same = step('error')   # raises at the first wait
    assert first == again   # the gradients only nearly: the backward of memory-efficient attention is not deterministic
    assert all((grads[n] - same[n]).norm() <= 1e-2 * grads[n].norm() for n in grads)


# ---------------------------------------------------------------- the tower one micro-batch ahead (trainer speed-up)
class ComputeTower:
    """A tower that computes (so the side thread really runs it) and records which thread called it."""
    out_dim, merge = 32, 2

    def __init__(self):
        g = torch.Generator().manual_seed(2)
        self.inputs = {0: torch.randn(6, 8, 16, generator=g), 1: torch.randn(5, 5, 16, generator=g),
                       2: torch.randn(7, 4, 16, generator=g)}
        self.w = torch.randn(16, 32, generator=g) / 4
        self.threads = []

    def __call__(self, images, prepared=None):
        import threading
        self.threads.append(threading.current_thread().name)
        with torch.no_grad():
            return [torch.tanh(self.inputs[i] @ self.w) for i in images]


def micro_batches():
    """Three micro-batches of a step as the prefetcher yields them: (items, batch, prepared)."""
    mbs = [[{'question': 'How many?', 'image': 0, 'answer': '3', 'K': 16},
            {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first',
             'turns': [('And the colour?', 'red')]}],
           [{'question': 'Text only', 'image': None, 'answer': 'yes'},
            {'question': 'Where is it?', 'image': 2, 'answer': 'left'}],   # K drawn by the loss (main thread)
           [{'question': 'Describe.', 'image': 1, 'answer': 'a grid of dots', 'K': 25}]]
    return [(mb, mb, {'pixel_values': None}) for mb in mbs]


def old_accumulate(model, feed, args):
    """The trainer's micro-batch loop before the tower ran ahead (tower inside the loss call)."""
    total_t, got = None, 0
    while got < args.batch:
        items, batch, prepared = next(feed)
        w = len(batch) / args.batch
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, info = model.loss(batch, use_state=not args.no_state, grad_ckpt='auto' if args.grad_ckpt else False,
                                    prepared=prepared, len_power=args.len_power)
        (loss * w).backward()
        part = loss.detach().float() * w
        total_t = part if total_t is None else total_t + part
        got += len(items)
    return total_t


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_tower_ahead_keeps_the_step_bit_identical(rwkv, tok):
    import random
    from types import SimpleNamespace

    from rwkvtune.vision.reader.data import TowerAhead
    from rwkvtune.vision.reader.train import accumulate

    model = make_model(rwkv, tok)
    model.tower = ComputeTower()
    args = SimpleNamespace(batch=5, no_state=False, grad_ckpt=False, len_power=0.75)

    def step(run):
        model.reader.zero_grad(set_to_none=True)
        random.seed(7)
        total = run()
        return total, {n: p.grad.clone() for n, p in model.reader.named_parameters()}

    ref_total, ref_grads = step(lambda: old_accumulate(model, iter(micro_batches()), args))
    assert set(model.tower.threads) == {'MainThread'}
    model.tower.threads.clear()
    ahead = TowerAhead(iter(micro_batches()), model)
    total, grads = step(lambda: accumulate(model, ahead, args)[0])
    ahead.close()
    assert model.tower.threads == ['tower-ahead'] * 3
    assert torch.equal(total, ref_total)
    assert grads.keys() == ref_grads.keys() and all(torch.equal(grads[n], ref_grads[n]) for n in grads)
    assert all(g.abs().sum() > 0 for g in grads.values())

    # the loss with precomputed grids is the loss with the tower inside
    batch = micro_batches()[0][1]
    with torch.no_grad():
        a, _ = model.loss(batch, grad_ckpt=False)
        b, _ = model.loss(batch, grad_ckpt=False, grids=model.tower_grids(batch))
    assert torch.equal(a, b)


def test_tower_ahead_looks_one_micro_batch_ahead_and_ends_cleanly(rwkv, tok):
    import time

    from rwkvtune.vision.reader.data import TowerAhead, with_grids

    model = make_model(rwkv, tok)
    model.tower = ComputeTower()
    pulled = []

    def feed():
        for mb in micro_batches():
            pulled.append(mb)
            yield mb

    ahead = TowerAhead(feed(), model)
    first = next(ahead)
    assert len(first) == 4 and len(first[3]) == 2 and with_grids(first) == first
    deadline = time.time() + 10
    while len(pulled) < 2 and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    assert len(pulled) == 2   # micro-batch 1 is prepared while 0 trains, 2 is not started yet
    assert next(ahead)[3] is not None and next(ahead)[0] == micro_batches()[2][0]
    with pytest.raises(StopIteration):
        next(ahead)
    ahead.close()
    assert with_grids(micro_batches()[0])[3] is None

    def broken():
        yield micro_batches()[0]
        raise ValueError('decoder died')

    ahead = TowerAhead(broken(), model)
    next(ahead)
    with pytest.raises(ValueError, match='decoder died'):
        next(ahead)
    ahead.close()

    ahead = TowerAhead(iter(micro_batches()), model)   # closed early: the thread stops, the lookahead is dropped
    next(ahead)
    ahead.close()
    assert not ahead._thread.is_alive()
    with pytest.raises(StopIteration):
        next(ahead)


def test_grad_ckpt_tokens_auto_follows_gpu_memory():
    from rwkvtune.vision.reader.train import auto_grad_ckpt_tokens, resolve_grad_ckpt_tokens

    assert auto_grad_ckpt_tokens(95.59) == 13000                               # RTX PRO 6000 (96 GB)
    # smaller GPUs keep what fits by the measurement of 2026-12-24 (9000 as well before: a 24 GB card ran out of memory)
    assert [auto_grad_ckpt_tokens(g) for g in (12, 15.99, 23.99, 31.36, 39.6, 47.98)] == [0, 0, 1000, 2500, 4500, 6000]
    sizes = [64, 80, 96, 141, 192]
    values = [auto_grad_ckpt_tokens(g) for g in sizes]
    assert values == sorted(values) and all(v % 500 == 0 for v in values)
    # the rule's own bound: at most 75% of the card at <= 6.1 MiB per token above the measured 47.7 GiB at 9000
    for g, v in zip(sizes, values):
        assert v == 9000 or 47.7 + (v - 9000) * 47.7 / 8000 <= 0.75 * g
    assert resolve_grad_ckpt_tokens('12000') == (12000, 'set')
    if not torch.cuda.is_available():
        assert resolve_grad_ckpt_tokens('auto')[0] == 9000


def test_grad_ckpt_tokens_auto_leaves_other_processes_their_memory(monkeypatch):
    from rwkvtune.vision.reader.train import resolve_grad_ckpt_tokens
    free = [31.0]
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda dev: SimpleNamespace(total_memory=32 * 2**30))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda dev: (int(free[0] * 2**30), 32 * 2**30))
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda dev: 0)
    assert resolve_grad_ckpt_tokens('auto') == (2500, 'auto for a 32.0 GiB GPU')
    free[0] = 24.0                                     # a server of 7 GiB runs on it
    assert resolve_grad_ckpt_tokens('auto') == (1000, 'auto for a 32.0 GiB GPU with 24.0 GiB left by others')
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda dev: 7 * 2**30)   # no, this process's own
    assert resolve_grad_ckpt_tokens('auto') == (2500, 'auto for a 32.0 GiB GPU')
    assert resolve_grad_ckpt_tokens(1234) == (1234, 'set')


def test_trainer_defaults_for_memory():
    from rwkvtune.vision.reader.train import parse_args
    args = parse_args(['--data', 'x', '--out', 'y', '--rwkv', 'r', '--qwen', 'q'])
    assert args.grad_ckpt_tokens == 'auto' and args.no_tower_overlap is False


def test_profiler_timer_nests_per_thread(rwkv, tok):
    from types import SimpleNamespace

    from rwkvtune.vision.reader import profile
    from rwkvtune.vision.reader.data import TowerAhead

    model = make_model(rwkv, tok)
    model.tower = ComputeTower()
    args = SimpleNamespace(batch=5, lr=1e-3, wd=0.05, lora_lr_mult=1.0, prefix_lr_mult=1.0, no_state=False,
                           grad_ckpt=False, len_power=0.5)
    opt, params = profile.make_optimizer(model, args, fused=False)
    timer = profile.PhaseTimer(sync=False)
    with profile.instrument(model, timer):
        ahead = TowerAhead(iter(micro_batches()), model)
        stats = profile.timed_step(model, opt, params, ahead, args, timer)
        ahead.close()
    assert stats['samples'] == 5 and stats['micro_batches'] == 3 and stats['recomputed'] == 0
    assert model.tower.threads == ['tower-ahead'] * 3 and timer.stack == []


def first_cast(y):
    """The ToCopyBackward of the bf16 weight cast (autocast's) feeding a linear's output."""
    return next(f for f, _ in y.grad_fn.next_functions if f is not None and 'ToCopy' in type(f).__name__)


def test_tower_ahead_leaves_the_trainers_autocast_casts_alone():
    """Autocast caches bf16 weight casts in one map for the whole process and clears it whenever any thread leaves
    its outermost autocast region. TowerAhead's thread runs the tower in its own region (on a GPU), so each tower
    call cleared the trainer thread's casts in the middle of its micro-batch: the two looks then got separate casts
    of the reader's weights, their weight gradients were summed in fp32 instead of bf16, and the trainer's gradients
    depended on thread timing (2026-12-19). The thread now holds a nesting level for its life."""
    from rwkvtune.vision.reader.data import TowerAhead
    lin, x = torch.nn.Linear(8, 8), torch.randn(2, 8)

    class AutocastTower:   # what the thread does on a GPU (TowerAhead._context): the tower in its own region
        out_dim, merge = 4, 2

        def __call__(self, images, prepared=None):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                return [torch.randn(2, 2, 4)]

    class Model:
        device, tower = torch.device('cpu'), AutocastTower()

        def tower_grids(self, batch, prepared=None):
            return self.tower(batch, prepared)

    with torch.autocast('cpu', dtype=torch.bfloat16):
        first = first_cast(lin(x))
        assert first_cast(lin(x)) is first   # one cast per weight within a region
        ahead = TowerAhead(iter([(['a'], ['a'], None)]), Model())
        assert next(ahead)[3] is not None     # the tower ran, and left its region, in the tower thread
        assert first_cast(lin(x)) is first
        ahead.close()


@pytest.mark.filterwarnings('ignore:CUDA is not available')
@pytest.mark.parametrize('keep', [0, 10 ** 6])   # every block computed again in backward, none
def test_backward_during_the_next_forward_keeps_the_step_bit_identical(rwkv, tok, keep, monkeypatch):
    """--overlap-backward: a step's loss, counts and gradients are those of the plain loop."""
    model = make_model(rwkv, tok)
    model.tower, model.grad_ckpt_tokens = ComputeTower(), keep
    args = SimpleNamespace(batch=5, no_state=False, grad_ckpt=True, len_power=0.5)
    steps = []
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda: 10)
    for back in (None, BackwardThread(), BackwardThread(limit=5)):   # the last one: always above its limit
        model.reader.zero_grad(set_to_none=True)
        random.seed(7)
        out = [accumulate(model, iter(micro_batches()), args, back=back) for _ in range(2)]   # the gradients add up
        steps.append((out, {n: p.grad.clone() for n, p in model.reader.named_parameters()}))
    a, ga = steps[0]
    for b, gb in steps[1:]:
        assert [x[1:] for x in a] == [x[1:] for x in b] and all(torch.equal(x[0], y[0]) for x, y in zip(a, b))
        assert ga.keys() == gb.keys() and all(torch.equal(ga[n], gb[n]) for n in ga)
    assert all(g.abs().sum() > 0 for g in ga.values())


def test_the_forward_pass_waits_while_too_much_memory_is_in_use(monkeypatch):
    """BackwardThread(limit): between blocks and before the head, until the backward pass has freed enough or ended."""
    used, free, back = [0], threading.Event(), BackwardThread(limit=100)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda: used[0])

    class Node(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 1

        @staticmethod
        def backward(ctx, g):
            free.wait(5)
            used[0] = after[0]
            time.sleep(after[1])
            return g

    x = torch.ones(1, requires_grad=True)
    for after in ((50, 0.5), (200, 0)):   # it freed enough long before its end; it ended with as much in use
        used[0] = 200
        free.clear()
        back.run(Node.apply(x).sum())
        threading.Timer(0.2, free.set).start()
        t = time.perf_counter()
        overlap.pace()
        assert 0.15 < time.perf_counter() - t < 0.45
        used[0] = 200
        with torch.no_grad():             # nothing is kept: no wait
            overlap.pace()
        back.wait()
        overlap.pace()                    # no backward pass: no wait, whatever is in use
    assert 0.3 < back.paused < 0.9
    used[0] = 200
    plain = BackwardThread()              # no limit: never
    free.clear()
    plain.run(Node.apply(x).sum())
    overlap.pace()
    assert not free.is_set() and plain.paused == 0
    free.set()
    plain.wait()


def test_the_model_offers_a_pause_before_every_block_and_the_head(rwkv, monkeypatch):
    calls = []
    monkeypatch.setattr('rwkvtune.models.rwkv7.model.pace', lambda: calls.append(1))
    rwkv(torch.randint(1, 50, (2, 7)))
    assert len(calls) == len(rwkv.blocks) + 1


def test_a_failed_backward_is_raised_by_the_next_call():
    order = []

    class Node(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, name, wait):
            ctx.name, ctx.wait = name, wait
            return x * 1

        @staticmethod
        def backward(ctx, g):
            time.sleep(ctx.wait)
            order.append((ctx.name, threading.current_thread() is threading.main_thread()))
            if ctx.name == 'bad':
                raise ValueError('no gradient')
            return g, None, None

    x, back = torch.ones(1, requires_grad=True), BackwardThread()
    back.run(Node.apply(x, 'first', 0.2).sum())
    order.append('caller')   # goes on while the first one runs
    back.run(Node.apply(x, 'second', 0).sum())
    back.wait()
    assert order == ['caller', ('first', False), ('second', False)] and x.grad.item() == 2
    back.run(Node.apply(x, 'bad', 0).sum())
    with pytest.raises(ValueError, match='no gradient'):
        back.run(x.sum())
    back.run(x.sum())   # and it goes on working
    back.wait()
    assert x.grad.item() == 3
