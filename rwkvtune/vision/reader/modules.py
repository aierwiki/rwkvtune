"""Question-first image reader for a frozen RWKV-7.

Body (RWKV-size independent, 1024 in / 1024 out):
  locality-preserving base: adaptive-avg-pool the tower's feature grid to K cells (aspect kept),
  two ResNet bottlenecks (C-Abstractor style);
  5 refinement layers: self-attention over [image tokens + question tokens], cross-attention to the
  full-resolution features, FFN; each sublayer gated by tanh(g).
Interfaces (RWKV-size specific):
  in: learned softmax mix over all RWKV layer outputs of the question, MLP d_rwkv -> 4096 -> 1024;
  out: MLP 1024 -> 4096 -> d_rwkv, the RWKV input embeddings of the image;
  state channel: per selected layer a zero-initialised Linear 1024 -> d_rwkv, added to the residual stream at
  image positions (``ImageContext.inject``);
  prefix: optional learned input vectors placed before the question of image samples;
  boundary: optional ``ImageBoundary``, learned input vectors at the positions of every image segment's delimiters;
  lora: optional ``ImageLoRA``, low-rank additions to the frozen RWKV used at image positions only.
Nothing here changes an RWKV parameter, and text-only inputs never touch any of it.
"""
import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rwkvtune.utils.transfer import upload

K_CHOICES = (64, 144, 256, 576)


def grid_for(K, h, w):
    """K cells shaped like the h x w feature grid, never finer than the grid itself."""
    gh = max(1, min(h, round(math.sqrt(K * h / w))))
    gw = max(1, min(w, round(K / gh)))
    return gh, gw


def look_tokens(K, h, w):
    """Embeddings a read of K tokens of an h x w grid yields (``Reader.forward``): the grid_for cells, about K but
    often not exactly (K 144 of a 13 x 16 grid: 11 x 13 = 143). Count image positions with this, never with K."""
    gh, gw = grid_for(K, h, w)
    return gh * gw


def size_groups(lengths, overhead):
    """Which sequences to pad together: the split of range(len(lengths)) into groups with the fewest places in total,
    a sequence taking as many as the longest of its group and every group ``overhead`` more. Indices ascend in a group."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__)   # stable; the best groups are runs of this order
    best = [(0, 0)]   # best[j]: the places of the first j sequences, where the last of their groups starts
    for j in range(1, len(order) + 1):
        best.append(min((best[i][0] + (j - i) * lengths[order[j - 1]] + overhead, i) for i in range(j)))
    groups, j = [], len(order)
    while j:
        i = best[j][1]
        groups.append(sorted(order[i:j]))
        j = i
    return groups


def strip_order(gh, gw, W, device=None):
    """Reading order of a gh x gw token grid in vertical strips of W columns: strips left to right, in a strip the rows
    top to bottom, in a row left to right; the last strip has the columns that are left. Returns the row-major indices
    in that order [gh * gw], or None where it is the row-major order itself (W 0 = off, or one strip: W >= gw).
    W = 1 reads column by column."""
    if W < 0:
        raise ValueError(f'a strip of {W} columns')
    if not W or W >= gw:
        return None
    cells = torch.arange(gh * gw, device=device).view(gh, gw)
    return torch.cat([cells[:, c:c + W].reshape(-1) for c in range(0, gw, W)])


@functools.lru_cache(maxsize=1024)
def _axis_code(n, q, device):
    """[n, 2 q]: sines, then cosines, of q frequencies at the n normalised cell centres of one axis of a grid. Kept: every
    image needs four of them, from a few dozen lengths (n up to a side of the tower's grid)."""
    with torch.inference_mode(False):   # a later call may train
        at = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
        freq = torch.exp(torch.arange(q, device=device, dtype=torch.float32) * (-math.log(1000.0) / q)) * math.pi * 64
        at = at[:, None] * freq
        code = torch.cat([torch.sin(at), torch.cos(at)], -1)
    if code.is_cuda:
        torch.cuda.current_stream().synchronize()   # the next user may be on another stream
    return code


def sincos_2d(sizes, dim, device):
    """Fixed 2D position code on normalised cell centres, so pooled and full grids align: the cells of all grids of the
    given (height, width), row by row, one grid after the other [sum of height * width, dim]."""
    sides, start, end = sorted({n for size in sizes for n in size}), {}, 0
    for n in sides:
        start[n], end = end, end + n
    codes = torch.cat([_axis_code(n, dim // 4, device) for n in sides])
    y = torch.cat([torch.arange(start[h], start[h] + h).repeat_interleave(w) for h, w in sizes])
    x = torch.cat([torch.arange(start[w], start[w] + w).repeat(h) for h, w in sizes])
    at = upload(torch.stack([y, x]), device)
    return torch.cat([codes.index_select(0, at[0]), codes.index_select(0, at[1])], -1)


class MLP(nn.Sequential):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__(nn.LayerNorm(d_in), nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


class Bottleneck(nn.Module):
    def __init__(self, d, mid=256):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.c1 = nn.Conv2d(d, mid, 1)
        self.c2 = nn.Conv2d(mid, mid, 3, padding=1)
        self.c3 = nn.Conv2d(mid, d, 1)

    def forward(self, x, at, shape):
        """x [T, d]: the cells of all images, one after the other. The 1 x 1 convolutions are matrix products over them.
        Only c2 looks at a cell's neighbours: for it every image lies on a sheet of its own, zero around it as in the
        convolution's padding. shape: (images, H, W) of these sheets, at [T]: the cells' places on them. (A
        convolution's launch costs the host several times a matrix product's, and one per image added up.)"""
        y = F.gelu(F.linear(self.norm(x), self.c1.weight.flatten(1), self.c1.bias))
        sheets = y.new_zeros(math.prod(shape), y.shape[-1]).index_copy_(0, at, y)
        y = self.c2(sheets.view(*shape, -1).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        y = F.gelu(y.reshape(-1, y.shape[-1]).index_select(0, at))
        return x + F.linear(y, self.c3.weight.flatten(1), self.c3.bias)


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x, ctx, ctx_mask):
        """x [B, Lq, d], ctx [B, Lk, d], ctx_mask [B, Lk] True = attend."""
        B, Lq, d = x.shape
        q = self.q(x).view(B, Lq, self.h, -1).transpose(1, 2)
        k, v = self.kv(ctx).view(B, ctx.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask[:, None, None, :])
        return self.o(y.transpose(1, 2).reshape(B, Lq, d))


class RefineLayer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.nq, self.n2, self.nf, self.n3 = (nn.LayerNorm(d) for _ in range(5))
        self.self_attn = Attention(d, heads)
        self.cross_attn = Attention(d, heads)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        # Small nonzero start: with exactly zero, the sublayers get no gradient and the gate's
        # gradient comes from random outputs, so both stay stuck (seen in run r1 at step 200).
        self.gates = nn.Parameter(torch.full((3,), math.atanh(0.1)))

    def forward(self, x, x_mask, q, q_mask, f, f_mask):
        g = torch.tanh(self.gates)
        h = self.n1(x)
        x = x + g[0] * self.self_attn(h, torch.cat([h, self.nq(q)], 1), torch.cat([x_mask, q_mask], 1))
        x = x + g[1] * self.cross_attn(self.n2(x), self.nf(f), f_mask)
        x = x + g[2] * self.ffn(self.n3(x))
        return x


class Reader(nn.Module):
    group_overhead = 2048   # the refinement layers launched once more cost about this many padded image tokens

    def __init__(self, rwkv_layers=24, d_rwkv=2048, d_vis=1024, d=1024, n_refine=5, heads=16,
                 state_layers=(2, 5, 8, 11, 14, 17, 20, 23)):
        super().__init__()
        self.d = d
        self.layer_mix = nn.Parameter(torch.zeros(rwkv_layers))
        self.q_in = MLP(d_rwkv, 4096, d)
        self.vis_in = nn.Sequential(nn.LayerNorm(d_vis), nn.Linear(d_vis, d))
        self.base = nn.Sequential(Bottleneck(d), Bottleneck(d))
        self.refine = nn.ModuleList(RefineLayer(d, heads) for _ in range(n_refine))
        self.out = MLP(d, 4096, d_rwkv)
        self.state_layers = tuple(state_layers)
        self.state_heads = nn.ModuleList(nn.Linear(d, d_rwkv) for _ in self.state_layers)
        for m in self.state_heads:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.lora = None  # optional image-position LoRA for the frozen RWKV (ImageLoRA)
        # Optional adapter of the second look's positions (2026-12-22), an ImageLoRA of its own. The second look is read
        # after the whole image: with the original weights there (recipe.lora_skip_second) nothing trainable runs once
        # all of the image has been seen. Image positions only, like the first look's.
        self.look2_lora = None
        # Optional learned prefix (2026-12-14, approved by the user): P trainable input vectors placed before the
        # question whenever an image is present. Inputs only, like the image embeddings: no RWKV parameter
        # changes, and nothing is added without an image.
        self.prefix = None
        self.boundary = None  # optional learned image boundary vectors (ImageBoundary)
        self.places = None    # optional: where the answers stand (PlaceHead), for training, to recall or to mark those cells
        self.marks = None     # optional: what a cell that is likely the answer's place carries into the answer pass

    def enable_prefix(self, init):
        self.prefix = nn.Parameter(init.detach().clone().float().to(self.layer_mix.device))

    def enable_boundary(self, open_init, close_init):
        self.boundary = ImageBoundary(open_init, close_init).to(self.layer_mix.device)
        return self.boundary

    def enable_lora(self, n_layer, n_embd, ffn_dim, rank):
        self.lora = ImageLoRA(n_layer, n_embd, ffn_dim, rank).to(self.layer_mix.device)
        return self.lora

    def enable_look2_lora(self, n_layer, n_embd, ffn_dim, rank):
        self.look2_lora = ImageLoRA(n_layer, n_embd, ffn_dim, rank).to(self.layer_mix.device)
        return self.look2_lora

    def enable_places(self, blocks, d_rwkv, rank=384):
        self.places = PlaceHead(blocks, d_rwkv, rank).to(self.layer_mix.device)
        return self.places

    def enable_marks(self, d_rwkv):
        """The vectors a marked cell carries (``VisionReaderRWKV.mark_cells``): one added to its embedding, one to its vector
        of every state-channel layer. From zero: marks change nothing at first."""
        self.marks = nn.Parameter(torch.zeros(1 + len(self.state_layers), d_rwkv, device=self.layer_mix.device))
        return self.marks

    def question(self, hidden, mask):
        """hidden: list of L tensors [B, Tq, d_rwkv] (RWKV layer outputs); mask [B, Tq]."""
        w = torch.softmax(self.layer_mix, 0)
        mixed = mix_sum(w, hidden) if any(x.requires_grad for x in hidden) else _MixSum.apply(w, *hidden)
        return self.q_in(mixed), mask

    def forward(self, grids, Ks, q, q_mask):
        """grids: list of [h, w, d_vis] tower features (one per sample); Ks: target K per sample;
        q [B, Tq, d] question vectors. Returns (embeds list of [K_i, d_rwkv],
        state list (per state layer) of lists [K_i, d_rwkv])."""
        # All images at once, their cells in a row: what is done per image is launched per image, forward and backward.
        # Images of like sizes are padded together: next to one of 1764 tokens, ten of 170 would hold ten times theirs.
        dev = q.device
        full = [tuple(g.shape[:2]) for g in grids]
        size = [grid_for(K, h, w) for K, (h, w) in zip(Ks, full)]   # look_tokens(K, h, w) cells
        groups = size_groups([h * w for h, w in size], self.group_overhead)
        order = [i for group in groups for i in group]
        if len(groups) > 1:
            grids, full, size = ([s[i] for i in order] for s in (grids, full, size))
            at = upload(torch.tensor(order), dev)
            q, q_mask = q.index_select(0, at), q_mask.index_select(0, at)
        n_full, n = ([h * w for h, w in s] for s in (full, size))
        f = self.vis_in(torch.cat([g.flatten(0, 1).to(dev) for g in grids]).float())
        x = torch.cat([t if a == b else
                       F.adaptive_avg_pool2d(t.view(*a, -1).permute(2, 0, 1)[None], b)[0].flatten(1).t()
                       for t, a, b in zip(f.split(n_full), full, size)])
        H, W = (max(side) for side in zip(*size))
        cells = torch.cat([(torch.arange(i * H, i * H + h)[:, None] * W + torch.arange(w)).flatten()
                           for i, (h, w) in enumerate(size)])
        cells = upload(cells, dev)
        for block in self.base:
            x = block(x, cells, (len(size), H, W))
        x, f = x + sincos_2d(size, self.d, dev), f + sincos_2d(full, self.d, dev)
        sizes = [len(group) for group in groups]
        n, n_full = _runs(n, sizes), _runs(n_full, sizes)
        out = [self._refine(*part) for part in zip(x.split([sum(k) for k in n]), n, q.split(sizes), q_mask.split(sizes),
                                                   f.split([sum(k) for k in n_full]), n_full)]
        place = {i: j for j, i in enumerate(order)}
        out = [[t for part in parts for t in part] for parts in zip(*out)]   # per output, the images in this order
        embeds, *state = ([t[place[i]] for i in range(len(order))] for t in out)
        return embeds, state

    def _refine(self, x, n, q, q_mask, f, n_full):
        """The refinement layers and the output heads on images padded together: x and f hold their n[i] and n_full[i]
        cells in a row. Per output (the embeddings, then the state channel's layers) the list of the images' rows."""
        x, x_mask, at = _pad(x, n)
        f, f_mask, _ = _pad(f, n_full)
        for layer in self.refine:
            x = layer(x, x_mask, q, q_mask, f, f_mask)
        # One gather for all images: a slice per image has a backward that fills and adds a tensor of the whole batch.
        return [t.reshape(-1, t.shape[-1]).index_select(0, at).split(n)
                for t in (self.out(x), *(head(x) for head in self.state_heads))]


def _runs(items, sizes):
    """The list in consecutive pieces of the given sizes."""
    items = iter(items)
    return [[next(items) for _ in range(k)] for k in sizes]


def mix_sum(w, hidden, acc=0):
    """acc + sum_i w_i * LN(hidden_i), added left to right: the reader's question interface (``Reader.question``,
    acc 0; the ops of the former ``sum(...)`` over a generator, which also started from 0). With pipeline parallel
    each stage continues the running sum over its own layers (``pipeline.py``), so the result is bit-identical."""
    for wi, x in zip(w, hidden):
        acc = acc + wi * F.layer_norm(x.float(), x.shape[-1:])
    return acc


def mix_grads(g, hidden):
    """Gradient of ``mix_sum`` with respect to w (one entry per hidden), given g, the gradient of its result: the
    ``(g * LN(hidden_i)).sum()`` autograd computes for each term (MulBackward, then the sum to the 0-dim w_i).
    Pipeline stages compute it for the layers they hold."""
    return torch.stack([(g * F.layer_norm(x.float(), x.shape[-1:])).sum() for x in hidden])


class _MixSum(torch.autograd.Function):
    """``mix_sum`` of hidden states without gradients (the frozen RWKV's), ``mix_grads`` its backward. What waits for the
    backward are the hidden states as they came (bf16), not a normalised fp32 copy of each: with a second look, whose
    question is the whole first look, these copies were a tenth of a micro-batch's memory."""

    @staticmethod
    def forward(ctx, w, *hidden):
        ctx.save_for_backward(*hidden)
        return mix_sum(w, hidden)

    @staticmethod
    def backward(ctx, g):
        return mix_grads(g, ctx.saved_tensors), *(None for _ in ctx.saved_tensors)


def _pad(x, n):
    """Sequences of n[i] rows that follow each other in x, as one [B, L, d] tensor with zeros to the right, the mask
    [B, L] of the places they take and these places in order (rows of [B * L, d]). One copy for all: assigning them one
    by one has a backward that copies the gradient of the whole tensor for each."""
    B, L, d = len(n), max(n), x.shape[-1]
    at = torch.cat([torch.arange(i * L, i * L + k) for i, k in enumerate(n)])
    mask = torch.zeros(B * L, dtype=torch.bool)
    mask[at] = True
    at, mask = upload(at, x.device), upload(mask.view(B, L), x.device)
    return x.new_zeros(B * L, d).index_copy_(0, at, x).view(B, L, d), mask, at


def box_cells(boxes, gh, gw):
    """The share of gh x gw cells, row by row, in boxes [x0, y0, x1, y1] (shares of the picture's width and height): every
    box has the same weight, spread over the cells it touches by how much of it they hold. They sum to 1 (all zero: no
    box has an area inside the picture)."""
    out = torch.zeros(gh, gw)
    y, x = torch.arange(gh + 1) / gh, torch.arange(gw + 1) / gw
    for x0, y0, x1, y1 in boxes:
        h = (y[1:].clamp(max=y1) - y[:-1].clamp(min=y0)).clamp(min=0)
        w = (x[1:].clamp(max=x1) - x[:-1].clamp(min=x0)).clamp(min=0)
        c = h[:, None] * w
        if c.sum() > 0:
            out += c / c.sum()
    return (out / out.sum().clamp(min=1e-9)).flatten()


class PlaceHead(nn.Module):
    """Which cells of a picture show what the question asks for, read off the RWKV's own states there.

    With the question first, the RWKV passes over the picture's cells knowing what it looks for, and halfway up its blocks
    the state at a cell says whether this is a place the answer comes from: in a reader trained on answers alone a linear map
    finds it for half of the questions, and what it finds is wrong where the answer is. The answer's few tokens teach that
    search only indirectly; where the place is known (``data.Places``) the loss on these scores
    (``VisionReaderRWKV.place_loss``) trains it directly: the gradient reaches what writes those states, the reader and the
    image-position LoRA. At inference the head runs only where the recipe recalls the best cells (``ReaderRecipe.recall``)
    or marks them (``ReaderRecipe.mark_places``), on the states of the second look's pass, which is there anyway.

    blocks: after which of the RWKV's blocks (1: the first). Per block the score of a cell is its layer-normalised state,
    whitened, times a trained vector. The whitening (the strongest ``rank`` directions of such states, all with the same
    spread) is ``fit`` once: a few channels of a block's output are a hundred times as large as the others, and a plain
    linear map would see little else."""

    def __init__(self, blocks, d, rank=384):
        super().__init__()
        self.at, rank = tuple(sorted(int(b) for b in blocks)), min(rank, d)
        self.register_buffer('blocks', torch.tensor(self.at))
        self.register_buffer('mean', torch.zeros(len(self.at), d))
        self.register_buffer('white', torch.zeros(len(self.at), d, rank))
        self.w = nn.Parameter(torch.zeros(len(self.at), rank))   # zero: every cell alike, no gradient to the states yet

    @property
    def fitted(self):
        return bool(self.white.any())

    @torch.no_grad()
    def fit(self, j, x):
        """The whitening of the j-th block's states from a sample of them, x [n, d]."""
        x = F.layer_norm(x.float(), x.shape[-1:])
        mean = x.mean(0)
        e, v = torch.linalg.eigh((x - mean).T @ (x - mean) / len(x))
        e, v = e.flip(0)[:self.w.shape[1]].clamp(min=0), v.flip(1)[:, :self.w.shape[1]]
        self.mean[j].copy_(mean)
        self.white[j].copy_(v / (e + 0.01 * e.mean()).sqrt())

    def forward(self, j, x):
        """The scores [n] of the states x [n, d] after the j-th of the blocks."""
        with torch.autocast(x.device.type, enabled=False):   # the small directions are lost in half precision
            return (F.layer_norm(x.float(), x.shape[-1:]) - self.mean[j]) @ (self.white[j] @ self.w[j])


class ImageBoundary(nn.Module):
    """Learned image boundary vectors (2026-12-21): the inputs at the positions of an image segment's delimiters.
    `open` [n_open, C] stands where the embeddings of the opening delimiter's tokens ("\\n<image>") stood, `close`
    [n_close, C] where those of the closing one ("</image>") stood: one vector per delimiter token, so no position
    moves, and the same vectors for every image segment. What other models get from trained vision_start /
    vision_end tokens; here the vocabulary is frozen, so the vectors live with the reader. They start as the
    delimiter tokens' own embeddings (``VisionReaderRWKV.enable_boundary``): enabling them changes no input at first.
    Inputs only, like the prefix: no RWKV parameter changes; the positions stay text positions (the original weights,
    no image-position LoRA, no state-channel vectors); and without an image there is no delimiter."""

    def __init__(self, open_init, close_init):
        super().__init__()
        self.open = nn.Parameter(open_init.detach().clone().float())
        self.close = nn.Parameter(close_init.detach().clone().float())


class ImageLoRA(torch.nn.Module):
    """Low-rank additions to the frozen RWKV-7 matrices, used ONLY at image-token positions
    (user decision 2026-12-11: text positions must always run the original weights; text-only input
    never touches this module). Per layer: receptance, key, value, output (time mix), key and value
    (channel mix), plus per-channel offsets for the decay and in-context-rate of image tokens.
    B matrices and offsets start at zero, so enabling it does not change any output at first."""

    def __init__(self, n_layer, n_embd, ffn_dim, rank=32):
        super().__init__()
        self.rank = rank
        dims = {'r': (n_embd, n_embd), 'k': (n_embd, n_embd), 'v': (n_embd, n_embd), 'o': (n_embd, n_embd),
                'fk': (n_embd, ffn_dim), 'fv': (ffn_dim, n_embd)}
        for name, (d_in, d_out) in dims.items():
            a = torch.empty(n_layer, rank, d_in)
            torch.nn.init.normal_(a, std=d_in ** -0.5)
            self.register_parameter('A_' + name, torch.nn.Parameter(a))
            self.register_parameter('B_' + name, torch.nn.Parameter(torch.zeros(n_layer, d_out, rank)))
        self.w0 = torch.nn.Parameter(torch.zeros(n_layer, n_embd))
        self.a0 = torch.nn.Parameter(torch.zeros(n_layer, n_embd))
        self.scale = 1.0  # < 1 shrinks every change toward the frozen weights (evaluation experiments)

    def delta(self, name, i, x):
        a, b = getattr(self, 'A_' + name)[i], getattr(self, 'B_' + name)[i]
        y = F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))
        return y if self.scale == 1 else y * self.scale
