"""Extra computation at image positions of a frozen RWKV-7 (question-first vision readers).

An ``ImageContext`` is passed along one forward pass. At text positions every value is computed exactly as
without it (the additions are computed for, and written to, image positions only), so a text-only input, or any text
token after an image, runs the original weights and gives bit-identical outputs.

What it can do at image positions:
- ``linear``: add a low-rank delta ``B(A x)`` to receptance / key / value / output (time mix) and key / value
  (channel mix);
- ``offset``: add per-channel offsets to the decay (``w0``) and in-context learning rate (``a0``) pre-activations;
- a second adapter (``lora2``) does the same two at its own positions (the reader's second look);
- ``entry``: add a vector to the residual stream at the entry of chosen layers (after ``ln0`` at layer 0);
- ``hidden``: keep every block's output (the reader reads the question through them).
"""
import copy

import torch
import torch.nn.functional as F

from rwkvtune.utils.transfer import upload
from .operators.plain import is_plain


class _RowsOffset(torch.autograd.Function):
    """``pre`` with the per-channel vector d added at the rows ``at`` of [B * T, C] (m: the same positions as a 0/1 mask in
    pre's dtype), i.e. ``pre.index_put(at, d.expand(n, -1), accumulate=True)`` without the index sort that call needs on
    a GPU. Same values: at those rows pre + d * 1 rounds once like pre + d; elsewhere pre + d * 0 = pre. The gradient of d
    sums the rows of ``at`` in their order, as the eager form does."""

    @staticmethod
    def forward(ctx, pre, d, m, at):
        ctx.save_for_backward(at)
        ctx.d_shape = d.shape
        return torch.addcmul(pre, d, m)

    @staticmethod
    def backward(ctx, g):
        (at,) = ctx.saved_tensors
        gd = g.reshape(-1, g.shape[-1]).index_select(0, at).sum_to_size(ctx.d_shape) if ctx.needs_input_grad[1] else None
        return (g if ctx.needs_input_grad[0] else None), gd, None, None


def _low_rank_grads(g, x, p, a, b, scale, need_x, need_a, need_b, out=None):
    """Gradients of ``B (A x) * scale`` for rows [n, C], p = A x: (x (written to ``out``), A, B)."""
    if scale != 1:
        g = g * scale
    gb = torch.mm(g.t(), p) if need_b else None
    if not (need_x or need_a):
        return None, None, gb
    gp = torch.mm(g, b)
    return (torch.mm(gp, a, out=out) if need_x else None), (torch.mm(gp.t(), x) if need_a else None), gb


class _AdaptedLinear(torch.autograd.Function):
    """A frozen linear map and low-rank additions at some rows of its input as one autograd node: ``W x``, plus
    ``B_j (A_j x) * scale_j`` at the rows ``rows[cuts[j]:cuts[j + 1]]`` of [B * T, C] for every adapter j (ab: A_0, B_0,
    A_1, B_1, ...; a row belongs to one adapter at most).

    The same products on the same operands as the composed form (``ImageContext.linear``), rounded at the same places
    and summed in autograd's order, so outputs and gradients are bit-identical. What goes away: a dozen autograd nodes
    per map, and per adapter an index sort for its gather's gradient and one for its scatter (the positions of a mask
    never repeat, ``index_put(accumulate=True)`` cannot know that) and a full-size zero tensor and sum. Only the
    adapters' rows of x are kept for backward.
    tap: x is returned too, for a consumer that comes later (its gradient is added first, as autograd would).
    act: the map's input is act(x) (``.forward(x)``, ``.backward(g, x)``), computed again in backward, not kept."""

    @staticmethod
    def forward(ctx, x, w, rows, cuts, scales, tap, act, *ab):
        ctx.set_materialize_grads(False)
        h = x
        if act is not None:
            x = act.forward(h)
        y = F.linear(x, w)
        ctx.cuts, ctx.scales, ctx.act, ctx.dtypes = cuts, scales, act, [t.dtype for t in ab]
        ab = [t.to(x.dtype) for t in ab]
        xs, ps = x.reshape(-1, x.shape[-1]).index_select(0, rows), []
        d = y.new_empty(rows.shape[0], y.shape[-1])
        for j, scale in enumerate(scales):
            part = slice(cuts[j], cuts[j + 1])
            ps.append(torch.mm(xs[part], ab[2 * j].t()))
            torch.mm(ps[j], ab[2 * j + 1].t(), out=d[part])
            if scale != 1:
                d[part] *= scale
        flat = y.view(-1, y.shape[-1])
        flat.index_copy_(0, rows, flat.index_select(0, rows).add_(d))
        ctx.save_for_backward(w, rows, *((None, h) if act is not None else (xs, None)), *ab, *ps)
        return (y, x) if tap else y

    @staticmethod
    def backward(ctx, g, g_tap=None):
        w, rows, xs, h, *rest = ctx.saved_tensors
        n, cuts, act, need, rest_none = len(ctx.scales), ctx.cuts, ctx.act, ctx.needs_input_grad, (None,) * 6
        if g is None:   # only the tapped x was used
            return (g_tap, *rest_none, *[None] * (2 * n))
        ab, ps, need_ab = rest[:2 * n], rest[2 * n:], need[7:]
        flat = g.reshape(-1, g.shape[-1])
        gs = flat.index_select(0, rows)
        if act is not None and any(need_ab[::2]):
            xs = act.forward(h.reshape(-1, h.shape[-1]).index_select(0, rows))
        gx = torch.mm(flat, w) if need[0] else None
        c = gx.new_empty(rows.shape[0], gx.shape[-1]) if need[0] else None
        out = []
        for j, scale in enumerate(ctx.scales):
            part = slice(cuts[j], cuts[j + 1])
            _, ga, gb = _low_rank_grads(gs[part], None if xs is None else xs[part], ps[j], ab[2 * j], ab[2 * j + 1], scale,
                                        need[0], need_ab[2 * j], need_ab[2 * j + 1], None if c is None else c[part])
            out += [ga, gb]
        out = [None if t is None else t.to(dt) for t, dt in zip(out, ctx.dtypes)]
        if need[0]:
            # Autograd adds the consumers of x last to first: the tap, the adapters, the frozen map.
            if g_tap is not None:
                tap = g_tap.reshape(gx.shape)
                gx.add_(tap.index_copy(0, rows, tap.index_select(0, rows).add_(c)))
            else:
                gx.index_copy_(0, rows, gx.index_select(0, rows).add_(c))
            gx = gx.view(*g.shape[:-1], -1)
            if act is not None:
                gx = act.backward(gx, h)
        return (gx, *rest_none, *out)


class _Layers:
    """An adapter's stacked parameters ([n_layer, ...] each) as one pass uses them: cast and split into layers once.

    ``A[i].to(dtype)`` per layer has the same values, but the backward of every such select fills a zero tensor of the
    whole stack and adds it up: n_layer times the adapter's size, for every layer. One ``unbind`` has one backward, which
    stacks the layers' gradients. An adapter that holds only some layers (a pipeline stage) has its first one in ``lo``."""

    def __init__(self, lora):
        self.lora, self.lo, self.split = lora, getattr(lora, 'lo', 0), {}

    def has(self, name):
        return hasattr(self.lora, 'A_' + name) and hasattr(self.lora, 'B_' + name)

    def __call__(self, name, layer, dtype):
        t = self.split.get((name, dtype))
        if t is None:
            t = getattr(self.lora, name)
            if not torch.is_tensor(t):   # a stand-in with one tensor per layer (a stage of a model split over devices)
                return t[layer].to(dtype)
            t = self.split[name, dtype] = t.to(dtype).unbind(0)
        return t[layer - self.lo]

    def low_rank(self, name, layer, dtype):
        return self('A_' + name, layer, dtype), self('B_' + name, layer, dtype)


def stretches(rows, at_least=32):
    """[(start, stop)] of the stretches of neighbouring values in ``rows`` (ascending), or None when they are shorter than
    ``at_least`` on average: slices of a tensor cost less than gathers and scatters only when they are long."""
    r = rows.cpu()
    first = torch.cat([r.new_zeros(1), ((r[1:] - r[:-1]) != 1).nonzero()[:, 0] + 1])
    if r.shape[0] < at_least * first.shape[0]:
        return None
    last = torch.cat([first[1:], r.new_tensor([r.shape[0]])]) - 1
    return list(zip(r[first].tolist(), (r[last] + 1).tolist()))


def add_delta_(y, x, rows, runs, delta):
    """y[rows] += delta(x[rows]) in place, x and y [B, T, channels] (contiguous), each row once; runs: ``stretches(rows)``."""
    x, flat = x.flatten(0, 1), y.view(-1, y.shape[-1])
    if runs is None:
        flat.index_add_(0, rows, delta(x.index_select(0, rows)).to(y.dtype))
    elif len(runs) == 1:
        (a, b), = runs
        flat[a:b].add_(delta(x[a:b]))
    else:
        d = delta(torch.cat([x[a:b] for a, b in runs]))
        for (a, b), part in zip(runs, d.split([b - a for a, b in runs])):
            flat[a:b].add_(part)
    return y


class ImageContext:
    def __init__(self, mask=None, lora=None, inject=None, collect=False, mask2=None, lora2=None, device=None):
        """mask: [B, T] bool, positions whose linear maps get the low-rank delta (ignored without ``lora``).
        lora: module with ``delta(name, layer, x)``, ``w0`` / ``a0`` of shape [n_layer, C] and ``scale``
            (``rwkvtune.vision.reader.ImageLoRA``). With the delta's factors as parameters ``A_<name>`` [n_layer, r, in]
            and ``B_<name>`` [n_layer, out, r] the maps take a shorter path (``project``). ``lo``: the first layer the
            stacks hold, for an adapter that holds a pipeline stage's layers only.
        inject: {layer: [B, T, C]} residual additions (zero outside image positions).
        collect: keep every block's output in ``self.hidden``, or only those of the blocks given by their indices
            (None stands for each of the others: a pass with gradients then holds no copy of theirs).
        mask2, lora2: the same for a second adapter; its positions must not be in ``mask``.
        device: where the pass runs, for masks that are still on the host. The positions they set are then read there;
            asking a GPU for them makes the host wait for all the work queued on it."""
        put = (lambda t: t) if device is None else (lambda t: upload(t, device))
        self.lora, self.lora2 = lora, lora2
        # the adapters in use: (its stacks, its positions as (batch rows, positions), as rows of [B * T, C])
        self.adapters, self.runs = [], []                 # runs: the ``stretches`` of each one's rows
        self.host_rows = []                               # each one's rows as host data (numpy: no device computes with it)
        self.mask, _ = self._add(mask, lora, put)         # [B, T, 1]; None if it sets no position
        self.mask2, self.at = self._add(mask2, lora2, put)
        self.rows, self.cuts = None, [0]                  # all their rows, adapter by adapter, and where each one starts
        if self.adapters:
            self.rows = torch.cat([rows for _, _, rows in self.adapters])
            for _, _, rows in self.adapters:
                self.cuts.append(self.cuts[-1] + rows.shape[0])
        self._mask_as, self._slot = {}, None              # (adapter, dtype) -> its 0/1 mask
        self.inject = inject or {}
        self.hidden, self.wanted = None, None
        if collect:
            self.collect(collect)

    def _add(self, mask, lora, put):
        at = None if mask is None or lora is None else mask.nonzero()
        if at is None or not at.shape[0]:
            return None, None
        rows = at[:, 0] * mask.shape[1] + at[:, 1]
        host = rows.cpu()
        self.host_rows.append(host.numpy())
        self.runs.append(stretches(host))
        *at, rows = put(torch.stack([at[:, 0], at[:, 1], rows]))
        at = tuple(at)
        self.adapters.append((_Layers(lora), at, rows))
        return put(mask).unsqueeze(-1), at

    def mirror(self, move, adapter, layers):
        """A copy for some ``layers`` of a model that is split over devices: every tensor as ``move`` returns it, the
        adapters' modules as ``adapter`` returns them, the residual additions of those layers. ``hidden`` is shared."""
        out = copy.copy(self)
        tensor = lambda t: None if t is None else move(t)
        out.mask, out.mask2, out.rows = tensor(self.mask), tensor(self.mask2), tensor(self.rows)
        out.lora, out.lora2 = (None if m is None else adapter(m) for m in (self.lora, self.lora2))
        out.adapters = [(_Layers(adapter(stacks.lora)), tuple(move(t) for t in at), move(rows)) for stacks, at, rows in self.adapters]
        out.at = None if self.at is None else next(at for (_, at, _), (_, mine, _) in zip(out.adapters, self.adapters) if mine is self.at)
        out._mask_as, out._slot = {}, None
        out.inject = {layer: move(t) for layer, t in self.inject.items() if layer in layers}
        return out

    def placed_adapters(self):
        """[(adapter, its rows of [B * T, C], their ``stretches``)]: all that ``linear`` and ``offset`` add, for a package
        that runs whole blocks in its own way (rwkvserve's ``fused_block``)."""
        return [(stacks.lora, rows, runs) for (stacks, _, rows), runs in zip(self.adapters, self.runs)]

    @property
    def slot(self):
        """[B * T] int32: a position's place in ``rows``, -1 without an adapter (None if there is none at all)."""
        if self._slot is None and self.adapters:
            n = (self.mask if self.mask is not None else self.mask2).numel()
            slot = torch.full((n,), -1, dtype=torch.int32, device=self.rows.device)
            self._slot = slot.index_copy_(0, self.rows, torch.arange(self.rows.shape[0], dtype=torch.int32, device=slot.device))
        return self._slot

    def _m(self, j, dtype):
        m = self._mask_as.get((j, dtype))
        if m is None:
            m = torch.zeros(self.mask.shape if self.mask is not None else self.mask2.shape, dtype=dtype, device=self.rows.device)
            m = self._mask_as[j, dtype] = m.index_put_(self.adapters[j][1], m.new_ones(()))
        return m

    def linear(self, name, layer, x, y):
        """y, a linear map's output for x, with the adapters' deltas added at their positions (computed for those only).
        y itself is changed where autograd is off."""
        for (stacks, _, rows), runs in zip(self.adapters, self.runs):
            delta = lambda rows_of_x: stacks.lora.delta(name, layer, rows_of_x)
            if torch.is_grad_enabled():
                d = delta(x.flatten(0, 1).index_select(0, rows)).to(y.dtype)
                y = y.flatten(0, 1).index_add(0, rows, d).view_as(y)
            else:
                y = add_delta_(y, x, rows, runs, delta)
        return y

    def project(self, name, layer, x, module, tap=False, act=None):
        """``linear(name, layer, x, module(x))``, bit for bit, as one autograd node when ``module`` is a frozen plain
        linear map and the adapters hold their factors as parameters (else exactly that call). tap: return (y, x), the x
        to hand to its later consumers: their gradient then joins the others' in the order autograd would add them.
        act: the same with act(x) in place of x (``fused_cmix.SquaredRelu``; not together with tap)."""
        w = getattr(module, 'weight', None)
        if not self.adapters or not is_plain(module, torch.nn.Linear) or module.bias is not None or w.requires_grad \
                or not all(stacks.has(name) for stacks, _, _ in self.adapters):
            if act is not None:
                x = act.apply(x)
            y = self.linear(name, layer, x, module(x))
            return (y, x) if tap else y
        ab = [t for stacks, _, _ in self.adapters for t in stacks.low_rank(name, layer, x.dtype)]
        return _AdaptedLinear.apply(x, w, self.rows, self.cuts, [stacks.lora.scale for stacks, _, _ in self.adapters], tap, act, *ab)

    def offset(self, name, layer, pre):
        for j, (stacks, _, rows) in enumerate(self.adapters):
            d, scale = stacks(name, layer, pre.dtype), stacks.lora.scale
            pre = _RowsOffset.apply(pre, d if scale == 1 else scale * d, self._m(j, pre.dtype), rows)
        return pre

    def entry(self, layer, x):
        add = self.inject.get(layer)
        return x if add is None else x + add.to(x.dtype)

    def collect(self, blocks=True):
        """Keep the outputs of these blocks (indices; True: all) in ``hidden`` during the pass that comes next."""
        self.hidden, self.wanted = [], None if blocks is True else frozenset(blocks)

    def wants(self):
        """Whether the output of the block that comes next is kept."""
        return self.hidden is not None and (self.wanted is None or len(self.hidden) in self.wanted)

    def keep(self, x):
        if self.hidden is not None:
            self.hidden.append(x if self.wants() else None)
