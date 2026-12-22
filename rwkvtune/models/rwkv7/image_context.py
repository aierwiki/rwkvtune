"""Extra computation at image positions of a frozen RWKV-7 (question-first vision readers).

An ``ImageContext`` is passed along one forward pass. At text positions every value is computed exactly as
without it (``torch.where`` keeps the original tensor there), so a text-only input, or any text token after an
image, runs the original weights and gives bit-identical outputs.

What it can do at image positions:
- ``linear``: add a low-rank delta ``B(A x)`` to receptance / key / value / output (time mix) and key / value
  (channel mix);
- ``offset``: add per-channel offsets to the decay (``w0``) and in-context learning rate (``a0``) pre-activations;
- a second adapter (``lora2``) does the same two at its own positions (the reader's second look), computed for those
  positions only;
- ``entry``: add a vector to the residual stream at the entry of chosen layers (after ``ln0`` at layer 0);
- ``hidden``: keep every block's output (the reader reads the question through them).
"""
import torch
import torch.nn.functional as F

from rwkvtune.utils.transfer import upload


class _MaskedAdd(torch.autograd.Function):
    """``torch.where(mask, y + d, y)`` as one ``addcmul(y, d, m)`` with m the 0/1 mask in y's dtype (on: the bool mask).

    Same values: on the mask y + d*1 rounds once exactly like ``y + d``; elsewhere y + d*0 = y. The backward passes
    the gradient of y through untouched (eager adds two complementary masked copies, which sum to it) and masks it
    once for d, reduced to d's shape as autograd would. Two forward and three backward element-wise kernels
    become one each, at eight to nine hooks per layer (``where`` alone was 5% of a reader training step, 12-17)."""

    @staticmethod
    def forward(ctx, y, d, m, on):
        ctx.save_for_backward(on)
        ctx.d_shape = d.shape
        return torch.addcmul(y, d, m)

    @staticmethod
    def backward(ctx, g):
        (on,) = ctx.saved_tensors
        gd = None
        if ctx.needs_input_grad[1]:
            gd = torch.where(on, g, torch.zeros((), dtype=g.dtype, device=g.device))
            if gd.shape != ctx.d_shape:
                gd = gd.sum_to_size(ctx.d_shape)
        return (g if ctx.needs_input_grad[0] else None), gd, None, None


class _RowsOffset(torch.autograd.Function):
    """``pre`` with the per-channel vector d added at the rows ``at`` of [B * T, C] (m: the same positions as a 0/1 mask in
    pre's dtype), i.e. ``pre.index_put(at, d.expand(n, -1), accumulate=True)`` without the index sort that call needs on
    a GPU. The gradient of d sums the rows of ``at`` in their order, as the eager form does."""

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


def _low_rank(x, a, b, scale):
    """(A x, B (A x) * scale)."""
    p = F.linear(x, a)
    d = F.linear(p, b)
    return p, d if scale == 1 else d * scale


def _low_rank_grads(g, x, p, a, b, scale, need_x, need_a, need_b):
    """Gradients of ``_low_rank``'s delta for rows [n, C]: (x, A, B)."""
    if scale != 1:
        g = g * scale
    gb = torch.mm(g.t(), p) if need_b else None
    if not (need_x or need_a):
        return None, None, gb
    gp = torch.mm(g, b)
    return (torch.mm(gp, a) if need_x else None), (torch.mm(gp.t(), x) if need_a else None), gb


class _AdaptedLinear(torch.autograd.Function):
    """A frozen linear map and the low-rank additions at image positions as one autograd node:
    ``W x``, plus ``B1 (A1 x)`` where the mask is set (m as 0/1, on as bool), plus ``B2 (A2 x)`` at the rows ``at`` of
    [B * T, C].

    The same products on the same operands as the composed form (``ImageContext.linear``), rounded at the same places
    and summed in autograd's order, so outputs and gradients are bit-identical. What goes away: a dozen autograd nodes
    per map; for the second adapter an index sort per gather's gradient and per scatter (the positions of a mask never
    repeat, ``index_put(accumulate=True)`` cannot know that) and a full-size zero tensor and sum per gather.
    tap: x is returned too, for a consumer that comes later (its gradient is added first, as autograd would).
    act: the map's input is act(x) (``.forward(x)``, ``.backward(g, x)``), computed again in backward, not kept."""

    @staticmethod
    def forward(ctx, x, w, m, on, a1, b1, s1, at, a2, b2, s2, tap, act):
        ctx.set_materialize_grads(False)
        h = x
        if act is not None:
            x = act.forward(h)
        y = F.linear(x, w)
        need, ctx.act = ctx.needs_input_grad, act
        ctx.scales, ctx.dtypes = (s1, s2), [None if t is None else t.dtype for t in (a1, b1, a2, b2)]
        p1 = x2 = p2 = None
        if m is not None:
            a1, b1 = a1.to(x.dtype), b1.to(x.dtype)
            p1, d = _low_rank(x, a1, b1, s1)
            y.addcmul_(d, m)
        if at is not None:
            a2, b2 = a2.to(x.dtype), b2.to(x.dtype)
            x2 = x.reshape(-1, x.shape[-1]).index_select(0, at)
            p2, d = _low_rank(x2, a2, b2, s2)
            rows = y.view(-1, y.shape[-1])
            rows.index_copy_(0, at, rows.index_select(0, at).add_(d))
        ctx.save_for_backward(h if need[4] or act is not None else None, w, on, a1, b1, p1, at, a2, b2,
                              x2 if need[8] and act is None else None, p2)
        return (y, x) if tap else y

    @staticmethod
    def backward(ctx, g, g_tap=None):
        x, w, on, a1, b1, p1, at, a2, b2, x2, p2 = ctx.saved_tensors
        need, (s1, s2) = ctx.needs_input_grad, ctx.scales
        if g is None:   # only the tapped x was used
            return (g_tap, *[None] * 12)
        act, h = ctx.act, x
        if act is not None:
            x = act.forward(h) if need[4] else None
            x2 = act.forward(h.reshape(-1, h.shape[-1]).index_select(0, at)) if need[8] else None
        shape = g.shape[:-1]
        rows = g.reshape(-1, g.shape[-1])
        gx = torch.mm(rows, w) if need[0] else None
        out = [None] * 4
        # Autograd adds the consumers of x last to first: the tap, the second adapter, the first one, the frozen map.
        # The adapters' positions are disjoint: a row has a delta of at most one of them.
        more = g_tap.reshape(gx.shape) if g_tap is not None and need[0] else None
        if on is not None:
            d = torch.where(on, g, torch.zeros((), dtype=g.dtype, device=g.device)).reshape(rows.shape)
            c, out[0], out[1] = _low_rank_grads(d, None if x is None else x.reshape(-1, x.shape[-1]),
                                                p1.reshape(-1, p1.shape[-1]), a1, b1, s1, need[0], need[4], need[5])
            if need[0]:
                more = c if more is None else more + c
        if at is not None:
            c, out[2], out[3] = _low_rank_grads(rows.index_select(0, at), x2, p2, a2, b2, s2, need[0], need[8], need[9])
            if need[0]:
                if more is None:
                    gx.index_copy_(0, at, gx.index_select(0, at).add_(c))
                else:
                    more = more.index_copy(0, at, more.index_select(0, at).add_(c))
        if more is not None:
            gx.add_(more)
        ga1, gb1, ga2, gb2 = [None if t is None else t.to(dt) for t, dt in zip(out, ctx.dtypes)]
        if need[0]:
            gx = gx.view(*shape, -1)
            if act is not None:
                gx = act.backward(gx, h)
        return gx, None, None, None, ga1, gb1, None, None, ga2, gb2, None, None, None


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
            t = self.split[name, dtype] = getattr(self.lora, name).to(dtype).unbind(0)
        return t[layer - self.lo]

    def low_rank(self, name, layer, dtype):
        return self('A_' + name, layer, dtype), self('B_' + name, layer, dtype)


class ImageContext:
    def __init__(self, mask=None, lora=None, inject=None, collect=False, mask2=None, lora2=None, device=None):
        """mask: [B, T] bool, positions whose linear maps get the low-rank delta (ignored without ``lora``).
        lora: module with ``delta(name, layer, x)``, ``w0`` / ``a0`` of shape [n_layer, C] and ``scale``
            (``rwkvtune.vision.reader.ImageLoRA``). With the delta's factors as parameters ``A_<name>`` [n_layer, r, in]
            and ``B_<name>`` [n_layer, out, r] the maps take a shorter path (``project``). ``lo``: the first layer the
            stacks hold, for an adapter that holds a pipeline stage's layers only.
        inject: {layer: [B, T, C]} residual additions (zero outside image positions).
        collect: keep every block's output in ``self.hidden``.
        mask2, lora2: the same for a second adapter; its positions must not be in ``mask``.
        device: where the pass runs, for masks that are still on the host. Whether a mask is empty and where the second
            one is set is then read there; asking a GPU makes the host wait for all the work queued on it."""
        put = (lambda t: t) if device is None else (lambda t: upload(t, device))
        self.lora = lora
        self.lora2, self.at = lora2, None   # at: (rows, positions) of the second adapter
        self.mask2 = self._flat = None      # the same positions as a [B, T, 1] mask, and as rows of [B * T, C]
        if mask2 is not None and lora2 is not None and bool(mask2.any()):
            rows, pos = mask2.nonzero(as_tuple=True)
            self.at = put(rows), put(pos)
            self.mask2, self._flat = put(mask2).unsqueeze(-1), put(rows * mask2.shape[1] + pos)
        self.mask = None if mask is None or lora is None or not bool(mask.any()) else put(mask).unsqueeze(-1)
        self._mask_as = {}   # (which, dtype) -> 0/1 mask
        self._split = None if lora is None else _Layers(lora), None if lora2 is None else _Layers(lora2)
        self.inject = inject or {}
        self.hidden = [] if collect else None

    def _m(self, which, dtype):
        m = self._mask_as.get((which, dtype))
        if m is None:
            m = self._mask_as[which, dtype] = (self.mask if which == 0 else self.mask2).to(dtype)
        return m

    def linear(self, name, layer, x, y):
        """y, a linear map's output for x, with the adapters' deltas added at their positions."""
        if self.mask is not None:   # where(mask, y + d, y)
            y = _MaskedAdd.apply(y, self.lora.delta(name, layer, x).to(y.dtype), self._m(0, y.dtype), self.mask)
        if self.at is not None:
            y = y.index_put(self.at, self.lora2.delta(name, layer, x[self.at]).to(y.dtype), accumulate=True)
        return y

    def project(self, name, layer, x, module, tap=False, act=None):
        """``linear(name, layer, x, module(x))``, bit for bit, as one autograd node when ``module`` is a frozen plain
        linear map and the adapters hold their factors as parameters (else exactly that call). tap: return (y, x), the x
        to hand to its later consumers: their gradient then joins the others' in the order autograd would add them.
        act: the same with act(x) in place of x (``fused_cmix.SquaredRelu``; not together with tap)."""
        w = getattr(module, 'weight', None)
        if (self.mask is None and self.at is None) or type(module) is not torch.nn.Linear or module.bias is not None \
                or w.requires_grad or (self.mask is not None and not self._split[0].has(name)) \
                or (self.at is not None and not self._split[1].has(name)):
            if act is not None:
                x = act.apply(x)
            y = self.linear(name, layer, x, module(x))
            return (y, x) if tap else y
        m = at = a1 = b1 = a2 = b2 = None
        if self.mask is not None:
            m, (a1, b1) = self._m(0, x.dtype), self._split[0].low_rank(name, layer, x.dtype)
        if self.at is not None:
            at, (a2, b2) = self._flat, self._split[1].low_rank(name, layer, x.dtype)
        return _AdaptedLinear.apply(x, w, m, self.mask, a1, b1, 1 if m is None else self.lora.scale,
                                    at, a2, b2, 1 if at is None else self.lora2.scale, tap, act)

    def offset(self, name, layer, pre):
        if self.mask is not None:
            pre = _MaskedAdd.apply(pre, self.lora.scale * self._split[0](name, layer, pre.dtype), self._m(0, pre.dtype), self.mask)
        if self.at is not None:
            pre = _RowsOffset.apply(pre, self.lora2.scale * self._split[1](name, layer, pre.dtype), self._m(1, pre.dtype),
                                    self._flat)
        return pre

    def entry(self, layer, x):
        add = self.inject.get(layer)
        return x if add is None else x + add.to(x.dtype)

    def keep(self, x):
        if self.hidden is not None:
            self.hidden.append(x)
