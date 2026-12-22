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


class _MaskedAdd(torch.autograd.Function):
    """``torch.where(mask, y + d, y)`` as one ``addcmul(y, d, m)`` with m the 0/1 mask in y's dtype.

    Same values: on the mask y + d*1 rounds once exactly like ``y + d``; elsewhere y + d*0 = y. The backward passes
    the gradient of y through untouched (eager adds two complementary masked copies, which sum to it) and masks it
    once for d, reduced to d's shape as autograd would. Two forward and three backward element-wise kernels
    become one each, at eight to nine hooks per layer (``where`` alone was 5% of a reader training step, 12-17)."""

    @staticmethod
    def forward(ctx, y, d, m):
        ctx.save_for_backward(m)
        ctx.d_shape = d.shape
        return torch.addcmul(y, d, m)

    @staticmethod
    def backward(ctx, g):
        (m,) = ctx.saved_tensors
        gd = None
        if ctx.needs_input_grad[1]:
            gd = torch.where(m.bool(), g, torch.zeros((), dtype=g.dtype, device=g.device))
            if gd.shape != ctx.d_shape:
                gd = gd.sum_to_size(ctx.d_shape)
        return (g if ctx.needs_input_grad[0] else None), gd, None


class ImageContext:
    def __init__(self, mask=None, lora=None, inject=None, collect=False, mask2=None, lora2=None):
        """mask: [B, T] bool, positions whose linear maps get the low-rank delta (ignored without ``lora``).
        lora: module with ``delta(name, layer, x)``, ``w0`` / ``a0`` of shape [n_layer, C] and ``scale``
            (``rwkvtune.vision.reader.ImageLoRA``).
        inject: {layer: [B, T, C]} residual additions (zero outside image positions).
        collect: keep every block's output in ``self.hidden``.
        mask2, lora2: the same for a second adapter; its positions must not be in ``mask``."""
        self.lora = lora
        self.lora2, self.at = lora2, None   # at: (rows, positions) of the second adapter
        if mask2 is not None and lora2 is not None and bool(mask2.any()):
            self.at = mask2.nonzero(as_tuple=True)
        self.mask = None if mask is None or lora is None or not bool(mask.any()) else mask.unsqueeze(-1)
        self._mask_as = {}   # dtype -> 0/1 mask for _MaskedAdd
        self.inject = inject or {}
        self.hidden = [] if collect else None

    def _masked_add(self, y, d):
        """where(mask, y + d, y); d is already in y's dtype."""
        m = self._mask_as.get(y.dtype)
        if m is None:
            m = self._mask_as[y.dtype] = self.mask.to(y.dtype)
        return _MaskedAdd.apply(y, d, m)

    def linear(self, name, layer, x, y):
        if self.mask is not None:
            y = self._masked_add(y, self.lora.delta(name, layer, x).to(y.dtype))
        if self.at is not None:
            y = y.index_put(self.at, self.lora2.delta(name, layer, x[self.at]).to(y.dtype), accumulate=True)
        return y

    def offset(self, name, layer, pre):
        if self.mask is not None:
            pre = self._masked_add(pre, self.lora.scale * getattr(self.lora, name)[layer].to(pre.dtype))   # eager's order
        if self.at is not None:
            d = self.lora2.scale * getattr(self.lora2, name)[layer].to(pre.dtype)
            pre = pre.index_put(self.at, d.expand(self.at[0].shape[0], -1), accumulate=True)
        return pre

    def entry(self, layer, x):
        add = self.inject.get(layer)
        return x if add is None else x + add.to(x.dtype)

    def keep(self, x):
        if self.hidden is not None:
            self.hidden.append(x)
