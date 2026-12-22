"""Batches of sequences of different lengths without their padding.

A position of RWKV depends on the position before it and on the recurrence's state, on nothing else, so the positions of a
batch need not form a [B, T] rectangle. ``PackedRows`` keeps those that exist as the rows of one [1, N, C] tensor and lists,
for the kernels, which row comes before and after each one. The order of the rows is free: each image-position adapter's
come first, side by side, so that its low-rank maps work on slices of the tensors instead of gathered rows.

    h = model.forward_from_embeddings(x, lengths=lengths)   # x [B, T, C], padded on the right

computes the padding or not, as switched: ``RWKVTUNE_PACKED=1`` or ``RWKV7Model.packed_rows = True`` turns this path on
(default off). It computes blocks in one call (``operators/fused_block.py``, whatever that path's own switch says); where one of
them cannot be, the padded batch is computed.

The arithmetic is that of the padded batch. Results differ from it by rounding only: the matrix products have fewer rows, and
what an adapter adds goes into its base map's output directly, rounded once instead of twice. Positions behind a sequence's
length come out as zeros, logits included, so a term over all logits (the text trainers' ``L2Wrap``) leaves them out.
"""
import os

import torch

from rwkvtune.utils.transfer import upload
from .operators.plain import is_plain

_ENV = "RWKVTUNE_PACKED"


def packed_requested() -> bool:
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def packing(model) -> bool:
    """Whether ``model`` leaves out the padding of batches it gets with ``lengths``."""
    on = getattr(model, 'packed_rows', False)   # (a model without this path)
    return packed_requested() if on is None else bool(on)


class PackedRows:
    """Which rows hold which positions, for the kernels (on ``device``) and for moving tensors in and out.

    order [N]: row -> position in [B * T]; cuts: the adapters' rows are cuts[0]:cuts[1], cuts[1]:cuts[2], ...;
    slot [N] (int32): a row's place among the adapters' rows (its own number), -1 for the others; lists, sizes: see ``Rows``
    in operators/cuda/block_op.cpp."""

    def __init__(self, lengths, T, adapters=(), device='cpu'):
        """lengths: steps of every sequence, 0 ... T; adapters: per adapter the positions of [B * T] it works on (on the host)."""
        n = torch.as_tensor(lengths)
        B, N, chunk = n.shape[0], int(n.sum()), 16
        self.shape = (B, T)
        real = (torch.arange(T) < n[:, None]).view(-1)
        flat = real.nonzero()[:, 0]                       # sequence after sequence, in time order
        owner = torch.full((B * T,), len(adapters))
        for j, at in enumerate(adapters):
            owner[at] = j
        self.cuts = [0]
        for at in adapters:
            self.cuts.append(self.cuts[-1] + len(at))
        assert int((owner[flat] < len(adapters)).sum()) == self.cuts[-1], "an adapter works on padding, or two on one position"
        order = flat[torch.argsort(owner[flat], stable=True)]
        row = torch.full((B * T,), -1)                    # position -> row
        row[order] = torch.arange(N)
        first, last = order % T == 0, (order + 1) % T == 0
        prev = torch.where(first, -1, row[order - 1])
        after = torch.where(last, -1, row[(order + 1) % (B * T)])
        by_length = torch.argsort(n, descending=True, stable=True)[:int((n > 0).sum())]   # the longest first: it takes longest
        m = n[by_length]
        start = torch.cat([n.new_zeros(1), ((m + 3) // 4 * 4).cumsum(0)])      # each one's list: whole groups of four, -1 behind the end
        step, begin = torch.arange(N) - torch.repeat_interleave(m.cumsum(0) - m, m), n.cumsum(0) - n   # begin: in ``flat``
        time = torch.full((int(start[-1]),), -1)
        time[torch.repeat_interleave(start[:-1], m) + step] = row[flat[torch.repeat_interleave(begin[by_length], m) + step]]
        chunks = (m + chunk - 1) // chunk
        self.sizes = [int(n.max()), int(chunks.sum())]
        slot = torch.arange(N)
        slot[self.cuts[-1]:] = -1
        parts = [time, prev, after, start, chunks.cumsum(0) - chunks, slot]   # time first: it has to be aligned
        self.order, lists = upload(order, device), upload(torch.cat(parts).int(), device)
        time, prev, after, start, chunk, self.slot = lists.split([len(p) for p in parts])
        self.lists = [prev, after, time, start, chunk]

    def pack(self, x):
        """[B, T, C] -> [1, N, C]"""
        return x.flatten(0, 1).index_select(0, self.order)[None]

    def unpack(self, x):
        """[1, N, C] -> [B, T, C], zeros where there is no row"""
        B, T = self.shape
        return x.new_zeros(B * T, x.shape[-1]).index_copy(0, self.order, x[0]).view(B, T, -1)


class PackedPass:
    """One pass of a model's blocks over packed rows: what they get in place of an ``ImageContext`` (``img``, if there is one).
    calls: per block, what its one-call kernel is called with (``fused_block.prepare``)."""

    def __init__(self, rows, img):
        self.rows, self.img, self.calls = rows, img, {}
        self.adapters = [] if img is None else img.adapters

    def entry(self, layer, x):
        add = None if self.img is None else self.img.inject.get(layer)
        return x if add is None else x + self.rows.pack(add).to(x.dtype)

    def keep(self, x):
        if self.img is not None and self.img.hidden is not None:
            self.img.keep(self.rows.unpack(x) if self.img.wants() else None)


def packed_pass(model, x, lengths, img=None):
    """(PackedPass, x as packed rows) for embeddings x [B, T, C] of sequences of the given ``lengths``, or None where the padded
    batch is to be computed: switched off, nothing to gain, or a block that cannot be computed in one call."""
    from .image_context import ImageContext
    if not (packing(model) and x.is_cuda and x.dtype == torch.bfloat16 and (img is None or type(img) is ImageContext)):
        return None
    B, T, C = x.shape
    lengths = [int(n) for n in lengths]
    if len(lengths) != B or not all(0 <= n <= T for n in lengths):
        raise ValueError(f"expected {B} lengths up to {T}, got {lengths}")
    at = [] if img is None else [torch.from_numpy(rows) for rows in img.host_rows]
    if sum(lengths) in (0, B * T) and not at:
        return None
    p = PackedPass(PackedRows(lengths, T, at, x.device), img)
    like = x.new_empty(1, sum(lengths), C)
    for block in model.blocks:
        call = p.calls[block.layer_id] = block.prepare(like, like, img, p.rows) if is_plain(block, type(block)) else None
        if call is None:
            return None
    return p, p.rows.pack(x)
