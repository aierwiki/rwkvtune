"""Data parallel for the reader trainer over the GPUs of one machine (2026-12-19).

Launched by torchrun, one process per GPU::

    python -m torch.distributed.run --standalone --nproc_per_node=2 -m rwkvtune.vision.reader.train ...

Every process holds the whole model (frozen RWKV and tower, and the reader) and reads its own share of the data
(``data.ShardStream`` rank / world). ``--batch`` stays the samples of one optimizer step in total: each rank fills
batch / world of them, its micro-batch losses weighted by len(micro-batch) / batch exactly as in one process, so the
ranks' gradients sum to the step's gradient. One all-reduce per step carries the reader's gradients (the frozen parts
have none) together with the step's loss, token counts and the time-limit flag. Clipping, the optimizer step and the
moving average then run on identical gradients on every rank, so the reader weights and the optimizer state stay
identical without being sent (``check_in_sync`` verifies it at every save). Rank 0 alone writes checkpoints and the
log; the other ranks' stdout is discarded (stderr is kept for warnings and tracebacks).

The trainer imports this module only when WORLD_SIZE > 1: one process never touches torch.distributed.
With pipeline parallel (``pipeline.py``, --pp) the replicas are whole pipelines: this class then runs over the
group of their stage-0 processes, which hold the reader (``DataParallel(group=...)``).
"""
import datetime
import os
import sys

import torch
import torch.distributed as dist


class DataParallel:
    """The process group of a torchrun launch: NCCL (RCCL on ROCm) with a GPU, gloo on CPU (the tests)."""

    def __init__(self, timeout_minutes=30, group=None, ranks=None, device=None):
        """Without `group`: initialise the process group of a torchrun launch (every process one replica).
        With `group` (pipeline parallel x data parallel, ``pipeline.Pipeline``): the replicas are the processes of
        `group`, whose global `ranks` are given in group order; the process group is already initialised and this
        process's stdout already handled, and `device` is this process's device."""
        self.group, self.src = group, 0
        if group is not None:
            self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
            self.src, self.device = ranks[0], torch.device(device)
            return
        # A generous collective timeout: rank 0 writes a ~4 GB checkpoint while the others wait in the next step's
        # all-reduce, and a first launch may compile CUDA extensions before the first broadcast.
        self.rank, self.world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
        self.local_rank = int(os.environ.get('LOCAL_RANK', self.rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)   # before the model is built: 'cuda' then means this rank's GPU
            self.device, backend = torch.device('cuda', self.local_rank), 'nccl'
        else:
            self.device, backend = torch.device('cpu'), 'gloo'
        dist.init_process_group(backend, timeout=datetime.timedelta(minutes=timeout_minutes),
                                device_id=self.device if backend == 'nccl' else None)
        if self.rank:
            sys.stdout = open(os.devnull, 'w')
        print(f'data parallel: {self.world} processes ({backend}), --batch split {self.world} ways', flush=True)

    def broadcast_(self, tensors):
        """Rank 0's values in place on every rank (the reader after building or loading)."""
        with torch.no_grad():
            for t in tensors:
                dist.broadcast(t.detach(), self.src, group=self.group)

    def reduce_step(self, params, loss, tokens, seq_tokens, late):
        """Sum one optimizer step over the ranks, in a single all-reduce.

        params: the trained parameters (the optimizer's, in group order: the same on every rank). Each gets the sum
        of the ranks' gradients. A rank whose micro-batches never reached a parameter contributes zeros; a parameter
        no rank reached keeps grad None, as in one process (AdamW then skips it, weight decay included).
        loss: this rank's weighted loss sum (a device scalar; already relative to the global batch).
        tokens, seq_tokens: this rank's answer and padded token counts. late: this rank is past --max-minutes.
        Returns (step loss as a device scalar, tokens, seq_tokens, any rank late), equal on every rank."""
        grads = [p.grad for p in params]
        stats = torch.tensor([float(g is not None) for g in grads] + [float(tokens), float(seq_tokens), float(late)],
                             device=loss.device)
        flat = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1).float() for p, g in zip(params, grads)]
                         + [loss.detach().reshape(1).float(), stats])
        dist.all_reduce(flat, group=self.group)
        o = 0
        for p in params:   # the gradients become views of the reduced buffer (no second copy)
            p.grad = flat[o:o + p.numel()].view_as(p).to(p.dtype)
            o += p.numel()
        loss = flat[o].clone()   # a view would keep the whole buffer alive into the next step
        *reached, tokens, seq_tokens, late = flat[o + 1:].tolist()   # counts: exact in fp32 below 2**24
        for p, r in zip(params, reached):
            if not r:
                p.grad = None
        return loss, round(tokens), round(seq_tokens), late > 0

    def check_in_sync(self, module, opt):
        """Raise unless every rank holds the same weights of `module` and the same optimizer state (one float64 sum
        per tensor, gathered and compared bit for bit). The ranks apply identical updates to identical values, so
        any difference is a bug, not rounding."""
        ts = list(module.parameters())
        for g in opt.param_groups:
            for p in g['params']:
                st = opt.state.get(p, {})
                ts += [st[k] for k in sorted(st) if torch.is_tensor(st[k])]
        fp = torch.stack([t.detach().sum(dtype=torch.float64).to(self.device) for t in ts])
        n = torch.tensor([len(ts)], device=self.device)
        sizes = [torch.zeros_like(n) for _ in range(self.world)]
        dist.all_gather(sizes, n, group=self.group)
        if len({int(s) for s in sizes}) > 1:
            raise RuntimeError(f'ranks out of sync: {[int(s) for s in sizes]} weight and optimizer tensors')
        every = [torch.empty_like(fp) for _ in range(self.world)]
        dist.all_gather(every, fp, group=self.group)
        same = [bool(((x == fp) | (x.isnan() & fp.isnan())).all()) for x in every]
        if not all(same):
            raise RuntimeError(f'ranks out of sync: weights or optimizer state differ (rank {self.rank} vs ranks '
                               f'{[r for r, s in enumerate(same) if not s]})')

    def close(self):
        if self.group is None:   # a subgroup's owner (the pipeline) tears the process group down
            dist.destroy_process_group()
