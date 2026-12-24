"""Train the question-first reader (RWKV-7 and the vision tower frozen).

python -m rwkvtune.vision.reader.train --rwkv rwkv7-g1m-1.5b.pth --qwen Qwen3.5-0.8B/ \\
    --data '/data/mix/*.parquet,/data/teacher/*.parquet@4' --out runs/r1 --steps 40000 --resume

Going on from a complete model (a directory ``export`` wrote, e.g. a released one) with data of one's own: ``--init DIR``.
The RWKV weights, the vision tower and the input format (resolution, second look, ...) are then the directory's, --rwkv and
--qwen can be left out, and an option given on the command line wins over the directory's:

python -m rwkvtune.vision.reader.train --init reader-model/ --data 'my_data/*.parquet' --out runs/mine --steps 2000 --batch 16 --lr 2e-5

The checkpoint is ``<out>/last.pt``: reader, reader_ema, opt, step, args, recipe. Stops cleanly at --stop-at /
--max-minutes and saves.

Speed (same computation): with CUDA the frozen tower runs one micro-batch ahead on a side stream, overlapping the
previous micro-batch's forward and backward (``data.TowerAhead``; --no-tower-overlap runs it in line), and
--grad-ckpt-tokens auto sizes the recompute threshold to the GPU memory (``auto_grad_ckpt_tokens``). Checkpoints are
written by a thread (``utils/background_save.py``; --sync-save writes them in line).

Several GPUs of one machine (2026-12-19, ``parallel.py``): launch with torchrun, e.g. ``python -m
torch.distributed.run --standalone --nproc_per_node=2 -m rwkvtune.vision.reader.train ...`` (the same arguments).
--batch stays the samples of one optimizer step in total; each process fills batch / N of them from its own share of
the data and the gradients are summed, so a step is the one-process step on the same samples (up to the summation
order). Rank 0 alone writes the checkpoint (same layout: it resumes with any number of GPUs) and the log, whose loss,
token rates and samples/s are the whole step's. Sample order: each process reads its own share of the row groups
(``ShardStream`` rank / world), so N processes see a different order than one. A resumed run restarts the stream from
seed + step (as with one process), so for a given number of processes the row stream depends only on seed and step;
micro-batch composition also depends on the decoding threads' timing, with one process or N.

Pipeline parallel (2026-12-19, ``pipeline.py``, its docstring has the details and the memory / speed trade-off): --pp N
splits the frozen RWKV's layers over N GPUs, for a model whose weights do not fit one, e.g. ``python -m
torch.distributed.run --standalone --nproc_per_node=2 -m rwkvtune.vision.reader.train --pp 2 --grad-ckpt ...``.
Stage 0 (rank 0) holds the tower, the reader and the first layers and runs everything this file does (data, optimizer,
moving average, log, checkpoints: the same layout, so runs resume across one GPU, data parallel and pipeline parallel);
the other stages hold layers only. --pp-split picks the layers per stage (default: balanced memory), --pp-inflight the
micro-batches in flight (default 2 x N; 1 = one at a time). With N x R processes, R pipelines run data parallel.
--pp 1 (the default) is the one-GPU trainer, unchanged.

Resolution (2026-12-20): --max-pixels sets the tower's pixel budget per image, the recipe's max_pixels (default 1344 x
1344 = 1806336). It is a PIXEL COUNT, like the recipe field, also accepted as a product:
``--max-pixels 3211264`` = ``--max-pixels 1792x1792``. An image then has up to max_pixels / 1024 features (1792 x 1792:
3136 instead of 1764) and the recipe's k_large follows, so large images stay unpooled at inference. The checkpoint's
recipe carries both; --resume without the option keeps the checkpoint's budget, with it the option wins (a note is
printed); the exported directory and rwkvserve read the budget from the recipe. --init does not take it over from
the initial weights' run. The stored images must be large enough for it to matter; the token budget still caps
micro-batches, an image above it alone is a micro-batch of one.
Memory (an estimate, not measured on a GPU yet): the RWKV passes follow the padded tokens as before, so --token-budget
and --grad-ckpt-tokens bound them as before; the tower and the reader take more per image (patches x 1.78, the
reader's attention over an unpooled page up to x 3.2 at 1792 x 1792), and the --grad-ckpt-tokens auto rule was measured
at the default budget. On a card that ran close to full, lower --grad-ckpt-tokens (an unpooled 3136-feature page is
about 3400 tokens: below it, part of such a page's blocks are recomputed) and read mem_gb in the first steps.

--min-pixels (2026-12-22) is the lower end: an image with fewer pixels is enlarged to it, so it gets that many / 1024
features (default 448 x 448: 196). Enlarging small photographs further gave a trained reader +6 points on counting
without any training (672 x 672: 441 features). Kept from the checkpoint and read by rwkvserve like max_pixels.

Learned image boundary (2026-12-21): --boundary trains the inputs at the positions of the image delimiters
"\\n<image>" and "</image>" (``modules.ImageBoundary``: one vector per delimiter token, 4 + 3, the same for every image
segment; what a vocabulary with trained vision_start / vision_end tokens would give, which the frozen RWKV cannot
have). They start as the delimiter tokens' own embeddings, so the first step's inputs and loss are those of a run
without the option, and they train in their own optimizer group (no weight decay, --boundary-lr-mult, as the prefix;
the multiplier is stored with the optimizer state like the LoRA's and the prefix's, so a run resumed from a checkpoint
that has the vectors keeps the multiplier they were started with).
The checkpoint's reader (and its moving average) holds them as ``boundary.open`` / ``boundary.close`` and its recipe
says ``boundary``; --resume from a checkpoint without them starts them from the embeddings, a checkpoint with them
keeps them whether or not the option is given. The exported directory and rwkvserve use them.

Thinking (2026-12-20): a row with a ``think`` column (the short reasoning that leads to its answer)
is trained with the think block open: "\\n\\nAssistant: <think" ">" think "</think>" answer "\\n\\n", the thinking, the
closing tag and the answer all targets (``model.VisionReaderRWKV.loss_items``). Rows without it are trained as before,
with the closed empty block, so there is no option: mix such shards in with --data
(".../mix/*.parquet,/data/think/*-think-*.parquet@2"). A thinking adds its tokens (up to about 120) to the row's
sequence and to its loss (sum over the targets / n ** --len-power).

Re-read (2026-12-21): --reread-frac F lays a share F of the image-first samples (--blind-frac) out in the re-read
format, the layout rwkvserve serves with ``ReaderRunner.render(reread=True)`` for an image that came before its
question: "User:" (image read blind) "\\n{q}" (the same image read again, with q) "\\n{q}" "\\n\\nAssistant: ..." (every
image blind, then every image again, for a sample with several; with --question-after 0 no "\\n{q}" at the end). The
tower runs once per image and the reader twice, both readings with the image's one K (the sample's K without the
option: --dense-k, --multi-k-cap and --multi-k-total apply as before). The targets are the answer's (and the thinking's) as in any format.
Cost per re-read sample: its image tokens (and image delimiters) twice in the answer pass, the question once more, and
a second question pass and second-look pass per image; the token budget counts all of it (``data.prefetcher``).
--blind-frac 0.4 --reread-frac 0.5: 20% of image samples are re-read, 20% image first, 60% question first. 0 (the
default) draws nothing more: the sample stream is the one without the option.
--reread-by SHARE:REGEX sets another share for the shards whose name REGEX finds, say 1 for pages that are copied word for
word: read once and blind, a page of small type cannot be kept in mind, and its samples would only teach to invent.
Strip order (2026-12-22): --reread-strip W lays the second reading of every re-read sample out in vertical strips of W
columns instead of row by row (``modules.strip_order``; W = 1: column by column; each image of a several-image sample
on its own grid), the reader's vectors and the sequence length unchanged. The checkpoint's recipe carries it
(``reread_strip``), so the exported directory and rwkvserve re-read the same way. --resume without the option keeps the
checkpoint's, with it the option wins (0 turns it off); --init does not take it over from the initial weights' run.

Second look (2026-12-22): --look2-lora-rank R gives the second look's positions a LoRA of their own (from zero;
``modules.Reader.look2_lora``). --look2-pass 0 conditions the second look on the question pass instead of an RWKV pass
over question + first look: that pass (no gradient) is about a quarter of a step, and the reader's cross-attention
that uses it is nearly closed after training. The recipe carries it (``look2_pass``), rwkvserve follows; --resume
without the option keeps the checkpoint's.

Several questions per image (2026-12-22): a row of kind 'multi' (``turns`` = more independent questions about its
image) is asked in a new random order at every draw (``data.SampleFormat``). Reading an image costs a thousand
tokens and a short answer trains a few, so such rows train several answers per reading. --turn-power Q weighs the
answers of every multi-turn row one by one (``model.answer_loss``); without it they share one answer's weight.
The image is read with the first question in mind, so the later ones rather train a memory of the whole image: on dense pages
(tables, scans) they are out of reach and slow the first one down (500 steps with the same pages, one question a row: 60 % of
the held-out look-ups on report tables right; five or six a row: 45 %). --multi-single SHARE:REGEX asks that share of these
rows only the first one, except where the image comes before its questions.

Loss: --robust-loss huber:K or gce:Q bounds the loss of the tokens the model finds nearly impossible, for the late part of
a training on data with noisy labels (``utils/robust_loss.py``). The logged loss is then this one, not cross-entropy.

Picture size: the tower sees a picture at one size only, decided by its pixels, so a row drawn again gives the same
features again, and print always meets the patches at the same places. --size-jitter SHARE:AMOUNT gives a share of the
pictures at sides up to AMOUNT longer or shorter, inside the pixel budget (``data.other_size``). Inference is unchanged.

Several unrelated images: --among SHARE:MOST[:REGEX] asks a share of the one-image rows with their image among up to MOST - 1
images of other rows, the question naming its place (``data.Among``). A reader trained on one image a question answers about
the last one it is given (65 % right alone, 41 % as one of three or four). --among-unnamed SHARE of them keep their question,
as people mostly do not say which picture they mean (after training on named ones only, unnamed ones: 66 % right alone, 37 % as
one of three that is not the last). --image-numbers 1 also tells the reader which image of the message it reads
(``model.image_places``); without it the readings of a message differ in nothing but the pixels. The recipe carries it
(``image_numbers``), rwkvserve follows; --resume without the option keeps the checkpoint's. The K of each image is
--multi-k-total's (or --multi-k-cap's): by default they share one image's, so a page among others is read coarsely.

Images of one view (2026-12-24): --image-changes compares an image with the earlier ones of its message that show the same view
(two screenshots around an action, two versions of a page or a sheet) and marks in its features what is different
(``modules.ImageChanges``, 2 M weights in an optimizer group of their own, --image-changes-lr-mult). Read one by one, both
pictures are read right and what changed between them is not found: a sequence model cannot lay one over the other from its
state. It starts at zero, on resume as well; one image, images of other sizes and unrelated ones are read as without it. The
checkpoint's recipe says ``image_changes``, and a checkpoint that has it keeps it whether or not the option is given.

Conversations (2026-12-24): --context N gives the reader about N tokens of the conversation before an image's message, not the
message alone (``model.context_ids``; marked by a learned vector, ``modules.Reader.mark_past``, from zero, on resume as well, an
optimizer group of its own, --context-lr-mult). "And in 2020?", or an image that comes as the result of a function called for an
earlier question, says nothing about what to look for: read with that alone, short follow-up questions about a table were 35 %
right, asked in full 99.6 %. --followup SHARE[:REGEX] and --later SHARE lay samples out as such conversations (``data`` docstring);
--unrelated SHARE[:MOST] puts turns about other things before a sample: without it the reader learns that whatever was said
before is about its image. --system SHARE:FILE puts one of the FILE's system messages before a sample, as agents send them.
The recipe carries ``context``, rwkvserve follows; a checkpoint that has it keeps it whether or not the option is given.

Learning rate: --lr-from S restarts the schedule at step S of a resumed run (--lr the new peak, --warmup and the
cosine over the steps from S to --steps), --lr-floor sets where it ends.
"""
import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time

import torch

from rwkvtune.utils.background_save import BackgroundSaver, save_whole
from rwkvtune.utils.overlap import BackwardThread
from rwkvtune.utils.robust_loss import parse as parse_robust_loss

from .data import (Later, SampleFormat, ShardStream, TowerAhead, expand_mix, parse_among, parse_multi_single, parse_size_jitter,
                   parse_system, parse_think_open, parse_unrelated, prefetcher, with_grids)
from .model import FEATURE_PIXELS, ReaderRecipe, VisionReaderRWKV, load_reader, pixel_budget
from .modules import Reader
from .tower import Tower


def official_tokenizer():
    from rwkvtune.data.tokenizers.rwkv_tokenizer import TRIE_TOKENIZER
    vocab = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'tokenizers', 'vocab', 'rwkv_vocab_v20230424.txt')
    return TRIE_TOKENIZER(os.path.normpath(vocab))


def load_frozen_rwkv(path, device='cuda', dtype=torch.bfloat16):
    from rwkvtune.models.auto_model import AutoModel
    rwkv = AutoModel.from_pretrained(path, device=device, dtype=dtype, strict=True)
    return rwkv.eval().requires_grad_(False)


def build(rwkv_path, qwen_dir, recipe=None, device='cuda', stage=None):
    """stage: (lo, hi) of pipeline stage 0 (``pipeline.py``): only those RWKV layers and the embedding are loaded."""
    recipe = recipe or ReaderRecipe()
    if stage is None:
        rwkv = load_frozen_rwkv(rwkv_path, device)
    else:
        from .pipeline import load_stage_rwkv
        rwkv = load_stage_rwkv(rwkv_path, *stage, first=True, last=False, device=device)
    tower = Tower(qwen_dir, min_pixels=recipe.min_pixels, max_pixels=recipe.max_pixels).to(device)
    reader = Reader(rwkv.config.n_layer, rwkv.config.n_embd, tower.out_dim).to(device)
    return VisionReaderRWKV(rwkv, tower, official_tokenizer(), reader, recipe)


# Recompute threshold rule, from one measurement (RTX PRO 6000, 2026-12-17): token budget 8000 with recompute above
# 9000 padded tokens peaks at 47.7 GiB allocated (the largest micro-batch whose activations are all kept is <= 9000
# tokens and, at that budget, about 8000 or more).
CKPT_REF_TOKENS, CKPT_REF_PEAK_GIB, CKPT_REF_BUDGET = 9000, 47.7, 8000
CKPT_MEMORY_SHARE = 0.75
# GPUs on which 9000 tokens do not fit: from a second measurement (RTX 5090, 2026-12-24; screens of up to 1764 features, LoRA,
# moving average; peaks in GiB): budget 4000 keeping 1500 / 2500 tokens 16.7 / 20.2, budget 6000 keeping 2500 21.4, i.e. 9.0 + 0.6 per
# 1000 tokens of the budget + 3.5 per 1000 tokens kept. The first number is that with nothing kept at the default budget, 8000.
# Keeping less costs little time: 9.55 and 9.64 samples/s with 1500 and 2500.
CKPT_NOTHING_KEPT_GIB, CKPT_KEPT_TOKEN_GIB = 13.9, 0.0035
# --overlap-backward: the forward pass waits for the backward pass while more than this share of the GPU's memory is
# allocated. 24 GB card, token budget 6000 without recompute: 18.3-18.9 GiB is the usual peak, one step in 400 met two
# heavy micro-batches in a row and ran out at 22.3 (12-22).
OVERLAP_MEMORY_SHARE = 0.85


def default_alloc_conf():
    """Expandable segments unless the caller chose an allocator configuration. Micro-batch shapes change every step
    (token-budget packing), which fragments the default allocator: on a 40 GB A100 a step that peaked at 35 GB of
    live tensors ran out of memory with 38.9 GB reserved (12-17). Must run before the first CUDA allocation."""
    if 'PYTORCH_CUDA_ALLOC_CONF' not in os.environ and 'PYTORCH_HIP_ALLOC_CONF' not in os.environ:
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def auto_grad_ckpt_tokens(total_gib):
    """Recompute threshold (padded tokens) for a GPU with `total_gib` GiB.

    Activation memory grows with the tokens of the largest micro-batch kept in full; above the threshold only the
    block inputs stay (and logits), a small fraction. Charging all of the measured peak to activations at the
    smallest size that could have reached it gives a per-token cost of at most 47.7 GiB / 8000 = 6.1 MiB. Every
    token above 9000 then costs at most that much, and the peak is kept under 75% of the card (headroom for
    fragmentation, the tower stream's own allocator cache, the driver context and logit-heavy micro-batches).
    A GPU that cannot keep the measured 9000 keeps what fits under the same share by the second measurement, 0 = every
    block of every micro-batch is recomputed (until 2026-12-24: 9000 there too, and a 24 GB card ran out of memory):
    16 GB -> 0, 24 GB -> 1000, 32 GB -> 2500-3000, 48 GB -> 6000, 64 GB -> 9000, 80 GB -> 10500-11000, 96 GB -> 13000,
    141 GB -> 18500, 192 GB -> 25000."""
    fits = int((CKPT_MEMORY_SHARE * total_gib - CKPT_NOTHING_KEPT_GIB) / CKPT_KEPT_TOKEN_GIB)
    if fits < CKPT_REF_TOKENS:
        return max(0, fits) // 500 * 500
    per_token = CKPT_REF_PEAK_GIB / CKPT_REF_BUDGET
    extra = int((CKPT_MEMORY_SHARE * total_gib - CKPT_REF_PEAK_GIB) / per_token)
    return CKPT_REF_TOKENS + max(0, extra) // 500 * 500


def resolve_grad_ckpt_tokens(value, device=None):
    """--grad-ckpt-tokens: an integer, or 'auto' = auto_grad_ckpt_tokens(the memory of this GPU that other processes leave)
    (9000 without a GPU). Returns (tokens, note)."""
    if str(value).strip().lower() != 'auto':
        return int(value), 'set'
    if not torch.cuda.is_available():
        return CKPT_REF_TOKENS, 'auto, no GPU'
    dev = device if device is not None and torch.device(device).type == 'cuda' else torch.cuda.current_device()
    total = torch.cuda.get_device_properties(dev).total_memory
    ours = min(total, torch.cuda.mem_get_info(dev)[0] + torch.cuda.memory_reserved(dev))
    if ours > 0.9 * total:   # what is missing is the driver's and this process's own context
        ours = total
    note = f'auto for a {total / 2**30:.1f} GiB GPU' + (f' with {ours / 2**30:.1f} GiB left by others' if ours < total else '')
    return auto_grad_ckpt_tokens(ours / 2**30), note


def accumulate(model, feed, args, samples=None, back=None):
    """Forward and backward over micro-batches until args.batch samples: one optimizer step's gradients.
    feed yields (items, batch, prepared) or, from TowerAhead, (items, batch, prepared, grids).
    samples: this process's share of args.batch under data parallel (default all of it). The weights stay
    len(micro-batch) / args.batch, so the processes' gradients and losses sum to the step's.
    args.micro_batches (--micro-batches): take exactly that many micro-batches instead, however many samples they hold.
    back (--overlap-backward): a ``BackwardThread``, which launches a micro-batch's backward during the next one's forward.
    Returns (summed loss on the device, answer tokens, padded tokens, samples): one host sync per step, not per
    micro-batch."""
    total_t, got, tok, seq, n, fixed = None, 0, 0, 0, 0, getattr(args, 'micro_batches', 0)
    while n < fixed if fixed else got < (samples or args.batch):
        items, batch, prepared, grids = with_grids(next(feed))
        w = len(batch) / args.batch
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, info = model.loss(batch, use_state=not args.no_state,
                                    grad_ckpt='auto' if args.grad_ckpt else False,
                                    prepared=prepared, len_power=args.len_power, grids=grids,
                                    turn_power=getattr(args, 'turn_power', None),
                                    robust_loss=getattr(args, 'robust_loss', None))
        part = loss.detach().float() * w
        if back is None:
            (loss * w).backward()
        else:
            back.run(loss * w)
        total_t = part if total_t is None else total_t + part
        got += len(items)
        tok += info['tokens']
        seq += info['seq_tokens']
        n += 1
    if back is not None:
        back.wait()
    return total_t, tok, seq, got


def mean_over_samples(total, params, batch, samples):
    """--micro-batches: a step weighted by 1 / batch per sample that got `samples` of them, made their mean (in place)."""
    grads = [p.grad for p in params if p.grad is not None]
    if grads:
        torch._foreach_mul_(grads, batch / samples)
    return total * (batch / samples)


def pixel_count(value):
    """--max-pixels: a pixel count ("3211264"), or the same as a product ("1792x1792", "1792*1792")."""
    parts = str(value).lower().replace('*', 'x').split('x')
    try:
        sides = [int(p) for p in parts]
    except ValueError:
        sides = []
    n = math.prod(sides) if sides else 0
    if len(sides) not in (1, 2) or n < ReaderRecipe.min_pixels:
        raise argparse.ArgumentTypeError(
            f'{value!r}: a pixel count is expected, e.g. 3211264 or 1792x1792 (not a side length), at least the '
            f'tower\'s minimum of {ReaderRecipe.min_pixels} (448 x 448)')
    return n


def smallest_pixels(value):
    """--min-pixels: as --max-pixels, but any count from one feature (32 x 32) up to the default max_pixels."""
    parts = str(value).lower().replace('*', 'x').split('x')
    n = math.prod(int(p) for p in parts) if len(parts) in (1, 2) and all(p.strip().isdigit() for p in parts) else 0
    if not FEATURE_PIXELS <= n <= ReaderRecipe.max_pixels:
        raise argparse.ArgumentTypeError(f'{value!r}: a pixel count is expected, e.g. 451584 or 672x672 (not a side '
                                         f'length), from {FEATURE_PIXELS} to {ReaderRecipe.max_pixels}')
    return n


def keep_checkpoint_pixels(recipe, ck_recipe, tower=None, largest=True, smallest=True):
    """--resume without --max-pixels (largest) or --min-pixels (smallest): the run keeps that end of the pixel budget
    its checkpoint was trained with (max_pixels and the k_large that goes with it, min_pixels), instead of falling
    back to the default. Updates the recipe and the tower's processor in place. Returns whether anything changed (a
    checkpoint at this recipe's budget: nothing)."""
    ck_recipe = ck_recipe or {}
    mp = ck_recipe.get('max_pixels', recipe.max_pixels) if largest else recipe.max_pixels
    lo = ck_recipe.get('min_pixels', recipe.min_pixels) if smallest else recipe.min_pixels
    if (mp, lo) == (recipe.max_pixels, recipe.min_pixels):
        return False
    if mp != recipe.max_pixels:
        recipe.max_pixels = mp
        recipe.k_large = ck_recipe.get('k_large', recipe.largest_image_features)
    recipe.min_pixels = lo
    if tower is not None:
        tower.set_pixels(recipe.min_pixels, recipe.max_pixels)
    return True


def lr_at(step, total, peak, warmup, start=0, floor=0.1):
    """Linear warm-up, then cosine to `floor` (10%) of the peak at `total`. start: the step the schedule begins at (a
    restart of a resumed run, --lr-from; warmup counts from there); steps before it get the first warm-up step's."""
    step, total = max(0, step - start), total - start
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def grow_lora(model, opt, rank):
    """Grow the image-position LoRA rank: trained directions kept, new A rows random, new B columns zero (the output
    is unchanged at first); the LoRA group restarts its Adam state."""
    old = model.reader.lora
    grp = next(g for g in opt.param_groups if any(p is old.A_r for p in g['params']))
    for p in grp['params']:
        opt.state.pop(p, None)
    r0 = old.rank
    model.enable_lora(rank)
    new = model.reader.lora
    with torch.no_grad():
        for (n, p_new), (_, p_old) in zip(new.named_parameters(), old.named_parameters()):
            if n.startswith('A_'):
                p_new[:, :r0] = p_old
            elif n.startswith('B_'):
                p_new.zero_()
                p_new[:, :, :r0] = p_old
            else:
                p_new.copy_(p_old)
    grp['params'] = list(new.parameters())
    print(f'image-position LoRA grown from rank {r0} to {new.rank}', flush=True)


def grow_prefix(model, opt, n):
    """Grow the learned prefix: trained vectors kept, newline-initialised ones appended; the prefix group restarts
    its Adam state."""
    grp = next(g for g in opt.param_groups if g['params'][0] is model.reader.prefix)
    old = model.reader.prefix.detach().clone()
    opt.state.pop(grp['params'][0], None)
    model.enable_prefix(n)
    with torch.no_grad():
        model.reader.prefix[:old.shape[0]] = old.to(model.reader.prefix.dtype)
    grp['params'] = [model.reader.prefix]
    print(f'learned prefix grown from {old.shape[0]} to {n} vectors', flush=True)


def order_groups(opt, reader):
    """The optimizer's optional groups in their fixed order after the reader's two: LoRA, prefix, image boundary,
    second-look LoRA, comparison of images, mark of the conversation before the message.
    A checkpoint's optimizer state is matched to the groups by position, and a resumed run builds the groups its
    checkpoint has in this order before loading it; so a group that is new on resume, added after the loaded ones,
    moves to its place here (the optimizer's per-parameter state follows the parameters, not the positions)."""
    heads = [None if reader.lora is None else reader.lora.A_r, reader.prefix,
             None if reader.boundary is None else reader.boundary.open,
             None if reader.look2_lora is None else reader.look2_lora.A_r,
             None if reader.changes is None else reader.changes.inner.weight, reader.past]
    opt.param_groups[2:] = sorted(opt.param_groups[2:],
                                  key=lambda g: next(i for i, p in enumerate(heads) if g['params'][0] is p))


def init_options(argv):
    """What --init stands for when it names an exported directory: {option: value} of its RWKV weights, its tower and the input
    format its reader was trained on ({} for a training checkpoint or without --init). What follows the reader's weights
    (LoRA, prefix, boundary vectors, comparison of images) is not an option here: ``load_reader`` brings it."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument('--init')
    path = ap.parse_known_args(argv)[0].init
    if not path or not os.path.isdir(path):
        return {}
    from .export import read_config, resolve
    cfg = read_config(path)
    r = ReaderRecipe(**cfg['recipe'])
    return dict(rwkv=resolve(path, cfg['text_model']), qwen=resolve(path, cfg['vision_tower']), two_look=r.two_look_k,
                question_after=int(r.question_after), lora_skip_second=int(r.lora_skip_second), look2_pass=int(r.look2_pass),
                image_numbers=int(r.image_numbers), reread_strip=r.reread_strip or None, context=r.context,
                min_pixels=r.min_pixels, max_pixels=r.max_pixels)


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True, help='comma-separated parquet globs, "glob@N" = sampling weight N')
    ap.add_argument('--out', required=True)
    ap.add_argument('--rwkv', help='official RWKV-7 .pth (or an rwkvtune model directory); required without --init DIR')
    ap.add_argument('--qwen', help='Qwen3.5-0.8B directory (the vision tower is taken from it); required without --init DIR')
    ap.add_argument('--steps', type=int, default=2000, help='length of the learning-rate schedule')
    ap.add_argument('--stop-at', type=int, default=0, help='stop at this step (the schedule still uses --steps)')
    ap.add_argument('--batch', type=int, default=64, help='samples per optimizer step')
    ap.add_argument('--micro-batches', type=int, default=0,
                    help='micro-batches per optimizer step and process, whatever number of samples they hold, instead of '
                         'filling --batch. Under --token-budget they cost about the same, so data-parallel processes '
                         'finish a step together; filling --batch leaves the one that drew short samples waiting for '
                         'the one that drew long ones (a tenth of the time with 30 samples per process). The step is '
                         'the mean over the samples it got (0: off)')
    ap.add_argument('--overlap-backward', type=int, default=0, metavar='US',
                    help="launch a micro-batch's backward in a thread during the next one's forward (utils/overlap.py; the "
                         'same gradients, some more memory: the forward pass waits for the backward pass while more than '
                         f'{OVERLAP_MEMORY_SHARE:.0%}'.replace('%', '%%') + " of the GPU's is allocated). US: how long, in "
                         'microseconds, one of the two threads may hold the Python interpreter while the other waits for '
                         'it (0: off)')
    ap.add_argument('--token-budget', type=int, default=8000, help='micro-batch size x longest sequence (est. tokens)')
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--warmup', type=float, default=0.03, help='share of --steps (with --lr-from: of the steps after it)')
    ap.add_argument('--lr-from', type=int, default=0, help='step the learning-rate schedule starts at: a restart of a resumed run '
                    '(warm-up, then cosine to --steps); 0: the run\'s first step')
    ap.add_argument('--lr-floor', type=float, default=0.1, help='final learning rate as a share of the peak')
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--len-power', type=float, default=0.5, help='per-sample loss = sum CE / n**p')
    ap.add_argument('--grad-ckpt', action='store_true', help='recompute RWKV blocks in backward for large micro-batches')
    ap.add_argument('--grad-ckpt-tokens', default='auto',
                    help='with --grad-ckpt: keep the RWKV activations of up to this many padded tokens per block; a '
                         'larger micro-batch recomputes only the (first) blocks that do not fit; "auto" picks it from '
                         'the GPU memory (1000 at 24 GB, 6000 at 48 GB, 13000 at 96 GB)')
    ap.add_argument('--no-tower-overlap', action='store_true',
                    help='run the vision tower in line (default with CUDA: one micro-batch ahead on a side stream)')
    ap.add_argument('--no-state', action='store_true', help='turn the state channel off')
    ap.add_argument('--two-look', type=int, default=144, help='tokens of the second, state-conditioned read (0 = off)')
    ap.add_argument('--question-after', type=int, default=1, help='1: the question again after the image ("qiq")')
    ap.add_argument('--lora-skip-second', type=int, default=1, help='1: the second look runs the original weights')
    ap.add_argument('--lora-rank', type=int, default=0, help='image-position LoRA rank (0 = off; grows on resume)')
    ap.add_argument('--lora-lr-mult', type=float, default=1.0)
    ap.add_argument('--look2-lora-rank', type=int, default=0, help='rank of the second look\'s own LoRA, image positions '
                    'too (0 = off: the second look runs the original weights; from zero on resume)')
    ap.add_argument('--look2-lora-lr-mult', type=float, default=None, help='default: --lora-lr-mult')
    ap.add_argument('--look2-pass', type=int, choices=(0, 1), default=None, help='condition the second look on an RWKV pass '
                    'over question + first look (1, the default of a new run) or on the question pass (0)')
    ap.add_argument('--turn-power', type=float, default=None, metavar='Q', help='weigh the T answers of a multi-turn row '
                    'one by one: their sum / T ** Q (default: all their tokens as one answer)')
    ap.add_argument('--multi-single', nargs='+', default=[], metavar='SHARE[:REGEX]', help='rows of independent questions (kind multi) '
                    'whose image is read with a question: this share asks that question alone, of the shards whose name REGEX '
                    'finds (the first one that does counts; without it all of them). Default: every question, in turn')
    ap.add_argument('--robust-loss', default=None, metavar='huber:K|gce:Q', help='bound the loss of target tokens the model '
                    'finds nearly impossible (wrong labels, questions out of reach): huber:0.05 is linear below a probability '
                    'of 0.05 (default: cross-entropy; rwkvtune.utils.robust_loss)')
    ap.add_argument('--prefix', type=int, default=0, help='learned prefix vectors of image samples (grows on resume)')
    ap.add_argument('--prefix-lr-mult', type=float, default=1.0)
    ap.add_argument('--boundary', action='store_true',
                    help='learned vectors as the inputs at the image delimiters ("\\n<image>", "</image>": one per '
                         'token, shared by all images), starting as the tokens\' embeddings; a checkpoint that has '
                         'them keeps them')
    ap.add_argument('--boundary-lr-mult', type=float, default=1.0)
    ap.add_argument('--blind-frac', type=float, default=0.0,
                    help='share of image samples in the image-first format, the reader not seeing the question')
    ap.add_argument('--reread-frac', type=float, default=0.0,
                    help='share of the image-first samples (--blind-frac) laid out in the re-read format instead: the '
                         'image(s) read blind, the question, the image(s) read again with it, the question again '
                         '(rwkvserve\'s render(reread=True)); --blind-frac 0.4 --reread-frac 0.5: 20%% of image '
                         'samples')
    ap.add_argument('--reread-by', nargs='+', default=[], metavar='SHARE:REGEX',
                    help='for the shards whose name REGEX finds, this share in place of --reread-frac (1: their images '
                         'are never read only before the question). Several: the first one that matches a shard counts')
    ap.add_argument('--reread-strip', type=int, default=None, metavar='W',
                    help='the second reading of the re-read samples in vertical strips of W columns, each strip row by '
                         'row (1: column by column). Default: 0 = off, row by row as every other reading, or with '
                         '--resume the checkpoint\'s')
    ap.add_argument('--think-open', nargs='+', default=[], metavar='SHARE:REGEX',
                    help='of the direct rows whose shard name REGEX finds, this share is asked with thinking on: the '
                         'think block open and closed at once, then the answer. Several: the first one that matches a '
                         'shard counts')
    ap.add_argument('--mc-shuffle', type=float, default=0.5, help='share of multiple-choice samples with shuffled options')
    ap.add_argument('--dense-k', default='', help='regex on shard file names: text-dense sources, trained mostly unpooled')
    ap.add_argument('--multi-k-cap', type=int, default=0,
                    help='multi-image samples: 0 = one K budget shared by the images (at most one large image\'s); N > 0 = '
                         'every image its own draw, at most N tokens (2026-12-19)')
    ap.add_argument('--multi-k-total', type=int, default=0,
                    help='multi-image samples: every image its own draw, at most an even share of N tokens (2352: two images '
                         'up to 1176 each, four up to 588), so that few images are read finely and many still fit')
    ap.add_argument('--max-pixels', type=pixel_count, default=None,
                    help='the tower\'s pixel budget per image, a pixel count as the recipe\'s max_pixels and '
                         'VRWKV_MAX_PIXELS, or a product: 3211264 = 1792x1792 (up to 3136 features per image). Default: '
                         '1344x1344 = 1806336 (1764 features), or with --resume the checkpoint\'s')
    ap.add_argument('--min-pixels', type=smallest_pixels, default=None,
                    help='images with fewer pixels are enlarged to this many, a pixel count or a product: 451584 = 672x672 '
                         '(441 features). Default: 448x448 (196 features), or with --resume the checkpoint\'s')
    ap.add_argument('--size-jitter', default=None, metavar='SHARE:AMOUNT',
                    help='this share of the pictures is given to the tower with sides up to AMOUNT longer or shorter than '
                         'usual, inside the pixel budget: 0.5:0.25 = half of them, by up to a quarter (default: off)')
    ap.add_argument('--among', nargs='+', default=[], metavar='SHARE:MOST[:REGEX]',
                    help='this share of the one-image rows is asked with its image among images of other rows, 2 to MOST in '
                         'all, the question naming its place; of the shards whose name REGEX finds (the first one that does '
                         'counts; without it all of them). 0.05:4 = one row in twenty (default: off)')
    ap.add_argument('--among-unnamed', type=float, default=0.0, metavar='SHARE',
                    help='this share of the --among rows keeps its question as it is instead of naming the image, among images of '
                         'other sources: the less the question says what it is about, the more often the image is the last '
                         'one (default: 0)')
    ap.add_argument('--image-numbers', type=int, choices=(0, 1), default=None,
                    help='1: the reader is told which image of a message with several it reads ("[Image 2 of 3]" before the '
                         'question). Default: 0, or with --resume the checkpoint\'s')
    ap.add_argument('--image-changes', action='store_true',
                    help='an image that shows the view of an earlier one of its message is read with what is different from it '
                         '(starts at zero; a checkpoint that has it keeps it)')
    ap.add_argument('--image-changes-lr-mult', type=float, default=1.0)
    ap.add_argument('--context', type=int, default=0, metavar='TOKENS',
                    help='the reader is given about this many tokens of the conversation before an image\'s message (0 = off: the '
                         'message alone; a checkpoint that has it keeps it)')
    ap.add_argument('--context-lr-mult', type=float, default=1.0)
    ap.add_argument('--followup', nargs='+', default=[], metavar='SHARE[:REGEX]',
                    help='this share of the rows with several questions (kinds multi and talk) asks a later one of them, the image '
                         'read again with it; of the shards whose name REGEX finds, the first one that does counts (default: off)')
    ap.add_argument('--later', type=float, default=0.0, metavar='SHARE',
                    help='this share of the samples gets its image a message after its question (default: 0)')
    ap.add_argument('--unrelated', default=None, metavar='SHARE[:MOST]',
                    help='this share of the samples comes later in a conversation about other things: one to MOST (3) turns of other '
                         'rows, as text, before its message (default: off)')
    ap.add_argument('--system', default=None, metavar='SHARE:FILE',
                    help='this share of the samples without a system message gets one of FILE, a JSON string a line (default: off)')
    ap.add_argument('--max-answer-chars', type=int, default=2000)
    ap.add_argument('--ema', type=float, default=0.0, help='decay of the moving average of the reader weights')
    ap.add_argument('--save-every', type=int, default=200)
    ap.add_argument('--sync-save', action='store_true',
                    help='stop training while a checkpoint is written (default: a thread writes a copy in host memory)')
    ap.add_argument('--log-every', type=int, default=10)
    ap.add_argument('--max-minutes', type=float, default=1e9)
    ap.add_argument('--resume', action='store_true', help='continue from <out>/last.pt when it exists')
    ap.add_argument('--init', default=None, help='reader weights to start from: a training checkpoint, or the directory of a '
                    'complete model, whose RWKV weights, tower and input format are then the defaults')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8, help='image decoding / preprocessing threads')
    ap.add_argument('--pp', type=int, default=1,
                    help='pipeline stages: the frozen RWKV\'s layers split over this many GPUs (torchrun processes; '
                         'N x pp processes also run N-way data parallel). 1 = off')
    ap.add_argument('--pp-split', default='',
                    help='layers per pipeline stage, e.g. "28,33" (all stages, or all but the last); default: balance '
                         'the memory, the tower, the reader and its optimizer state counted on stage 0')
    ap.add_argument('--pp-inflight', type=int, default=0,
                    help='micro-batches in flight in the pipeline (0 = 2 x --pp; 1 = one at a time); with more than '
                         'one, use --grad-ckpt: the stages before the last then recompute every micro-batch')
    try:
        own = init_options(argv)
    except (OSError, ValueError, TypeError, KeyError) as e:
        ap.error(f'--init: {e}')
    ap.set_defaults(**own)
    args = ap.parse_args(argv)
    if not args.rwkv or not args.qwen:
        ap.error('--rwkv and --qwen are required, or --init with the directory of a complete model')
    if not 0 <= args.reread_frac <= 1:
        ap.error('--reread-frac is a share, between 0 and 1')
    try:
        parse_multi_single(args.reread_by)
    except (ValueError, re.error) as e:
        ap.error(f'--reread-by: {e}')
    if (args.reread_frac or args.reread_by) and not args.blind_frac:
        ap.error('--reread-frac and --reread-by re-read image-first samples: they need --blind-frac')
    if args.reread_strip is not None and args.reread_strip < 0:
        ap.error('--reread-strip is a number of columns, 0 (off) or more')
    if args.reread_strip and not (args.reread_frac or args.reread_by) and not own.get('reread_strip'):
        ap.error('--reread-strip orders the second reading of the re-read samples: it needs --reread-frac')
    try:
        parse_think_open(args.think_open)
    except (ValueError, re.error) as e:
        ap.error(f'--think-open: {e}')
    try:
        parse_robust_loss(args.robust_loss)
    except ValueError as e:
        ap.error(f'--robust-loss: {e}')
    try:
        parse_multi_single(args.multi_single)
    except (ValueError, re.error) as e:
        ap.error(f'--multi-single: {e}')
    try:
        parse_multi_single(args.followup)
    except (ValueError, re.error) as e:
        ap.error(f'--followup: {e}')
    if not 0 <= args.later <= 1:
        ap.error('--later is a share, between 0 and 1')
    try:
        parse_unrelated(args.unrelated)
    except ValueError as e:
        ap.error(f'--unrelated: {e}')
    try:
        parse_system(args.system)
    except (ValueError, OSError) as e:
        ap.error(f'--system: {e}')
    if args.context < 0 or 0 < args.context < 32:
        ap.error('--context is a number of tokens, 0 (off) or at least 32')
    if args.size_jitter is not None:
        try:
            args.size_jitter = parse_size_jitter(args.size_jitter)
        except ValueError as e:
            ap.error(f'--size-jitter: {e}')
    if args.multi_k_total < 0 or args.multi_k_total and args.multi_k_cap:
        ap.error('--multi-k-total is a number of tokens shared evenly, instead of --multi-k-cap for each image')
    try:
        parse_among(args.among, args.among_unnamed)
    except (ValueError, re.error) as e:
        ap.error(f'--among: {e}')
    return args


def format_note(args):
    """The log line of the per-sample format choices (``data.SampleFormat``)."""
    note = (f'sample formats: mc-shuffle {args.mc_shuffle:g} | image first (reader blind) {args.blind_frac:g} of image '
            f'samples | reread {args.reread_frac:g} of those')
    if args.reread_frac:
        note += f' ({args.blind_frac * args.reread_frac:.1%} of image samples; both readings of an image use its one K)'
    if args.reread_by:
        note += ' | reread share by shard: ' + ', '.join(args.reread_by)
    if args.reread_strip and (args.reread_frac or args.reread_by):
        note += f' | second reading in strips of {args.reread_strip} columns'
    if args.think_open:
        note += ' | asked with thinking on, nothing to think: ' + ', '.join(args.think_open)
    if args.multi_single:
        note += ' | rows of independent questions with one question alone, unless the image comes first: ' + ', '.join(args.multi_single)
    if args.size_jitter:
        note += f' | {args.size_jitter[0]:g} of the images up to {args.size_jitter[1]:.0%} larger or smaller a side'
    if args.among:
        note += ' | one image asked about among images of other rows: ' + ', '.join(args.among)
        if args.among_unnamed:
            note += f', {args.among_unnamed:g} of them without saying which'
    if args.image_numbers:
        note += ' | the reader told which image of several it reads'
    if args.image_changes:
        note += ' | images compared with the earlier ones of the same view'
    if args.followup:
        note += ' | rows of several questions asked a later one, the image read again: ' + ', '.join(args.followup)
    if args.later:
        note += f' | {args.later:g} of the samples get the image a message after the question'
    if args.unrelated:
        note += f' | samples later in a conversation about other things (share[:most turns]): {args.unrelated}'
    if args.system:
        note += f' | samples given a system message (share:file): {args.system}'
    if args.context:
        note += f' | the reader given {args.context} tokens of the conversation before the message'
    return note


def main(argv=None):
    args = parse_args(argv)
    default_alloc_conf()
    # Data parallel under torchrun (2026-12-19, parallel.py); one process never imports torch.distributed.
    # Pipeline parallel (--pp, pipeline.py): rank / world below are this pipeline's replica index and the replica
    # count; the later stages only serve stage 0 and return.
    dp, rank, world, pipe = None, 0, 1, None
    if args.pp > 1:
        from .pipeline import Pipeline
        pipe = Pipeline(args)
        if pipe.stage:
            pipe.serve(args)
            return
        dp, rank, world = pipe.dp, pipe.dp_rank, pipe.dp_world
    elif int(os.environ.get('WORLD_SIZE', '1')) > 1:
        from .parallel import DataParallel
        dp = DataParallel()
        rank, world = dp.rank, dp.world
    assert args.batch % world == 0, f'--batch {args.batch} does not split over {world} processes'
    assert not (args.micro_batches and args.pp > 1), '--micro-batches does not work with --pp'
    assert not (args.overlap_backward and args.pp > 1), '--overlap-backward does not work with --pp'
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    random.seed(args.seed if dp is None else f'{args.seed}/{rank}')   # per-sample format draws differ by rank
    torch.manual_seed(args.seed)   # same reader initialisation on every rank (and broadcast from rank 0 below)
    recipe = ReaderRecipe(two_look_k=args.two_look, question_after=bool(args.question_after),
                          lora_skip_second=bool(args.lora_skip_second), reread_strip=args.reread_strip or 0,
                          look2_pass=args.look2_pass != 0, image_numbers=bool(args.image_numbers),
                          **pixel_budget(args.max_pixels, args.min_pixels))
    if pipe is None:
        model = build(args.rwkv, args.qwen, recipe)
    else:
        model = pipe.attach(build(args.rwkv, args.qwen, recipe, stage=pipe.bounds[0]))
    model.grad_ckpt_tokens, note = resolve_grad_ckpt_tokens(args.grad_ckpt_tokens, model.device)
    print('grad-ckpt: ' + (f'keep the RWKV activations of {model.grad_ckpt_tokens} padded tokens per block ({note}), '
                            f'recompute the blocks that do not fit' if args.grad_ckpt else 'off'), flush=True)

    # Optimizer groups, in this order (the checkpoint's optimizer state depends on it): reader weights with decay,
    # reader vectors without, then the LoRA group, the prefix group, the image boundary group (``order_groups``).
    params = [p for n, p in model.reader.named_parameters() if p.requires_grad and not n.startswith('lora.')]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': args.wd}, {'params': no_decay, 'weight_decay': 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)

    def add_lora_group():
        opt.add_param_group({'params': list(model.reader.lora.parameters()), 'weight_decay': 0.0,
                             'lr_mult': args.lora_lr_mult})
        print(f'image-position LoRA: rank {model.reader.lora.rank}, '
              f'{sum(p.numel() for p in model.reader.lora.parameters()) / 1e6:.1f}M parameters', flush=True)

    def add_prefix_group():
        opt.add_param_group({'params': [model.reader.prefix], 'weight_decay': 0.0, 'lr_mult': args.prefix_lr_mult})
        print(f'learned prefix: {model.reader.prefix.shape[0]} vectors', flush=True)

    def add_boundary_group():
        b = model.reader.boundary
        opt.add_param_group({'params': list(b.parameters()), 'weight_decay': 0.0, 'lr_mult': args.boundary_lr_mult})
        print(f'learned image boundary: {b.open.shape[0]} + {b.close.shape[0]} vectors', flush=True)

    def add_look2_group():
        a = model.reader.look2_lora
        if pipe is not None:   # the stages are sent the first look's LoRA only
            raise ValueError('a second-look LoRA is not supported with --pp')
        mult = args.lora_lr_mult if args.look2_lora_lr_mult is None else args.look2_lora_lr_mult
        opt.add_param_group({'params': list(a.parameters()), 'weight_decay': 0.0, 'lr_mult': mult})
        print(f'second-look LoRA: rank {a.rank}, {sum(p.numel() for p in a.parameters()) / 1e6:.1f}M parameters', flush=True)

    def add_changes_group():
        a = model.reader.changes
        opt.add_param_group({'params': list(a.parameters()), 'weight_decay': 0.0, 'lr_mult': args.image_changes_lr_mult})
        print(f'comparison of images of one view: {sum(p.numel() for p in a.parameters()) / 1e6:.1f}M parameters', flush=True)

    def add_context_group():
        opt.add_param_group({'params': [model.reader.past], 'weight_decay': 0.0, 'lr_mult': args.context_lr_mult})
        print(f'the reader is given the conversation before the message: {recipe.context} tokens', flush=True)

    step, ck = 0, None
    last = os.path.join(args.out, 'last.pt')
    if args.resume and os.path.exists(last):
        ck = load_reader(model, last, rank=args.lora_rank, ema=False)
        if keep_checkpoint_pixels(recipe, ck.get('recipe'), model.tower, args.max_pixels is None, args.min_pixels is None):
            print(f'pixel budget of the checkpoint kept: max_pixels {recipe.max_pixels}, min_pixels {recipe.min_pixels}',
                  flush=True)
        if args.reread_strip is None and (ck.get('recipe') or {}).get('reread_strip'):
            recipe.reread_strip = ck['recipe']['reread_strip']
            print(f'strip order of the checkpoint kept: reread_strip {recipe.reread_strip}', flush=True)
        if args.look2_pass is None and not (ck.get('recipe') or {}).get('look2_pass', True):
            recipe.look2_pass = False
            print('second look of the checkpoint kept: conditioned on the question pass', flush=True)
        if args.image_numbers is None and (ck.get('recipe') or {}).get('image_numbers'):
            recipe.image_numbers = True
            print('image numbers of the checkpoint kept: the reader is told which image of several it reads', flush=True)
        if 'recipe' in ck and ck['recipe'] != recipe.to_dict():
            print(f'note: checkpoint recipe {ck["recipe"]} differs from {recipe.to_dict()}', flush=True)
        had_lora = 'lora.A_r' in ck['reader']
        had_prefix = 'prefix' in ck['reader']
        had_boundary = 'boundary.open' in ck['reader']
        had_look2 = 'look2_lora.A_r' in ck['reader']
        had_changes = 'changes.out.weight' in ck['reader']
        had_context = 'past' in ck['reader']
        if had_lora:
            add_lora_group()
        if had_prefix:
            add_prefix_group()
        if had_boundary:
            add_boundary_group()
        if had_look2:
            add_look2_group()
        if had_changes:
            add_changes_group()
        if had_context:
            recipe.context = args.context or recipe.context
            add_context_group()
        opt.load_state_dict(ck['opt'])
        if args.prefix and not had_prefix:
            model.enable_prefix(args.prefix)
            add_prefix_group()
        elif had_prefix and args.prefix > model.reader.prefix.shape[0]:
            grow_prefix(model, opt, args.prefix)
        if had_lora and args.lora_rank > model.reader.lora.rank:
            grow_lora(model, opt, args.lora_rank)
        if model.reader.lora is not None and not had_lora:
            assert not had_prefix, 'a new LoRA group after an existing prefix group would break the group order'
            add_lora_group()
        if args.boundary and not had_boundary:   # new on resume: from the delimiter tokens' embeddings
            model.enable_boundary()
            add_boundary_group()
        if args.look2_lora_rank and not had_look2:   # new on resume: from zero, no output changes at first
            model.enable_look2_lora(args.look2_lora_rank)
            add_look2_group()
        if args.image_changes and not had_changes:   # new on resume: from zero, no output changes at first
            model.enable_changes()
            add_changes_group()
        if args.context and not had_context:   # new on resume: the mark from zero
            model.enable_context(args.context)
            add_context_group()
        order_groups(opt, model.reader)
        step = ck['step']
        print(f'resumed from step {step}', flush=True)
    else:
        if args.init:
            load_reader(model, args.init, rank=args.lora_rank)
        elif args.lora_rank:
            model.enable_lora(args.lora_rank)
        if model.reader.lora is not None:
            add_lora_group()
        if args.prefix and model.reader.prefix is None:
            model.enable_prefix(args.prefix)
        if model.reader.prefix is not None:
            add_prefix_group()
        if args.boundary and model.reader.boundary is None:
            model.enable_boundary()
        if model.reader.boundary is not None:
            add_boundary_group()
        if args.look2_lora_rank and model.reader.look2_lora is None:
            model.enable_look2_lora(args.look2_lora_rank)
        if model.reader.look2_lora is not None:
            add_look2_group()
        if args.image_changes and model.reader.changes is None:
            model.enable_changes()
        if model.reader.changes is not None:
            add_changes_group()
        if args.context and model.reader.past is None:
            model.enable_context(args.context)
        if model.reader.past is not None:
            recipe.context = args.context or recipe.context
            add_context_group()
    if dp is not None:   # every rank starts from rank 0's reader (the same seed already gives the same one)
        dp.broadcast_(model.reader.parameters())

    files = expand_mix(args.data, log=lambda m: print(m, flush=True))
    rows = iter(ShardStream(files, seed=args.seed + step, rank=rank, world=world))
    warmup = max(1, int(args.warmup * (args.steps - args.lr_from)))
    if args.lr_from:
        print(f'learning rate: schedule restarted at step {args.lr_from}, peak {args.lr:g}, warm-up {warmup} steps, cosine to '
              f'{args.lr * args.lr_floor:g} at step {args.steps}', flush=True)
    log = open(os.path.join(args.out, 'log.jsonl'), 'a') if rank == 0 else None
    model.reader.train()
    fmt = SampleFormat(args.mc_shuffle, args.blind_frac, args.max_answer_chars, args.reread_frac,
                       parse_think_open(args.think_open), parse_multi_single(args.multi_single), parse_among(args.among, args.among_unnamed),
                       parse_multi_single(args.followup), Later(args.later) if args.later else None,
                       parse_unrelated(args.unrelated), parse_system(args.system), parse_multi_single(args.reread_by))
    args.reread_strip = recipe.reread_strip   # the one in effect: in the log line and the checkpoints' args
    args.image_numbers = int(recipe.image_numbers)
    args.image_changes, args.context = recipe.image_changes, recipe.context
    print(format_note(args), flush=True)
    if recipe.max_pixels != ReaderRecipe.max_pixels:
        print(f'vision tower: pixel budget {recipe.max_pixels} per image (default {ReaderRecipe.max_pixels}), up to '
              f'{recipe.largest_image_features} features; inference K of large images {recipe.k_large}', flush=True)
    if recipe.min_pixels != ReaderRecipe.min_pixels:
        print(f'vision tower: images below {recipe.min_pixels} pixels are enlarged to it (default '
              f'{ReaderRecipe.min_pixels}), {recipe.min_pixels // FEATURE_PIXELS} features or more', flush=True)
    feed = prefetcher(rows, model.tower, fmt, args.token_budget, workers=args.workers, extra_k=args.two_look,
                      dense_re=re.compile(args.dense_k) if args.dense_k else None, multi_k_cap=args.multi_k_cap, multi_k_total=args.multi_k_total,
                      largest=recipe.largest_image_features, size_jitter=args.size_jitter)
    if torch.cuda.is_available() and not args.no_tower_overlap:
        feed = TowerAhead(feed, model)
    print('vision tower: ' + ('one micro-batch ahead on a side stream' if isinstance(feed, TowerAhead) else 'in line'),
          flush=True)

    # Moving average of the reader weights (--ema): evaluation and delivery use it. Only rank 0 saves, so only rank 0
    # keeps it (the weights it averages are the same on every rank).
    w_ema = None
    if args.ema and rank == 0:
        w_ema = {n: p.detach().clone() for n, p in model.reader.named_parameters()}
        if ck is not None and 'reader_ema' in ck:
            for n in w_ema:
                if n in ck['reader_ema']:
                    src = ck['reader_ema'][n]
                    if src.shape != w_ema[n].shape:   # grown prefix / LoRA rank: the new part starts at the weights
                        w_ema[n][tuple(slice(0, d) for d in src.shape)].copy_(src)
                    else:
                        w_ema[n].copy_(src)
            print('moving average restored from the checkpoint', flush=True)
        else:
            print(f'moving average starts from the current weights (decay {args.ema})', flush=True)
    ck = None
    saver = BackgroundSaver() if rank == 0 and not args.sync_save else None

    def save(path):
        out = {'reader': model.reader.state_dict(), 'opt': opt.state_dict(), 'step': step, 'args': vars(args),
               'recipe': recipe.to_dict()}
        if w_ema is not None:
            sd = dict(model.reader.state_dict())
            sd.update(w_ema)
            out['reader_ema'] = sd
        (save_whole if saver is None else saver.save)(out, path)

    trained = [p for g in opt.param_groups for p in g['params']]
    back = None
    if args.overlap_backward:
        back = BackwardThread(None if not torch.cuda.is_available() else
                              int(OVERLAP_MEMORY_SHARE * torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory))
        sys.setswitchinterval(args.overlap_backward * 1e-6)
    running, t0, tok, seq, smp = None, time.time(), 0, 0, 0
    while step < args.steps:
        for g in opt.param_groups:
            g['lr'] = lr_at(step, args.steps, args.lr, warmup, args.lr_from, args.lr_floor) * g.get('lr_mult', 1.0)
        opt.zero_grad(set_to_none=True)
        if pipe is None:
            total_t, *counts = accumulate(model, feed, args, args.batch // world, back)
        else:
            total_t, *counts = *pipe.step(model, feed, args, args.batch // world), args.batch // world
        if dp is not None:   # sum the step over the ranks: gradients, loss, counts; agree on the time limit
            total_t, counts, late = dp.reduce_step(trained, total_t, counts,
                                                   (time.time() - t_start) / 60 > args.max_minutes)
        if args.micro_batches:
            total_t = mean_over_samples(total_t, trained, args.batch, counts[2])
        tok += counts[0]
        seq += counts[1]
        smp += counts[2]
        total = total_t.item()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        if model.reader.lora is not None:
            torch.nn.utils.clip_grad_norm_(model.reader.lora.parameters(), 1.0)
        if model.reader.look2_lora is not None:
            torch.nn.utils.clip_grad_norm_(model.reader.look2_lora.parameters(), 1.0)
        if model.reader.changes is not None:
            torch.nn.utils.clip_grad_norm_(model.reader.changes.parameters(), 1.0)
        opt.step()
        step += 1
        if w_ema is not None:
            with torch.no_grad():
                for n, p in model.reader.named_parameters():
                    if n in w_ema:
                        w_ema[n].lerp_(p.detach(), 1 - args.ema)
        running = total if running is None else 0.98 * running + 0.02 * total
        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t0
            rec = {'step': step, 'loss': round(total, 4), 'ema': round(running, 4), 'gn': round(gn, 3),
                   'lr': opt.param_groups[0]['lr'],
                   'samples_s': round(smp / dt, 2) if step > 1 else None,
                   'seq_tok_s': round(seq / dt), 'ans_tok_s': round(tok / dt),
                   'gates': [round(math.tanh(x), 4) for x in model.reader.refine[0].gates.tolist()],
                   'mem_gb': round(torch.cuda.max_memory_allocated() / 2**30, 1),   # rank 0's
                   'min': round((time.time() - t_start) / 60, 1)}
            if back is not None and back.paused:   # rank 0's seconds of forward passes waiting for memory, so far
                rec['paused_s'] = round(back.paused, 1)
            if pipe is not None:   # every stage's peak (stage 0 first)
                rec['mem_gb_stages'] = [round(g, 1) for g in pipe.mem]
            print(json.dumps(rec), flush=True)
            if log:
                log.write(json.dumps(rec) + '\n')
                log.flush()
            t0, tok, seq, smp = time.time(), 0, 0, 0
        if step % args.save_every == 0:
            if dp is not None:   # the ranks' weights and optimizer state must be identical (one sum per tensor)
                dp.check_in_sync(model.reader, opt)
            if rank == 0:
                save(last)
        if args.stop_at and step >= args.stop_at:
            print('stop-at reached', flush=True)
            break
        if (late if dp is not None else (time.time() - t_start) / 60 > args.max_minutes):
            print('time limit reached', flush=True)
            break
    if rank == 0:
        save(last)
        torch.save({'reader': model.reader.state_dict(), 'step': step, 'args': vars(args), 'recipe': recipe.to_dict()},
                   os.path.join(args.out, f'reader-step{step}.pt'))
        if saver is not None:
            saver.wait()
    print('done', step, flush=True)
    if pipe is not None:
        pipe.close()
    elif dp is not None:
        dp.close()


if __name__ == '__main__':
    main()
