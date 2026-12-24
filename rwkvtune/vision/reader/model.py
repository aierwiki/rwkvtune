"""Vision RWKV with a question-first reader: frozen RWKV-7 + frozen Qwen3.5 tower + trainable reader.

Sequence of an image sample (with ``question_after``, the default: question, image, question):
  [P prefix vectors] "User: {q}" "\\n<image>" [K first-look embeddings][K2 second-look embeddings] "</image>"
  "\\n{q}" "\\n\\nAssistant: <think></think" ">" answer "\\n\\n"
A look asked for K tokens yields ``look_tokens(K, h, w)`` embeddings (the reader pools to an aspect-kept grid of about K
cells), so image positions are counted with ``image_tokens``, never with K itself.
Image-first format (the image arrives before any question; the reader does not see the question):
  [P] "User:" "\\n<image>" [...] "</image>" "\\n{q}" "\\n\\nAssistant: <think></think" ">" answer "\\n\\n"
Re-read format (fmt 'reread', 2026-12-21; the trainer's --reread-frac, rwkvserve's ``render(reread=True)``): the
image-first sequence, then what the question-first format puts after "User: {q}": the image once more, this time read
with the question, and the question again (not with the recipe's question_after off):
  [P] "User:" "\\n<image>" [blind read] "</image>" "\\n{q}" "\\n<image>" [read with q] "</image>" "\\n{q}"
  "\\n\\nAssistant: <think></think" ">" answer "\\n\\n"
The tower runs once per image, the reader twice (blind, then with q), both readings with the image's one K (as
inference reads both with the recipe's K); every image segment is a segment as in the other formats (boundary vectors,
LoRA on its first look, state-channel vectors at all its positions). Several images: every image blind, "\\n{q}", every
image with q, "\\n{q}" (``read_args`` lists the readings, ``assemble`` lays them out in that order).
Strip order (2026-12-22; the recipe's ``reread_strip`` W, the trainer's --reread-strip): RWKV reads an image row by row,
so the cells of one column (a table's, a chart's axis) are a whole row of tokens apart. With W > 0 the second reading
of the re-read format is laid out in vertical strips of W columns instead (``modules.strip_order``: strips left to
right, each row by row; W = 1: column by column), so the two readings of an image give both neighbourhoods. Only the
order changes: the reader's passes are the same and every first-look embedding moves together with its state-channel
vectors (``strip_readings``). The second look of that reading, a coarse overview at the end of its segment, stays row by
row, as do the blind reading and every other format. 0 (the default): nothing is reordered.
Without an image the sequence is the base model's own chat format, so text-only outputs are bit-identical.

Learned image boundary (2026-12-21; the reader's ``boundary``, the trainer's --boundary): the inputs at the positions
of "\\n<image>" and "</image>" are trained vectors instead of those tokens' embeddings, one per delimiter token (4 and
3 with the official tokenizer), the same for every image segment of every layout here (one image, several, image
first) and for the opener of the second-look pass. They start as the tokens' own embeddings, so every input is at first
what it was. The sequence, its token ids and every position stay as written here; the delimiter positions are text
positions as before (the original weights: the image-position LoRA and the state channel cover the image embeddings
only).

Thinking (2026-12-20; a sample with ``think``, the short reasoning that leads to its answer): the block is left open
and the reasoning, the closing tag and the answer are all targets:
  ... "\\n\\nAssistant: <think" ">" think "</think>" answer "\\n\\n"
(``target_ids``: the forced ">" on its own; the thinking with its closing tag as one string, the base model's own
tokenization of it; the answer and the stop on their own, the direct format's tokens after its ">"). This is the
prompt rwkvserve renders for a request with thinking on (``ReaderRunner.render(think=True)``), followed by what the
model is to write. A sample without ``think`` keeps the closed, empty block: nothing changes for it. In a multi-turn
sample the thinking belongs to the last answer; the earlier turns stay direct, as a served conversation carries its
earlier replies without their thinking.

Several images in one user message (a sample with ``images``, e.g. an agent's 2-4 screenshots), exactly as
rwkvserve's ``ReaderRunner.render`` serves them:
  [P] "User: {q}" ("\\n<image>" [K_i first look][K2 second look] "</image>") x n "\\n{q}" "\\n\\nAssistant: ..."
  [P] "User:" ("\\n<image>" [...] "</image>") x n "\\n{q}" "\\n\\nAssistant: ..."        (image first, blind)
The prefix comes once; every image is read on its own with the same question (no question when blind); the
image-position LoRA covers each image's first look (``lora_skip_second``); state-channel vectors are added at all
positions of every image. With the recipe's ``image_numbers`` the reader is told which image it reads: its question starts
with "[Image 2 of 3]" (``image_places``; blind: that alone). Without it the readings of a message's images differ in nothing but
the pixels, so of a question about the second one the reader cannot know which reading it is for. RWKV's sequence is the same
either way. With the recipe's ``image_changes`` the features of an image that shows the view of an earlier one of its message
again (screenshots around an action, two versions of a page) carry what is different from it (``modules.ImageChanges``), in
every reading. K per image: at inference the recipe's (``k_small`` / ``k_large``, as for one image); in
training ``multi_k``: one draw of the single-image rule for the images' total feature count (capped at one largest
image: ``largest_image_features`` of the recipe's max_pixels, 1764 at the default 1344 x 1344), split evenly, at least
64 per image (or the image's own feature count), so a sample's image tokens stay in the single-image range (each
image's K2 second-look tokens come on top, as at inference).

Resolution: the tower reads an image at its own size inside the recipe's pixel budget [min_pixels, max_pixels] (a
smaller image is enlarged to min_pixels, a larger one reduced to max_pixels), one
feature per 32 x 32 pixels, so one image has at most max_pixels / 1024 features (1344 x 1344: 1764; 1792 x 1792: 3136).
Everything that counts image tokens follows the image's actual feature grid; the two places that need the largest
possible count take it from the recipe (``multi_k``'s shared budget, and ``k_large``, which ``pixel_budget`` sets with
max_pixels so that large images stay unpooled at inference).

Passes per batch:
  1. RWKV reads "User: {q}" (no grad); every layer's output goes to the reader's question interface.
  2. Reader -> first look (K embeddings + state-channel vectors).
  3. Second look: RWKV reads "User: {q}\\n<image>" + first look (no grad); the reader, conditioned on that
     reading, adds K2 more embeddings.
  4. The full sequence from the zero state: image embeddings at image positions, state-channel vectors added
     to the residual stream there, image-position LoRA on the first look. Gradients reach the reader.
"""
import math
import os
import random
import re
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.utils.robust_loss import robust
from rwkvtune.utils.transfer import upload
from rwkvtune.models.rwkv7.model import blocks_to_recompute
from rwkvtune.models.rwkv7.packed import packing
from .modules import K_CHOICES, Reader, grid_for, look_tokens, strip_order

CHUNK = 16
IMG_OPEN, IMG_CLOSE = '\n<image>', '</image>'
ASSISTANT = '\n\nAssistant: <think></think'
ASSISTANT_THINK = '\n\nAssistant: <think'
THINK_CLOSE = '</think>'
STOP = '\n\n'


class Cut(str):
    """An answer that was cut at a length limit: it goes on, so no stop is trained after it (``target_ids``)."""


SMALL_IMAGE_FEATURES = 400
REREAD = 'reread'   # the re-read format: image first (read blind), then the image(s) once more, read with the question
FOLLOWUP = 'followup'   # a later question about the image(s) of the conversation's first message, read again with it


@dataclass
class ReaderRecipe:
    """Everything that fixes the input format; stored with exported checkpoints and checked on load."""
    answer_prefix: str = '>'
    question_after: bool = True       # "qiq": the question again right after the image
    two_look_k: int = 144             # tokens of the second, state-conditioned read (0 = off)
    lora_skip_second: bool = True     # the second look goes through the original weights
    k_small: int = 400                # inference K for small images (<= 400 tower features): unpooled
    k_large: int = 1764               # inference K for large images (1344 x 1344 at most): unpooled
    min_pixels: int = 448 * 448
    max_pixels: int = 1344 * 1344     # the tower's pixel budget per image (a pixel count); see pixel_budget
    boundary: bool = False            # the image delimiters' inputs are the reader's learned boundary vectors
    reread_strip: int = 0             # columns per strip of a re-read's second reading (0 = row by row)
    look2_pass: bool = True           # the second look is conditioned on an RWKV pass over question + first look;
                                      # False: on the question pass, as the first look (one RWKV pass less)
    image_numbers: bool = False       # the reader is told which image of a message with several it reads (image_places)
    image_changes: bool = False       # an image of an earlier one's view is read with what is different (modules.ImageChanges)
    context: int = 0                  # the reader is given the conversation before the image's message, about this many tokens
    #                                   of it (VisionReaderRWKV.context_ids; 0: the message alone)

    def to_dict(self):
        d = asdict(self)
        for k in ('boundary', 'reread_strip', 'image_numbers', 'image_changes', 'context'):   # off is not written: recipes stay as they were
            if not d[k]:
                del d[k]
        if d['look2_pass']:   # likewise: the default is not written
            del d['look2_pass']
        return d

    @property
    def largest_image_features(self):
        """Most tower features one image can have under this recipe's max_pixels."""
        return largest_image_features(self.max_pixels)


def clean_question(q):
    return re.sub(r'\n{2,}', '\n', q.replace('\r\n', '\n')).strip()


def pick_k(n_features, rng=random, train=True, k_small=144, k_large=576, dense=False):
    """Training: random K, large images biased to large K. Inference: fixed per size class.
    dense=True (training, text-dense sources): mostly unpooled."""
    small = n_features <= SMALL_IMAGE_FEATURES
    if not train:
        return min(k_small if small else k_large, n_features)
    if dense:
        if small:
            return n_features if rng.random() < 0.7 else min(rng.choice((144, 256)), n_features)
        return min(rng.choices((576, 1024, n_features), (1.0, 2.0, 2.0))[0], n_features)
    choices = [k for k in K_CHOICES if k <= max(n_features, K_CHOICES[0])]
    weights = [1.0] * len(choices) if small else [2.0, 3.0, 3.0, 2.0][:len(choices)]
    return min(rng.choices(choices, weights)[0], n_features)


LARGEST_IMAGE_FEATURES = 1764   # one image at the default max_pixels (1344 x 1344), one feature per 32 x 32 pixels
MULTI_K_MIN = 64                # training K floor per image of a multi-image sample
FEATURE_PIXELS = 32 * 32        # pixels of one tower feature (Qwen3.5: patch 16, 2 x 2 merge)


def largest_image_features(max_pixels):
    """Most features the tower gives one image under the pixel budget max_pixels (``ReaderRecipe.max_pixels``): the
    processor fits the image, sides in multiples of 32, into max_pixels, and there is one feature per 32 x 32 pixels.
    1344 x 1344 -> 1764 (LARGEST_IMAGE_FEATURES), 1792 x 1792 -> 3136."""
    return int(max_pixels) // FEATURE_PIXELS


def pixel_budget(max_pixels=None, min_pixels=None):
    """The ReaderRecipe fields of a tower pixel budget (the trainer's --max-pixels and --min-pixels, pixel counts):
    max_pixels, and k_large = all features of the largest image, so large images are still read unpooled at inference
    (the meaning of the default 1764 at 1344 x 1344); min_pixels, the size smaller images are enlarged to. None: that
    field's default is left alone."""
    out = {} if max_pixels is None else {'max_pixels': int(max_pixels), 'k_large': largest_image_features(max_pixels)}
    if min_pixels is not None:
        out['min_pixels'] = int(min_pixels)
    return out


def split_k(budget, n_features):
    """A total K budget split evenly over several images: at least MULTI_K_MIN each, never above an image's own
    feature count."""
    per = max(MULTI_K_MIN, budget // len(n_features))
    return [min(per, n) for n in n_features]


def multi_k(n_features, rng=random, dense=False, per_image_cap=0, largest=LARGEST_IMAGE_FEATURES):
    """Training K of each image of a multi-image sample (list of feature counts).

    per_image_cap 0 (the default): one ``pick_k`` draw for the images' total feature count, capped at one largest
    image, then ``split_k``. The sample's first-look tokens stay in the range of a single image's (64 to `largest`),
    with a floor of 64 per image. largest: the features of one largest image, ``largest_image_features`` of the
    recipe's max_pixels (default: 1764, the default 1344 x 1344 budget).
    per_image_cap > 0 (2026-12-19): every image its own ``pick_k`` draw, as a single image of that size, capped at
    per_image_cap. With the shared budget a 4-image sample saw at most 441 tokens per image, and the multi-image
    probe showed the cross-image tasks need resolution (144 -> 441 tokens per image: diff_code 11 -> 28 %) but
    gain nothing above 441 at inference (49.2 % at 400 / 1764): the reader never learned to use more."""
    if per_image_cap > 0:
        return [min(pick_k(n, rng, dense=dense), per_image_cap, n) for n in n_features]
    return split_k(pick_k(min(sum(n_features), largest), rng, dense=dense), n_features)


def sample_images(b):
    """The images of a batch sample, in order: ``b['images']`` (several), ``[b['image']]`` or []."""
    ims = b.get('images')
    if ims:
        return list(ims)
    return [] if b.get('image') is None else [b['image']]


def readings(fmt):
    """How often the format reads every image of a sample: 2 for the re-read format (blind, then with the question) and for a
    follow-up question (with the first question, then with this one), else 1."""
    return 2 if fmt in (REREAD, FOLLOWUP) else 1


def image_places(n):
    """What the reader is told before the question of each of a message's n images (the recipe's ``image_numbers``); an image
    on its own: nothing."""
    return [f'[Image {i} of {n}]' for i in range(1, n + 1)] if n > 1 else [''] * n


def placed(question, place):
    """The question as the reader gets it: behind the place of its image (``image_places``), if there is one."""
    return f'{place} {question}'.rstrip() if place else question


def target_tokens(n, tmask):
    """Answer tokens a sample's loss counts: all n targets, or a multi-turn sample's assistant tokens (at least 1)."""
    return n if tmask is None else max(1, sum(tmask))


def turn_spans(mask):
    """[(start, end)] of the runs of ones in a multi-turn target mask: one run per answer."""
    edges = [i for i in range(len(mask) + 1) if bool(mask[i] if i < len(mask) else 0) != bool(mask[i - 1] if i else 0)]
    return list(zip(edges[::2], edges[1::2]))


def answer_loss(logits_fn, h, tgt, idx, tmasks, len_power, turn_power=None, robust_loss=None):
    """The training loss from the last block's output h [B, T, C] (``VisionReaderRWKV.loss``; with pipeline parallel
    the last stage's): per sample the answer tokens' summed CE / n_tokens**len_power, mean over the batch.
    tgt: per sample (target start, length); idx [B, T] token ids; tmasks: per sample None or the multi-turn mask.
    turn_power: weigh the answers of a multi-turn sample one by one, sum over its T answers of CE / n_tokens**len_power,
    / T**turn_power (0: every answer counts as a sample of its own, 1: their mean). None: all its answer tokens as
    one answer, i.e. eight short answers weigh about 1.7 times one.
    robust_loss: "huber:K" or "gce:Q", every token's CE with a bounded tail (``utils.robust_loss``); None: CE.
    Returns (loss, answer tokens)."""
    losses, ntok = [], 0
    for i, (s, n) in enumerate(tgt):
        if tmasks[i] is None:
            logits, want = logits_fn(h[i, s - 1:s - 1 + n]).float(), idx[i, s:s + n]
            ce = (robust(F.cross_entropy(logits, want, reduction='none'), robust_loss).sum() if robust_loss
                  else F.cross_entropy(logits, want, reduction='sum'))
        else:   # multi-turn: only the assistant tokens count (between two answers there may be the image once more)
            spans = turn_spans(tmasks[i])
            at = upload(torch.tensor([s + j for a, b in spans for j in range(a, b)]), h.device)
            ce = robust(F.cross_entropy(logits_fn(h[i].index_select(0, at - 1)).float(), idx[i].index_select(0, at), reduction='none'),
                        robust_loss)
            if turn_power is not None:
                sizes = [b - a for a, b in spans]
                losses.append(sum(c.sum() / k ** len_power for c, k in zip(ce.split(sizes), sizes)) / len(spans) ** turn_power)
                ntok += target_tokens(n, tmasks[i])
                continue
            ce = ce.sum()
        nt = target_tokens(n, tmasks[i])
        losses.append(ce / nt ** len_power)  # 0.5: InternVL-style sqrt; 1.0: per-sample mean
        ntok += nt
    return torch.stack(losses).mean(), ntok


def reader_state_dict(ck, ema=True):
    """The reader weights of a training checkpoint (the moving average when present and ema)."""
    return ck['reader_ema'] if ema and 'reader_ema' in ck else ck['reader']


def load_reader(model, path_or_ck, rank=0, ema=True):
    """Load reader weights from a training checkpoint (path or dict) or an exported directory. Enables the prefix, the image
    boundary vectors, the comparison of images, the conversation before the message and the image-position LoRA when the
    checkpoint has them (or the LoRA from zero when rank > 0 and it has none).
    Returns the dict."""
    if not isinstance(path_or_ck, dict) and os.path.isdir(path_or_ck):
        from .export import as_checkpoint
        path_or_ck = as_checkpoint(path_or_ck)
    ck = path_or_ck if isinstance(path_or_ck, dict) else torch.load(
        path_or_ck, map_location=model.device, weights_only=False)
    sd = reader_state_dict(ck, ema)
    if any(k.startswith('vocab.') for k in sd):
        raise ValueError('Checkpoints with the experimental vocabulary head are not supported')
    if 'prefix' in sd and model.reader.prefix is None:
        model.reader.enable_prefix(sd['prefix'])
    if 'boundary.open' in sd and model.reader.boundary is None:
        model.enable_boundary((sd['boundary.open'], sd['boundary.close']))
    had = 'lora.A_r' in sd
    rank = sd['lora.A_r'].shape[1] if had else rank
    if rank and model.reader.lora is None:
        model.enable_lora(rank)
    if 'look2_lora.A_r' in sd and model.reader.look2_lora is None:
        model.enable_look2_lora(sd['look2_lora.A_r'].shape[1])
    if 'changes.out.weight' in sd and model.reader.changes is None:
        model.enable_changes()
    if 'past' in sd and model.reader.past is None:
        model.enable_context(ck['recipe']['context'])
    missing, unexpected = model.reader.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith(('lora.', 'prefix', 'boundary.', 'look2_lora.', 'changes.', 'past')) for k in missing), (
        missing[:4], unexpected[:4])
    assert not (had and any(k.startswith('lora.') for k in missing)), missing[:4]
    return ck


class VisionReaderRWKV(nn.Module):
    def __init__(self, rwkv, tower, tokenizer, reader=None, recipe=None):
        """rwkv: rwkvtune RWKV7Model (frozen, bf16); tower: reader.tower.Tower; tokenizer: official RWKV
        tokenizer (encode / decode / decodeBytes)."""
        super().__init__()
        self.rwkv, self.tower, self.tok = rwkv, tower, tokenizer
        self.rwkv.requires_grad_(False)
        cfg = rwkv.config
        self.reader = reader or Reader(cfg.n_layer, cfg.n_embd, tower.out_dim if tower else 1024)
        self.recipe = recipe or ReaderRecipe()
        # grad_ckpt='auto' keeps at most the RWKV activations of this many (padded) tokens per block: a larger micro-batch
        # recomputes the blocks that do not fit in backward. 9000 fits a 40-48 GB GPU at token budget 4000; larger GPUs
        # raise it (the trainer's --grad-ckpt-tokens auto, see train.auto_grad_ckpt_tokens) and skip most recomputation
        # (~15% of a step).
        self.grad_ckpt_tokens = 9000
        enc = tokenizer.encode
        self.ids_open, self.ids_close, self.ids_asst = enc(IMG_OPEN), enc(IMG_CLOSE), enc(ASSISTANT)
        self.ids_asst_think = enc(ASSISTANT_THINK)   # the think block left open (a sample with thinking)
        if self.reader.boundary is not None:   # a reader that came with its boundary vectors (an exported directory)
            self._check_boundary(self.reader.boundary.open, self.reader.boundary.close)

    @property
    def device(self):
        return self.rwkv.emb.weight.device

    @property
    def two_look_k(self):
        return self.recipe.two_look_k

    @property
    def largest_image_features(self):
        """Most tower features one image can have under the recipe's max_pixels (1764 at the default)."""
        return self.recipe.largest_image_features

    def inference_k(self, n_features):
        """K asked of the first look at inference: the recipe's fixed K per size class (as rwkvserve serves it)."""
        r = self.recipe
        return pick_k(n_features, train=False, k_small=r.k_small, k_large=r.k_large)

    def second_look_k(self, n_features):
        """K asked of the second look (0: off)."""
        return min(self.two_look_k, n_features) if self.two_look_k else 0

    def image_tokens(self, h, w, K=None):
        """(first look, second look) embeddings ``read_images`` returns for an h x w tower grid read with K (default
        ``inference_k``): ``look_tokens`` of the K of each look, the counts the reader itself produces."""
        K = self.inference_k(h * w) if K is None else K
        K2 = self.second_look_k(h * w)
        return look_tokens(K, h, w), look_tokens(K2, h, w) if K2 else 0

    def embed(self, idx):
        return self.rwkv.emb(idx)

    def logits(self, h):
        return self.rwkv.head(self.rwkv.ln_out(h))

    def run_rwkv(self, x, img=None, grad_ckpt=False, dtype=None, grad_ckpt_layers=None, lengths=None):
        """Full-sequence pass (training kernel), returns the last block's output [B, T, C]. dtype: input precision
        (the answer pass feeds bf16, as the training kernel computes in bf16 anyway). lengths: steps of every sequence;
        nothing behind them is used, so the padding may be left out (``models/rwkv7/packed.py``)."""
        training = {} if grad_ckpt_layers is None else {'grad_ckpt_layers': grad_ckpt_layers}   # rwkvserve's model has
        if lengths is not None and packing(self.rwkv):                                           # neither
            training['lengths'] = lengths
        with torch.autocast('cuda', enabled=False):
            return self.rwkv.forward_from_embeddings(x.to(dtype or self.rwkv.emb.weight.dtype), img=img,
                                                     grad_ckpt=grad_ckpt, return_hidden=True, **training)

    def enable_prefix(self, n):
        """n prefix vectors, initialised as the embedding of a newline (nearly neutral for the frozen model)."""
        nl = self.tok.encode('\n')[0]
        self.reader.enable_prefix(self.embed(torch.full((n,), nl, dtype=torch.long, device=self.device)))
        return self.reader.prefix

    def enable_boundary(self, init=None):
        """Learned image boundary vectors (``modules.ImageBoundary``), one per token of "\\n<image>" and of
        "</image>". init None: those tokens' own embeddings, so every input is what it was until they are trained;
        else (open, close) vectors, e.g. a checkpoint's. The recipe records them."""
        if init is None:
            ids = lambda t: torch.tensor(t, dtype=torch.long, device=self.device)   # noqa: E731
            init = self.embed(ids(self.ids_open)), self.embed(ids(self.ids_close))
        self._check_boundary(*init)
        self.reader.enable_boundary(*init)
        self.recipe.boundary = True
        return self.reader.boundary

    def enable_context(self, tokens):
        """The reader is given about ``tokens`` tokens of the conversation before an image's message (``context_ids``), marked by
        a learned vector that starts at zero (``Reader.mark_past``). The recipe records it."""
        self.recipe.context = tokens
        return self.reader.enable_past()

    def enable_changes(self):
        """Images compared with the earlier ones of their message (``modules.ImageChanges``), from zero: no output changes at
        first. The recipe records it."""
        self.recipe.image_changes = True
        return self.reader.enable_changes()

    def _check_boundary(self, opening, closing):
        """One vector per delimiter token: the sequence keeps every position."""
        got, want = (opening.shape[0], closing.shape[0]), (len(self.ids_open), len(self.ids_close))
        if got != want:
            raise ValueError(f'{got} image boundary vectors (open, close) for delimiters of {want} tokens')

    def put_boundary(self, x, opens, closes):
        """x [B, T, C] with the learned boundary vectors as the inputs of the image delimiters. opens / closes:
        (row, first position) of every "\\n<image>" / "</image>" in x; all of them get the same vectors."""
        b = self.reader.boundary
        bi, ti, vals = [], [], []
        for spans, vec in ((opens, b.open), (closes, b.close)):
            n = vec.shape[0]
            for i, s in spans:
                bi += [i] * n
                ti += range(s, s + n)
            vals.append(vec.repeat(len(spans), 1))
        return x.index_put(tuple(upload(torch.tensor([bi, ti]), x.device)), torch.cat(vals).to(x.dtype))

    def enable_lora(self, rank):
        cfg = self.rwkv.config
        return self.reader.enable_lora(cfg.n_layer, cfg.n_embd, self.rwkv.blocks[0].ffn.key.weight.shape[0], rank)

    def enable_look2_lora(self, rank):
        """The second look's own adapter, from zero: no output changes at first. Needs a second look that the first
        look's LoRA leaves alone (recipe.lora_skip_second)."""
        if not (self.two_look_k and self.recipe.lora_skip_second):
            raise ValueError('a second-look LoRA needs two_look_k > 0 and lora_skip_second')
        cfg = self.rwkv.config
        return self.reader.enable_look2_lora(cfg.n_layer, cfg.n_embd, self.rwkv.blocks[0].ffn.key.weight.shape[0], rank)

    # ---------------------------------------------------------------- sequences
    def prompt_parts(self, question, has_image, fmt=None, think=False):
        """(before the image, image opener, after the image) token ids; fmt: None (recipe default), 'qiq',
        'image_first', 'plain' (question only before the image) or 'reread' (image_first's part before the first
        reading, the recipe default's part after the second one; ``reread_middle`` goes between the readings).
        think: the assistant marker leaves the think block open ("\\n\\nAssistant: <think") instead of closing it
        empty."""
        q = self.tok.encode('User: ' + clean_question(question))
        asst = self.ids_asst_think if think else self.ids_asst
        if not has_image:
            return q, None, asst
        if fmt == REREAD:
            return self.tok.encode('User:'), self.ids_open, self.prompt_parts(question, True, None, think)[2]
        if fmt is None:
            fmt = 'qiq' if self.recipe.question_after else 'plain'
        if fmt == 'image_first':
            q = clean_question(question)   # a later message may be the image alone
            return self.tok.encode('User:'), self.ids_open, self.ids_close + (self.tok.encode('\n' + q) if q else []) + asst
        if fmt == 'qiq':
            return (q, self.ids_open,
                    self.ids_close + self.tok.encode('\n' + clean_question(question)) + asst)
        return q, self.ids_open, self.ids_close + asst

    def reread_middle(self, question):
        """Token ids between the two readings of the re-read format: the end of the blind reading's last segment and
        the question ("</image>" "\\n{q}", as image_first has them after its image)."""
        return self.ids_close + self.tok.encode('\n' + clean_question(question))

    def turn_ids(self, question, answer):
        """Token ids of an earlier turn as text: a user message (nothing of its images; '' if it was images alone) and its answer,
        without thinking."""
        return (self.tok.encode(('User: ' + clean_question(question)).rstrip()) + list(self.ids_asst)
                + self.tok.encode(self.recipe.answer_prefix) + self.tok.encode(clean_question(answer) + STOP))

    def system_ids(self, text):
        """Token ids of a system message, which stands before everything else of a conversation."""
        return self.tok.encode('System: ' + clean_question(text) + STOP)

    def context_ids(self, history):
        """What the reader is given of the conversation before an image's message: token ids of the earlier turns [(question,
        answer)] as text (``turn_ids``), the latest one and those before it while all of them stay within the recipe's
        ``context`` tokens. A longer text keeps its beginning and its end, half of that number each."""
        limit, out = self.recipe.context, []

        def short(text):
            ids = self.tok.encode(clean_question(text))
            return text if len(ids) <= limit else (self.tok.decode(ids[:limit // 2]) + ' ... ' + self.tok.decode(ids[-(limit // 2):]))
        for q, a in reversed(history):
            turn = self.turn_ids(short(q), short(a))
            if out and len(out) + len(turn) > limit:
                break
            out = turn + out
        return out

    def target_ids(self, answer, think=None):
        """Target token ids of an answer: the forced prefix, the answer and the stop. think (a nonempty text; the
        assistant marker is then the open one): the thinking with its closing tag goes in between, as one string
        (the base model's own tokenization: "... 27." + "</think>" is ".</" "think" ">"). The answer and the stop
        are encoded on their own in both cases, so they are the same tokens after the ">" of "</think>" as after
        the forced ">" of the direct format (an answer like "-5" is not merged into the tag as ">-" "5").
        think '' (not None): the open block is closed at once. The closing tag is encoded on its own after the
        forced ">", as rwkvserve's prompt with thinking on ends in that ">" and the model writes the tag next; the
        direct format's "<think></think" has the tokens "></" instead, which such a prompt never contains.
        An answer that was cut at a length limit (``Cut``) gets no stop: it would teach to end in the middle of a line."""
        # prefix encoded on its own, exactly as generation forces it
        prefix = self.tok.encode(self.recipe.answer_prefix)
        if think is not None:
            prefix = prefix + self.tok.encode(think + THINK_CLOSE)
        return prefix + self.tok.encode(str(answer) if isinstance(answer, Cut) else answer + STOP)

    # ---------------------------------------------------------------- reader
    def _question_ids(self, questions):
        return [self.tok.encode('User: ' + clean_question(q)) for q in questions]

    def reading_ids(self, questions, blind=None, places=None, contexts=None):
        """(token ids of the question pass per reading, per reading how many of them are the conversation before its message or
        None): what the reader is told, see ``read_images``."""
        if blind:
            questions = ['' if b else q for q, b in zip(questions, blind)]
        if places:
            questions = [placed(q, p) for q, p in zip(questions, places)]
        q_ids = self._question_ids(questions)
        if not contexts:
            return q_ids, None
        return [list(c) + list(ids) for c, ids in zip(contexts, q_ids)], [len(c) for c in contexts]

    def read_images(self, questions, grids, Ks, blind=None, strips=None, places=None, contexts=None):
        """Passes 1-3. Returns (embeds list [K_i (+K2), C], state list per state layer of lists [K_i, C]).
        blind: per-image flags; True = the reader does not see the question (the image came first).
        strips: per-image strip widths (``strip_readings``; None: every reading row by row).
        places: per-image texts the reader sees before the question, also of a blind reading (``image_places``; None: none).
        contexts: per-image token ids of the conversation before the image's message (``context_ids``), which the reader is
        given first, also with a blind reading: an image that comes after its question, in a later message, is read for it
        (None: none)."""
        q_ids, past = self.reading_ids(questions, blind, places, contexts)
        idx, mask = self.question_batch(q_ids)
        with torch.no_grad():
            ctx = ImageContext(collect=True)
            self.run_rwkv(self.embed(idx), ctx, lengths=[len(ids) for ids in q_ids])
        q, q_mask = self.reader.question(ctx.hidden, mask, past)
        embeds, state = self.reader(grids, Ks, q, q_mask)
        if self.two_look_k and self.recipe.look2_pass:
            embeds, state = self._second_look(q_ids, embeds, state, grids, past)
        elif self.two_look_k:
            embeds, state = self.join_looks(embeds, state, *self.reader(grids, self.second_look_ks(grids), q, q_mask))
        return self.strip_readings(embeds, state, grids, Ks, strips) if strips else (embeds, state)

    def strip_readings(self, embeds, state, grids, Ks, strips):
        """The readings (``read_images``' results) with the first look of reading i in strips of strips[i] columns
        (``modules.strip_order`` over the grid the reader pooled K to; 0: the reading as it is): the embeddings and,
        in the same order, the state-channel vectors of every layer. The second look keeps its place and its own
        row-by-row order."""
        embeds, state = list(embeds), [list(layer) for layer in state]
        for i, (g, K, W) in enumerate(zip(grids, Ks, strips)):
            e = embeds[i]
            order = strip_order(*grid_for(K, g.shape[0], g.shape[1]), W, device=e.device)
            if order is None:
                continue
            k2 = getattr(e, 'k2', 0)
            n = order.shape[0]
            assert n + k2 == e.shape[0], (n, k2, e.shape[0])
            order = torch.cat([order, torch.arange(n, n + k2, device=order.device)])
            embeds[i] = e.index_select(0, order)
            if hasattr(e, 'k2'):
                embeds[i].k2 = k2   # ``assemble`` takes the LoRA's end from it
            for layer in state:
                layer[i] = layer[i].index_select(0, order)
        return embeds, state

    def question_batch(self, q_ids):
        """Token ids [B, T] and mask of the question pass (pass 1), right-padded to a multiple of 16."""
        T = max(map(len, q_ids))
        T += (-T) % CHUNK
        idx = torch.zeros(len(q_ids), T, dtype=torch.long)
        mask = torch.zeros(len(q_ids), T, dtype=torch.bool)
        for i, ids in enumerate(q_ids):
            idx[i, :len(ids)] = torch.tensor(ids)
            mask[i, :len(ids)] = True
        return upload(idx, self.device), upload(mask, self.device)

    def _second_look(self, q_ids, embeds, state, grids, past=None):
        """RWKV reads question + first look (no grad); the reader, conditioned on that reading, takes
        `two_look_k` more tokens, appended to the image segment."""
        x, img, mask = self.second_look_inputs(q_ids, embeds)
        with torch.no_grad():
            ctx = ImageContext(mask=img, lora=self.reader.lora, collect=True, device=self.device)
            self.run_rwkv(x, ctx, lengths=[len(q) + len(self.ids_open) + e.shape[0] for q, e in zip(q_ids, embeds)])
        q2, m2 = self.reader.question(ctx.hidden, mask, past)
        e2, s2 = self.reader(grids, self.second_look_ks(grids), q2, m2)
        return self.join_looks(embeds, state, e2, s2)

    def second_look_inputs(self, q_ids, embeds):
        """Input of the second-look pass: (x [B, T, C] = question, image opener (the learned boundary vectors when
        the reader has them, as in the answer pass) and the first look's embeddings (detached), image-position mask
        [B, T] (on the host), attention mask [B, T])."""
        seqs = [list(q) + self.ids_open for q in q_ids]
        L = [len(s) + e.shape[0] for s, e in zip(seqs, embeds)]
        T = max(L)
        T += (-T) % CHUNK
        idx = torch.zeros(len(seqs), T, dtype=torch.long)
        mask, img = torch.zeros(len(seqs), T, dtype=torch.bool), torch.zeros(len(seqs), T, dtype=torch.bool)
        for i, s in enumerate(seqs):
            idx[i, :len(s)] = torch.tensor(s)
            mask[i, :L[i]] = True
            img[i, len(s):L[i]] = True
        with torch.no_grad():
            x = self.embed(upload(idx, self.device))
            if self.reader.boundary is not None:
                x = self.put_boundary(x, [(i, len(q)) for i, q in enumerate(q_ids)], [])
            for i, (s, e) in enumerate(zip(seqs, embeds)):
                x[i, len(s):L[i]] = e.detach().to(x.dtype)
        return x, img, upload(mask, self.device)

    def second_look_ks(self, grids):
        return [self.second_look_k(g.shape[0] * g.shape[1]) for g in grids]

    def join_looks(self, embeds, state, e2, s2):
        """The second look appended to each image's first look (embeddings and state-channel vectors)."""
        n1, n2 = [e.shape[0] for e in embeds], [e.shape[0] for e in e2]
        # Rows of (all first looks, all second looks) in the order (image 1: first look, second look; image 2: ...)
        rows = zip(torch.arange(sum(n1)).split(n1), torch.arange(sum(n1), sum(n1) + sum(n2)).split(n2))
        order = upload(torch.cat([r for pair in rows for r in pair]), embeds[0].device)
        join = lambda a, b: list(torch.cat([*a, *b]).index_select(0, order).split([i + j for i, j in zip(n1, n2)]))
        embeds = join(embeds, e2)
        for e, k in zip(embeds, n2):
            # The last k2 tokens of this image segment are the second look: the tokens the reader returned
            # (look_tokens(K2, h, w)), not K2 (until 12-18 it was K2, which moved the LoRA boundary for most grids).
            e.k2 = k
        return embeds, [join(a, b) for a, b in zip(state, s2)]

    # ---------------------------------------------------------------- batch assembly
    def assemble(self, items, embeds, state, pad=True):
        """items: dicts with 'question', 'has_image', optional 'n_images' (default 1), 'fmt', 'target' ids,
        'think' (True: the think block before the target is left open), multi-turn 'cont' / 'cont_mask', 'system' (the system
        message, first of all; the reader is not given it), 'history' ([(question, answer)]: the turns before
        the message, text only; fmt 'followup': the images came with the first one, laid out as an image-first
        message if 'blind', and its answer counts like the target).
        embeds / state: one entry per image reading, in order (several per item with
        n_images > 1: one "\\n<image>" ... "</image>" segment each; fmt 'reread': 2 x n_images, every image blind,
        then every image read with the question; fmt 'followup': 2 x n_images, every image with the first turn, then
        every image with the question). Returns (x [B, T, C], ImageContext or None,
        per-sample (target_start, target_len), lengths, idx); per-sample target masks in self._tgt_masks and
        per-sample image segments [(start, length)] in self._img_pos. pad=False: no right padding to 16.
        With learned boundary vectors (``enable_boundary``) x has them at the delimiter positions of every segment;
        idx keeps the delimiter tokens and no position moves."""
        dev = self.device
        C = self.rwkv.config.n_embd
        seqs, img_pos, tgt, masks = [], [], [], []
        opens, closes = [], []   # (row, first position) of every image delimiter: where the boundary vectors go
        starts = []              # the same of every message with images: where the prefix vectors go
        P = 0 if self.reader.prefix is None else self.reader.prefix.shape[0]
        j = 0
        for it in items:
            ids, pos, first = [], [], None

            def message(question, fmt, think=False):   # a user message with the images, up to the start of its answer
                nonlocal j
                pre, op, post = self.prompt_parts(question, True, fmt, think)
                starts.append((len(seqs), len(ids)))
                ids.extend([0] * P + list(pre))
                for reading in range(readings(fmt)):
                    if reading:   # re-read: the blind reading ends with "</image>" "\n{q}"; the images once more
                        closes.append((len(seqs), len(ids)))
                        ids.extend(self.reread_middle(question))
                    for m in range(it.get('n_images', 1)):
                        if m:   # "</image>" of the previous segment ("post" closes the last one)
                            closes.append((len(seqs), len(ids)))
                            ids.extend(self.ids_close)
                        opens.append((len(seqs), len(ids)))
                        ids.extend(op)
                        k = embeds[j].shape[0]
                        pos.append((len(ids), k))
                        ids.extend([0] * k)
                        j += 1
                closes.append((len(seqs), len(ids)))   # "post" starts with "</image>"
                ids.extend(post)

            history, fmt = list(it.get('history') or []), it.get('fmt')
            if it.get('system'):
                ids += self.system_ids(it['system'])
            if fmt == FOLLOWUP:   # the images' own message and its answer
                (q0, a0), history, fmt = history[0], history[1:], None
                message(q0, 'image_first' if it.get('blind') else None)
                first = (len(ids), self.target_ids(str(a0)))   # (the next message follows: always with its stop)
                ids += first[1]
            for q, a in history:
                ids += self.turn_ids(q, a)
            if it['has_image']:
                message(it['question'], fmt, bool(it.get('think')))
            else:
                pre, _, post = self.prompt_parts(it['question'], False, fmt, bool(it.get('think')))
                ids += list(pre) + list(post)
            t = list(it.get('target') or [])
            cont, cmask = it.get('cont') or [], it.get('cont_mask') or []
            counts = [1] * len(t) + list(cmask)
            start = len(ids)
            if first:   # both answers count, nothing between them does
                counts = [1] * len(first[1]) + [0] * (start - first[0] - len(first[1])) + counts
                start = first[0]
            tgt.append((start, len(counts)))
            masks.append(counts if cont or first else None)
            seqs.append(ids + t + list(cont))
            img_pos.append(pos)
        self._tgt_masks = masks
        self._img_pos = img_pos
        T = max(map(len, seqs))
        if pad:
            T += (-T) % CHUNK
        idx = torch.zeros(len(seqs), T, dtype=torch.long)
        for i, s in enumerate(seqs):
            idx[i, :len(s)] = torch.tensor(s)
        idx = upload(idx, dev)
        x = self.embed(idx)
        if P and starts:
            at = torch.tensor([[i for i, _ in starts for _ in range(P)], [s + n for _, s in starts for n in range(P)]])
            x = x.index_put(tuple(upload(at, dev)), self.reader.prefix.to(x.dtype).repeat(len(starts), 1))
        if self.reader.boundary is not None and opens:
            x = self.put_boundary(x, opens, closes)
        ctx = None
        if any(img_pos):
            bi, ti = [], []
            lora_mask = torch.zeros(len(seqs), T, dtype=torch.bool)   # the masks: on the host, ImageContext copies them
            for i, segs in enumerate(img_pos):
                for s, k in segs:
                    bi += [i] * k
                    ti += range(s, s + k)
                    lora_mask[i, s:s + k] = True
            bi, ti = upload(torch.tensor([bi, ti]), dev)
            x = x.index_put((bi, ti), torch.cat(embeds).to(x.dtype))
            look2 = None if self.reader.look2_lora is None else torch.zeros_like(lora_mask)
            if self.recipe.lora_skip_second and self.two_look_k:
                # the second look (coarse, question-and-state-conditioned) goes through the original weights, or
                # through its own adapter; the LoRA only writes the first, detailed look (of every image)
                j = 0
                for i, segs in enumerate(img_pos):
                    for s, k in segs:
                        k2 = embeds[j].k2   # AttributeError here means the embeds were rebuilt after reading
                        lora_mask[i, s + k - k2:s + k] = False
                        if look2 is not None:
                            look2[i, s + k - k2:s + k] = True
                        j += 1
            inject = None
            if state is not None:
                inject = {}
                for layer, vecs in zip(self.reader.state_layers, state):
                    z = torch.zeros(len(seqs), T, C, dtype=x.dtype, device=dev)
                    inject[layer] = z.index_put((bi, ti), torch.cat(vecs).to(x.dtype))
            ctx = ImageContext(mask=lora_mask, lora=self.reader.lora, inject=inject, mask2=look2,
                               lora2=self.reader.look2_lora, device=dev)
        return x, ctx, tgt, [len(s) for s in seqs], idx

    # ---------------------------------------------------------------- training loss
    def tower_grids(self, batch, prepared=None):
        """The frozen tower's feature grids for the images of `batch`, in order (None when it has no image).
        The one tower call of a training micro-batch: ``loss`` makes it unless the grids are passed in (the trainer
        runs it ahead on a side stream, see ``data.TowerAhead``)."""
        imgs = [im for b in batch for im in sample_images(b)]
        return self.tower(imgs, prepared=prepared) if imgs else None

    def image_ks(self, samples, grids, train=True):
        """K of every image of `samples` (each with at least one image), flat in order; grids flat in the same
        order. A sample's 'K': one image: its K; several: a list (one per image) or an int (a total, ``split_k``).
        Drawn when absent: training ``pick_k`` (one image) or ``multi_k`` (several); inference the recipe's K per
        image (``inference_k``), as rwkvserve serves it."""
        Ks, g = [], 0
        for b in samples:
            feats = [x.shape[0] * x.shape[1] for x in grids[g:g + len(sample_images(b))]]
            g += len(feats)
            k = b.get('K')
            if len(feats) == 1:
                k = k[0] if isinstance(k, (list, tuple)) else k
                Ks.append(k or (pick_k(feats[0]) if train else self.inference_k(feats[0])))
            elif isinstance(k, (list, tuple)):
                assert len(k) == len(feats), (len(k), len(feats))
                Ks += list(k)
            elif k:
                Ks += split_k(k, feats)
            elif train:
                Ks += multi_k(feats, largest=self.largest_image_features)
            else:
                Ks += [self.inference_k(f) for f in feats]
        return Ks

    def changed_grids(self, grids):
        """The grids of one message's images, in order, with what is different from the images before them when the reader
        compares images (``modules.ImageChanges``); else the grids themselves."""
        if self.reader.changes is None or len(grids) < 2:
            return grids
        return [self.reader.changes(g, grids[:i]) for i, g in enumerate(grids)]

    def read_args(self, samples, grids, train=True):
        """``read_images``' arguments for every image reading of `samples`: (questions, Ks, blind, grids), one entry
        per reading, each image read with its sample's question and format. One reading per image, in order; a
        re-read sample has two of each of its images (all blind, then all with the question), and so has a follow-up question
        (all with the first turn's question, or blind, then all with this one), both with the image's
        one K and its one grid (`grids`: one per image, as the tower made them; ``changed_grids``)."""
        reps = [len(sample_images(b)) for b in samples]
        assert len(grids) == sum(reps), (len(grids), sum(reps))
        Ks = self.image_ks(samples, grids, train)
        out_q, out_k, out_b, out_g = [], [], [], []
        g = 0
        for b, n in zip(samples, reps):
            fmt, own, q = b.get('fmt'), self.changed_grids(grids[g:g + n]), b['question']
            for q, blind in (((q, True), (q, False)) if fmt == REREAD else
                             ((b['history'][0][0], bool(b.get('blind'))), (q, False)) if fmt == FOLLOWUP else
                             ((q, fmt == 'image_first'),)):
                out_q += [q] * n
                out_k += Ks[g:g + n]
                out_b += [blind] * n
                out_g += own
            g += n
        return out_q, out_k, out_b, out_g

    def sample_strips(self, samples):
        """``read_images``' strips for the readings of `samples` (``read_args``' order): the recipe's reread_strip for
        every second reading of a sample's images, 0 for all others. None: none is in strips."""
        W, out = self.recipe.reread_strip, []
        for b in samples:
            n = len(sample_images(b))
            out += [0] * n + [W] * n * (readings(b.get('fmt')) - 1)
        return out if any(out) else None

    def sample_places(self, samples):
        """``read_images``' places for the readings of `samples` (``read_args``' order). None: the recipe has no
        ``image_numbers``, or no sample has several images."""
        if not self.recipe.image_numbers:
            return None
        out = [p for b in samples for p in image_places(len(sample_images(b))) * readings(b.get('fmt'))]
        return out if any(out) else None

    def sample_contexts(self, samples):
        """``read_images``' contexts for the readings of `samples` (``read_args``' order). None: the recipe has no ``context``,
        or no sample has a conversation before its images' message."""
        if not self.recipe.context or not any(b.get('history') for b in samples):
            return None
        out = []
        for b in samples:
            n, before = len(sample_images(b)), self.context_ids(b.get('history') or [])
            # a follow-up: the images' first message is the conversation's first
            out += [[]] * n + [before] * n if b.get('fmt') == FOLLOWUP else [before] * n * readings(b.get('fmt'))
        return out

    def read_samples(self, samples, grids, train=True):
        """``read_images`` for every image reading of `samples` (``read_args``), each read with its sample's question
        and format. Returns (embeds, state), one entry per reading in order."""
        questions, Ks, blind, grids = self.read_args(samples, grids, train)
        more = {'strips': self.sample_strips(samples), 'places': self.sample_places(samples),
                'contexts': self.sample_contexts(samples)}
        return self.read_images(questions, grids, Ks, blind=blind, **{k: v for k, v in more.items() if v})

    def loss_items(self, batch):
        """``assemble`` items of a training batch: question, image count, answer target ids, format, and the later
        turns of multi-turn samples (text positions only; only their assistant tokens count). The targets do not
        depend on the format (a re-read sample's are its answer's, and its thinking's, as in any other format).
        A sample with 'think' (the reasoning that leads to its answer): the think block of its last answer is left
        open and the target is the thinking, the closing tag, the answer and the stop, all counted (``target_ids``);
        the earlier answers of a multi-turn sample stay direct. A sample with 'think_open' and no thinking is laid
        out the same way with nothing to think: the block is open and the target closes it at once.
        A sample with 'history' has turns before its question, text only and not trained; fmt 'followup': the images came with
        the first of them, whose answer is trained as well (``assemble``). One with 'system' has that system message before
        everything else, not trained either."""
        items = []
        for b in batch:
            turns = b.get('turns') or []
            think = b.get('think') or ('' if b.get('think_open') else None)   # None: the closed, empty block
            first = None if turns else think   # the thinking belongs to the sample's last answer
            it = {'question': b['question'], 'has_image': bool(sample_images(b)), 'n_images': len(sample_images(b)),
                  'target': self.target_ids(str(b['answer']) if turns else b['answer'], first), 'fmt': b.get('fmt')}
            if first is not None:
                it['think'] = True
            if b.get('history'):
                it.update(history=b['history'], blind=b.get('blind'))
            if b.get('system'):
                it['system'] = b['system']
            if turns:   # multi-turn: later turns follow the first answer, text positions only
                cont, cmask = [], []
                for n, (q2, a2) in enumerate(turns):
                    th = think if n == len(turns) - 1 else None
                    u = self.tok.encode('User: ' + clean_question(q2)) + list(self.ids_asst if th is None
                                                                             else self.ids_asst_think)
                    a = self.target_ids(a2 if n == len(turns) - 1 else str(a2), th)
                    cont += u + a
                    cmask += [0] * len(u) + [1] * len(a)
                it['cont'], it['cont_mask'] = cont, cmask
            items.append(it)
        return items

    def loss(self, batch, use_state=True, grad_ckpt=True, prepared=None, len_power=0.5, grids=None, turn_power=None,
             robust_loss=None):
        """batch: list of dicts {question, image (PIL or None) or images (list of PIL, several images in one user
        message), answer, optional K, fmt, turns, system, history, blind, think, think_open (see ``loss_items``)}.
        grids: precomputed ``tower_grids(batch, prepared)`` (then the tower is not run here).
        Loss per sample = sum of answer-token CE / n_tokens**len_power (turn_power, robust_loss: see ``answer_loss``);
        mean over the batch."""
        imgs = [b for b in batch if sample_images(b)]
        embeds, state = [], None
        if imgs:
            if grids is None:
                grids = self.tower_grids(batch, prepared)
            embeds, state = self.read_samples(imgs, grids)
            if not use_state:
                state = None
        items = self.loss_items(batch)
        x, ctx, tgt, lengths, idx = self.assemble(items, embeds, state)
        layers = None
        if grad_ckpt == 'auto':  # recompute only the blocks whose activations do not fit the budget
            kept = sum(lengths) if packing(self.rwkv) else x.shape[0] * x.shape[1]   # positions a block keeps
            layers = blocks_to_recompute(kept, self.grad_ckpt_tokens, self.rwkv.config.n_layer)
        h = self.run_rwkv(x, ctx, grad_ckpt=bool(grad_ckpt), dtype=torch.bfloat16, grad_ckpt_layers=layers, lengths=lengths)
        loss, ntok = answer_loss(self.logits, h, tgt, idx, self._tgt_masks, len_power, turn_power, robust_loss)
        return loss, {'tokens': ntok, 'seq_tokens': x.shape[0] * x.shape[1]}

    # ---------------------------------------------------------------- generation
    @torch.no_grad()
    def prefill(self, item, embeds=None, state=None):
        """Stateful prefill of one sample (no right padding). item: {'question', 'has_image', optional 'n_images',
        'fmt', 'system', 'history', 'blind', 'think' (True: the think block is left open), 'target' (forced tokens, e.g. the answer
        prefix)}. embeds: one image's [K (+K2), C], or a list of them (one per image reading: two per image when fmt is
        'reread' or 'followup'); state: per state layer one image's vectors, or a list of them per reading.
        Returns (logits of the last position [V], RWKV state)."""
        several = isinstance(embeds, (list, tuple))
        if several:
            item = {**item, 'n_images': len(embeds) // readings(item.get('fmt'))}
        x, ctx, _, lens, _ = self.assemble(
            [item], (list(embeds) if several else [embeds]) if embeds is not None else [],
            None if state is None else [list(v) if several else [v] for v in state], pad=False)
        with torch.autocast('cuda', enabled=False):   # inputs in the RWKV's own dtype (bf16 when deployed)
            logits, st = self.rwkv.forward_from_embeddings_with_state(
                x[:, :lens[0]].to(self.rwkv.emb.weight.dtype), img=ctx, logits_to_keep=1)
        return logits[0, -1].float(), st

    @torch.no_grad()
    def generate(self, batch, max_new=32, use_state=True, think=False, think_new=256):
        """Greedy decoding with an RNN-mode state: one prefill per sample, then one batched step per token
        (the GPT-mode reference re-ran the whole prefix for every token). batch: list of {question, image or
        images, optional fmt, system, history, blind, K}. Returns a list of strings (the answer after </think> when think)."""
        imgs = [b for b in batch if sample_images(b)]
        embeds, state = [], None
        if imgs:
            grids = self.tower([im for b in imgs for im in sample_images(b)])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                embeds, state = self.read_samples(imgs, grids, train=False)
            if not use_state:
                state = None
        forced = self.tok.encode(self.recipe.answer_prefix)   # '>' closes '<think></think' (or '<think')
        logits, states, j = [], [], 0
        for b in batch:
            n = len(sample_images(b)) * readings(b.get('fmt'))   # this sample's readings (``read_samples``' order)
            has = n > 0
            e = None if not has else embeds[j] if n == 1 else embeds[j:j + n]
            st = None if (not has or state is None) else \
                [layer[j] if n == 1 else layer[j:j + n] for layer in state]
            # think: leave the think block open: the frozen RWKV reasons in text first
            lg, s = self.prefill({'question': b['question'], 'has_image': has, 'fmt': b.get('fmt'), 'history': b.get('history'),
                                  'system': b.get('system'), 'blind': b.get('blind'), 'think': think, 'target': forced}, e, st)
            j += n
            logits.append(lg)
            states.append(s)
        return self._decode(logits, states, think_new if think else max_new, think)

    def _decode(self, logits, states, max_new, think):
        """Batched greedy RNN decoding from per-sample states; finished samples leave the batch."""
        n = len(logits)
        out = [[] for _ in range(n)]
        done = [False] * n
        nxt = torch.stack(logits).argmax(-1).tolist()
        cat = lambda key, ss: torch.cat([s[key] for s in ss])   # per-sample states are [1, ...]
        st = [{k: cat(k, [s[li] for s in states]) for k in states[0][li]} for li in range(len(states[0]))]
        stop = STOP.encode()
        act = list(range(n))
        for _ in range(max_new):
            keep = []
            for row, (i, t) in enumerate(zip(act, nxt)):
                if t == 0:
                    done[i] = True
                    continue
                out[i].append(t)
                txt = self.tok.decodeBytes(out[i])
                if think:   # stop once the answer after </think> has ended (or is long)
                    k = txt.find(b'</think>')
                    after = txt[k + 8:] if k >= 0 else b''
                    if after.strip() and (after.endswith(stop) or len(after) > 160):
                        done[i] = True
                elif txt.endswith(stop):
                    done[i] = True
                if not done[i]:
                    keep.append(row)
            if not keep:
                break
            if len(keep) < len(act):
                sel = torch.tensor(keep, device=self.device)
                st = [{k: v.index_select(0, sel) for k, v in layer.items()} for layer in st]
                act = [act[r] for r in keep]
            ids = torch.tensor([[out[i][-1]] for i in act], device=self.device)
            with torch.autocast('cuda', enabled=False):
                lg, st = self.rwkv.forward_with_state(ids, st)
            nxt = lg[:, -1].float().argmax(-1).tolist()
        texts = [self.tok.decode(o) for o in out]
        if think:   # the answer is the first paragraph after </think>; an unclosed block counts as no answer
            self.last_thoughts = [t.split('</think>')[0][:400] for t in texts]
            return [t.split('</think>', 1)[1].strip().split(STOP)[0].strip() if '</think>' in t else '' for t in texts]
        return [t.split(STOP)[0].strip() for t in texts]
