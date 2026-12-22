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
positions of every image. K per image: at inference the recipe's (``k_small`` / ``k_large``, as for one image); in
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
  3. Second look: RWKV reads "User: {q}\\n<image>" + first look (no grad; with ``look2_state`` including its state
     channel, without which the states hardly know which cells matter); the reader, conditioned on that
     reading, adds K2 more embeddings. With ``recall`` N the N cells of the first look whose states in that pass
     say loudest "here is what is asked for" come once more in between (their embeddings as they are): what
     matters of a thousand tokens is then among the last ones the RWKV reads before it answers. With ``mark_places``
     they carry it where they stand: every cell of the first look learned vectors times how likely it is the place, so
     the answer pass knows at a cell, from its first block on, what only the whole picture could tell.
  4. The full sequence from the zero state: image embeddings at image positions, state-channel vectors added
     to the residual stream there, image-position LoRA on the first look. Gradients reach the reader.
"""
import math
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
from .modules import K_CHOICES, Reader, box_cells, grid_for, look_tokens, strip_order

CHUNK = 16
IMG_OPEN, IMG_CLOSE = '\n<image>', '</image>'
ASSISTANT = '\n\nAssistant: <think></think'
ASSISTANT_THINK = '\n\nAssistant: <think'
THINK_CLOSE = '</think>'
STOP = '\n\n'
SMALL_IMAGE_FEATURES = 400
REREAD = 'reread'   # the re-read format: image first (read blind), then the image(s) once more, read with the question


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
    look2_state: bool = False         # that pass is the answer pass' own beginning: with the first look's state channel and
                                      # the learned prefix
    recall: int = 0                   # cells of the first look given once more, those the RWKV's states of that pass
                                      # mark as the answer's place (``modules.PlaceHead``); 0 = off
    mark_places: bool = False         # the first look's cells carry how likely those states make each the answer's place

    def to_dict(self):
        d = asdict(self)
        for k in ('boundary', 'reread_strip', 'look2_state', 'recall', 'mark_places'):   # off is not written: recipes without the option stay as they were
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
    """How often the format reads every image of a sample: 2 for the re-read format (blind, then with the question),
    else 1."""
    return 2 if fmt == REREAD else 1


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
    def token_ce(logits, i, s, n):
        return robust(F.cross_entropy(logits, idx[i, s:s + n], reduction='none'), robust_loss)
    losses, ntok = [], 0
    for i, (s, n) in enumerate(tgt):
        logits = logits_fn(h[i, s - 1:s - 1 + n]).float()
        if tmasks[i] is None:
            ce = token_ce(logits, i, s, n).sum() if robust_loss else F.cross_entropy(logits, idx[i, s:s + n], reduction='sum')
        else:   # multi-turn: only the assistant tokens count
            m = upload(torch.tensor(tmasks[i], dtype=logits.dtype), logits.device)
            ce = token_ce(logits, i, s, n) * m
            if turn_power is not None:
                spans = turn_spans(tmasks[i])
                losses.append(sum(ce[a:b].sum() / (b - a) ** len_power for a, b in spans) / len(spans) ** turn_power)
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
    """Load reader weights from a training checkpoint (path or dict). Enables the prefix, the image boundary vectors
    and the image-position LoRA when the checkpoint has them (or the LoRA from zero when rank > 0 and it has none).
    Returns the dict."""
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
    if 'places.w' in sd and model.reader.places is None:
        model.reader.enable_places(sd['places.blocks'].tolist(), sd['places.mean'].shape[1], sd['places.w'].shape[1])
    if 'marks' in sd and model.reader.marks is None:
        model.reader.enable_marks(sd['marks'].shape[1])
    missing, unexpected = model.reader.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith(('lora.', 'prefix', 'boundary.', 'look2_lora.', 'places.', 'marks')) for k in missing), (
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
        self.place_log = 0.0   # ``place_loss``' sums since the trainer last took them
        self._look = None      # the last second look's pass, for the head: (its cells, the states)
        self._plain = None     # per reading of the training batch: its cells are not marked (``mark_cells``)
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

    def image_tokens(self, h, w, K=None, blind=False):
        """(first look, second look) embeddings ``read_images`` returns for an h x w tower grid read with K (default
        ``inference_k``): ``look_tokens`` of the K of each look, the counts the reader itself produces. The first count
        includes the recalled cells (``recipe.recall``; none in a blind reading)."""
        K = self.inference_k(h * w) if K is None else K
        K2 = self.second_look_k(h * w)
        first = look_tokens(K, h, w)
        return first + (0 if blind else self.recall_count(first)), look_tokens(K2, h, w) if K2 else 0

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
            return (self.tok.encode('User:'), self.ids_open,
                    self.ids_close + self.tok.encode('\n' + clean_question(question)) + asst)
        if fmt == 'qiq':
            return (q, self.ids_open,
                    self.ids_close + self.tok.encode('\n' + clean_question(question)) + asst)
        return q, self.ids_open, self.ids_close + asst

    def reread_middle(self, question):
        """Token ids between the two readings of the re-read format: the end of the blind reading's last segment and
        the question ("</image>" "\\n{q}", as image_first has them after its image)."""
        return self.ids_close + self.tok.encode('\n' + clean_question(question))

    def target_ids(self, answer, think=None):
        """Target token ids of an answer: the forced prefix, the answer and the stop. think (a nonempty text; the
        assistant marker is then the open one): the thinking with its closing tag goes in between, as one string
        (the base model's own tokenization: "... 27." + "</think>" is ".</" "think" ">"). The answer and the stop
        are encoded on their own in both cases, so they are the same tokens after the ">" of "</think>" as after
        the forced ">" of the direct format (an answer like "-5" is not merged into the tag as ">-" "5").
        think '' (not None): the open block is closed at once. The closing tag is encoded on its own after the
        forced ">", as rwkvserve's prompt with thinking on ends in that ">" and the model writes the tag next; the
        direct format's "<think></think" has the tokens "></" instead, which such a prompt never contains."""
        # prefix encoded on its own, exactly as generation forces it
        prefix = self.tok.encode(self.recipe.answer_prefix)
        if think is not None:
            prefix = prefix + self.tok.encode(think + THINK_CLOSE)
        return prefix + self.tok.encode(answer + STOP)

    # ---------------------------------------------------------------- reader
    def _question_ids(self, questions):
        return [self.tok.encode('User: ' + clean_question(q)) for q in questions]

    def read_images(self, questions, grids, Ks, blind=None, strips=None):
        """Passes 1-3. Returns (embeds list [K_i (+K2), C], state list per state layer of lists [K_i, C]).
        blind: per-image flags; True = the reader does not see the question (the image came first).
        strips: per-image strip widths (``strip_readings``; None: every reading row by row)."""
        if blind:
            questions = ['' if b else q for q, b in zip(questions, blind)]
        q_ids = self._question_ids(questions)
        idx, mask = self.question_batch(q_ids)
        with torch.no_grad():
            ctx = ImageContext(collect=True)
            self.run_rwkv(self.embed(idx), ctx, lengths=[len(ids) for ids in q_ids])
        q, q_mask = self.reader.question(ctx.hidden, mask)
        embeds, state = self.reader(grids, Ks, q, q_mask)
        if self.two_look_k and self.recipe.look2_pass:
            embeds, state = self._second_look(q_ids, embeds, state, grids, blind)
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
            assert n + getattr(e, 'recalled', 0) + k2 == e.shape[0], (n, k2, e.shape[0])
            order = torch.cat([order, torch.arange(n, e.shape[0], device=order.device)])
            embeds[i] = e.index_select(0, order)
            if hasattr(e, 'k2'):
                embeds[i].k2 = k2   # ``assemble`` takes the LoRA's end from it
                embeds[i].recalled = getattr(e, 'recalled', 0)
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

    def _second_look(self, q_ids, embeds, state, grids, blind=None):
        """RWKV reads question + first look (no grad); the reader, conditioned on that reading, takes
        `two_look_k` more tokens, appended to the image segment; before them come the recalled cells (``recall_cells``;
        none for a blind reading: the RWKV does not know yet what to look for)."""
        x, img, mask = self.second_look_inputs(q_ids, embeds)
        with torch.no_grad():
            inject = None
            if self.recipe.look2_state:
                at = tuple(upload(img.nonzero().T, self.device))   # one first look after the other, cell by cell
                inject = {layer: torch.zeros_like(x).index_put(at, torch.cat(vecs).to(x.dtype))
                          for layer, vecs in zip(self.reader.state_layers, state)}
            ctx = ImageContext(mask=img, lora=self.reader.lora, inject=inject, collect=True, device=self.device)
            starts = self.first_look_starts(q_ids)
            self.run_rwkv(x, ctx, lengths=[s + e.shape[0] for s, e in zip(starts, embeds)])
        q2, m2 = self.reader.question(ctx.hidden, mask)
        e2, s2 = self.reader(grids, self.second_look_ks(grids), q2, m2)
        head, recalled = self.reader.places, None
        if head is not None:   # where the cells of every first look are in this pass, and the states the head reads
            look = [(i, s, e.shape[0]) for i, (s, e) in enumerate(zip(starts, embeds))], [ctx.hidden[b - 1] for b in head.at]
            if torch.is_grad_enabled():
                self._look = look   # for ``place_loss``
        if (self.recipe.recall or self.recipe.mark_places) and head is None:
            raise ValueError('recall and marks need the head that says where the answer stands (Reader.places)')
        if self.recipe.recall:
            counts = [0 if blind and blind[i] else self.recall_count(e.shape[0]) for i, e in enumerate(embeds)]
            recalled = counts, self.recall_cells(*look, counts)
        if self.recipe.mark_places:
            plain = blind or [False] * len(embeds)
            if torch.is_grad_enabled() and self._plain is not None:
                plain = [a or b for a, b in zip(plain, self._plain)]
                self._plain = plain   # for ``place_loss``
            embeds, state = self.mark_cells(embeds, state, self.place_scores(*look), plain)
        return self.join_looks(embeds, state, e2, s2, recalled)

    @torch.no_grad()
    def place_scores(self, readings, states):
        """The ``PlaceHead``'s scores of the first looks' cells, one reading after the other. Per reading (row, first position,
        cells) of a pass over question and first look; states: the outputs [B, T, C] of the blocks the head reads."""
        rows = torch.arange(len(readings)).repeat_interleave(torch.tensor([k for *_, k in readings]))
        at = torch.cat([torch.arange(s, s + k) for _, s, k in readings])
        rows, at = upload(torch.stack([torch.tensor([i for i, *_ in readings])[rows], at]), self.device)
        return sum(self.reader.places(j, h[rows, at]) for j, h in enumerate(states))

    def mark_cells(self, embeds, state, scores, plain):
        """The first looks with every cell's likelihood of being the answer's place written on it: its share of the picture
        (softmax of the scores) on a log scale, 0 for the share all cells would have alike or less, 1 for all of it, times
        ``Reader.marks``. scores: ``place_scores``; plain: the readings that stay as they are (no question, or the training's
        choice). The cells the head is sure of get much, a few candidates each somewhat less, the page around them nothing."""
        n, V = [e.shape[0] for e in embeds], self.reader.marks
        how = [x.new_zeros(k) if off or k < 2 else (torch.log_softmax(x, 0) / math.log(k) + 1).clamp(min=0)
               for x, k, off in zip(scores.split(n), n, plain)]
        how = torch.cat(how)[:, None]
        put = lambda parts, v: list((torch.cat(list(parts)) + (how * v).to(parts[0].dtype)).split(n))   # noqa: E731
        return put(embeds, V[0]), [put(vecs, v) for vecs, v in zip(state, V[1:])]

    def recall_count(self, n_cells):
        """How many of a first look's cells are given once more: the recipe's number, at most a quarter of them."""
        return min(self.recipe.recall, n_cells // 4)

    @torch.no_grad()
    def recall_cells(self, readings, states, counts):
        """Per reading (row, first position, cells) of a pass over question and first look the counts[i] cells with the best
        scores of the ``PlaceHead``, in reading order: one tensor of numbers within their first look, one reading after the
        other. states: the outputs [B, T, C] of the blocks the head reads."""
        most = max(counts)
        if not most:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        rows = torch.arange(len(readings)).repeat_interleave(torch.tensor([k for *_, k in readings]))
        cols = torch.cat([torch.arange(k) for *_, k in readings])
        at = torch.cat([torch.arange(s, s + k) for _, s, k in readings])
        rows, cols, at = upload(torch.stack([rows, cols, at]), self.device)
        scores = sum(self.reader.places(j, h[rows, at]) for j, h in enumerate(states))
        table = scores.new_full((len(readings), max(k for *_, k in readings)), float('-inf')).index_put((rows, cols), scores)
        best = table.topk(most, dim=1).indices
        taken = upload(torch.arange(most)[None] < torch.tensor(counts)[:, None], self.device)
        # in reading order, those not taken behind all others
        best = best.masked_fill(~taken, table.shape[1]).sort(1).values
        return best[taken]

    def look_prefix(self):
        """Prefix vectors before the question in the second look's pass: the reader's with ``look2_state``, else none."""
        return self.reader.prefix.shape[0] if self.recipe.look2_state and self.reader.prefix is not None else 0

    def first_look_starts(self, q_ids):
        """Where the first look's cells start in the second look's pass."""
        return [self.look_prefix() + len(q) + len(self.ids_open) for q in q_ids]

    def second_look_inputs(self, q_ids, embeds):
        """Input of the second-look pass: (x [B, T, C] = question, image opener (the learned boundary vectors when
        the reader has them, as in the answer pass) and the first look's embeddings (detached), image-position mask
        [B, T] (on the host), attention mask [B, T]). With ``look2_state`` the prefix vectors come first, outside the
        attention mask: the RWKV reads them, the reader does not."""
        P = self.look_prefix()
        seqs = [[0] * P + list(q) + self.ids_open for q in q_ids]
        L = [len(s) + e.shape[0] for s, e in zip(seqs, embeds)]
        T = max(L)
        T += (-T) % CHUNK
        idx = torch.zeros(len(seqs), T, dtype=torch.long)
        mask, img = torch.zeros(len(seqs), T, dtype=torch.bool), torch.zeros(len(seqs), T, dtype=torch.bool)
        for i, s in enumerate(seqs):
            idx[i, :len(s)] = torch.tensor(s)
            mask[i, P:L[i]] = True
            img[i, len(s):L[i]] = True
        with torch.no_grad():
            x = self.embed(upload(idx, self.device))
            if P:
                x[:, :P] = self.reader.prefix.to(x.dtype)
            if self.reader.boundary is not None:
                x = self.put_boundary(x, [(i, P + len(q)) for i, q in enumerate(q_ids)], [])
            for i, (s, e) in enumerate(zip(seqs, embeds)):
                x[i, len(s):L[i]] = e.detach().to(x.dtype)
        return x, img, upload(mask, self.device)

    def second_look_ks(self, grids):
        return [self.second_look_k(g.shape[0] * g.shape[1]) for g in grids]

    def join_looks(self, embeds, state, e2, s2, recalled=None):
        """The second look appended to each image's first look (embeddings and state-channel vectors). recalled: (counts,
        cells) from ``recall_cells``: these rows of the first look once more in between."""
        n1, n2 = [e.shape[0] for e in embeds], [e.shape[0] for e in e2]
        again, cells = recalled or ([0] * len(n1), None)
        # Rows of (all first looks, all second looks) in the order (image 1: first look, second look; image 2: ...)
        rows = zip(torch.arange(sum(n1)).split(n1), (torch.full((k,), -1) for k in again), torch.arange(sum(n1), sum(n1) + sum(n2)).split(n2))
        order = torch.cat([r for part in rows for r in part])
        if cells is None or not cells.shape[0]:
            order = upload(order, embeds[0].device)
        else:
            start = torch.cat([torch.zeros(1, dtype=torch.long), torch.tensor(n1).cumsum(0)[:-1]]).repeat_interleave(torch.tensor(again))
            gaps, start = (order < 0).nonzero()[:, 0], upload(start, cells.device)
            order = upload(order, cells.device).index_put((upload(gaps, cells.device),), start + cells)
        join = lambda a, b: list(torch.cat([*a, *b]).index_select(0, order).split([i + r + j for i, r, j in zip(n1, again, n2)]))
        embeds = join(embeds, e2)
        for e, k, r in zip(embeds, n2, again):
            # The last k2 tokens of this image segment are the second look: the tokens the reader returned
            # (look_tokens(K2, h, w)), not K2 (until 12-18 it was K2, which moved the LoRA boundary for most grids).
            e.k2, e.recalled = k, r
        return embeds, [join(a, b) for a, b in zip(state, s2)]

    # ---------------------------------------------------------------- batch assembly
    def assemble(self, items, embeds, state, pad=True):
        """items: dicts with 'question', 'has_image', optional 'n_images' (default 1), 'fmt', 'target' ids,
        'think' (True: the think block before the target is left open), multi-turn 'cont' / 'cont_mask'.
        embeds / state: one entry per image reading, in order (several per item with
        n_images > 1: one "\\n<image>" ... "</image>" segment each; fmt 'reread': 2 x n_images, every image blind,
        then every image read with the question). Returns (x [B, T, C], ImageContext or None,
        per-sample (target_start, target_len), lengths, idx); per-sample target masks in self._tgt_masks and
        per-sample image segments [(start, length)] in self._img_pos. pad=False: no right padding to 16.
        With learned boundary vectors (``enable_boundary``) x has them at the delimiter positions of every segment;
        idx keeps the delimiter tokens and no position moves."""
        dev = self.device
        C = self.rwkv.config.n_embd
        seqs, img_pos, tgt, masks = [], [], [], []
        opens, closes = [], []   # (row, first position) of every image delimiter: where the boundary vectors go
        P = 0 if self.reader.prefix is None else self.reader.prefix.shape[0]
        j = 0
        for it in items:
            pre, op, post = self.prompt_parts(it['question'], it['has_image'], it.get('fmt'), bool(it.get('think')))
            ids = ([0] * P if it['has_image'] else []) + list(pre)
            pos = []
            if it['has_image']:
                for reading in range(readings(it.get('fmt'))):
                    if reading:   # re-read: the blind reading ends with "</image>" "\n{q}"; the images once more
                        closes.append((len(seqs), len(ids)))
                        ids += self.reread_middle(it['question'])
                    for m in range(it.get('n_images', 1)):
                        if m:   # "</image>" of the previous segment ("post" closes the last one)
                            closes.append((len(seqs), len(ids)))
                            ids += self.ids_close
                        opens.append((len(seqs), len(ids)))
                        ids += op
                        k = embeds[j].shape[0]
                        pos.append((len(ids), k))
                        ids += [0] * k
                        j += 1
                closes.append((len(seqs), len(ids)))   # "post" starts with "</image>"
                ids += post
            else:
                ids += post
            t = list(it.get('target') or [])
            cont, cmask = it.get('cont') or [], it.get('cont_mask') or []
            tgt.append((len(ids), len(t) + len(cont)))
            masks.append([1] * len(t) + list(cmask) if cont else None)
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
        if P:
            rows = [i for i, p in enumerate(img_pos) if p]
            if rows:
                at = torch.tensor([[i for i in rows for _ in range(P)], [*range(P)] * len(rows)])
                x = x.index_put(tuple(upload(at, dev)), self.reader.prefix.to(x.dtype).repeat(len(rows), 1))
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

    def read_args(self, samples, grids, train=True):
        """``read_images``' arguments for every image reading of `samples`: (questions, Ks, blind, grids), one entry
        per reading, each image read with its sample's question and format. One reading per image, in order; a
        re-read sample has two of each of its images (all blind, then all with the question), both with the image's
        one K and its one grid (`grids`: one per image, as the tower made them)."""
        reps = [len(sample_images(b)) for b in samples]
        assert len(grids) == sum(reps), (len(grids), sum(reps))
        Ks = self.image_ks(samples, grids, train)
        out_q, out_k, out_b, out_g = [], [], [], []
        g = 0
        for b, n in zip(samples, reps):
            fmt = b.get('fmt')
            for blind in ((True, False) if fmt == REREAD else (fmt == 'image_first',)):
                out_q += [b['question']] * n
                out_k += Ks[g:g + n]
                out_b += [blind] * n
                out_g += grids[g:g + n]
            g += n
        return out_q, out_k, out_b, out_g

    def sample_strips(self, samples):
        """``read_images``' strips for the readings of `samples` (``read_args``' order): the recipe's reread_strip for
        every reading with the question of a re-read sample, 0 for all others. None: none is in strips."""
        W, out = self.recipe.reread_strip, []
        for b in samples:
            n = len(sample_images(b))
            out += [0] * n + [W] * n if b.get('fmt') == REREAD else [0] * n
        return out if any(out) else None

    def read_samples(self, samples, grids, train=True):
        """``read_images`` for every image reading of `samples` (``read_args``), each read with its sample's question
        and format. Returns (embeds, state), one entry per reading in order."""
        questions, Ks, blind, grids = self.read_args(samples, grids, train)
        # Per reading, for ``place_loss``: the cells (rows, columns) of its first look, None where the question was not known
        self._asked_cells = [None if b else grid_for(K, *g.shape[:2]) for K, g, b in zip(Ks, grids, blind)]
        # Per reading: its cells stay unmarked (a training sample's 'plain'; ``mark_cells``)
        self._plain = [bool(b.get('plain')) for b in samples for _ in range(len(sample_images(b)) * readings(b.get('fmt')))]
        strips = self.sample_strips(samples)
        return self.read_images(questions, grids, Ks, blind=blind, **({'strips': strips} if strips else {}))

    def loss_items(self, batch):
        """``assemble`` items of a training batch: question, image count, answer target ids, format, and the later
        turns of multi-turn samples (text positions only; only their assistant tokens count). The targets do not
        depend on the format (a re-read sample's are its answer's, and its thinking's, as in any other format).
        A sample with 'think' (the reasoning that leads to its answer): the think block of its last answer is left
        open and the target is the thinking, the closing tag, the answer and the stop, all counted (``target_ids``);
        the earlier answers of a multi-turn sample stay direct. A sample with 'think_open' and no thinking is laid
        out the same way with nothing to think: the block is open and the target closes it at once."""
        items = []
        for b in batch:
            turns = b.get('turns') or []
            think = b.get('think') or ('' if b.get('think_open') else None)   # None: the closed, empty block
            first = None if turns else think   # the thinking belongs to the sample's last answer
            it = {'question': b['question'], 'has_image': bool(sample_images(b)), 'n_images': len(sample_images(b)),
                  'target': self.target_ids(b['answer'], first), 'fmt': b.get('fmt')}
            if first is not None:
                it['think'] = True
            if turns:   # multi-turn: later turns follow the first answer, text positions only
                cont, cmask = [], []
                for n, (q2, a2) in enumerate(turns):
                    th = think if n == len(turns) - 1 else None
                    u = self.tok.encode('User: ' + clean_question(q2)) + list(self.ids_asst if th is None
                                                                             else self.ids_asst_think)
                    a = self.target_ids(a2, th)
                    cont += u + a
                    cmask += [0] * len(u) + [1] * len(a)
                it['cont'], it['cont_mask'] = cont, cmask
            items.append(it)
        return items

    def placed(self, batch):
        """[(row, first position of the picture's first look, its cells (rows, columns), the reading's number, boxes)] of
        the samples of `batch` that say where on their picture the answer stands ('boxes'): one picture, read with the
        question (a re-read sample's second reading; in strips it is left out), as ``assemble`` has just laid them out. Of a
        picture and a part of it ('zoom') the picture."""
        out, j = [], 0
        for i, (b, segs) in enumerate(zip(batch, self._img_pos)):
            j, n = j + len(segs), len(sample_images(b))
            if b.get('boxes') and segs and (n == 1 or b.get('zoom')) and not (len(segs) > n and self.recipe.reread_strip):
                cells = self._asked_cells[j - n]
                if cells is not None:
                    out.append((i, segs[-n][0], cells, j - n, b['boxes']))
        return out

    def place_loss(self, placed, hidden, n):
        """How far the RWKV's states at the cells of the `placed` samples are from saying where the answer stands: per sample
        the cross-entropy between the ``PlaceHead``'s scores of the cells and the boxes, averaged over the head's blocks;
        their sum over n, the samples of the batch. hidden: the answer pass' outputs [B, T, C] by block. The same for the
        states of the second look's pass (``_look``; constants, so this part trains the head only): there the head also
        chooses the cells to recall or to mark. Marked cells say it already in the answer pass: such a sample has the second
        part only (``mark_places``; 'plain' samples have both). ``place_log`` counts for the trainer's log, of the pass that
        chooses: [cross-entropy, how often the best cell touches a box, the boxes' share in the best cells (as many as are
        recalled, else 48), samples]."""
        head, look, total, log = self.reader.places, self._look, [], []
        for i, s, (gh, gw), reading, boxes in placed:
            target = box_cells(boxes, gh, gw)
            if not target.any():
                continue
            target = upload(target, self.device)
            marked = self.recipe.mark_places and not self._plain[reading]
            passes = [] if marked else [[head(j, hidden[b - 1][i, s:s + gh * gw]) for j, b in enumerate(head.at)]]
            if look is not None:
                row, first, k = look[0][reading]
                passes.append([head(j, h[row, first:first + k]) for j, h in enumerate(look[1])])
            ce = [-sum((target * torch.log_softmax(x, 0)).sum() for x in scores) / len(scores) for scores in passes]
            total.append(sum(ce))
            with torch.no_grad():
                best = sum(passes[-1]).topk(self.recall_count(gh * gw) or min(48, gh * gw)).indices
                log.append(torch.stack([ce[-1], (target[best[0]] > 0).float(), target[best].sum(), target.new_ones(())]))
        if not total:
            return None
        self.place_log = self.place_log + torch.stack(log).sum(0)
        return torch.stack(total).sum() / n

    @torch.no_grad()
    def fit_places(self, batches, most=60000):
        """The whitening of a new ``PlaceHead`` from the RWKV's states at the pictures of some micro-batches (as ``loss``
        gets them: (batch, prepared, grids))."""
        head, got = self.reader.places, None
        for batch, prepared, grids in batches:
            imgs = [b for b in batch if sample_images(b)]
            if not imgs:
                continue
            embeds, state = self.read_samples(imgs, grids if grids is not None else self.tower_grids(batch, prepared))
            x, ctx, _, lengths, _ = self.assemble(self.loss_items(batch), embeds, state)
            ctx.collect([b - 1 for b in head.at])
            self.run_rwkv(x, ctx, dtype=torch.bfloat16, lengths=lengths)
            segs = [(i, s) for i, segs in enumerate(self._img_pos) for s, _ in segs]
            at = [(i, p) for (i, s), cells in zip(segs, self._asked_cells) if cells for p in range(s, s + cells[0] * cells[1])]
            if not at:
                continue
            at = upload(torch.tensor(random.Random(0).sample(at, min(len(at), 6000))).T, self.device)
            part = [ctx.hidden[b - 1][at[0], at[1]].float() for b in head.at]
            got = part if got is None else [torch.cat(t) for t in zip(got, part)]
            if len(got[0]) >= most:
                break
        for j, x in enumerate(got):
            head.fit(j, x)

    def loss(self, batch, use_state=True, grad_ckpt=True, prepared=None, len_power=0.5, grids=None, turn_power=None,
             robust_loss=None, place_weight=0.0):
        """batch: list of dicts {question, image (PIL or None) or images (list of PIL, several images in one user
        message), answer, optional K, fmt, turns, think, think_open (see ``loss_items``), boxes, zoom (``placed``), plain
        (``mark_cells``)}.
        grids: precomputed ``tower_grids(batch, prepared)`` (then the tower is not run here).
        Loss per sample = sum of answer-token CE / n_tokens**len_power (turn_power, robust_loss: see ``answer_loss``),
        plus place_weight x ``place_loss`` with a ``PlaceHead``; mean over the batch."""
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
        placed = self.placed(batch) if place_weight and imgs and self.reader.places is not None else []
        if placed:
            ctx.collect([b - 1 for b in self.reader.places.at])
        layers = None
        if grad_ckpt == 'auto':  # recompute only the blocks whose activations do not fit the budget
            kept = sum(lengths) if packing(self.rwkv) else x.shape[0] * x.shape[1]   # positions a block keeps
            layers = blocks_to_recompute(kept, self.grad_ckpt_tokens, self.rwkv.config.n_layer)
        h = self.run_rwkv(x, ctx, grad_ckpt=bool(grad_ckpt), dtype=torch.bfloat16, grad_ckpt_layers=layers, lengths=lengths)
        loss, ntok = answer_loss(self.logits, h, tgt, idx, self._tgt_masks, len_power, turn_power, robust_loss)
        places = self.place_loss(placed, ctx.hidden, len(batch)) if placed else None
        self._look = None
        if places is not None:
            loss = loss + place_weight * places
        return loss, {'tokens': ntok, 'seq_tokens': x.shape[0] * x.shape[1]}

    # ---------------------------------------------------------------- generation
    @torch.no_grad()
    def prefill(self, item, embeds=None, state=None):
        """Stateful prefill of one sample (no right padding). item: {'question', 'has_image', optional 'n_images',
        'fmt', 'think' (True: the think block is left open), 'target' (forced tokens, e.g. the answer prefix)}.
        embeds: one image's [K (+K2), C], or a list of them (one per image reading: two per image when fmt is
        'reread'); state: per state layer one image's vectors, or a list of them per reading.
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
        images, optional fmt, K}. Returns a list of strings (the answer after </think> when think)."""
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
            lg, s = self.prefill({'question': b['question'], 'has_image': has, 'fmt': b.get('fmt'),
                                  'think': think, 'target': forced}, e, st)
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
