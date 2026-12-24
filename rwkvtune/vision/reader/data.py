"""Training data for the reader: unified parquet shards, load-time cleaning, weighted mixing and length-aware
micro-batches.

Unified sample (parquet columns): image (bytes), question (str), answer (str), source (str),
kind ('mc' | 'short' | 'long' | 'multi' | 'talk'), optional turns (JSON list of [question, answer] about the same image).
kind 'multi' (2026-12-22): the question and the turns are independent questions about
the image; every draw asks them in a new random order (so another one is the first, the one the reading is done with).
kind 'talk' (2026-12-24): a conversation; a later question may lean on what was said before ("And in 2020?").
System message (2026-12-24): optional column system (str; empty or null: none), the text that stands before the conversation,
an agent's instructions and the functions it may call, say; the answer can then be such a call (``call``).
Earlier turns (2026-12-25): optional column history (JSON list of [question, answer]; empty or null: none), the conversation
before the message with the images, text only and not trained: what an agent has been asked and has done until now, say. With
the recipe's ``context`` the reader is given it. Such a row's question may lean on them, so it is asked as it is: no earlier
turn of other samples, not among other images, not as a follow-up.
Several images in one user message (agent screenshots, say): optional column images (list of
bytes, in order; image is then null). A row whose images list has one entry is an ordinary one-image sample. K of
each image: ``model.multi_k`` (one single-image draw for the sample, split over its images).
Thinking (2026-12-20): optional column think (str; empty or null: none), the short reasoning
that leads to the row's answer (of its last answer when it has turns). Such a row is trained with the think block
open: thinking, closing tag and answer are all targets (``model.VisionReaderRWKV.loss_items``). Rows without it are
trained as before, with the closed empty block.
Nothing to think (2026-12-22): optional column think_open (bool; false, null or absent:
no). A row with it and without a thinking text has the think block open and closes it at once, so that a model asked
with thinking on learns which questions need none. Everything else about such a row is a direct row's (its options are
shuffled too); next to a thinking text the column says nothing new.
The trainer's --think-open "SHARE:REGEX" lays a share of the direct rows of some sources out this way when they are
loaded, for the kinds of question no thinking row covers: a model that has seen the open block only with some sources
answers inside it and ends its turn for the others (12-22: several screenshots with thinking on, 22% closed, 12%
right; the answer itself was there in 73%).
Re-read (2026-12-21, the trainer's --reread-frac): a share of the image-first samples (--blind-frac) is laid out in the
re-read format instead (``model`` docstring; rwkvserve's ``ReaderRunner.render(reread=True)``): the images read blind,
the question, the same images read again with the question, the question again. Any image-first sample can be: one
image or several (at most REREAD_MAX_IMAGES: more, each read twice, would be too long a sample), with turns or
thinking; not one whose question is empty (rwkvserve re-reads only a message with text). Its K per image is the one the
sample has without the option (``pick_k``; ``multi_k`` over its images when it has several), the same for both
readings: the second reading is not a further image of the sample and never shares or splits the first one's budget.
Size jitter (2026-12-23, the trainer's --size-jitter "SHARE:AMOUNT"): a share of the pictures comes a little larger or
smaller than the tower would take them (``other_size``), so that a row drawn again meets the tower's patches elsewhere.
Pictures of one size in one message stay pictures of one size (``other_sizes``): two screenshots around an action.
Among other images (2026-12-23, the trainer's --among "SHARE:MOST[:REGEX]"): a share of the one-image rows is asked with its
image somewhere among images of other rows, the question saying which one it is about (``Among``). A message with several
unrelated pictures and a question about one of them is everyday use, and rows made for it beforehand are few and learned by
heart; put together at every draw, no two are alike. People mostly do not say which picture they mean (2026-12-24,
--among-unnamed SHARE): that share of these samples keeps its question as it is. The more the question says what it is about
(``tells``), the more often its image is anywhere and has to be found by that; one that says nothing is about the last image.
Conversations (2026-12-24), as a server lays them out that reads the images again for a later question:
--followup "SHARE[:REGEX]": a share of the rows with several questions (kinds 'multi' and 'talk') asks a later one of them, the
image read once more with it (``model.FOLLOWUP``): the images' own message with the first question, its answer, for some
samples a turn or two as text, then the question. Both answers are trained, so a reading trains as much as in another format.
--later SHARE: a share of the samples gets the image a message after its question (``Later``), as an agent does that is asked
something, takes a screenshot and is given it: the message with the image says nothing about what to look for.
With the recipe's ``context`` the reader is given the conversation before the message in both.
--unrelated SHARE[:MOST]: a share of the samples comes later in a conversation about other things, one to MOST turns of other rows
as text (``Unrelated``). With --followup and --later alone every conversation the reader is given is about its image, and it
learns to look for what was said before: in a conversation that went on to another image, questions with an image of their own
were answered 7 points worse than without the conversation.
--system SHARE:FILE: a share of the samples that have no system message gets one of the FILE's (``SystemMessages``). Agents send
one with every request, mostly with a list of functions; a reader that never met any answers as if they were not there: asked to
click something on a screenshot, a model that calls the right function for text alone called none.
"""
import collections
import contextlib
import glob
import io
import json
import os
import queue
import random
import re
import threading
import time

import torch
from PIL import Image

from ..processing import rgb_on_ground
from .model import FOLLOWUP, LARGEST_IMAGE_FEATURES, REREAD, Cut, clean_question, multi_k, pick_k, readings


MC_SUFFIX = "\nAnswer with the option's letter from the given choices directly."
MC_SUFFIX_MMSTAR = "\nAnswer with the option's letter from the given choices directly"
SHORT_SUFFIXES = ("\nAnswer the question with a single word.",
                  "\nAnswer the question using a single word or phrase.")


_BREVITY = re.compile(r"\b(brief|briefly|brevity|short|shortly|succinct|concise|concisely|terse|quick|compact|"
                      r"direct|one word|single word|few words)\b", re.I)


def is_brevity_line(line):
    """FineVision appends lines like "Keep it brief." / "Quick response, please." to short-answer questions."""
    line = line.strip()
    return 0 < len(line) <= 70 and '?' not in line and bool(_BREVITY.search(line))


def strip_brevity(q):
    lines = q.split('\n')
    while len(lines) > 1 and is_brevity_line(lines[-1]):
        lines.pop()
    return '\n'.join(lines)


def reclean(q):
    """Load-time fix for shards made before strip_brevity existed."""
    for suf in SHORT_SUFFIXES + (MC_SUFFIX,):
        if q.endswith(suf):
            return strip_brevity(q[:-len(suf)]).rstrip() + suf
    return q


_OPT_LINE = re.compile(r'^(\(?)([A-H])([\.\):])\s*(.+)$')


def shuffle_options(q, a, rng=random):
    """Randomly permute one-per-line options ("A. x" / "(A) x" / "A: x") and remap the answer
    letter, so the model cannot learn a position prior. Returns (q, a) unchanged if unparsable."""
    if not re.fullmatch(r'[A-H]', a):
        return q, a
    lines = q.split('\n')
    idx = [i for i, l in enumerate(lines) if _OPT_LINE.match(l.strip())]
    if len(idx) < 2 or idx != list(range(idx[0], idx[0] + len(idx))):
        return q, a
    parsed = [_OPT_LINE.match(lines[i].strip()) for i in idx]
    letters = [m.group(2) for m in parsed]
    if letters != [chr(65 + k) for k in range(len(letters))] or a not in letters:
        return q, a
    texts = [m.group(4) for m in parsed]
    order = list(range(len(texts)))
    rng.shuffle(order)
    for new_pos, (i, m) in enumerate(zip(idx, parsed)):
        lines[i] = f'{m.group(1)}{chr(65 + new_pos)}{m.group(3)} {texts[order[new_pos]]}'
    return '\n'.join(lines), chr(65 + order.index(letters.index(a)))


def inline_options(q):
    """Rewrite one-per-line options as MMStar's inline form: "Options: A: x, B: y"."""
    lines = q.split('\n')
    idx = [i for i, l in enumerate(lines) if _OPT_LINE.match(l.strip())]
    if len(idx) < 2 or idx != list(range(idx[0], idx[0] + len(idx))):
        return q
    opts = ', '.join(f'{m.group(2)}: {m.group(4)}' for m in (_OPT_LINE.match(lines[i].strip()) for i in idx))
    return '\n'.join(lines[:idx[0]] + ['Options: ' + opts] + lines[idx[-1] + 1:])


class ShardStream:
    """Endless shuffled stream over unified parquet shards (row-group granularity).

    Data parallel (rank of world processes, 2026-12-19): every rank shuffles each pass's row-group order with the
    same generator (from `seed`) and reads every world-th group of it, starting at its rank; within a pass the ranks
    read disjoint row groups and together all of them. Rows are then shuffled in a per-rank buffer (its own
    generator). The stream is a function of (files, seed, rank, world). One process (world 1) keeps the single
    generator for both, so its stream is unchanged."""

    def __init__(self, files, seed=0, buffer=2048, rank=0, world=1):
        import pyarrow.parquet as pq
        self.files, self.rng, self.buffer = list(files), random.Random(seed), buffer
        self.groups = [(f, g) for f in self.files for g in range(pq.ParquetFile(f).num_row_groups)]
        self.rank, self.world, self.order_rng = rank, world, self.rng
        if world > 1:
            if len(self.groups) < world:
                raise ValueError(f'{len(self.groups)} row groups cannot be shared by {world} processes')
            self.order_rng, self.rng = random.Random(seed), random.Random(f'{seed}/{rank}')

    def __iter__(self):
        import pyarrow.parquet as pq
        buf = []
        while True:
            order = self.groups[:]
            self.order_rng.shuffle(order)
            for f, g in order[self.rank::self.world]:
                rows = pq.ParquetFile(f).read_row_group(g).to_pylist()
                for r in rows:
                    r['_file'] = f
                buf.extend(rows)
                if len(buf) >= self.buffer:
                    self.rng.shuffle(buf)
                    while len(buf) > self.buffer // 2:
                        yield buf.pop()
            self.rng.shuffle(buf)
            while buf:
                yield buf.pop()


def expand_mix(spec, log=print):
    """Comma-separated globs; "glob@N" repeats its files N times (sampling weight); "glob@0.25" keeps every 4th
    file (a fixed subset, so the mix is reproducible).

    An entry without glob characters names one file, and that file must exist: FileNotFoundError lists every such
    entry that is missing (2026-12-19: a fixed list expanded on another machine - "file@N" entries - silently lost
    54 of its 353 files on a machine with a different data subset, because glob.glob of a missing literal path is
    empty). A glob that matches nothing is still only logged ("0 files"): the mix scripts list directories that a
    machine with a data subset may not have."""
    files, missing = [], []
    for pat in spec.split(','):
        pat, _, w = pat.partition('@')
        w = float(w or 1)
        fs = sorted(glob.glob(pat))
        if not fs and not glob.has_magic(pat):
            missing.append(pat)
        files += fs[::round(1 / w)] if w < 1 else fs * int(w)
        log(f'data {pat}: {len(fs)} files x {w:g}')
    if missing:
        raise FileNotFoundError(f'{len(missing)} data file(s) of the mix do not exist: '
                                + ', '.join(missing[:5]) + (' ...' if len(missing) > 5 else ''))
    return files


REREAD_MAX_IMAGES = 8   # a row with more images is not laid out with two readings of each: it would be too long (a server takes more, reader_max_images)


ORDINALS = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth')
NAMED = ('In image {i}: {q}', 'In the {o} image: {q}', 'Image {i}: {q}', 'Look at the {o} picture. {q}', 'About picture {i}: {q}',
         'This is about image {i} of {n}. {q}', '{q}\n(Image {i})')
NAMED_LAST = NAMED + ('In the last image: {q}', 'Look at the last picture. {q}')
NAMED_ZH = ('第{i}张图：{q}', '第{z}张图片：{q}', '看第{i}张图。{q}', '关于图{i}：{q}', '图{i}：{q}', '一共{n}张图，问的是第{i}张。{q}', '{q}\n（第{i}张图）')
NAMED_ZH_LAST = NAMED_ZH + ('最后一张图：{q}', '看最后一张图。{q}')
CHINESE = re.compile('[\u3400-\u9fff]')


VAGUE = frozenset(
    'a an the of in on at to for from by with and or is are was were be do does did has have can there it its this that these those '
    'what which who whom whose where when why how many much number count color colour name title text word words written shown show '
    'shows see seen visible given above below left right top bottom image images picture photo photograph figure screenshot page '
    'document chart graph table diagram main thing things object objects item items type kind value people person man woman say says '
    'option options answer correct following statement true false yes no not than all read transcribe describe list tell caption line lines '
    'please note question respond'.split())
VAGUE_ZH = re.compile('请|读出|识别|转写|描述|列出|所有|全部|这张|这个|图片|图中|图上|图里|照片|截图|画面|页面|文档|图表|表格|内容|标题|名称|名字|文字|颜色|数量|什么|多少|哪[个些张里]?|几[个张]?|'
                      '怎么|如何|为什么|是否|请问|根据|[的是了吗呢啊在有和与或上中里下这那图表页人写叫个张它]')


SEVERAL = re.compile(r'\b(images|pictures|photos|photographs|screenshots|(first|second|third|fourth|last|left|right|other|previous|next) '
                     r'(image|picture|photo|photograph|screenshot))\b|张图|[两几哪]张', re.I)


def tells(q):
    """How much a question says about the image it belongs to, for telling that image from images of other kinds: the number of its
    words that would not fit any picture, 2 for more of them (two Chinese characters are a word). 0: "What is it?", 1: "What colour
    is the car?", 2: "What was the total revenue in 2019?". Read is its first line with a question mark, else its first: the other
    lines say how to answer."""
    lines = q.strip().split('\n')
    q = next((x for x in lines if '?' in x or '？' in x), lines[0]).lower()
    words = [w for w in re.findall(r'[^\W_]+', CHINESE.sub(' ', q)) if w not in VAGUE]
    return min(2, len(words) + len(CHINESE.findall(VAGUE_ZH.sub(' ', q))) // 2)


def name_image(q, i, n, rng=random):
    """The question with the image it is about named by its place, number i (from 1) of the n images of its message, in one of
    several wordings: Chinese ones for a question in Chinese."""
    zh = CHINESE.search(q) is not None
    ways = (NAMED_ZH_LAST if zh else NAMED_LAST) if i == n else (NAMED_ZH if zh else NAMED)
    return rng.choice(ways).format(q=q, i=i, n=n, o=ORDINALS[i - 1], z='一二三四五六七八'[i - 1])


class Among:
    """--among: puts the image of a sample at a random place among 1 to most - 1 images of other rows; every question of the
    sample then names it (``name_image``). shares: [(share, compiled pattern)], as SampleFormat's multi_single.
    The others come from the latest `keep` one-image rows (the stream is shuffled, so they are a sample of the mix); in `alike`
    of the cases, where there are enough of them, only from rows of the same source, which nothing but the place tells apart.
    unnamed (--among-unnamed): this share of the samples keeps its questions as they are, among images of other sources only. Its
    image is the last one in `last` of the cases, by how much the question ``tells`` (nothing, a word, more), else at any place:
    what a question does not say it is taken to mean the latest picture by. A question that speaks of several images itself
    (``SEVERAL``) is named all the same. 0: no draw is made for it."""

    def __init__(self, shares, most, keep=256, alike=0.3, unnamed=0.0, last=(1.0, 0.6, 0.25)):
        self.shares, self.most, self.alike, self.unnamed, self.last = tuple(shares), most, alike, unnamed, last
        self.latest, self.lock = collections.deque(maxlen=keep), threading.Lock()   # (source, image as stored)

    def __call__(self, item, r, rng=random):
        """item: the one-image item of row r, changed in place when the draw falls on it."""
        source = re.sub(r'[-_]?\d*\.parquet$', '', os.path.basename(r.get('_file') or ''))
        blob = r.get('image') or r['images'][0]
        with self.lock:
            others = [x for x in self.latest if x[1] != blob]
            self.latest.append((source, blob))
        if not SampleFormat.drawn(self.shares, r, rng) or not clean_question(item['question']):
            return
        n = rng.randint(2, self.most)
        unnamed = self.unnamed > 0 and rng.random() < self.unnamed and not SEVERAL.search(item['question'])
        same = [x for x in others if x[0] == source]
        if unnamed:
            others = [x for x in others if x[0] != source]
        elif len(same) >= n - 1 and rng.random() < self.alike:
            others = same
        if len(others) < n - 1:
            return
        try:
            ims = [rgb_on_ground(Image.open(io.BytesIO(b))) for _, b in rng.sample(others, n - 1)]
        except Exception:   # an image that does not decode: its own row is left out too
            return
        at = rng.randrange(n)
        if unnamed and rng.random() < self.last[tells(item['question'])]:
            at = n - 1
        ims.insert(at, item.pop('image'))
        item['images'] = ims
        if unnamed:
            return
        item['question'] = name_image(item['question'], at + 1, n, rng)
        if item.get('turns'):
            item['turns'] = [(name_image(q, at + 1, n, rng), a) for q, a in item['turns']]


def call(name, arguments, tags=False):
    """An assistant's call of a function in one of the RWKV-7 G1 models' two formats: a json fence, or tags."""
    begin, end = ('<tool_call>', '</tool_call>') if tags else ('```json', '```')
    return f"{begin}\n{json.dumps({'name': name, 'arguments': arguments}, ensure_ascii=False, separators=(',', ':'))}\n{end}"


def result(text='', tags=False):
    """What a function returned, as the user message of either format; text: '' for a result that is only an image."""
    return '\n'.join(filter(None, ('<tool_response>', text, '</tool_response>') if tags else ('Function output:', text)))


def is_result(text):
    return text.startswith(('Function output:', '<tool_response>'))


class Later:
    """--later: the sample's images come a message after its question. What the assistant says to the question and what the user
    says with the images is one of a few exchanges: asked for in words, or by calling a function whose result they are (half of
    the samples, in either format of the models; now and then with a line of text in the result, or after another call)."""
    ASKED = (('Please send me the image.', ''), ('Sure, please share it.', 'Here it is.'), ('Of course. Could you upload it?', ''),
             ('I need to see it first.', 'Here you go.'), ('Please attach the image and I will take a look.', 'Attached.'))
    ASKED_ZH = (('请把图片发给我。', ''), ('好的，请上传图片。', '给你。'), ('我需要先看到图片。', '图在这里。'), ('没问题，请发图。', ''))
    CALLS = (('screenshot', {}), ('take_screenshot', {}), ('view_image', {'path': 'image.png'}), ('read_file', {'path': 'docs/page_3.png'}),
             ('open_image', {'file': 'screenshot_2.png'}), ('get_attachment', {'id': 1}), ('capture_window', {'title': 'main'}))
    BEFORE = ((('list_files', {'path': '.'}), 'image.png\nnotes.txt\nreport.pdf'), (('run', {'command': 'ls'}), 'app.py  image.png  static'),
              (('open_page', {'url': 'http://localhost:3000'}), '{"status":"ok"}'), (('search', {'query': 'latest file'}), '["image.png"]'))
    SAID = ('OK', 'Screenshot saved.', 'Image loaded.', '1 image', 'Captured the current window.', 'Saved to /tmp/screen.png')

    def __init__(self, share):
        self.share = share

    def __call__(self, item, rng=random):
        """item: a sample with one question (its last draw), changed in place when the draw falls on it."""
        if rng.random() >= self.share or item.get('turns') or item.get('history') or item.get('fmt') == REREAD \
                or not clean_question(item['question']):
            return
        q = item['question']
        if rng.random() < 0.5:
            says, text = rng.choice(self.ASKED_ZH if CHINESE.search(q) else self.ASKED)
            item['history'] = [(q, says)]
        else:
            tags = rng.random() < 0.5
            text, says = result(rng.choice(self.SAID) if rng.random() < 0.3 else '', tags), call(*rng.choice(self.CALLS), tags)
            item['history'] = [(q, says)]
            if rng.random() < 0.3:
                first, out = rng.choice(self.BEFORE)
                item['history'] = [(q, call(*first, tags)), (result(out, tags), says)]
        item['question'] = text
        item.pop('fmt', None)
        if not text or not is_result(text) and rng.random() < 0.5:   # (a function's image comes after its text)
            item['fmt'] = 'image_first'


class Unrelated:
    """--unrelated: puts one to `most` turns of other rows, text only, before a sample's message: a conversation that was about other
    things until now. The turns are first questions with their answers from the latest `keep` rows (the stream is shuffled, so
    they are a sample of the mix), short ones (`longest` characters together); never the sample's own question. A follow-up question
    has them after the images' own message, when its questions are independent ones (kind 'multi'); a row of kind 'talk' refers to
    the turns it has and is left alone. A row with a system message is in nobody else's conversation: its answer, a function call
    say, is right with that message only; nor is one with earlier turns of its own (column history), which stay next to it."""

    def __init__(self, share, most=3, keep=256, longest=600):
        self.share, self.most, self.longest = share, most, longest
        self.latest, self.lock = collections.deque(maxlen=keep), threading.Lock()   # (question, answer)

    def __call__(self, item, r, rng=random):
        """item: the sample of row r, changed in place when the draw falls on it; whatever else is done to a sample is done before."""
        follow, own = item.get('fmt') == FOLLOWUP, clean_question(r['question'])
        with self.lock:
            others = [t for t in dict(self.latest).items() if t[0] != own]   # no question twice
            if own and r['answer'].strip() and not (r.get('system') or '').strip() and not r.get('history') \
                    and len(own) + len(r['answer']) <= self.longest:
                self.latest.append((own, r['answer']))
        if rng.random() >= self.share or follow and r.get('kind') != 'multi':
            return
        some = rng.sample(others, min(rng.randint(1, self.most), len(others)))
        history = item.get('history') or []
        if some:
            item['history'] = history[:follow] + some + history[follow:]


class SystemMessages:
    """--system: gives a share of the samples one of these system messages, those that have none of their own. The answers stay
    what they are, so texts that list functions teach to answer in words what is only a question."""

    def __init__(self, share, texts):
        self.share, self.texts = share, tuple(texts)

    def __call__(self, item, rng=random):
        if not item.get('system') and rng.random() < self.share:
            item['system'] = rng.choice(self.texts)


_WIDE = re.compile('[\u2e80-\u9fff\uac00-\ud7a3\uf900-\ufaff\uff00-\uff60]')


def text_tokens(*texts):
    """About how many tokens the texts have together: a third of their characters, those of Chinese, Japanese and Korean
    (a token each or more) counted in full."""
    wide = sum(len(_WIDE.findall(t)) for t in texts)
    return wide + (sum(map(len, texts)) - wide) // 3


class SampleFormat:
    """Per-sample format choices made at load time (see the trainer's --mc-shuffle / --blind-frac / --reread-frac).
    reread_frac: the share of the image-first samples laid out in the re-read format instead (one more draw per
    image-first sample, only when it is nonzero: with 0 every draw, and so the stream, is the one without it).
    reread_by: [(share, compiled pattern)] (--reread-by): the share in place of reread_frac for the shards whose name a
    pattern finds (the first one that does counts). Pages to be copied word for word want 1: a page of small type cannot be
    kept in mind by a reader that does not know yet what it will be asked, so read once and blind they only teach to invent.
    think_open: [(share, compiled pattern)] (--think-open): of the direct rows whose shard name a pattern finds (the
    first one that does counts), that share is asked with thinking on: the think block open, and closed at once, as
    a row with the think_open column. The draw is the row's last one and only made for such rows.
    multi_single: [(share, compiled pattern)] (--multi-single): of the rows of independent questions (kind 'multi') whose image
    is read with a question and whose shard name a pattern finds (the first one that does counts), that share asks this
    question alone. The image is read for the first question only, so the later ones train something else, a memory of the
    whole image, with most of the row's loss. An image that comes before its questions is asked all of them. One draw more
    for such rows, the last one.
    among: an ``Among`` (--among), the last thing but one that happens to a one-image sample; None: no draw is made for it.
    followup: [(share, compiled pattern)] (--followup): of the rows with several questions (kinds 'multi' and 'talk') whose shard
    name a pattern finds (the first one that does counts), that share asks a later one, the image read again with it
    (``follow_up``). later: a ``Later`` (--later), the last thing but one that happens to a sample; None: no draw is made for it.
    unrelated: an ``Unrelated`` (--unrelated), the last thing but one that happens to a sample; None: no draw is made for it.
    system: a ``SystemMessages`` (--system), the last thing that happens to a sample; None: no draw is made for it."""

    def __init__(self, mc_shuffle=0.5, blind_frac=0.0, max_answer_chars=2000, reread_frac=0.0, think_open=(), multi_single=(),
                 among=None, followup=(), later=None, unrelated=None, system=None, reread_by=()):
        self.among, self.followup, self.later, self.unrelated = among, tuple(followup or ()), later, unrelated
        self.system = system
        self.multi_single = tuple(multi_single or ())
        self.mc_shuffle, self.blind_frac, self.max_answer_chars = mc_shuffle, blind_frac, max_answer_chars
        self.reread_frac, self.reread_by, self.think_open = reread_frac, tuple(reread_by or ()), tuple(think_open or ())

    @staticmethod
    def share(shares, r, default=None):
        """The share of the first pattern that finds the name of a row's shard."""
        name = os.path.basename(r.get('_file') or '')
        return next((share for share, pattern in shares if pattern.search(name)), default)

    @staticmethod
    def drawn(shares, r, rng):
        """Whether this draw of a row falls into the share of the first pattern that finds its shard's name."""
        share = SampleFormat.share(shares, r)
        return share is not None and rng.random() < share

    @staticmethod
    def follow_up(item, talk, rng=random):
        """A sample with later questions (``turns``) as a follow-up question, in place: a 'talk' row's at any place after its first,
        with the turns before it; of independent questions the second to fourth."""
        qas = [(item['question'], item['answer'])] + item.pop('turns')
        at = rng.randrange(1, len(qas)) if talk else min(len(qas) - 1, rng.choices((1, 2, 3), (6, 3, 1))[0])
        item.update(question=qas[at][0], answer=qas[at][1], history=qas[:at], blind=item.get('fmt') in ('image_first', REREAD),
                    fmt=FOLLOWUP)

    def within(self, answer):
        """An answer up to the length limit; a longer one is cut there, which its type says (``Cut``): no stop follows it."""
        return answer if len(answer) <= self.max_answer_chars else Cut(answer[:self.max_answer_chars])

    def __call__(self, r, rng=random):
        """One parquet row -> one training item, or None if an image does not decode. Rows with several images
        (column images) give items with 'images' (list of PIL), the others items with 'image'."""
        try:
            blobs = r.get('images')
            ims = [rgb_on_ground(Image.open(io.BytesIO(b))) for b in (blobs if blobs else [r['image']])]
        except Exception:
            return None
        im = ims[0]
        if r.get('kind') == 'multi' and r.get('turns'):   # independent questions about one image: a new order every time
            qas = [(r['question'], r['answer'])] + [tuple(x) for x in json.loads(r['turns'])]
            rng.shuffle(qas)
            qas = [shuffle_options(q, a) if len(a) == 1 and a.isupper() and rng.random() < self.mc_shuffle else (q, a)
                   for q, a in qas]
            r = dict(r, question=qas[0][0], answer=qas[0][1], turns=json.dumps(qas[1:], ensure_ascii=False))
        q, a = reclean(r['question']), self.within(r['answer'])
        think = (r.get('think') or '').strip()[:self.max_answer_chars]
        if r.get('kind') == 'mc':
            if not think and rng.random() < self.mc_shuffle:   # a thinking text names the options as they stand
                q, a = shuffle_options(q, a)
            if rng.random() < 0.3:
                q = inline_options(q)
        item = {'question': q, 'answer': a, 'image': im}
        if len(ims) > 1:
            del item['image']
            item['images'] = ims
        if (r.get('system') or '').strip():
            item['system'] = r['system'].strip()
        if r.get('history'):   # the conversation before the images' message
            item['history'] = [(reclean(q1), self.within(a1)) for q1, a1 in json.loads(r['history'])]
        if r.get('turns'):   # multi-turn rows: later [question, answer] pairs about the same image
            item['turns'] = [(reclean(q2), self.within(a2)) for q2, a2 in json.loads(r['turns'])]
        if think:   # the reasoning before the (last) answer: trained with the think block open
            item['think'] = think
        elif r.get('think_open'):   # the think block open, and closed at once
            item['think_open'] = True
        if self.blind_frac and rng.random() < self.blind_frac:
            item['fmt'] = 'image_first'   # the image arrives before the question; the reader does not see it
            reread = self.share(self.reread_by, r, self.reread_frac)
            if reread and rng.random() < reread and len(ims) <= REREAD_MAX_IMAGES \
                    and clean_question(q):
                item['fmt'] = REREAD      # ... and is read again once the question is known
        if self.followup and item.get('turns') and not item.get('history') and not think and r.get('kind') in ('multi', 'talk') \
                and len(ims) <= REREAD_MAX_IMAGES and self.drawn(self.followup, r, rng):
            self.follow_up(item, r['kind'] == 'talk', rng)
        if self.think_open and not think and not item.get('think_open') and self.drawn(self.think_open, r, rng):
            item['think_open'] = True
        if self.multi_single and r.get('kind') == 'multi' and item.get('turns') and item.get('fmt') != 'image_first' \
                and self.drawn(self.multi_single, r, rng):
            del item['turns']
        if self.among and 'image' in item and not item.get('history'):
            self.among(item, r, rng)
        if self.later:
            self.later(item, rng)
        if self.unrelated:
            self.unrelated(item, r, rng)
        if self.system:
            self.system(item, rng)
        return item


def parse_multi_single(specs):
    """The "SHARE:REGEX" texts, or "SHARE" for every shard, of --multi-single, --followup and --reread-by, as SampleFormat's
    multi_single, followup and reread_by. 0 leaves shards out."""
    out = []
    for spec in specs or ():
        share, _, pattern = spec.partition(':')
        try:
            share = float(share)
        except ValueError:
            share = -1
        if not 0 <= share <= 1:
            raise ValueError(f'{spec!r}: "SHARE" or "SHARE:REGEX" is expected, the share between 0 and 1')
        out.append((share, re.compile(pattern)))
    return out


def parse_unrelated(spec):
    """'SHARE[:MOST]' (--unrelated) -> an ``Unrelated``, or None without one."""
    if not spec:
        return None
    share, _, most = str(spec).partition(':')
    try:
        share, most = float(share), int(most or 3)
    except ValueError:
        raise ValueError(f'{spec!r} is not SHARE[:MOST]') from None
    if not 0 <= share <= 1 or most < 1:
        raise ValueError(f'{spec!r}: a share from 0 to 1, and at least one turn')
    return Unrelated(share, most) if share else None


def parse_system(spec):
    """'SHARE:FILE' (--system) -> ``SystemMessages`` of the texts of FILE, a JSON string a line; None without one."""
    if not spec:
        return None
    share, colon, path = str(spec).partition(':')
    try:
        share = float(share)
    except ValueError:
        colon = ''
    if not colon or not path or not 0 <= share <= 1:
        raise ValueError(f'{spec!r} is not SHARE:FILE, the share from 0 to 1')
    with open(path, encoding='utf-8') as f:
        texts = [json.loads(line) for line in f if line.strip()]
    if not texts or not all(isinstance(t, str) and t.strip() for t in texts):
        raise ValueError(f'{path}: a JSON string on every line is expected')
    return SystemMessages(share, texts) if share else None


def parse_among(specs, unnamed=0.0):
    """--among's "SHARE:MOST" or "SHARE:MOST:REGEX" texts as an ``Among`` (None for none of them). The most images a sample
    gets is one number for all shards. unnamed: --among-unnamed, the share of these samples whose question does not say which."""
    if not 0 <= unnamed <= 1:
        raise ValueError(f'the unnamed share {unnamed:g} is not between 0 and 1')
    if unnamed and not specs:
        raise ValueError('an unnamed share needs --among')
    shares, most = [], set()
    for spec in specs or ():
        share, _, rest = spec.partition(':')
        n, _, pattern = rest.partition(':')
        try:
            share, n = float(share), int(n)
        except ValueError:
            share = -1
        if not 0 <= share <= 1 or not 2 <= n <= len(ORDINALS):
            raise ValueError(f'{spec!r}: "SHARE:MOST" or "SHARE:MOST:REGEX" is expected, the share between 0 and 1, the most '
                             f'images between 2 and {len(ORDINALS)}')
        shares.append((share, re.compile(pattern)))
        most.add(n)
    if len(most) > 1:
        raise ValueError(f'one number of images for all shards, not {sorted(most)}')
    return Among(shares, *most, unnamed=unnamed) if shares else None


def parse_think_open(specs):
    """--think-open's "SHARE:REGEX" texts as SampleFormat's think_open."""
    out = []
    for spec in specs or ():
        share, colon, pattern = spec.partition(':')
        try:
            share = float(share)
        except ValueError:
            colon = ''
        if not colon or not pattern or not 0 < share <= 1:
            raise ValueError(f'{spec!r}: "SHARE:REGEX" is expected, the share above 0 and at most 1')
        out.append((share, re.compile(pattern)))
    return out


def parse_size_jitter(spec):
    """--size-jitter's "SHARE:AMOUNT" as (share, amount)."""
    try:
        share, amount = (float(x) for x in spec.split(':'))
    except ValueError:
        share = amount = 0.0
    if not 0 < share <= 1 or not 0 < amount < 1:
        raise ValueError(f'{spec!r}: "SHARE:AMOUNT" is expected, the share above 0 and at most 1, the amount between 0 and 1')
    return share, amount


def other_size(im, tower, amount, rng=random):
    """The picture at another size: sides of the tower's feature grid up to `amount` (a share of the side) longer or
    shorter than the tower's own for it, one drawn evenly from those inside the tower's pixel budget that keep the shape
    to within one feature. The tower's processor leaves such a size as it is. Places given relative to the picture stay
    right. Small pictures are at the lower end of the budget and only grow, the largest ones only shrink."""
    h, w = tower.grid_size(im)
    cell = tower.proc.patch_size * tower.merge
    dh, dw = int(amount * h), int(amount * w)
    sizes = [(a, b) for a in range(max(1, h - dh), h + dh + 1) for b in range(max(1, w - dw), w + dw + 1)
             if tower.min_pixels <= a * b * cell ** 2 <= tower.max_pixels and abs(a * w - b * h) <= max(h, w)]
    a, b = rng.choice(sizes) if sizes else (h, w)
    return im if (a, b) == (h, w) else im.resize((b * cell, a * cell), Image.BICUBIC)


def other_sizes(ims, tower, share, amount, rng=random):
    """The pictures of one message, each with probability `share` at ``other_size``. Pictures of one size come at one size
    again, whatever is drawn: what differs between them is found cell by cell (--image-changes)."""
    out, drawn = [], {}
    for im in ims:
        if im.size not in drawn:
            new = other_size(im, tower, amount, rng) if rng.random() < share else im
            drawn[im.size] = new.size
        else:
            new = im if drawn[im.size] == im.size else im.resize(drawn[im.size], Image.BICUBIC)
        out.append(new)
    return out


def pool_order(item):
    """Sorts a pool for its micro-batches: by estimated tokens among samples whose images are of like sizes too. The
    images of a micro-batch are padded to its longest, in the reader and in the second look's pass; one large image and
    ten small ones can make sequences of the same length (6 % less computation than by tokens alone, second look on)."""
    return len(item.get('images') or ()) > 1, readings(item.get('fmt')), item['est']


ROW_FAILURES = 20   # rows one worker fails to prepare in a row before the training stops


def prefetcher(rows, tower, fmt, token_budget, workers=8, pool=256, extra_k=0, dense_re=None, multi_k_cap=0, multi_k_total=0,
               largest=LARGEST_IMAGE_FEATURES, size_jitter=None):
    """Length-aware micro-batches.

    Worker threads decode each image, run the Qwen preprocessing per sample (all its images) and pick K
    (``pick_k``, or ``multi_k`` per image of a multi-image sample; so the sequence length is known before
    batching; a re-read sample's estimate counts both readings of its images). The main thread keeps a pool of
    samples, sorts it (``pool_order``) and cuts
    micro-batches under a token budget (B * max_len), which removes most of the padding and keeps memory steady.
    A sample above the budget on its own (one unpooled image at a raised max_pixels has up to 3136 + 144 image tokens
    at 1792 x 1792) is a micro-batch of one.
    largest: the features of one largest image under the tower's pixel budget (``largest_image_features`` of the
    recipe's max_pixels), the cap of ``multi_k``'s shared budget; K and the token estimate otherwise come from each
    image's own grid as the tower prepared it, so they follow the budget by themselves.
    multi_k_cap, multi_k_total: ``multi_k``'s per_image_cap for samples of several images, the same for all of them, or an
    even share of a total (0, 0: one image's budget shared).
    size_jitter: (share, amount), that share of the images at ``other_size``, the same one for the images of a message that
    have one size (``other_sizes``). None: no draw is made for it.
    A row that cannot be prepared is left out with a line in the log; ROW_FAILURES of them in a row, or an error of the
    stream, end the training with that error.
    Yields (items, batch, prepared)."""
    q = queue.Queue(maxsize=pool * 2)
    lock = threading.Lock()
    merge = tower.merge

    def ready(r):
        """The row's item with its prepared images, K and token estimate; None if an image does not decode."""
        dense = bool(dense_re and dense_re.search(os.path.basename(r.get('_file', ''))))
        item = fmt(r)
        if item is None:
            return None
        ims = item.get('images') or [item['image']]
        if size_jitter:
            ims = other_sizes(ims, tower, *size_jitter)
        prep = tower.prepare(ims)
        feats = [(h // merge) * (w // merge) for t, h, w in prep['image_grid_thw'].tolist()]
        item['K'] = (pick_k(feats[0], dense=dense) if len(ims) == 1
                     else multi_k(feats, dense=dense, largest=largest,   # cap 0: shared budget
                                  per_image_cap=multi_k_total // len(ims) if multi_k_total else multi_k_cap))
        item['prep'] = prep
        turns = (item.get('turns') or []) + (item.get('history') or [])
        k_tokens = item['K'] if len(ims) == 1 else sum(item['K']) + 4 * len(ims)   # + "</image>\n<image>"
        item['est'] = (text_tokens(item['question']) + k_tokens + extra_k * len(ims) + text_tokens(item['answer']) + 24
                       + text_tokens(*(x for turn in turns for x in turn)) + 16 * len(turns)
                       + text_tokens(item.get('think', ''), item.get('system', '')))
        # re-read: every image segment once more (its K, the second look, "\n<image>" + "</image>": 7 tokens)
        # and the question once more
        item['est'] += (readings(item.get('fmt')) - 1) * (
            (item['K'] if len(ims) == 1 else sum(item['K'])) + (extra_k + 7) * len(ims)
            + text_tokens(item['question']))
        return item

    ended = threading.Event()   # the feed was closed or dropped: its workers end, and draw no more random numbers

    def put(item):
        while not ended.is_set():
            try:
                return q.put(item, timeout=0.2)
            except queue.Full:
                pass

    def work():
        failed = 0
        while not ended.is_set():
            try:
                with lock:
                    r = next(rows)
            except Exception as e:   # the stream itself: nothing more comes from it
                return put(_Failure(RuntimeError('the training data ran out') if isinstance(e, StopIteration) else e))
            try:
                item, failed = ready(r), 0
            except Exception as e:   # one row: left out, like one whose image does not decode
                failed += 1
                print(f'a row of {os.path.basename(r.get("_file") or "?")} left out: {type(e).__name__}: {e}', flush=True)
                if failed == ROW_FAILURES:   # not the rows' fault
                    return put(_Failure(e))
                continue
            if item is not None:
                put(item)

    def get():
        item = q.get()
        if isinstance(item, _Failure):   # raised where the training waits for it: a dead worker is no reason to wait forever
            raise item.error
        return item

    threads = [threading.Thread(target=work, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    try:
        while True:
            items = sorted([get() for _ in range(pool)], key=pool_order)
            micro, cur = [], []
            for it in items:
                longest = max([x['est'] for x in cur] + [it['est']])
                if cur and (len(cur) + 1) * longest > token_budget:
                    micro.append(cur)
                    cur = []
                cur.append(it)
            if cur:
                micro.append(cur)
            random.shuffle(micro)
            for mb in micro:
                prepared = {'pixel_values': torch.cat([x['prep']['pixel_values'] for x in mb]),
                            'image_grid_thw': torch.cat([x['prep']['image_grid_thw'] for x in mb])}
                batch = [{k: v for k, v in x.items() if k not in ('prep', 'est')} for x in mb]
                yield mb, batch, prepared
    finally:
        ended.set()
        for t in threads:
            t.join(2)


def with_grids(micro_batch):
    """A feed element as (items, batch, prepared, grids); grids None = the loss runs the tower itself."""
    return tuple(micro_batch) if len(micro_batch) == 4 else (*micro_batch, None)


class _Failure:
    def __init__(self, error):
        self.error = error


_END = object()


class TowerAhead:
    """Runs the frozen tower one micro-batch ahead: in a background thread, on a side CUDA stream.

    Wraps a feed of (items, batch, prepared) and yields (items, batch, prepared, grids), grids being
    ``model.tower_grids(batch, prepared)``, computed while the consumer's previous micro-batch runs its forward and
    backward on the default stream. Only the scheduling changes: the same call on the same inputs under the same
    autocast setting as the trainer's loss call (``autocast_dtype``), so the grids are bit-identical to the in-line
    path. The data wait (pool sorting, pixel collation, host-to-device copy) moves into the thread too, and the
    tower's host syncs (per-image ``tolist`` in the Qwen attention) no longer stall the trainer's kernel launches.

    Synchronisation: the thread records an event on the side stream after the tower; ``__next__`` makes the
    consumer's current stream wait on that event (only on this micro-batch's tower, not on the next one already
    queued, which ``wait_stream`` would include) and calls ``record_stream`` on the grids, so the caching allocator
    does not hand their memory to a later tower call while the consumer's stream may still read them.

    Lookahead is one micro-batch: the tower of i+1 starts when the consumer takes i, so at most two micro-batches
    of grids (and one tower's activations) exist besides the training step. The thread holds an autocast nesting
    level for its whole life, so its autocast regions never clear the trainer thread's cached weight casts (see
    ``_work``). On a CPU device the same thread runs
    without streams (used by the tests); the trainer only wraps its feed when CUDA is available.
    """

    def __init__(self, feed, model, autocast_dtype=torch.bfloat16, device=None, poll=5.0):
        self.feed, self.model, self.poll = feed, model, poll
        dev = torch.device(device if device is not None else model.device)
        self.cuda = dev.type == 'cuda'
        if self.cuda and dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())
        self.device, self.autocast_dtype = dev, autocast_dtype
        self.stream = torch.cuda.Stream(device=dev) if self.cuda else None
        self._req, self._out = queue.Queue(), queue.Queue()
        self._done = False
        self.wait_s = 0.0   # host time the consumer spent blocked on the next micro-batch (tower or data behind)
        self.served = 0
        self._req.put(True)   # micro-batch 0
        self._thread = threading.Thread(target=self._work, name='tower-ahead', daemon=True)
        self._thread.start()

    def _context(self):
        stack = contextlib.ExitStack()
        if self.cuda:
            stack.enter_context(torch.cuda.stream(self.stream))
            if self.autocast_dtype is not None:   # the trainer's loss runs under it (on CPU it is a no-op there)
                stack.enter_context(torch.autocast('cuda', dtype=self.autocast_dtype))
        return stack

    def _work(self):
        try:
            if self.cuda:
                torch.cuda.set_device(self.device)
            # Autocast's cache of bf16 weight casts is one map for the whole process, cleared whenever any thread
            # leaves its outermost autocast region (the nesting count is per thread). This thread's tower regions
            # used to clear the trainer thread's casts in the middle of its micro-batch (2026-12-19): when that fell
            # between the two looks, they got separate casts of the reader's weights, so their weight gradients were
            # summed in fp32 instead of in bf16 at one shared cast, and the step's gradients depended on thread
            # timing. A nesting level held for the life of this thread keeps its region exits from clearing.
            torch.autocast_increment_nesting()
            while self._req.get() is not None:
                try:
                    items, batch, prepared = next(self.feed)[:3]
                except StopIteration:
                    self._out.put(_END)
                    return
                event = None
                with self._context():
                    grids = self.model.tower_grids(batch, prepared)
                    if self.cuda:
                        event = torch.cuda.Event()
                        event.record(self.stream)
                self._out.put((items, batch, prepared, grids, event))
        except BaseException as e:   # surfaces in the consumer's next()
            self._out.put(_Failure(e))

    def __iter__(self):
        return self

    def __next__(self):
        if self._done:
            raise StopIteration
        self._req.put(True)   # start the next micro-batch's tower while this one trains
        t = time.perf_counter()
        while True:
            try:
                r = self._out.get(timeout=self.poll)
                break
            except queue.Empty:
                if not self._thread.is_alive() and self._out.empty():
                    self._done = True
                    raise RuntimeError('tower thread ended without a result')
        self.wait_s += time.perf_counter() - t
        if r is _END:
            self._done = True
            raise StopIteration
        if isinstance(r, _Failure):
            self._done = True
            raise r.error
        items, batch, prepared, grids, event = r
        if event is not None:
            consumer = torch.cuda.current_stream(self.device)
            consumer.wait_event(event)
            for g in grids or ():
                g.record_stream(consumer)
        self.served += 1
        return items, batch, prepared, grids

    def close(self, timeout=120.0):
        """Stop the thread after its current micro-batch; the lookahead is dropped and the feed can be read
        directly again."""
        self._done = True
        if self._thread.is_alive():
            while True:
                try:
                    self._req.get_nowait()
                except queue.Empty:
                    break
            self._req.put(None)
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise RuntimeError(f'tower thread did not stop within {timeout:.0f}s (stalled data workers?)')
        if self.cuda:
            self.stream.synchronize()   # dropped grids were only ever used on the side stream
        while not self._out.empty():
            self._out.get_nowait()
