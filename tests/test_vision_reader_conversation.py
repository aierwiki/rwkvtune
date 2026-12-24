"""Images in a conversation (rwkvtune.vision.reader, the trainer's --context, --followup, --later; 2026-12-24), CPU, tiny RWKV-7.

"And in 2020?" after an answer, or a screenshot that comes as the result of a call: the message with the image does not say what
to look for, the conversation before it does. Checked here:

- the layouts, token by token: a follow-up question with the images once more (the images' own message, its answer, turns as
  text, the question), an image a message after its question; prefix, delimiters, LoRA and state channel at every segment;
- the loss: both answers of a follow-up count, each as if it stood alone; nothing between them does, and the logits are made for
  the counted tokens only;
- the reader is given the conversation (``context_ids``: the latest turns, long texts cut) with the readings that have one and no
  others, and the mark of what is past; without the recipe's ``context`` the message alone;
- from zero: the same model bit for bit where there is no conversation; a checkpoint resumes with it, keeps it, exports it;
- a system message: first of all in every layout, not trained, not given to the reader; a row's own, or one of a file for a share;
- the loader: which rows, which question, which history, turns about other things before a sample; nothing drawn without the options.

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_conversation.py
"""
import collections
import io
import json
import random
import shutil

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from rwkvtune.vision.reader import ReaderRecipe, export, load_reader, train
from rwkvtune.vision.reader.data import (CHINESE, Later, SampleFormat, SystemMessages, Unrelated, call, is_result, parse_among,
                                         parse_multi_single, parse_system, parse_unrelated, prefetcher, result)
from rwkvtune.vision.reader.model import FOLLOWUP, STOP, answer_loss

import test_vision_reader_max_pixels as tiny
from test_vision_reader import C, L, tiny_rwkv
from test_vision_reader_boundary import BATCH, assembled, groups, log_of, make_model as boundary_model, trainer   # noqa: F401
from test_vision_reader_look2_lora import loss_and_grads
from test_vision_reader_max_pixels import GridOnly, load, qwen_tower, same, take, tiny_qwen_dir, tiny_trainer   # noqa: F401

SHOT = call('screenshot', {})
TALK = [{'question': 'And Bo?', 'image': 0, 'answer': '7', 'K': 16, 'fmt': FOLLOWUP,
         'history': [('How old  is Al?', '5'), ('Sure?', 'Yes.')]},
        {'question': 'Which one?', 'images': [1, 0], 'answer': 'the left', 'K': [9, 16], 'fmt': FOLLOWUP, 'blind': True,
         'history': [('What are they?', 'Two cats')]},
        {'question': '', 'image': 2, 'answer': 'B5', 'K': 12, 'fmt': 'image_first', 'history': [('How many dogs?', 'Please send it.')]},
        {'question': 'Function output:', 'image': 0, 'answer': '3', 'K': 16, 'history': [('Count them', SHOT)]},
        {'question': 'Text only', 'image': None, 'answer': 'yes', 'history': [('Hi', 'Hello')]},
        {'question': 'Who?', 'image': 1, 'answer': 'Ann', 'K': 9, 'history': [('Hi', 'Hello')], 'turns': [('When?', 'today')]}]


@pytest.fixture(scope='module')
def rwkv():
    return tiny_rwkv()


@pytest.fixture(scope='module')
def tok():
    return train.official_tokenizer()


def make_model(rwkv, tok, context=0, moved=False, **kw):
    model = boundary_model(rwkv, tok, **kw)
    if context:
        model.enable_context(context)
    if moved:
        with torch.no_grad():
            model.reader.past.copy_(3 * torch.randn(64, generator=torch.Generator().manual_seed(6)))
    return model


# ------------------------------------------------------------------------------------------------- the layouts
def test_layouts_token_by_token(rwkv, tok):
    model = make_model(rwkv, tok, context=64, moved=True, boundary=True)
    (x, ctx, tgt, lens, idx), embeds, state = assembled(model, TALK)
    enc, P, k2 = tok.encode, [0] * 3, model.two_look_k
    asst = enc('\n\nAssistant: <think></think') + enc('>')
    j = iter(range(len(embeds)))

    def image():
        return model.ids_open + [0] * embeds[next(j)].shape[0]
    shut = model.ids_close
    want = [
        P + enc('User: How old  is Al?') + image() + shut + enc('\nHow old  is Al?') + asst + enc('5' + STOP)
        + enc('User: Sure?') + asst + enc('Yes.' + STOP)
        + P + enc('User: And Bo?') + image() + shut + enc('\nAnd Bo?') + asst + enc('7' + STOP),
        P + enc('User:') + image() + shut + image() + shut + enc('\nWhat are they?') + asst + enc('Two cats' + STOP)
        + P + enc('User: Which one?') + image() + shut + image() + shut + enc('\nWhich one?') + asst + enc('the left' + STOP),
        enc('User: How many dogs?') + asst + enc('Please send it.' + STOP) + P + enc('User:') + image() + shut + asst + enc('B5' + STOP),
        enc('User: Count them') + asst + enc(SHOT + STOP)
        + P + enc('User: Function output:') + image() + shut + enc('\nFunction output:') + asst + enc('3' + STOP),
        enc('User: Hi') + asst + enc('Hello' + STOP) + enc('User: Text only') + asst + enc('yes' + STOP),
        enc('User: Hi') + asst + enc('Hello' + STOP) + P + enc('User: Who?') + image() + shut + enc('\nWho?') + asst + enc('Ann' + STOP)
        + enc('User: When?') + asst + enc('today' + STOP)]
    assert next(j, None) is None and lens == [len(w) for w in want]
    for row, w in zip(idx.tolist(), want):
        assert row[:len(w)] == w and not any(row[len(w):])
    # what counts: both answers of a follow-up, the last one otherwise
    counted = []
    for row, (s, n), m in zip(idx.tolist(), tgt, model._tgt_masks):
        counted.append(tok.decode([t for t, c in zip(row[s:s + n], m or [1] * n) if c]))
    assert counted == ['>5\n\n>7\n\n', '>Two cats\n\n>the left\n\n', '>B5\n\n', '>3\n\n', '>yes\n\n', '>Ann\n\n>today\n\n']
    # inputs: prefix and delimiters of every message, the LoRA on every first look, state channel on all of every segment
    reader, i = model.reader, 0
    for row, spans in enumerate(model._img_pos):
        ids = idx[row].tolist()
        for s, k in spans:
            assert torch.equal(x[row, s:s + k], embeds[i].to(x.dtype)) and embeds[i].k2 == k2
            assert ctx.mask[row, s:s + k, 0].tolist() == [True] * (k - k2) + [False] * k2
            assert torch.equal(x[row, s - 4:s], reader.boundary.open) and torch.equal(x[row, s + k:s + k + 3], reader.boundary.close)
            for layer, vecs in zip(reader.state_layers, state):
                assert torch.equal(ctx.inject[layer][row, s:s + k], vecs[i].to(x.dtype))
            i += 1
        assert int(ctx.mask[row].sum()) == sum(k - k2 for _, k in spans)
        at = [p for p in range(lens[row]) if ids[p:p + 3] == P and (not spans or all(not s <= p < s + k for s, k in spans))]
        assert len(at) == (2, 2, 1, 1, 0, 1)[row]
        for p in at:
            assert torch.equal(x[row, p:p + 3], reader.prefix)


def test_first_reading_and_answer_are_those_of_the_question_alone(rwkv, tok):
    model = make_model(rwkv, tok, context=64, moved=True)
    alone = [{'question': 'How old  is Al?', 'image': 0, 'answer': '5', 'K': 16},
             {'question': 'What are they?', 'images': [1, 0], 'answer': 'Two cats', 'K': [9, 16], 'fmt': 'image_first'}]
    one = lambda b: model.loss([b], turn_power=0.0)[0].item()   # noqa: E731  every answer counts as a sample of its own
    for b, first in zip(TALK, alone):
        (x, _, tgt, *_), embeds, _ = assembled(model, [b])
        (y, _, tgt1, *_), embeds1, _ = assembled(model, [first])
        for e, e1 in zip(embeds, embeds1):
            assert torch.allclose(e, e1, atol=1e-5)
        s, n = tgt1[0]
        assert tgt[0][0] == s and torch.allclose(x[0, :s + n], y[0, :s + n], atol=1e-5)
        assert one(b) > one(first) and abs(one(b) - one(first) - second_answer(model, b)) < 1e-2   # bf16 inputs
    batch = TALK + BATCH   # next to other formats every sample keeps its own loss
    together = model.loss(batch, turn_power=0.5)[0].item()
    assert abs(together - sum(model.loss([b], turn_power=0.5)[0].item() for b in batch) / len(batch)) < 1e-2


def test_a_system_message_stands_before_everything(rwkv, tok):
    model = make_model(rwkv, tok, context=64, moved=True, boundary=True)
    text = 'Be brief.\n\n\nTools:\n[\n{"name":"click"}\n]'
    head = tok.encode('System: Be brief.\nTools:\n[\n{"name":"click"}\n]' + STOP)

    def laid_out(b):
        if b.get('image', 0) is None:
            return model.assemble(model.loss_items([b]), [], None), []
        return assembled(model, [b])[:2]
    for b in [*TALK, *BATCH]:
        (x, _, tgt, lens, idx), embeds = laid_out(b)
        masks, at = model._tgt_masks, model._img_pos
        (y, _, tgt1, lens1, idx1), embeds1 = laid_out(dict(b, system=text))
        n = len(head)
        assert idx1[0, :n].tolist() == head and lens1 == [lens[0] + n] and tgt1 == [(tgt[0][0] + n, tgt[0][1])]
        assert idx1[0, n:lens1[0]].tolist() == idx[0, :lens[0]].tolist() and torch.equal(y[0, n:lens1[0]], x[0, :lens[0]])
        assert model._tgt_masks == masks and model._img_pos == [[(s + n, k) for s, k in at[0]]]
        assert all(torch.equal(e, e1) for e, e1 in zip(embeds, embeds1))       # the readings are the same


def second_answer(model, b):
    """CE / sqrt(tokens) of a follow-up's own answer, from the whole sequence's logits."""
    (x, ctx, tgt, lens, idx), *_ = assembled(model, [b])
    with torch.no_grad():
        h = model.run_rwkv(x, ctx)
        ids = model.target_ids(b['answer'])
        s = lens[0] - len(ids)
        logits = model.logits(h[0, s - 1:s - 1 + len(ids)]).float()
    assert idx[0, s:lens[0]].tolist() == ids
    return F.cross_entropy(logits, idx[0, s:lens[0]], reduction='sum').item() / len(ids) ** 0.5


def test_loss_only_makes_the_logits_that_count():
    torch.manual_seed(0)
    h, idx, head, asked = torch.randn(2, 40, 8), torch.randint(0, 11, (2, 40)), torch.randn(8, 11), []

    def logits(x):
        asked.append(x.shape[0])
        return x @ head
    mask = [1, 1, 1] + [0] * 20 + [1, 1]
    tgt = [(10, 25), (5, 4)]
    ce = F.cross_entropy((h[0] @ head)[9:34], idx[0, 10:35], reduction='none')
    other = F.cross_entropy((h[1] @ head)[4:8], idx[1, 5:9], reduction='sum')
    want = {None: (ce[:3].sum() + ce[23:].sum()) / 5 ** 0.75, 0.5: (ce[:3].sum() / 3 ** 0.75 + ce[23:].sum() / 2 ** 0.75) / 2 ** 0.5}
    for power, first in want.items():
        asked.clear()
        loss, n = answer_loss(logits, h, tgt, idx, [mask, None], 0.75, power)
        assert torch.allclose(loss, (first + other / 4 ** 0.75) / 2) and n == 9 and asked == [5, 4]


# ------------------------------------------------------------------------------------------------- what the reader is told
def test_context_is_the_latest_turns(rwkv, tok):
    model = make_model(rwkv, tok, context=40)
    turns = [(f'Question number {i}?', f'answer {i}') for i in range(9)]
    one = len(model.turn_ids(*turns[0]))
    ids = model.context_ids(turns)
    n = 40 // one
    assert 1 < n < 9 and ids == [t for turn in turns[-n:] for t in model.turn_ids(*turn)] and len(ids) <= 40
    assert tok.decode(ids).startswith(f'User: Question number {9 - n}?\n\nAssistant: <think></think>answer {9 - n}\n\n')
    # the latest turn is always there; a long text keeps its beginning and its end
    words = ' '.join(f'w{i}' for i in range(100))
    text = tok.decode(model.context_ids(turns + [(words, 'Yes,\n\nit is')]))
    assert text.startswith('User: w0 w1 ') and ' ... ' in text and 'w99\n\nAssistant: <think></think>Yes,\nit is\n\n' in text
    assert 'w50' not in text and 'Question' not in text and len(tok.encode(text)) < 40 + 25
    assert model.context_ids([]) == []
    assert tok.decode(model.context_ids([('', 'I see a page.')])) == 'User:\n\nAssistant: <think></think>I see a page.\n\n'


def test_which_readings_get_it(rwkv, tok, monkeypatch):
    model, seen = make_model(rwkv, tok, context=64, moved=True), []
    question = model.reader.question
    monkeypatch.setattr(model.reader, 'question', lambda h, m, past=None: seen.append((m.sum(1).tolist(), past)) or question(h, m, past))
    batch = [BATCH[0], *TALK[:4], dict(BATCH[1], fmt='reread', turns=[])]
    grids = model.tower_grids(batch)
    embeds, _ = model.read_samples(batch, grids)
    turn = lambda *t: model.turn_ids(*t)   # noqa: E731
    before = [[], [], turn('How old  is Al?', '5') + turn('Sure?', 'Yes.'), [], [],
              turn('What are they?', 'Two cats'), turn('What are they?', 'Two cats'), turn('How many dogs?', 'Please send it.'),
              turn('Count them', SHOT), [], []]
    told = ['How many?', 'How old  is Al?', 'And Bo?', '', '', 'Which one?', 'Which one?', '', 'Function output:', '', 'Read it.']
    lengths = [len(b) + len(tok.encode('User: ' + q)) for b, q in zip(before, told)]
    assert seen[0] == (lengths, [len(b) for b in before])
    assert seen[1][1] == seen[0][1]   # the second look is conditioned on the same words, then the first look
    questions, Ks, blind, own = model.read_args(batch, grids)
    assert [q for q, b in zip(questions, blind) if not b] == [q for q in told if q] and Ks[1] == Ks[2] == 16
    # each reading by itself, given those words, is the same reading
    for i, (g, K, b, q) in enumerate(zip(own, Ks, before, told)):
        e, _ = model.read_images([q], [g], [K], contexts=[b] if b else None)
        assert torch.allclose(e[0], embeds[i], atol=1e-5), i
    # the mark tells the conversation from the message: the same words without it read differently
    plain, _ = make_model(rwkv, tok, context=64).read_samples(batch, grids)
    differ = [not torch.allclose(a, b, atol=1e-5) for a, b in zip(plain, embeds)]
    assert differ == [bool(b) for b in before]


def test_without_context_the_message_alone(rwkv, tok):
    model = make_model(rwkv, tok)
    assert model.sample_contexts(TALK) is None and make_model(rwkv, tok, context=64).sample_contexts(BATCH) is None
    batch = TALK[:4]
    embeds, _ = model.read_samples(batch, model.tower_grids(batch))
    grid = model.tower([0])[0]
    assert torch.allclose(embeds[1], model.read_images(['And Bo?'], [grid], [16])[0][0], atol=1e-5)


def test_from_zero_it_is_the_same_model(rwkv, tok):
    off, on = make_model(rwkv, tok), make_model(rwkv, tok, context=64)
    assert 'context' not in off.recipe.to_dict() and off.reader.past is None and 'past' not in off.reader.state_dict()
    assert on.recipe.to_dict() == dict(off.recipe.to_dict(), context=64) and ReaderRecipe(**on.recipe.to_dict()) == on.recipe
    (l0, g0), (l1, g1) = loss_and_grads(off, BATCH), loss_and_grads(on, BATCH)
    assert torch.equal(l0, l1) and g1.pop('past') is None and same(g0, g1)
    batch = [dict(b, answer=None) for b in BATCH if not b.get('turns')]
    assert off.generate(batch, max_new=6) == on.generate(batch, max_new=6)
    _, g = loss_and_grads(on, TALK)   # where there is a conversation it learns
    assert g['past'].any() and all(p.grad is None for p in on.rwkv.parameters())


def test_generation_reads_the_conversation(rwkv, tok):
    """The greedy answer's first token is the argmax of the training sequence before the answer."""
    model = make_model(rwkv, tok, context=64, moved=True, boundary=True)
    for b in [*TALK, dict(TALK[0], system='Be brief.'), dict(TALK[4], system='Be brief.')]:
        if b.get('image', 0) is None:
            x, ctx, tgt, lens, idx = model.assemble(model.loss_items([b]), [], None)
        else:
            (x, ctx, tgt, lens, idx), *_ = assembled(model, [b])
        with torch.no_grad():
            h = model.run_rwkv(x, ctx)
        at = lens[0] - len(tok.encode(b['answer'] + STOP)) - 1   # the forced ">"
        first = int(model.logits(h[0, at]).argmax())
        said = []
        model._decode = lambda logits, *a: said.append(int(logits[0].argmax())) or ['']
        model.generate([dict(b, answer=None)])
        assert said == [first]


# ------------------------------------------------------------------------------------------------- the trainer
def micro_batches(step):
    """The first micro-batch has no conversation: its step's gradient of the mark comes from the second alone."""
    return [[{'question': f'How many? {step}', 'image': 0, 'answer': str(3 + step), 'K': 16},
             {'question': 'Read it.', 'image': 1, 'answer': 'B', 'K': 9, 'fmt': 'image_first'}],
            [{'question': 'Text only', 'image': None, 'answer': 'yes'},
             {'question': f'And Bo? {step}', 'image': 0, 'answer': 'left', 'K': 16, 'fmt': FOLLOWUP, 'history': [('And Al?', '4')]}]]


@pytest.fixture
def talks(trainer, monkeypatch):   # noqa: F811
    monkeypatch.setattr(tiny, 'micro_batches', micro_batches)
    return trainer


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_trainer_saves_it_and_resumes_bit_identically(talks, tmp_path, capsys):
    on = ('--boundary', '--context', '64', '--context-lr-mult', '4', '--followup', '0.2:fintab', '--later', '0.1')
    talks(tmp_path / 'whole', '--steps', '3', *on)
    said = capsys.readouterr().out
    assert 'the reader given 64 tokens of the conversation' in said and 'asked a later one, the image read again: 0.2:fintab' in said
    whole = load(tmp_path / 'whole' / 'last.pt')
    assert whole['recipe']['context'] == 64 and whole['reader']['past'].any()
    assert not torch.equal(whole['reader']['past'], whole['reader_ema']['past'])   # averaged too
    assert groups(whole) == [(14, 1.0), (1, 1.0), (2, 1.0), (1, 4.0)]   # LoRA, prefix, boundary, mark
    talks(tmp_path / 'parts', '--steps', '3', '--stop-at', '2', *on)
    talks(tmp_path / 'parts', '--steps', '3', '--resume')   # without repeating the option: the checkpoint's
    parts = load(tmp_path / 'parts' / 'last.pt')
    assert parts['step'] == 3 and all(same(parts[k], whole[k]) for k in ('reader', 'reader_ema', 'opt', 'recipe'))


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_checkpoint_without_it_resumes_with_the_option(trainer, tmp_path):   # noqa: F811
    trainer(tmp_path / 'a', '--steps', '4', '--stop-at', '2')
    base = load(tmp_path / 'a' / 'last.pt')
    assert 'past' not in base['reader'] and 'context' not in base['recipe']
    for name in 'bc':
        shutil.copytree(tmp_path / 'a', tmp_path / name)
    trainer(tmp_path / 'b', '--steps', '3', '--resume')
    trainer(tmp_path / 'c', '--steps', '3', '--resume', '--context', '256')
    b, c = load(tmp_path / 'b' / 'last.pt'), load(tmp_path / 'c' / 'last.pt')
    assert log_of(tmp_path / 'b')[3]['loss'] == log_of(tmp_path / 'c')[3]['loss']   # no conversation in the batch: the same step
    for k, v in b['reader'].items():
        assert torch.equal(v, c['reader'][k]), k
    assert not c['reader']['past'].any() and groups(c) == groups(b) + [(1, 1.0)] and c['recipe']['context'] == 256


@pytest.mark.filterwarnings('ignore:CUDA is not available')
def test_export_and_initial_weights_carry_it(talks, rwkv, tok, tmp_path):
    talks(tmp_path / 'run', '--steps', '2', '--context', '64')
    ck = load(tmp_path / 'run' / 'last.pt')
    model = make_model(rwkv, tok)
    load_reader(model, ck)
    assert model.recipe.context == 64 and torch.equal(model.reader.past, ck['reader_ema']['past'])
    talks(tmp_path / 'more', '--steps', '1', '--context', '96', '--lr', '0', '--init', str(tmp_path / 'run' / 'last.pt'))
    more = load(tmp_path / 'more' / 'last.pt')
    assert more['recipe']['context'] == 96 and torch.equal(more['reader']['past'], ck['reader_ema']['past'])   # not from zero again

    rwkv_path, qwen, out = str(tmp_path / 'rwkv.pth'), tmp_path / 'qwen', str(tmp_path / 'out')
    qwen.mkdir()
    torch.save(tiny_rwkv().state_dict(), rwkv_path)
    config = export.export(str(tmp_path / 'run' / 'last.pt'), rwkv_path, tiny_qwen_dir(qwen), out, state_layers=(1, 2))
    assert config['recipe']['context'] == 64
    _, reader, recipe, *_ = export.load_reader_parts(out)
    assert recipe.context == 64 and torch.equal(reader.past, ck['reader_ema']['past'])
    path = tmp_path / 'out' / 'config.json'
    cfg = json.loads(path.read_text())
    del cfg['recipe']['context']
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='context=0'):
        export.load_reader_parts(out)


def test_options():
    args = train.parse_args(tiny.BASE)
    assert (args.context, args.context_lr_mult, args.followup, args.later, args.unrelated, args.system) == (0, 1.0, [], 0.0, None, None)
    for bad in (['--context', '5'], ['--context', '-1'], ['--later', '2'], ['--followup', '1.5:x'], ['--followup', '0.1:('],
                ['--unrelated', '1.5'], ['--unrelated', '0.2:0'], ['--unrelated', '0.2:x'], ['--system', '0.2'], ['--system', '0.2:/nowhere']):
        with pytest.raises(SystemExit):
            train.parse_args([*tiny.BASE, *bad])
    assert parse_unrelated(None) is None and parse_unrelated('0') is None
    assert [(u.share, u.most) for u in map(parse_unrelated, ('0.2', '0.1:5'))] == [(0.2, 3), (0.1, 5)]


# ------------------------------------------------------------------------------------------------- the loader
def row(n, kind='multi', source='fintab', q='What is the total of item {i}?', **more):
    b = io.BytesIO()
    Image.new('RGB', (32, 32), (n, 9, 9)).save(b, 'PNG')
    qas = [(q.format(i=i), str(i)) for i in range(n)]
    return dict({'image': b.getvalue(), 'question': qas[0][0], 'answer': qas[0][1], 'kind': kind, '_file': f'/d/{source}-00001.parquet',
                 'turns': json.dumps(qas[1:]) if n > 1 else None}, **more)


def number(q):
    return int(q.split('item ')[1].split('?')[0])


def test_follow_up_rows():
    fmt = SampleFormat(0.0, blind_frac=0.4, reread_frac=0.5, multi_single=parse_multi_single(['1']),
                       followup=parse_multi_single(['0.3:^fintab', '1:^talks']))
    rng, seen, past, blind = random.Random(1), collections.Counter(), collections.Counter(), 0
    for _ in range(3000):
        it = fmt(row(5), rng)
        seen[it.get('fmt') == FOLLOWUP] += 1
        if it.get('fmt') == FOLLOWUP:
            asked = [number(q) for q, _ in it['history']] + [number(it['question'])]
            assert len(set(asked)) == len(asked) and it['answer'] == str(asked[-1]) and 'turns' not in it
            assert all(a == str(number(q)) for q, a in it['history'])
            past[len(it['history'])] += 1
            blind += it['blind']
        else:
            assert 'history' not in it
    assert 0.27 < seen[True] / 3000 < 0.33 and 0.55 < past[1] / seen[True] < 0.65 and set(past) == {1, 2, 3}
    assert 0.33 < blind / seen[True] < 0.47
    # a conversation keeps its order: any later question, everything before it
    asked = collections.Counter()
    for _ in range(600):
        it = fmt(row(4, kind='talk', source='talks'), rng)
        n = number(it['question'])
        assert [number(q) for q, _ in it['history']] == list(range(n)) and it['fmt'] == FOLLOWUP
        asked[n] += 1
    assert set(asked) == {1, 2, 3} and min(asked.values()) > 150
    # other rows: none; one question, a thinking text, other kinds, more images than are read twice
    for r in (row(1), row(3, kind='short'), row(3, think='Two and two.', source='talks'), row(3, source='web'),
              dict(row(3, source='talks'), image=None, images=[row(1)['image']] * 9)):
        assert all(fmt(r, rng).get('fmt') != FOLLOWUP for _ in range(40))


def test_later_rows():
    fmt, rng = SampleFormat(0.0, blind_frac=0.4, reread_frac=0.5, later=Later(0.25)), random.Random(2)
    n, called, last, plain, forms = 0, 0, collections.Counter(), collections.Counter(), collections.Counter()
    for _ in range(4000):
        it = fmt(row(1), rng)
        if 'history' not in it:
            plain[it.get('fmt')] += 1
            continue
        n += 1
        assert it['history'][0][0].startswith('What is the total') and it['answer'] == '0' and 'total' not in it['question']
        assert it.get('fmt') in (None, 'image_first') and (it['question'] or it['fmt'] == 'image_first')
        if is_result(it['question']):
            called += 1
            last[len(it['history'])] += 1
            tags = it['question'].startswith('<tool_response>')   # one conversation, one format
            forms[tags, it['question'] == result('', tags)] += 1
            begin, end = ('<tool_call>\n', '\n</tool_call>') if tags else ('```json\n', '\n```')
            assert 'fmt' not in it and all(is_result(q) and q.startswith('<tool_response>') == tags for q, _ in it['history'][1:])
            for _, says in it['history']:
                assert says.startswith(begin) and says.endswith(end)
                assert set(json.loads(says[len(begin):-len(end)])) == {'name', 'arguments'}
    assert 0.17 < n / 4000 < 0.23   # a quarter of all but the re-read ones
    assert 0.45 < called / n < 0.55 and 0.2 < last[2] / called < 0.4 and plain['reread'] > 700
    assert 0.4 < (forms[True, True] + forms[True, False]) / called < 0.6 and 0.2 < (forms[True, False] + forms[False, False]) / called < 0.4
    zh = [fmt(row(1, q='这张表的合计是多少？{i}'), rng) for _ in range(400)]
    said = [it['history'][0][1] for it in zh if it.get('history') and not is_result(it['question'])]
    assert len(said) > 20 and all(CHINESE.search(x) for x in said)
    for r in (row(3, kind='short'), row(1, q=' {i}'[:1])):   # later turns, no question: as they are
        assert all('history' not in fmt(r, rng) for _ in range(60))


def test_with_images_of_other_rows():
    """The question that names its image goes before the images; a follow-up keeps its own image alone."""
    fmt, rng = SampleFormat(0.0, among=parse_among(['1:3']), followup=parse_multi_single(['1:^talks']), later=Later(1.0)), random.Random(3)
    for i in range(20):
        fmt(row(1, source=f's{i}', image=row(i + 2)['image']), rng)
    it = fmt(row(1), rng)
    assert len(it['images']) > 1 and 'image' in it['history'][0][0].lower() + ' image' and (is_result(it['question']) or it['question'] in ('',) + tuple(t for _, t in Later.ASKED))
    it = fmt(row(3, kind='talk', source='talks'), rng)
    assert 'image' in it and it['fmt'] == FOLLOWUP


def test_turns_about_other_things():
    fmt, rng = SampleFormat(0.0, blind_frac=0.4, reread_frac=0.5, unrelated=parse_unrelated('0.25:2')), random.Random(4)
    n, turns, forms = 0, collections.Counter(), collections.Counter()
    for i in range(4000):
        it = fmt(row(1, q=f'What is on page {i % 500}?'), rng)
        said = it.get('history')
        assert it['question'] == f'What is on page {i % 500}?' and it['answer'] == '0'
        if said:
            n += 1
            turns[len(said)] += 1
            forms[it.get('fmt')] += 1
            assert len({q for q, _ in said}) == len(said) and it['question'] not in [q for q, _ in said]
            assert all(q.startswith('What is on page ') and a == '0' for q, a in said)
    assert 0.23 < n / 4000 < 0.27 and 0.45 < turns[1] / n < 0.55 and set(turns) == {1, 2} and set(forms) == {None, 'image_first', 'reread'}

    # the same question again: never its own answer; a long one is nobody's turn before
    fmt = SampleFormat(0.0, unrelated=Unrelated(1.0))
    assert all('history' not in fmt(row(1), rng) for _ in range(9))
    fmt(row(1, q='Write it out.', answer='x' * 700), rng)
    assert fmt(row(1, q='Other?'), rng)['history'] == [('What is the total of item 0?', '0')]

    # one with a system message has turns before it, and is nobody's turn itself
    it = fmt(row(1, q='Click it.', system='Tools: []'), rng)
    assert it['system'] == 'Tools: []' and it['history'] and set(it['history']) <= {('What is the total of item 0?', '0'), ('Other?', '0')}
    assert all('Click it.' not in [q for q, _ in fmt(row(1, q=q), rng)['history']] for q in ('Other?', 'What is the total of item 0?') * 9)

    # several questions in one conversation keep their order after it; one that is a message after its question has it before both
    it = fmt(row(3, kind='short'), rng)
    assert len(it['turns']) == 2 and it['history'] == [('Other?', '0')]
    fmt = SampleFormat(0.0, later=Later(1.0), unrelated=Unrelated(1.0))
    fmt(row(1, q='Other?'), rng)
    it = fmt(row(1), rng)
    assert it['history'][0] == ('Other?', '0') and it['history'][1][0] == 'What is the total of item 0?' and 'total' not in it['question']

    # a follow-up: after the images' own message, and only when it does not lean on the turn before it
    fmt = SampleFormat(0.0, followup=parse_multi_single(['1']), unrelated=Unrelated(1.0))
    for r in [row(1, q=f'Other {i}?') for i in range(9)]:
        fmt(r, rng)
    it = fmt(row(3), rng)
    assert it['fmt'] == FOLLOWUP and 'item' in it['history'][0][0] and it['history'][1][0].startswith('Other ')
    assert 'item' in it['question'] and all('item' in q for q, _ in it['history'][1:] if not q.startswith('Other '))
    it = fmt(row(3, kind='talk'), rng)
    assert it['fmt'] == FOLLOWUP and [number(q) for q, _ in it['history']] == list(range(len(it['history'])))


def test_a_row_with_earlier_turns():
    """Column history: the conversation before the message with the image, as it is; the row stays out of what is made of other rows."""
    before = [['Open the  settings, then save.', SHOT], [result('OK'), call('click', {'x': 4, 'y': 5})]]
    mine = dict(q=result('Clicked.') + '\nOpen the settings, then save.', answer=call('click', {'x': 7, 'y': 8}), history=json.dumps(before))
    want = [('Open the  settings, then save.', SHOT), (result('OK'), call('click', {'x': 4, 'y': 5}))]
    it = SampleFormat(0.0)(row(1, **mine), random.Random(1))
    assert it['history'] == want and it['question'] == mine['q'] and it['answer'] == mine['answer'] and it.get('fmt') is None
    for none in (None, '', '[]'):
        assert not SampleFormat(0.0)(row(1, history=none), random.Random(1)).get('history')

    # everything that could happen to it does: other turns come before its own, a system message; nothing else
    rng = random.Random(3)
    fmt = SampleFormat(0.0, among=parse_among(['1:3'], unnamed=0.5), followup=parse_multi_single(['1']), later=Later(1.0), unrelated=Unrelated(1.0),
                       system=SystemMessages(1.0, ['x']))
    for i in range(9):
        fmt(row(1, q=f'Other {i}?'), rng)
    for kind in ('short', 'multi', 'talk'):
        it = fmt(row(3, kind=kind, **{**mine, 'history': json.dumps(before)}), rng)
        assert it['history'][-2:] == want and 1 <= len(it['history'][:-2]) <= 3 and all(q.startswith('Other ') for q, _ in it['history'][:-2])
        assert 'images' not in it and it.get('fmt') is None and it['system'] == 'x' and len(it['turns']) == 2
    assert all(result('Clicked.') not in q for _ in range(30) for q, _ in fmt(row(1, q='Again?'), rng)['history'])   # nobody else's turn


def test_system_messages(tmp_path):
    f = tmp_path / 'system.jsonl'
    f.write_text('"Be brief."\n\n"You are an agent.\\nTools:\\n[]"\n', encoding='utf-8')
    fmt, rng = SampleFormat(0.0, blind_frac=0.4, reread_frac=0.5, system=parse_system(f'0.25:{f}')), random.Random(4)
    got = collections.Counter(fmt(row(1), rng).get('system') for _ in range(4000))
    assert set(got) == {None, 'Be brief.', 'You are an agent.\nTools:\n[]'} and 2900 < got[None] < 3100 and 0.8 < got['Be brief.'] / 500 < 1.2
    fmt = SampleFormat(0.0, followup=parse_multi_single(['1']), unrelated=Unrelated(1.0), system=SystemMessages(1.0, ['x']))
    assert fmt(row(1, system=' Mine. '), rng)['system'] == 'Mine.'              # a row's own stays
    it = fmt(row(3), rng)
    assert it['system'] == 'x' and it['fmt'] == FOLLOWUP
    assert SampleFormat(0.0)(row(1, system='Mine.'), rng)['system'] == 'Mine.' and 'system' not in SampleFormat(0.0)(row(1, system=''), rng)
    assert parse_system(None) is None and parse_system(f'0:{f}') is None
    f.write_text('{"a": 1}\n')
    for bad in ('0.2', f'2:{f}', f'x:{f}', f'0.2:{f}'):
        with pytest.raises(ValueError):
            parse_system(bad)


def test_the_length_of_a_system_message_counts():
    size = {}
    for text in ('', 'word ' * 300):
        feed = prefetcher(iter([row(1, system=text)] * 400), GridOnly(qwen_tower()), SampleFormat(0.0), 4000, workers=1, pool=4)
        size[bool(text)] = min(x['est'] for x in take(feed, 20)[0])      # K is drawn: the smallest one
        feed.close()
    assert size[True] - size[False] == 1499 // 3


def test_nothing_is_drawn_without_the_options():
    a, b = random.Random(5), random.Random(5)
    x, y = SampleFormat(0.5, 0.4, reread_frac=0.5), SampleFormat(0.5, 0.4, reread_frac=0.5, followup=(), later=None, unrelated=None,
                                                                        system=None)
    rows = [row(4), row(1), row(3, kind='talk'), row(3, kind='short')]
    for r in rows * 20:
        x(r, a), y(r, b)
        assert a.getstate() == b.getstate()
    it = x(row(3, kind='talk'), a)   # a conversation without the option: text turns in their order
    assert number(it['question']) == 0 and [number(q) for q, _ in it['turns']] == [1, 2]
