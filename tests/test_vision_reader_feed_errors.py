"""What the training feed (rwkvtune.vision.reader.data.prefetcher) does with rows and streams that fail, CPU.

Its workers are threads. One that met an error ended without a word to the training, and once all of them had, the training
waited forever (2026-12-23, found in a test). Now:
- a row whose image cannot be prepared (a strip 300 times as long as wide: the processor refuses it) is left out, with a
  line in the log, and the others go on;
- a feed that is closed or dropped ends its workers: they used to go on, and their draws from the shared random generator
  changed those of whatever ran next (a test after a feed's test failed for it);
- ROW_FAILURES rows of one worker in a row, an error of the stream, and a stream that ends reach the training as that error.

Run: PYTHONPATH=. python -m pytest tests/test_vision_reader_feed_errors.py
"""
import itertools
import threading

import pytest

from rwkvtune.vision.reader import data
from rwkvtune.vision.reader.data import SampleFormat, prefetcher

from test_vision_reader_max_pixels import GridOnly, png, qwen_tower, take

GOOD = {'image': png((640, 480)), 'question': 'What is it?', 'answer': 'a wall', 'kind': 'short', '_file': '/d/good-0.parquet'}
STRIP = dict(GOOD, image=png((3000, 10)), _file='/d/strips-0.parquet')


def feed(rows, workers=2):
    return prefetcher(rows, GridOnly(qwen_tower()), SampleFormat(), 4000, workers=workers, pool=8)


def within(seconds, f):
    """f's result or error; a failure when it does not come: a feed that waits forever must not hang the tests."""
    out = []

    def run():
        try:
            out.append((f(), None))
        except Exception as e:
            out.append((None, e))
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    assert out, 'the feed still waits'
    return out[0]


def test_a_row_that_fails_is_left_out(capsys):
    (items, _), error = within(60, lambda: take(feed(itertools.cycle([GOOD, STRIP, GOOD])), 64))
    assert error is None and len(items) >= 64
    said = [x for x in capsys.readouterr().out.splitlines() if 'left out' in x]
    assert len(said) > 20 and all(x.startswith('a row of strips-0.parquet left out: ValueError: ') for x in said)


def test_rows_that_all_fail_end_the_training(capsys):
    got, error = within(60, lambda: take(feed(itertools.repeat(STRIP)), 8))
    assert got is None and isinstance(error, ValueError) and 'aspect ratio' in str(error)
    assert capsys.readouterr().out.count('left out') >= data.ROW_FAILURES


def broken():
    yield from [GOOD] * 20
    raise OSError('shard-3.parquet: unexpected end of file')


@pytest.mark.parametrize('workers', [1, 4])
def test_an_error_of_the_stream_reaches_the_training(workers):
    got, error = within(60, lambda: take(feed(broken(), workers), 100))
    # with several workers another may meet the ended stream first
    assert got is None and (isinstance(error, OSError) and 'unexpected end' in str(error) or workers > 1 and 'ran out' in str(error))


def test_a_stream_that_ends():
    got, error = within(60, lambda: take(feed(iter([GOOD] * 20)), 100))
    assert got is None and isinstance(error, RuntimeError) and str(error) == 'the training data ran out'


@pytest.mark.parametrize('drop', [False, True])
def test_a_feed_that_is_closed_ends_its_workers(drop):
    before = set(threading.enumerate())
    f = feed(itertools.repeat(GOOD), workers=3)
    take(f, 8)
    mine = set(threading.enumerate()) - before
    assert len(mine) == 3
    if drop:
        del f
    else:
        f.close()
    assert not any(t.is_alive() for t in mine)
