"""expand_mix (2026-12-19): a fixed data list ("file@N" entries, expanded on one machine and replayed on another) must
not silently lose files that the other machine lacks; globs that match nothing stay a logged count."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rwkvtune.vision.reader.data import expand_mix  # noqa: E402


def touch(d, name):
    p = os.path.join(d, name)
    open(p, 'w').close()
    return p


def test_fixed_list_with_a_missing_file_raises(tmp_path):
    a, b = touch(tmp_path, 'a-00000.parquet'), touch(tmp_path, 'b-00000.parquet')
    gone = str(tmp_path / 'c-00000.parquet')
    with pytest.raises(FileNotFoundError) as e:
        expand_mix(f'{a}@2,{gone}@3,{b}', log=lambda *x: None)
    assert '1 data file(s)' in str(e.value) and 'c-00000.parquet' in str(e.value)


def test_fixed_list_complete_expands_with_repeats(tmp_path):
    a, b = touch(tmp_path, 'a-00000.parquet'), touch(tmp_path, 'b-00000.parquet')
    assert expand_mix(f'{a}@2,{b}', log=lambda *x: None) == [a, a, b]


def test_glob_matching_nothing_is_logged_not_raised(tmp_path):
    a = touch(tmp_path, 'a-00000.parquet')
    logged = []
    out = expand_mix(f'{tmp_path}/a-*.parquet,{tmp_path}/nodir/*.parquet@0.5', log=logged.append)
    assert out == [a]
    assert any('nodir' in m and ': 0 files' in m for m in logged)


def test_glob_weights_unchanged(tmp_path):
    fs = [touch(tmp_path, f'x-{i:05d}.parquet') for i in range(4)]
    assert expand_mix(f'{tmp_path}/x-*.parquet@0.5', log=lambda *x: None) == fs[::2]
    assert expand_mix(f'{tmp_path}/x-*.parquet@2', log=lambda *x: None) == fs * 2
