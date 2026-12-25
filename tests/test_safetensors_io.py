"""Weights saved as safetensors can be read by other users, like every other file the framework writes."""

import os
import stat

import pytest
import torch

pytest.importorskip('safetensors')

from rwkvtune.utils.safetensors_io import save_safetensors  # noqa: E402


def mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def test_a_new_file_has_ordinary_permissions(tmp_path):
    from safetensors.torch import load_file
    plain, saved = tmp_path / 'plain', tmp_path / 'w.safetensors'
    plain.write_text('')
    save_safetensors({'a': torch.arange(3.)}, saved, metadata={'format': 'pt'})
    assert mode(saved) == mode(plain)
    assert torch.equal(load_file(str(saved))['a'], torch.arange(3.))


def test_a_file_that_is_replaced_keeps_its_permissions(tmp_path):
    from safetensors.torch import load_file
    saved = tmp_path / 'w.safetensors'
    save_safetensors({'a': torch.zeros(2)}, saved)
    os.chmod(saved, 0o640)
    save_safetensors({'a': torch.ones(4)}, str(saved))
    assert mode(saved) == 0o640
    assert torch.equal(load_file(str(saved))['a'], torch.ones(4))


def test_a_failed_save_leaves_nothing_behind(tmp_path):
    saved = tmp_path / 'w.safetensors'
    with pytest.raises(Exception):
        save_safetensors({'a': 'not a tensor'}, saved)
    assert not saved.exists()
