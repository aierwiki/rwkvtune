"""A machine without a CUDA toolkit builds the kernels with the compiler that pip installs, and without any compiler it is told
what to install (2026-12-24, the published vision model tried on such a machine: the server ended with ninja's output)."""
from pathlib import Path

import pytest
import torch
import torch.utils.cpp_extension as extension

from rwkvtune.models.rwkv7.operators import wkv_loader
from rwkvtune.models.rwkv7.operators.cuda_compiler import cuda_compiler, find_cuda_compiler

FILES = 'bin/nvcc', 'nvvm/bin/cicc', 'include/cuda.h', 'lib/libcudart.so.99'


@pytest.fixture
def pip_installs(tmp_path, monkeypatch):
    """A machine without a toolkit and a PyTorch for CUDA 99; the function puts files where pip puts CUDA's."""
    monkeypatch.setattr(torch.version, 'cuda', '99.1')
    monkeypatch.setattr(torch.version, 'hip', None, raising=False)
    monkeypatch.setattr(extension, 'CUDA_HOME', None)
    monkeypatch.delenv('PYTORCH_NVCC', raising=False)
    monkeypatch.setenv('TORCH_EXTENSIONS_DIR', str(tmp_path / 'cache'))

    def put(files, release='cu99'):
        for f in files:
            path = tmp_path / 'site' / 'nvidia' / release / f
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f)
        monkeypatch.syspath_prepend(str(tmp_path / 'site'))
    return put


def test_the_compiler_of_pip_becomes_the_toolkit(tmp_path, pip_installs):
    pip_installs(FILES)
    home = find_cuda_compiler(tmp_path / 'cache')
    assert extension.CUDA_HOME == home and Path(home).parent == tmp_path / 'cache'
    assert [(Path(home) / f).read_text() for f in FILES[:3]] == list(FILES[:3])
    assert (Path(home) / 'lib' / 'libcudart.so').read_text() == FILES[3]    # the name the linker asks for
    assert find_cuda_compiler(tmp_path / 'cache') == home
    extension.CUDA_HOME = None                                              # the next process: the links are there
    assert find_cuda_compiler(tmp_path / 'cache') == home


def test_a_toolkit_of_the_machine_is_kept(tmp_path, pip_installs):
    pip_installs(FILES)
    nvcc = tmp_path / 'own' / 'bin' / 'nvcc'
    nvcc.parent.mkdir(parents=True)
    extension.CUDA_HOME = str(tmp_path / 'own')
    assert find_cuda_compiler(tmp_path / 'cache') != str(tmp_path / 'own')  # only a runtime, no compiler in it
    nvcc.write_text('')
    extension.CUDA_HOME = str(tmp_path / 'own')
    assert find_cuda_compiler(tmp_path / 'cache') == extension.CUDA_HOME == str(tmp_path / 'own')


@pytest.mark.parametrize('files, release', [(FILES[1:], 'cu99'),            # what PyTorch installs by itself
                                            (FILES, 'cu98')])               # the compiler of another CUDA
def test_what_cannot_build_is_not_taken(tmp_path, pip_installs, files, release):
    pip_installs(files, release)
    assert find_cuda_compiler(tmp_path / 'cache') is None and extension.CUDA_HOME is None


def test_only_an_error_without_a_compiler_is_put_in_other_words(tmp_path, pip_installs):
    with pytest.raises(RuntimeError, match=r'cuda-toolkit\[nvcc\]'):
        with cuda_compiler(tmp_path / 'cache'):
            raise OSError('CUDA_HOME environment variable is not set')
    pip_installs(FILES)
    with pytest.raises(OSError, match='an error in the source'):
        with cuda_compiler(tmp_path / 'cache'):
            raise OSError('an error in the source')


def test_without_a_compiler_training_says_what_to_install(pip_installs, monkeypatch):
    def load(**kwargs):
        raise OSError('CUDA_HOME environment variable is not set')
    monkeypatch.setattr(extension, 'load', load)
    with pytest.raises(RuntimeError, match=r'cuda-toolkit\[nvcc\]'):
        wkv_loader.load_cuda_operator_train(48)
    assert 48 not in wkv_loader._cuda_operator_train
