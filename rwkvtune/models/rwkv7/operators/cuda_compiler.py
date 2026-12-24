"""A CUDA compiler for the kernels where the machine has none of its own: the one that pip installs.

The kernels are compiled on first use by ``torch.utils.cpp_extension``. It takes the CUDA toolkit at CUDA_HOME, else the one of the
``nvcc`` on PATH, else /usr/local/cuda. A machine with the driver and pip's PyTorch has none of these, but most of a toolkit:
PyTorch installs CUDA's headers and libraries into site-packages/nvidia/cu13, and ``pip install "cuda-toolkit[nvcc]"`` adds the
compiler of the same release to them. What is still missing is a name: the linker asks for libcudart.so, the package has
libcudart.so.13. ``cuda_compiler`` gives torch a folder of links, in the cache of the built kernels, that has it.
"""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

NO_COMPILER = ('no CUDA compiler (nvcc) found. pip install "cuda-toolkit[nvcc]" puts one beside PyTorch; or set CUDA_HOME to a '
               'CUDA toolkit')


def _pip_toolkit(major: str) -> Optional[Path]:
    """site-packages/nvidia/cu<major> if everything a build needs is in it."""
    from importlib.util import find_spec
    try:
        folders = list(find_spec('nvidia').submodule_search_locations)
    except (AttributeError, TypeError, ValueError):   # no such package, or not a folder of packages
        return None
    for folder in folders:
        toolkit = Path(folder) / f'cu{major}'
        if all((toolkit / f).exists() for f in ('bin/nvcc', 'nvvm/bin/cicc', 'include/cuda.h', f'lib/libcudart.so.{major}')):
            return toolkit
    return None


def _as_cuda_home(toolkit: Path, major: str, cache: Path) -> Path:
    home = cache / f'cuda_home-{hashlib.sha256(str(toolkit).encode()).hexdigest()[:12]}'
    links = {name: toolkit / name for name in ('bin', 'include', 'nvvm')}
    links['lib/libcudart.so'] = toolkit / 'lib' / f'libcudart.so.{major}'
    for name, target in links.items():
        link = home / name
        if link.is_symlink() and os.readlink(link) == str(target):
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        part = link.with_name(f'.{link.name}.{os.getpid()}')   # processes that start together: each puts a whole link there
        part.symlink_to(target)
        os.replace(part, link)
    return home


def find_cuda_compiler(cache: Path) -> Optional[str]:
    """The toolkit that ``torch.utils.cpp_extension`` will compile with: its own choice if there is a compiler in it, else
    pip's, which it is then told to use. None: there is no compiler. ``cache``: where the folder of links goes."""
    import torch
    import torch.utils.cpp_extension as extension
    if getattr(torch.version, 'hip', None):
        return 'hipcc'                      # ROCm has its own compiler and its own rules
    home = extension.CUDA_HOME
    if os.environ.get('PYTORCH_NVCC') or (home and os.path.exists(os.path.join(home, 'bin', 'nvcc'))):
        return home or os.environ['PYTORCH_NVCC']
    major = (torch.version.cuda or '').split('.')[0]
    toolkit = _pip_toolkit(major) if major else None
    if toolkit is None:
        return None
    extension.CUDA_HOME = str(_as_cuda_home(toolkit, major, Path(cache)))
    return extension.CUDA_HOME


@contextmanager
def cuda_compiler(cache: Path):
    """Around a build: torch finds a compiler if there is one, and a build that fails for want of one says what to install."""
    found = find_cuda_compiler(cache)
    try:
        yield found
    except Exception as e:
        if found is None:
            raise RuntimeError(NO_COMPILER) from e
        raise
