"""The kernels' sources must survive PyTorch's translation to HIP, which runs only where an AMD card compiles them.

The translation takes `else kernel<2><<<grid, threads>>>(...)` for one name and drops the space: `elsehipLaunchKernelGGL(...)`, which does not
compile (seen on a W7900D, 2026-12-23: every fused kernel was lost on AMD). A launch after a bare `else` therefore stands in braces. This test
runs the translation itself, so it needs no card."""
import glob
import os
import re

import pytest

import rwkvtune

ROOT = os.path.dirname(rwkvtune.__file__)
SOURCES = sorted(glob.glob(os.path.join(ROOT, '**', '*.cu'), recursive=True))


def translated(text):
    hipify = pytest.importorskip('torch.utils.hipify.hipify_python')
    return hipify.processKernelLaunches(text, {'kernel_launches': [], 'unsupported_calls': []})


def glued(text):
    return re.findall(r'\w+hipLaunchKernelGGL', text)


@pytest.mark.parametrize('path', SOURCES, ids=[os.path.relpath(p, ROOT) for p in SOURCES])
def test_every_launch_stands_alone_after_the_translation(path):
    with open(path) as f:
        source = f.read()
    out = translated(source)
    assert not glued(out)
    assert out.count('hipLaunchKernelGGL(') == len(re.findall(r'<<<', source))      # and none is left out


def test_a_launch_after_a_bare_else_is_what_breaks():
    """The reason for the braces; if this fails, the translation has been repaired and they are only a matter of style."""
    bare = 'void f() { if (a) g<1><<<n, 8>>>(x); else g<2><<<n, 8>>>(x); }'
    assert glued(translated(bare)) == ['elsehipLaunchKernelGGL']
    assert not glued(translated('void f() { if (a) { g<1><<<n, 8>>>(x); } else { g<2><<<n, 8>>>(x); } }'))
