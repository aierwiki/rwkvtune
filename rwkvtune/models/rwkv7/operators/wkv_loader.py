"""
RWKV7 WKV Operator Loader - Unified Entry Point

Responsibilities:
- Load appropriate WKV operator based on device type (CPU/CUDA)
- Manage operator cache to avoid repeated compilation
- Provide unified interface for upper layer calls
- Manage standard training and infinite context (infctx) operators

Design Principles:
- Single responsibility: Each function does one thing
- Lazy loading: Compile CUDA operators only when needed
- Clear separation: CPU and CUDA logic separated
"""

import hashlib
import os
import sys
import time
import threading
from contextlib import contextmanager
from typing import Any, Callable, Optional
from pathlib import Path


# ============================================================================
# Global Cache
# ============================================================================
_cpu_operators = {}
_cuda_operator_train = {}
_cuda_train_kernels = {}   # the torch.ops namespaces behind them
_cuda_operator_inference = {}
_cuda_operator_infctx = None
_load_lock = threading.Lock()

# ============================================================================
# Compiler flags (NVIDIA nvcc or AMD ROCm hipcc)
# ============================================================================

def _is_hip() -> bool:
    """True on ROCm builds of PyTorch, where AMD GPUs appear as device "cuda"."""
    import torch
    return bool(getattr(torch.version, "hip", None))


def _kernel_cflags(defines) -> list:
    """Flags for the official RWKV-7 kernels.

    On ROCm, torch.utils.cpp_extension hipifies the .cu sources and compiles them
    with hipcc, which rejects nvcc-only options such as --use_fast_math and -Xptxas.
    """
    if _is_hip():
        return list(defines) + ['-O3', '-ffast-math']
    return ['-res-usage'] + list(defines) + [
        '--use_fast_math', '-O3', '-Xptxas -O3', '--extra-device-vectorization']


def _elementwise_cflags(defines) -> list:
    """Flags for the fused element-wise kernels (tmix_mix6, relu2, tmix_core).

    No fast-math: these kernels are memory-bound and must round exactly as PyTorch's eager bf16 ops (fp32 denormals
    kept, no a*b+c contraction across a bf16 rounding)."""
    if _is_hip():
        return list(defines) + ['-O3']
    return ['-res-usage'] + list(defines) + ['-O3', '-Xptxas -O3', '--extra-device-vectorization']


def _infctx_cuda_cflags() -> list:
    # -std and the C++ ABI are left to torch.utils.cpp_extension: recent PyTorch
    # requires C++20 and sets its own ABI flag, so forcing -std=c++17 or
    # -D_GLIBCXX_USE_CXX11_ABI=0 breaks the build.
    # So is the GPU architecture, as for the other kernels: PyTorch builds for the cards it sees. A list of architectures
    # given here began with compute_70, which CUDA 13 no longer has: the kernel was not built, and training went on with
    # the PyTorch recurrence after one line of output.
    if _is_hip():
        return ['-O3', '-ffast-math']
    return ['-O3', '--use_fast_math']


# ============================================================================
# Extension names
# ============================================================================
#
# The official kernels register fixed TORCH_LIBRARY namespaces (``wind_backstepping``, ``wkv7s_custom``) and were
# JIT-built under fixed module names. A namespace can be registered once per process, so two head sizes could not
# coexist, and importing rwkvtune next to other code that builds the same kernels aborted the process. Every
# extension is therefore built under a package- and head-size-specific name, which is also its op namespace
# (passed to the C++ side as -DRWKVTUNE_OP_NAMESPACE=<name>) and its build-cache directory.

_PACKAGE_PREFIX = "rwkvtune"
_NAMESPACE_MACRO = "RWKVTUNE_OP_NAMESPACE"


def extension_name(kind: str, head_size=None) -> str:
    """Module name, build-cache directory and TORCH_LIBRARY namespace of one rwkvtune kernel extension.

    kind: 'wkv7' (training), 'wkv7s' (stateful inference), 'wkv7_infctx', 'tmix_mix6' (fused time-mix token
    shift), 'relu2' (fused channel-mix relu^2), 'tmix_core' (fused time-mix arithmetic), 'block' (a block in one
    call) or a kernel given to ``load_cuda_operator_from``; head_size: compiled-in head size (None for kernels that take
    it at run time or have none)."""
    if kind not in ("wkv7", "wkv7s", "wkv7_infctx", *_ELEMENTWISE_SOURCES):
        raise ValueError(f"Unknown RWKV-7 kernel kind: {kind!r}")
    name = f"{_PACKAGE_PREFIX}_{kind}"
    if head_size is not None:
        if isinstance(head_size, bool) or int(head_size) != head_size or head_size <= 0:
            raise ValueError(f"head_size must be a positive integer, got {head_size!r}")
        name += f"_h{int(head_size)}"
    return name


def _namespace_define(namespace: str) -> str:
    return f"-D{_NAMESPACE_MACRO}={namespace}"


# ============================================================================
# Distributed Training Utilities
# ============================================================================

def _get_rank():
    """Get current process rank."""
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except:
        pass
    try:
        return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    except Exception:
        return 0
    return 0

def _get_world_size():
    """Get total number of processes."""
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
    except:
        pass
    try:
        return int(os.environ.get("WORLD_SIZE", "1"))
    except Exception:
        return 1
    return 1

# ============================================================================
# Compilation Cache Detection
# ============================================================================

def _get_cache_dir():
    """Get PyTorch extension cache directory."""
    import torch.utils.cpp_extension as cpp_ext
    cache_dir = os.environ.get('TORCH_EXTENSIONS_DIR')
    if cache_dir is None:
        cache_dir = os.path.join(os.path.expanduser('~'), '.cache', 'torch_extensions')
    return Path(cache_dir)


@contextmanager
def _interprocess_build_lock(module_name: str):
    cache_dir = _get_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir / f".{module_name}.lock"
    f = open(lock_path, "a+")
    try:
        try:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        except Exception:
            pass
        yield
    finally:
        try:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            f.close()
        except Exception:
            pass


def _extension_build_dirs(module_name: str) -> list:
    """Directories where ``torch.utils.cpp_extension.load(name=module_name)`` builds.

    torch's own rule is used when available (it differs across versions, e.g. the ROCm folder name); otherwise
    the extension root and its per-Python/accelerator sub-folders are searched."""
    dirs = []
    try:
        from torch.utils.cpp_extension import _get_build_directory
        dirs.append(Path(_get_build_directory(module_name, verbose=False)))
    except Exception:
        pass
    root = os.environ.get('TORCH_EXTENSIONS_DIR')
    if root is None:
        try:
            from torch.utils.cpp_extension import get_default_build_root
            root = get_default_build_root()
        except Exception:
            root = os.path.join(os.path.expanduser('~'), '.cache', 'torch_extensions')
    root = Path(root)
    for candidate in [root / module_name, *(d for pattern in (module_name, f"{module_name}-*") for d in
                                            sorted([*root.glob(pattern), *root.glob(f"*/{pattern}")]))]:
        if candidate not in dirs:
            dirs.append(candidate)
    return dirs


def _check_cache_exists(module_name: str) -> bool:
    """Whether a built library of ``module_name`` (the name passed to ``load``) is already in the cache.

    Only changes log messages ("cached" vs "compiling"); torch decides whether to rebuild."""
    try:
        for build_dir in _extension_build_dirs(module_name):
            if build_dir.is_dir() and any(f.suffix in ('.so', '.pyd') for f in build_dir.iterdir()):
                return True
        return False
    except Exception:
        return False


def _shared_build(module_name: str, sources: list, flags) -> tuple:
    """(build directory, sources) for ``load``: a directory named after what is built (the contents of the sources, the
    flags, the torch version) and copies of the sources beside it.

    ninja builds again whenever a command changes, and the commands hold the sources' paths. With the package's own
    files every copy of the package built its kernels again, in the one directory of the module: code directories that
    took turns on a machine recompiled at every start (four minutes on a training box, 2026-12-22). Copies with the same
    kernels now share one build, and different kernels do not overwrite each other's."""
    import torch
    try:
        from torch.utils.cpp_extension import _get_build_directory
    except ImportError:
        return None, sources
    texts = [Path(s).read_bytes() for s in sources]
    key = hashlib.sha256(repr((texts, flags, torch.__version__)).encode()).hexdigest()[:12]
    build = Path(_get_build_directory(f'{module_name}-{key}', verbose=False))
    copies = [build.parent / 'sources' / build.name / os.path.basename(s) for s in sources]
    for path, text in zip(copies, texts):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_bytes() != text:   # written once: a file with a new time is built again
            part = path.with_name(f'.{path.name}.{os.getpid()}')
            part.write_bytes(text)
            os.replace(part, path)
    return str(build), [str(p) for p in copies]


def _load_extension(module_name: str, sources: list, *, extra_cflags=None, extra_cuda_cflags=None,
                    is_python_module: bool = False):
    """JIT-build or load one extension, in every process independently.

    An interprocess file lock serialises builds of the same module: the first process to get it compiles, the others
    wait for the lock and then load the cached build (torch's own build-directory lock backs this up).
    2026-12-19: this used to be "rank 0 builds, a global ``dist.barrier()``, then the other ranks load". That only
    works when every rank reaches its first WKV call together (data parallel). With pipeline parallelism stage 0
    reached the barrier at its first forward while stage 1 waited for stage 0's activations: a deadlock (2 x RTX
    5090, rwkvtune benchmarks/pp_check.py; also any rank-0-only path, e.g. an evaluation on rank 0).
    Returns (what ``load`` returns, seconds this process spent)."""
    from torch.utils.cpp_extension import load
    from .cuda_compiler import cuda_compiler

    def build():
        flags = list(extra_cflags or []), list(extra_cuda_cflags or [])
        with _interprocess_build_lock(module_name), cuda_compiler(_get_cache_dir()):
            directory, copies = _shared_build(module_name, sources, flags)
            return load(name=module_name, sources=copies, extra_cflags=flags[0], extra_cuda_cflags=flags[1],
                        is_python_module=is_python_module, build_directory=directory, verbose=False)

    start_time = time.time()
    module = build()
    return module, time.time() - start_time


def _should_print_compile_info() -> bool:
    """
    Determine if compilation info should be printed.
    
    Rules:
    - Only rank 0 prints detailed info
    - Or in single GPU mode
    """
    rank = _get_rank()
    return rank == 0


# ============================================================================
# CPU Operator Loading
# ============================================================================

def load_cpu_operator(head_size: int = 64) -> Callable:
    """
    Load CPU WKV operator (official implementation).
    
    Args:
        head_size: Attention head size
    
    Returns:
        CPU operator function
    """
    global _cpu_operators

    if head_size in _cpu_operators:
        return _cpu_operators[head_size]

    from .wkv_cpu import RUN_CPU_RWKV7
    
    print(f"[INFO] Loading portable PyTorch RWKV7 recurrence (head_size={head_size})")
    
    def _cpu_operator_wrapper(r, w, k, v, a, b, state=None, return_state=False):
        output, final_state = RUN_CPU_RWKV7(r, w, k, v, a, b, head_size, state=state)
        output = output.to(r.dtype)      # computed in fp32, given back as the kernels do: the next layer has r's dtype
        if return_state:
            return output, final_state
        else:
            return output
    
    _cpu_operators[head_size] = _cpu_operator_wrapper

    return _cpu_operator_wrapper


# ============================================================================
# CUDA Operator Loading
# ============================================================================

def load_cuda_operator_train(head_size: int = 64) -> Callable:
    """
    Load CUDA WKV operator (training version).
    
    Features:
    - Supports backward propagation
    - Uses Wind Backstepping algorithm
    - Automatic JIT compilation
    - Supports distributed training (multi-GPU)
    - Auto-detects cache for smart compilation
    
    Args:
        head_size: Attention head size
    
    Returns:
        CUDA training operator function
    """
    global _cuda_operator_train
    
    if head_size in _cuda_operator_train:
        return _cuda_operator_train[head_size]
    
    with _load_lock:
        if head_size in _cuda_operator_train:
            return _cuda_operator_train[head_size]
            
        import torch
        from typing import cast

        rank = _get_rank()
        world_size = _get_world_size()

        local_cuda_dir = os.path.join(os.path.dirname(__file__), 'cuda')
        module_name = extension_name("wkv7", head_size)

        cache_exists = _check_cache_exists(module_name)
        
        if rank == 0:
            if cache_exists:
                if world_size > 1:
                    print(f"[OK] [Rank 0/{world_size}] Loading RWKV7 CUDA training operator (cached, head_size={head_size})")
                else:
                    print(f"[OK] Loading RWKV7 CUDA training operator (cached, head_size={head_size})")
            else:
                if world_size > 1:
                    print(f"[INFO] [Rank 0/{world_size}] First time loading RWKV7 CUDA training operator (head_size={head_size})")
                    print(f"       Compiling CUDA kernel... (other processes will wait)")
                    print(f"       [TIP] Compilation is one-time, subsequent loads will use cache")
                else:
                    print(f"[INFO] First time loading RWKV7 CUDA training operator (head_size={head_size})", flush=True)
                    print("       Compiling CUDA kernel...")
                    print("       [TIP] Compilation is one-time, subsequent loads will use cache")
        else:
            if cache_exists:
                print(f"[OK] [Rank {rank}/{world_size}] Waiting to load training operator...")
            else:
                print(f"[WAIT] [Rank {rank}/{world_size}] Waiting for Rank 0 to complete CUDA operator compilation...")
        
        CHUNK_LEN = 16
        
        namespace = _namespace_define(module_name)
        flags = _kernel_cflags([f'-D_C_={head_size}', f'-D_CHUNK_LEN_={CHUNK_LEN}', namespace])

        _, load_time = _load_extension(
            module_name,
            [os.path.join(local_cuda_dir, 'wkv7_cuda.cu'), os.path.join(local_cuda_dir, 'wkv7_op.cpp')],
            extra_cflags=[namespace],
            extra_cuda_cflags=flags,
        )
        if rank == 0:
            if cache_exists:
                print(f"[OK] Training operator loaded ({load_time:.2f}s)")
            else:
                print(f"[OK] Training operator compiled and loaded ({load_time:.2f}s)", flush=True)
                print(f"     Next startup will use cache for faster loading!")
        else:
            print(f"[OK] [Rank {rank}] Training operator loaded")
        ops = _cuda_train_kernels[head_size] = getattr(torch.ops, module_name)

        class WindBackstepping(torch.autograd.Function):
            @staticmethod
            def forward(ctx, w, q, k, v, z, b):
                B, T, H, C = w.shape
                assert T % CHUNK_LEN == 0, f"Sequence length {T} must be divisible by {CHUNK_LEN}"
                
                w, q, k, v, z, b = [i.to(torch.bfloat16) if i.dtype != torch.bfloat16 else i 
                                    for i in [w, q, k, v, z, b]]
                
                assert all(i.is_contiguous() for i in [w, q, k, v, z, b])
                
                y = torch.empty_like(v)
                s = torch.empty(B, H, T//CHUNK_LEN, C, C, dtype=torch.float32, device=w.device)
                sa = torch.empty(B, T, H, C, dtype=torch.float32, device=w.device)
                ops.forward(w, q, k, v, z, b, y, s, sa)
                ctx.save_for_backward(w, q, k, v, z, b, s, sa)
                return y
            
            @staticmethod
            def backward(ctx, *grad_outputs):
                (dy,) = grad_outputs
                assert dy.dtype == torch.bfloat16
                # Autograd may pass a non-contiguous grad (e.g. from y.sum()); the kernel needs contiguous memory.
                dy = dy.contiguous()
                w, q, k, v, z, b, s, sa = ctx.saved_tensors
                dw, dq, dk, dv, dz, db = [torch.empty_like(x) for x in [w, q, k, v, z, b]]
                ops.backward(w, q, k, v, z, b, dy, s, sa, dw, dq, dk, dv, dz, db)
                return dw, dq, dk, dv, dz, db
        
        def RUN_CUDA_RWKV7g(q, w, k, v, a, b):
            """RWKV7 CUDA operator call interface."""
            B, T, HC = q.shape
            # The kernel requires T % CHUNK_LEN(16) == 0. Pad to a multiple with an
            # identity chunk (w=-20 -> decay=exp(-exp(-20))~1, q/k/v/a/b=0 -> no
            # write) so arbitrary-length GPT-mode forwards work; outputs are sliced
            # back to T. Training inputs already divisible by 16 are unaffected.
            pad = (-T) % 16
            if pad:
                q = torch.cat([q, q.new_zeros(B, pad, HC)], dim=1)
                w = torch.cat([w, w.new_full((B, pad, HC), -20.0)], dim=1)
                k = torch.cat([k, k.new_zeros(B, pad, HC)], dim=1)
                v = torch.cat([v, v.new_zeros(B, pad, HC)], dim=1)
                a = torch.cat([a, a.new_zeros(B, pad, HC)], dim=1)
                b = torch.cat([b, b.new_zeros(B, pad, HC)], dim=1)
            q = q.to(torch.bfloat16) if q.dtype != torch.bfloat16 else q
            w = w.to(torch.bfloat16) if w.dtype != torch.bfloat16 else w
            k = k.to(torch.bfloat16) if k.dtype != torch.bfloat16 else k
            v = v.to(torch.bfloat16) if v.dtype != torch.bfloat16 else v
            a = a.to(torch.bfloat16) if a.dtype != torch.bfloat16 else a
            b = b.to(torch.bfloat16) if b.dtype != torch.bfloat16 else b
            q, w, k, v, a, b = [i.view(B, T + pad, HC//head_size, head_size) for i in [q, w, k, v, a, b]]
            y_chunk = WindBackstepping.apply(w, q, k, v, a, b)
            y_tensor = cast(torch.Tensor, y_chunk)
            return torch.reshape(y_tensor, (B, T + pad, HC))[:, :T, :]
        
        _cuda_operator_train[head_size] = RUN_CUDA_RWKV7g

        if rank == 0:
            print("[OK] RWKV7 CUDA training operator loaded successfully")

        return _cuda_operator_train[head_size]


def load_cuda_operator_inference(head_size: int = 64) -> Callable:
    """
    Load CUDA WKV operator (inference version with state support).
    
    Features:
    - Supports state passing (RNN mode inference)
    - Forward pass only
    - Optimized for inference
    - Supports distributed training (multi-GPU)
    - Auto-detects cache for smart compilation
    
    Args:
        head_size: Attention head size
    
    Returns:
        CUDA inference operator function
    """
    global _cuda_operator_inference

    if head_size in _cuda_operator_inference:
        return _cuda_operator_inference[head_size]

    with _load_lock:
        if head_size in _cuda_operator_inference:
            return _cuda_operator_inference[head_size]
            
        import torch

        rank = _get_rank()
        world_size = _get_world_size()

        local_cuda_dir = os.path.join(os.path.dirname(__file__), 'cuda')
        module_name = extension_name("wkv7s", head_size)
        
        cache_exists = _check_cache_exists(module_name)
        
        if rank == 0:
            if cache_exists:
                if world_size > 1:
                    print(f"[OK] [Rank 0/{world_size}] Loading RWKV7s CUDA inference operator (cached, head_size={head_size})")
                else:
                    print(f"[OK] Loading RWKV7s CUDA inference operator (cached, head_size={head_size})")
            else:
                if world_size > 1:
                    print(f"[INFO] [Rank 0/{world_size}] First time loading RWKV7s CUDA inference operator (head_size={head_size})")
                    print(f"       Compiling CUDA kernel...")
                else:
                    print(f"[INFO] First time loading RWKV7s CUDA inference operator (head_size={head_size})")
                    print("       Compiling CUDA kernel...")
        else:
            if not cache_exists:
                print(f"[WAIT] [Rank {rank}/{world_size}] Waiting for Rank 0 to complete inference operator compilation...")
        
        namespace = _namespace_define(module_name)
        flags = _kernel_cflags([f'-D_N_={head_size}', namespace])

        try:
            _, load_time = _load_extension(
                module_name,
                [os.path.join(local_cuda_dir, 'wkv7s_op.cpp'), os.path.join(local_cuda_dir, 'wkv7s.cu')],
                extra_cflags=[namespace],
                extra_cuda_cflags=flags,
            )
            if rank == 0:
                if cache_exists:
                    print(f"[OK] Inference operator loaded ({load_time:.2f}s)")
                else:
                    print(f"[OK] Inference operator compiled and loaded ({load_time:.2f}s)")
            else:
                print(f"[OK] [Rank {rank}] Inference operator loaded")
            ops = getattr(torch.ops, module_name)

        except Exception as e:
            print(f"[WARN] CUDA operator compilation failed: {e}")
            print("       Falling back to pure PyTorch implementation (slower)")
            _cuda_operator_inference[head_size] = load_cpu_operator(head_size)
            return _cuda_operator_inference[head_size]
        
        class WKV7S(torch.autograd.Function):
            @staticmethod
            def forward(ctx, state, r, w, k, v, a, b):
                with torch.no_grad():
                    if r.ndim == 2:
                        T, C = r.size()
                        B = 1
                        y = torch.empty((T, C), device=r.device, dtype=r.dtype)
                    elif r.ndim == 3:
                        B, T, C = r.size()
                        y = torch.empty((B, T, C), device=r.device, dtype=r.dtype)
                    else:
                        raise RuntimeError(f"Unexpected input shape: {r.shape}, expected [T, C] or [B, T, C]")
                    
                    H = C // head_size
                    
                    if r.dtype == torch.float16:
                        ops.forward_fp16(B, T, C, H, state, r, w, k, v, a, b, y)
                    elif r.dtype == torch.bfloat16:
                        ops.forward_bf16(B, T, C, H, state, r, w, k, v, a, b, y)
                    elif r.dtype == torch.float32:
                        ops.forward_fp32(B, T, C, H, state, r, w, k, v, a, b, y)
                    else:
                        raise RuntimeError(f"Unsupported dtype for wkv7s operator: {r.dtype}")
                    return y
        
        def RUN_CUDA_RWKV7S(r, w, k, v, a, b, state=None, return_state=False):
            if state is None:
                raise ValueError("wkv7s requires state parameter")
            # The wkv7s kernel writes the updated state back into the passed buffer
            # in-place. Clone here so caller-owned tensors (state caches, other
            # requests' slots) are never corrupted; CPU path is out-of-place, so this
            # also unifies CPU/CUDA mutation semantics. Return the updated clone.
            # The kernel indexes raw pointers, assuming contiguous [B, T, C] inputs and a
            # contiguous [B, H, N, N] state. Slices such as x[:, :n] would be misread.
            r, w, k, v, a, b = [t.contiguous() for t in (r, w, k, v, a, b)]
            state_work = state.clone(memory_format=torch.contiguous_format)
            y = WKV7S.apply(state_work, r, w, k, v, a, b)
            if return_state:
                return y, state_work
            return y

        _cuda_operator_inference[head_size] = RUN_CUDA_RWKV7S

        if rank == 0:
            print("[OK] RWKV7s CUDA inference operator loaded (with state support)")

        return _cuda_operator_inference[head_size]


def load_cuda_train_kernels(head_size: int = 64):
    """The training kernels themselves (``torch.ops`` namespace with ``forward`` / ``backward``), for a caller with its
    own autograd node around them (``operators.fused_tmix``)."""
    load_cuda_operator_train(head_size)
    return _cuda_train_kernels[head_size]


_cuda_operator_elementwise = {}
_ELEMENTWISE_SOURCES = {
    "tmix_mix6": ("tmix_mix6_op.cpp", "tmix_mix6_cuda.cu", "fused time-mix token shift"),
    "relu2": ("relu2_op.cpp", "relu2_cuda.cu", "fused channel-mix relu^2"),
    "tmix_core": ("tmix_core_op.cpp", "tmix_core_cuda.cu", "fused time-mix arithmetic"),
    "block": ("block_op.cpp", "block_cuda.cu", "one-call block"),
}


def _load_cuda_operator_elementwise(kind: str, defines=()):
    """Build (rank 0) or load one fused element-wise kernel; returns its ``torch.ops`` namespace. defines: more
    compiler flags for the C++ source."""
    if kind in _cuda_operator_elementwise:
        return _cuda_operator_elementwise[kind]
    with _load_lock:
        if kind in _cuda_operator_elementwise:
            return _cuda_operator_elementwise[kind]
        import torch
        cpp, cu, what = _ELEMENTWISE_SOURCES[kind]
        local_cuda_dir = os.path.join(os.path.dirname(__file__), 'cuda')
        module_name = extension_name(kind)
        cached = _check_cache_exists(module_name)
        if _should_print_compile_info():
            print(f"[INFO] {'Loading' if cached else 'Compiling'} {what} kernel ({module_name})", flush=True)
        namespace = _namespace_define(module_name)
        _, load_time = _load_extension(
            module_name,
            [os.path.join(local_cuda_dir, cpp), os.path.join(local_cuda_dir, cu)],
            extra_cflags=[namespace, *defines, '-O3'],
            extra_cuda_cflags=_elementwise_cflags([namespace]),
        )
        if _should_print_compile_info() and load_time is not None:
            print(f"[OK] {what} kernel ready ({load_time:.2f}s)", flush=True)
        _cuda_operator_elementwise[kind] = getattr(torch.ops, module_name)
        return _cuda_operator_elementwise[kind]


def load_cuda_operator_from(folder: str, kind: str, what: str):
    """A fused kernel of another part of the package, ``folder``/``kind``_op.cpp and _cuda.cu, built and loaded like the
    ones here; returns its ``torch.ops`` namespace."""
    _ELEMENTWISE_SOURCES.setdefault(kind, (os.path.join(folder, f"{kind}_op.cpp"), os.path.join(folder, f"{kind}_cuda.cu"), what))
    return _load_cuda_operator_elementwise(kind)


def load_cuda_operator_tmix_mix6():
    """Fused time-mix token shift (``tmix_mix6_cuda.cu``): ``torch.ops`` namespace with ``forward`` / ``backward``.
    Used by ``operators.fused_mix``."""
    return _load_cuda_operator_elementwise("tmix_mix6")


def load_cuda_operator_relu2():
    """Fused channel-mix relu(h)**2 (``relu2_cuda.cu``): ``torch.ops`` namespace with ``forward`` / ``backward``.
    Used by ``operators.fused_relu2``."""
    return _load_cuda_operator_elementwise("relu2")


def load_cuda_operator_tmix_core():
    """Fused element-wise arithmetic of time mix around the WKV kernel (``tmix_core_cuda.cu``). Used by
    ``operators.fused_tmix``."""
    return _load_cuda_operator_elementwise("tmix_core")


def load_cuda_operator_block():
    """A whole block's forward and backward as one call each (``block_op.cpp``), on top of the kernels above, which it
    finds by their op names. Used by ``operators.fused_block``."""
    if "block" not in _cuda_operator_elementwise:
        load_cuda_train_kernels(64)
        for kind in ("tmix_mix6", "relu2", "tmix_core"):
            _load_cuda_operator_elementwise(kind)
    return _load_cuda_operator_elementwise("block", [f"-DRWKVTUNE_NS_{macro}={name}" for macro, name in (
        ("MIX6", extension_name("tmix_mix6")), ("CORE", extension_name("tmix_core")), ("RELU2", extension_name("relu2")),
        ("WKV7", extension_name("wkv7", 64)))])


# ============================================================================
# Unified Loading Interface
# ============================================================================

def default_device() -> str:
    """The device of an operator that is loaded before there are tensors to look at: RWKV_DEVICE, else a GPU if there is
    one."""
    chosen = os.environ.get("RWKV_DEVICE", "auto")
    if chosen != "auto":
        return chosen
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_wkv_operator(device: Optional[str] = None, for_inference: bool = False, head_size: int = 64) -> Callable:
    """
    Load WKV operator (unified entry point).
    
    Args:
        device: 'cpu', 'cuda' or 'npu' (default: see ``default_device``)
        for_inference: Whether for inference (only affects CUDA)
        head_size: Attention head size
    
    Returns:
        WKV operator function
    
    Examples:
        >>> # CPU training/inference
        >>> op = load_wkv_operator(device='cpu')
        >>> 
        >>> # CUDA training
        >>> op = load_wkv_operator(device='cuda', for_inference=False)
        >>> 
        >>> # CUDA inference
        >>> op = load_wkv_operator(device='cuda', for_inference=True)
    """
    device = device or default_device()
    if device in ('cpu', 'npu'):
        # This PyTorch recurrence allocates its output and state on the input device.
        return load_cpu_operator(head_size)
    
    elif device == 'cuda':
        if for_inference:
            return load_cuda_operator_inference(head_size)
        else:
            return load_cuda_operator_train(head_size)
    
    else:
        raise ValueError(f"Unsupported device type: {device}, expected cpu, cuda, or npu")


# ============================================================================
# Convenient Interface (Backward Compatible)
# ============================================================================

def rwkv7_wkv(q, w, k, v, a, b, head_size=64, state=None, return_state=False):
    """
    Convenient interface for RWKV7 WKV operation.
    
    The device of the input tensors selects the operator, and nothing else: a process may run models on several devices
    (RWKV_DEVICE, which a trainer sets for its whole process, used to decide it).
    
    Args:
        q, w, k, v, a, b: Input tensors [B, T, C]
        head_size: Attention head size
        state: Input state (optional, for inference)
        return_state: Whether to return state
    
    Returns:
        Output tensor [B, T, C]
        state: Final state (only when return_state=True)
    """
    device_type = "cuda" if q.device.type == "cuda" else "cpu"   # "cpu": the PyTorch recurrence, on any other device
    for_inference = (state is not None) or return_state
    
    operator = load_wkv_operator(device=device_type, for_inference=for_inference, head_size=head_size)
    
    if for_inference and device_type == 'cuda':
        return operator(q, w, k, v, a, b, state, return_state)
    elif for_inference:
        return operator(q, w, k, v, a, b, state=state, return_state=return_state)
    else:
        return operator(q, w, k, v, a, b)


# ============================================================================
# Infinite Context (Infctx) Operator Loading
# ============================================================================

def load_cuda_operator_infctx():
    """
    Load CUDA WKV operator (infinite context training version).
    
    Features:
    - Supports infinite length context training
    - Uses segmented state passing
    - Automatic JIT compilation
    - Supports distributed training (multi-GPU)
    - Auto-detects cache for smart compilation
    
    Returns:
        CUDA infctx operator module
    """
    import torch
    global _cuda_operator_infctx
    
    if _cuda_operator_infctx is not None:
        return _cuda_operator_infctx
    
    with _load_lock:
        if _cuda_operator_infctx is not None:
            return _cuda_operator_infctx
            
        rank = _get_rank()
        world_size = _get_world_size()
        
        cuda_dir = Path(__file__).parent / 'cuda'
        # A pybind11 module (no TORCH_LIBRARY namespace); the package-specific name keeps its build directory
        # apart from other code that builds the same sources as 'wkv7_infctx_op'.
        module_name = extension_name("wkv7_infctx")
        
        cache_exists = _check_cache_exists(module_name)
        
        if rank == 0:
            if cache_exists:
                if world_size > 1:
                    print(f"[OK] [Rank 0/{world_size}] Loading RWKV7 infinite context CUDA operator (cached)")
                else:
                    print("[OK] Loading RWKV7 infinite context CUDA operator (cached)")
            else:
                if world_size > 1:
                    print(f"[INFO] [Rank 0/{world_size}] First time loading RWKV7 infinite context CUDA operator")
                    print("       Compiling CUDA kernel...")
                else:
                    print("[INFO] First time loading RWKV7 infinite context CUDA operator")
                    print("       Compiling CUDA kernel...")
        else:
            if not cache_exists:
                print(f"[WAIT] [Rank {rank}/{world_size}] Waiting for Rank 0 to complete infctx operator compilation...")
        
        try:
            module, load_time = _load_extension(
                module_name,
                [str(cuda_dir / 'wkv7_infctx_op.cpp'), str(cuda_dir / 'wkv7_infctx_cuda.cu')],
                extra_cflags=['-O3'],
                extra_cuda_cflags=_infctx_cuda_cflags(),
                is_python_module=True,
            )
            if rank == 0:
                if cache_exists:
                    print(f"[OK] Infctx operator loaded ({load_time:.2f}s)")
                else:
                    print(f"[OK] Infctx operator compiled and loaded ({load_time:.2f}s)")
            else:
                print(f"[OK] [Rank {rank}] Infctx operator loaded")
            _cuda_operator_infctx = module
            return _cuda_operator_infctx
            
        except Exception as e:
            if rank == 0:
                print(f"[ERROR] Failed to load the infctx operator: {e}")
                print("        Falling back to pure PyTorch implementation (slower)")
            _cuda_operator_infctx = None
            return None
