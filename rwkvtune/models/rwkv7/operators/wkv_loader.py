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

import os
import sys
import time
import threading
from contextlib import contextmanager
from typing import Callable, Any
from pathlib import Path


# ============================================================================
# Global Cache
# ============================================================================
_cpu_operators = {}
_cuda_operator_train = {}
_cuda_operator_inference = {}
_cuda_operator_infctx = None
_load_lock = threading.Lock()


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

def _barrier():
    """Distributed synchronization barrier."""
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    except:
        pass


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

def _check_cache_exists(module_name: str) -> bool:
    """
    Check if CUDA operator compilation cache exists.
    
    Args:
        module_name: Module name (e.g., 'wind_backstepping')
    
    Returns:
        Whether cache exists
    """
    try:
        import torch
        cache_dir = _get_cache_dir()

        python_version = f"py{sys.version_info.major}{sys.version_info.minor}"
        cuda_version = torch.version.cuda.replace('.', '') if torch.version.cuda else 'cpu'

        candidates = [
            cache_dir / module_name,
            cache_dir / f"{python_version}_cu{cuda_version}" / module_name,
        ]

        for module_cache_dir in candidates:
            if module_cache_dir.exists():
                so_files = list(module_cache_dir.rglob('*.so')) + list(module_cache_dir.rglob('*.pyd'))
                if len(so_files) > 0:
                    return True

        return False
    except:
        return False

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
        from torch.utils.cpp_extension import load
        from typing import cast
        
        rank = _get_rank()
        world_size = _get_world_size()
        
        local_cuda_dir = os.path.join(os.path.dirname(__file__), 'cuda')
        module_name = f"wind_backstepping_h{head_size}"
        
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
        
        flags = [
            '-res-usage',
            f'-D_C_={head_size}',
            f'-D_CHUNK_LEN_={CHUNK_LEN}',
            '--use_fast_math',
            '-O3',
            '-Xptxas -O3',
            '--extra-device-vectorization'
        ]
        
        if rank == 0:
            with _interprocess_build_lock(module_name):
                start_time = time.time()
                wkv_module = load(
                    name="wind_backstepping",
                    sources=[
                        os.path.join(local_cuda_dir, 'wkv7_cuda.cu'),
                        os.path.join(local_cuda_dir, 'wkv7_op.cpp')
                    ],
                    is_python_module=False,
                    verbose=False,
                    extra_cuda_cflags=flags
                )
                load_time = time.time() - start_time

                if cache_exists:
                    print(f"[OK] Training operator loaded ({load_time:.2f}s)")
                else:
                    print(f"[OK] Training operator compiled and loaded ({load_time:.2f}s)", flush=True)
                    print(f"     Next startup will use cache for faster loading!")
        
        _barrier()
        
        if rank > 0:
            with _interprocess_build_lock(module_name):
                wkv_module = load(
                    name="wind_backstepping",
                    sources=[
                        os.path.join(local_cuda_dir, 'wkv7_cuda.cu'),
                        os.path.join(local_cuda_dir, 'wkv7_op.cpp')
                    ],
                    is_python_module=False,
                    verbose=False,
                    extra_cuda_cflags=flags
                )
            print(f"[OK] [Rank {rank}] Training operator loaded")
        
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
                torch.ops.wind_backstepping.forward(w, q, k, v, z, b, y, s, sa)
                ctx.save_for_backward(w, q, k, v, z, b, s, sa)
                return y
            
            @staticmethod
            def backward(ctx, *grad_outputs):
                (dy,) = grad_outputs
                assert dy.dtype == torch.bfloat16
                assert dy.is_contiguous()
                w, q, k, v, z, b, s, sa = ctx.saved_tensors
                dw, dq, dk, dv, dz, db = [torch.empty_like(x) for x in [w, q, k, v, z, b]]
                torch.ops.wind_backstepping.backward(w, q, k, v, z, b, dy, s, sa, dw, dq, dk, dv, dz, db)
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
        from torch.utils.cpp_extension import load
        
        rank = _get_rank()
        world_size = _get_world_size()
        
        local_cuda_dir = os.path.join(os.path.dirname(__file__), 'cuda')
        module_name = f"wkv7s_custom_h{head_size}"
        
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
        
        flags = [
            '-res-usage',
            f'-D_N_={head_size}',
            '--use_fast_math',
            '-O3',
            '-Xptxas -O3',
            '--extra-device-vectorization'
        ]
        
        try:
            if rank == 0:
                with _interprocess_build_lock(module_name):
                    start_time = time.time()
                    load(
                        name="wkv7s_custom",
                        sources=[
                            os.path.join(local_cuda_dir, 'wkv7s_op.cpp'),
                            os.path.join(local_cuda_dir, 'wkv7s.cu')
                        ],
                        is_python_module=False,
                        verbose=False,
                        extra_cuda_cflags=flags
                    )
                    load_time = time.time() - start_time

                    if cache_exists:
                        print(f"[OK] Inference operator loaded ({load_time:.2f}s)")
                    else:
                        print(f"[OK] Inference operator compiled and loaded ({load_time:.2f}s)")
            
            _barrier()
            
            if rank > 0:
                with _interprocess_build_lock(module_name):
                    load(
                        name="wkv7s_custom",
                        sources=[
                            os.path.join(local_cuda_dir, 'wkv7s_op.cpp'),
                            os.path.join(local_cuda_dir, 'wkv7s.cu')
                        ],
                        is_python_module=False,
                        verbose=False,
                        extra_cuda_cflags=flags
                    )
                print(f"[OK] [Rank {rank}] Inference operator loaded")
                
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
                        torch.ops.wkv7s_custom.forward_fp16(B, T, C, H, state, r, w, k, v, a, b, y)
                    elif r.dtype == torch.bfloat16:
                        torch.ops.wkv7s_custom.forward_bf16(B, T, C, H, state, r, w, k, v, a, b, y)
                    elif r.dtype == torch.float32:
                        torch.ops.wkv7s_custom.forward_fp32(B, T, C, H, state, r, w, k, v, a, b, y)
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
            state_work = state.clone()
            y = WKV7S.apply(state_work, r, w, k, v, a, b)
            if return_state:
                return y, state_work
            return y

        _cuda_operator_inference[head_size] = RUN_CUDA_RWKV7S

        if rank == 0:
            print("[OK] RWKV7s CUDA inference operator loaded (with state support)")

        return _cuda_operator_inference[head_size]


# ============================================================================
# Unified Loading Interface
# ============================================================================

def load_wkv_operator(device: str = 'cuda', for_inference: bool = False, head_size: int = 64) -> Callable:
    """
    Load WKV operator (unified entry point).
    
    Args:
        device: 'cpu' or 'cuda'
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
    if device == 'cuda':
        import torch

        # HIP and Hygon DTK expose devices as "cuda". The NVIDIA extensions
        # below use NVCC flags and CUDA kernels specific to NVIDIA hardware.
        if getattr(torch.version, "hip", None):
            return load_cpu_operator(head_size)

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
    
    Automatically selects appropriate operator based on input tensor device and parameters.
    
    Args:
        q, w, k, v, a, b: Input tensors [B, T, C]
        head_size: Attention head size
        state: Input state (optional, for inference)
        return_state: Whether to return state
    
    Returns:
        Output tensor [B, T, C]
        state: Final state (only when return_state=True)
    """
    import os
    
    device_type = os.environ.get("RWKV_DEVICE", "auto")
    if device_type == "auto":
        device_type = "cuda" if q.is_cuda else "cpu"
    if q.device.type == "npu":
        device_type = "npu"
    
    for_inference = (state is not None) or return_state
    
    operator = load_wkv_operator(device=device_type, for_inference=for_inference, head_size=head_size)
    
    if for_inference and device_type == 'cuda':
        return operator(q, w, k, v, a, b, state, return_state)
    elif for_inference and device_type in ('cpu', 'npu'):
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

    if getattr(torch.version, "hip", None):
        return None  # The caller uses its PyTorch recurrence.
    global _cuda_operator_infctx
    
    if _cuda_operator_infctx is not None:
        return _cuda_operator_infctx
    
    with _load_lock:
        if _cuda_operator_infctx is not None:
            return _cuda_operator_infctx
            
        from torch.utils.cpp_extension import load
        
        rank = _get_rank()
        world_size = _get_world_size()
        
        cuda_dir = Path(__file__).parent / 'cuda'
        module_name = 'wkv7_infctx_op'
        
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
            if rank == 0:
                with _interprocess_build_lock(module_name):
                    start_time = time.time()
                    _cuda_operator_infctx = load(
                        name='wkv7_infctx_op',
                        sources=[
                            str(cuda_dir / 'wkv7_infctx_op.cpp'),
                            str(cuda_dir / 'wkv7_infctx_cuda.cu'),
                        ],
                        extra_cflags=['-O3', '-std=c++17', '-D_GLIBCXX_USE_CXX11_ABI=0'],
                        extra_cuda_cflags=[
                            '-O3',
                            '--use_fast_math',
                            '-std=c++17',
                            '-D_GLIBCXX_USE_CXX11_ABI=0',
                            '-gencode=arch=compute_70,code=sm_70',
                            '-gencode=arch=compute_75,code=sm_75',
                            '-gencode=arch=compute_80,code=sm_80',
                            '-gencode=arch=compute_86,code=sm_86',
                            '-gencode=arch=compute_89,code=sm_89',
                            '-gencode=arch=compute_90,code=sm_90',
                        ],
                        verbose=False
                    )
                    load_time = time.time() - start_time

                    if cache_exists:
                        print(f"[OK] Infctx operator loaded ({load_time:.2f}s)")
                    else:
                        print(f"[OK] Infctx operator compiled and loaded ({load_time:.2f}s)")
            
            _barrier()
            
            if rank > 0:
                with _interprocess_build_lock(module_name):
                    _cuda_operator_infctx = load(
                        name='wkv7_infctx_op',
                        sources=[
                            str(cuda_dir / 'wkv7_infctx_op.cpp'),
                            str(cuda_dir / 'wkv7_infctx_cuda.cu'),
                        ],
                        extra_cflags=['-O3', '-std=c++17', '-D_GLIBCXX_USE_CXX11_ABI=0'],
                        extra_cuda_cflags=[
                            '-O3',
                            '--use_fast_math',
                            '-std=c++17',
                            '-D_GLIBCXX_USE_CXX11_ABI=0',
                            '-gencode=arch=compute_70,code=sm_70',
                            '-gencode=arch=compute_75,code=sm_75',
                            '-gencode=arch=compute_80,code=sm_80',
                            '-gencode=arch=compute_86,code=sm_86',
                            '-gencode=arch=compute_89,code=sm_89',
                            '-gencode=arch=compute_90,code=sm_90',
                        ],
                        verbose=False
                    )
                print(f"[OK] [Rank {rank}] Infctx operator loaded")
            
            return _cuda_operator_infctx
            
        except Exception as e:
            if rank == 0:
                print(f"[ERROR] Failed to load wkv7_infctx_op: {e}")
                print("        Falling back to pure PyTorch implementation (slower)")
            _cuda_operator_infctx = None
            return None
