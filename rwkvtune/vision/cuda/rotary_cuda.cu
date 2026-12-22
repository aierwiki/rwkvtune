// Rotary position embedding of bf16 vectors, in place: x[n, g] for g < groups becomes
//     x * cos[n] + rotate_half(x) * sin[n],   rotate_half(x) = (-x[D/2:], x[:D/2])
// with cos, sin [n, D] in fp32, for x [N, G, D].
//
// Numerics. What the eager form computes: x in fp32, two fp32 products and their fp32 sum, each rounded, then one rounding
// to bf16. The products must not be contracted into the sum, hence the rounding intrinsics (nvcc never merges them) and
// the pragma (clang, on ROCm). No fast-math (see _elementwise_cflags in wkv_loader.py).
//
// The eager form runs a dozen kernels over fp32 copies of q and k; here each value is read and written once.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <stdint.h>

#if !defined(__HIP_PLATFORM_AMD__)
#include <cuda_bf16.h>
#endif

namespace {

constexpr int THREADS = 256;

__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }

// fp32 -> bf16 bits, round to nearest even (NaN -> canonical NaN), as c10::BFloat16(float).
__device__ __forceinline__ uint32_t f2bf(float f) {
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
#else
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
#endif
}

// a * c + b * s, every operation rounded
__device__ __forceinline__ float two_products(float a, float c, float b, float s) {
#if defined(__HIP_PLATFORM_AMD__)
#pragma clang fp contract(off)
    const float p = a * c, q = b * s;
    return p + q;
#else
    return __fadd_rn(__fmul_rn(a, c), __fmul_rn(b, s));
#endif
}

template <typename T, int V>
struct alignas(sizeof(T) * V < 16 ? sizeof(T) * V : 16) Pack {
    T v[V];
};

template <int V, typename T>
__device__ __forceinline__ Pack<T, V> load(const T* p) { return *reinterpret_cast<const Pack<T, V>*>(p); }

// A thread rotates V pairs (j, j + half) of one vector.
template <int V>
__global__ void __launch_bounds__(THREADS) rotary_kernel(
    uint16_t* __restrict__ x, const float* __restrict__ cos, const float* __restrict__ sin,
    uint32_t total, uint32_t vectors, uint32_t groups, uint32_t half) {
    const uint32_t i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= total) return;
    const uint32_t parts = half / V, vector = i / parts, row = vector / groups, j = (i % parts) * V;
    uint16_t* a = x + (row * vectors + vector % groups) * (2 * half) + j;
    uint16_t* b = a + half;
    cos += row * (2 * half) + j;
    sin += row * (2 * half) + j;
    Pack<uint16_t, V> lo = load<V>(a), hi = load<V>(b);
    const Pack<float, V> c0 = load<V>(cos), c1 = load<V>(cos + half), s0 = load<V>(sin), s1 = load<V>(sin + half);
#pragma unroll
    for (int k = 0; k < V; k++) {
        const float p = bf2f(lo.v[k]), q = bf2f(hi.v[k]);
        lo.v[k] = static_cast<uint16_t>(f2bf(two_products(p, c0.v[k], -q, s0.v[k])));
        hi.v[k] = static_cast<uint16_t>(f2bf(two_products(q, c1.v[k], p, s1.v[k])));
    }
    *reinterpret_cast<Pack<uint16_t, V>*>(a) = lo;
    *reinterpret_cast<Pack<uint16_t, V>*>(b) = hi;
}

} // namespace

void rotary_cuda(const at::Tensor& x, const at::Tensor& cos, const at::Tensor& sin, int64_t groups) {
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    const uint32_t vectors = x.size(1), half = x.size(2) / 2;
    if (x.size(0) == 0 || groups == 0 || half == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    uint16_t* px = reinterpret_cast<uint16_t*>(x.data_ptr());
    const float *pc = reinterpret_cast<const float*>(cos.data_ptr()), *ps = reinterpret_cast<const float*>(sin.data_ptr());
    auto aligned = [&](uint32_t v) {
        const uintptr_t floats = v * 4 < 16 ? v * 4 : 16;
        return half % v == 0 && reinterpret_cast<uintptr_t>(px) % (2 * v) == 0
            && reinterpret_cast<uintptr_t>(pc) % floats == 0 && reinterpret_cast<uintptr_t>(ps) % floats == 0;
    };
    const uint32_t v = aligned(8) ? 8 : aligned(4) ? 4 : aligned(2) ? 2 : 1;
    const uint32_t total = static_cast<uint32_t>(x.size(0)) * static_cast<uint32_t>(groups) * (half / v);
    const uint32_t blocks = (total - 1) / THREADS + 1;
#define ROTARY(V) rotary_kernel<V><<<blocks, THREADS, 0, stream>>>(px, pc, ps, total, vectors, static_cast<uint32_t>(groups), half)
    switch (v) {
        case 8: ROTARY(8); break;
        case 4: ROTARY(4); break;
        case 2: ROTARY(2); break;
        default: ROTARY(1); break;
    }
#undef ROTARY
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
