// Fused RWKV-7 channel-mix activation a = relu(h) ** 2, bf16, one kernel each way.
//
// Replaces the eager ops (forward: relu, pow; backward: pow_backward's copy, *2, *grad, then threshold_backward).
// Same element-wise math as the relu_sq kernels in BlinkDL's RWKV-LM/RWKV-v7/train_temp/cuda/rwkv7_cmix_bf16_v5.cu,
// except the backward: the official kernel takes relu(h) = sqrt(a) from the rounded output, which differs from eager
// (6% of elements on W7900D); here backward reads h itself (saved instead of eager's relu(h), same size).
//
// Numerics. Each op is evaluated as PyTorch eager does it in bf16: in fp32, rounded to bf16 (round to nearest even)
// after every op, so outputs and gradients are bit-identical to
//     forward : r = relu(h);  a = rnd(r * r)                       (pow(r, 2) computes base * base)
//     backward: d = (r <= 0) ? 0 : rnd(g * rnd(2 * r))            (pow_backward: grad * (2 * r.pow(1)), then
//                                                                  threshold_backward(grad, r, 0))
// NaN propagates as in eager (relu(NaN) = NaN). Compiled without fast-math (fp32 denormals kept).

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

__device__ __forceinline__ float rnd(float f) { return bf2f(f2bf(f)); }

template <int V>
struct alignas(2 * V) Pack {
    uint16_t h[V];
};

template <int V>
__device__ __forceinline__ Pack<V> ld(const uint16_t* p) { return *reinterpret_cast<const Pack<V>*>(p); }

template <int V>
__device__ __forceinline__ void st(uint16_t* p, const Pack<V>& v) { *reinterpret_cast<Pack<V>*>(p) = v; }

template <int V>
__global__ void __launch_bounds__(THREADS) relu2_forward_kernel(
    const uint16_t* __restrict__ h, uint16_t* __restrict__ a, int64_t n_groups) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_groups) return;
    const Pack<V> hv = ld<V>(h + i * V);
    Pack<V> out;
#pragma unroll
    for (int j = 0; j < V; j++) {
        const float x = bf2f(hv.h[j]);
        const float r = (x <= 0.f) ? 0.f : x;  // NaN stays NaN
        out.h[j] = static_cast<uint16_t>(f2bf(r * r));
    }
    st<V>(a + i * V, out);
}

template <int V>
__global__ void __launch_bounds__(THREADS) relu2_backward_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ h, uint16_t* __restrict__ d, int64_t n_groups) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_groups) return;
    const Pack<V> gv = ld<V>(g + i * V);
    const Pack<V> hv = ld<V>(h + i * V);
    Pack<V> out;
#pragma unroll
    for (int j = 0; j < V; j++) {
        const float x = bf2f(hv.h[j]);
        out.h[j] = (x <= 0.f) ? static_cast<uint16_t>(0)
                              : static_cast<uint16_t>(f2bf(bf2f(gv.h[j]) * rnd(2.f * x)));
    }
    st<V>(d + i * V, out);
}

int64_t ceil_div(int64_t n, int64_t d) { return (n + d - 1) / d; }

// Widest V in {8, 4, 2, 1}, at most `vmax`, dividing n with every pointer aligned to 2V bytes.
int pick_vec(int64_t n, std::initializer_list<const void*> ptrs, int64_t vmax) {
    for (int v : {8, 4, 2}) {
        if (v > vmax || n % v != 0) continue;
        bool ok = true;
        for (const void* q : ptrs) ok = ok && (reinterpret_cast<uintptr_t>(q) % (2 * v) == 0);
        if (ok) return v;
    }
    return 1;
}

const uint16_t* cptr(const at::Tensor& t) { return reinterpret_cast<const uint16_t*>(t.data_ptr()); }
uint16_t* mptr(const at::Tensor& t) { return reinterpret_cast<uint16_t*>(t.data_ptr()); }

} // namespace

at::Tensor relu2_forward_cuda(const at::Tensor& h, int64_t vec) {
    const at::cuda::OptionalCUDAGuard device_guard(h.device());
    at::Tensor a = at::empty_like(h);
    const int64_t n = h.numel();
    if (n == 0) return a;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int v = pick_vec(n, {h.data_ptr(), a.data_ptr()}, vec > 0 ? vec : 8);
    const int64_t groups = n / v;
    const unsigned int blocks = static_cast<unsigned int>(ceil_div(groups, THREADS));
    switch (v) {
        case 8: relu2_forward_kernel<8><<<blocks, THREADS, 0, stream>>>(cptr(h), mptr(a), groups); break;
        case 4: relu2_forward_kernel<4><<<blocks, THREADS, 0, stream>>>(cptr(h), mptr(a), groups); break;
        case 2: relu2_forward_kernel<2><<<blocks, THREADS, 0, stream>>>(cptr(h), mptr(a), groups); break;
        default: relu2_forward_kernel<1><<<blocks, THREADS, 0, stream>>>(cptr(h), mptr(a), groups); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return a;
}

at::Tensor relu2_backward_cuda(const at::Tensor& g, const at::Tensor& h, int64_t vec) {
    const at::cuda::OptionalCUDAGuard device_guard(h.device());
    at::Tensor d = at::empty_like(h);
    const int64_t n = h.numel();
    if (n == 0) return d;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int v = pick_vec(n, {g.data_ptr(), h.data_ptr(), d.data_ptr()}, vec > 0 ? vec : 8);
    const int64_t groups = n / v;
    const unsigned int blocks = static_cast<unsigned int>(ceil_div(groups, THREADS));
    switch (v) {
        case 8: relu2_backward_kernel<8><<<blocks, THREADS, 0, stream>>>(cptr(g), cptr(h), mptr(d), groups); break;
        case 4: relu2_backward_kernel<4><<<blocks, THREADS, 0, stream>>>(cptr(g), cptr(h), mptr(d), groups); break;
        case 2: relu2_backward_kernel<2><<<blocks, THREADS, 0, stream>>>(cptr(g), cptr(h), mptr(d), groups); break;
        default: relu2_backward_kernel<1><<<blocks, THREADS, 0, stream>>>(cptr(g), cptr(h), mptr(d), groups); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return d;
}
