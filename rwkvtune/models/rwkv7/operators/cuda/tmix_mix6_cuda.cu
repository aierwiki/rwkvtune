// Fused RWKV-7 time-mix token shift ("mix6"), bf16.
//
// Ported from BlinkDL's official kernel RWKV-LM/RWKV-v7/train_temp/cuda/rwkv7_tmix_mix6_bf16_v5.cu
// (commit e6f74b63a06e08606d130043599d218209628bad). It replaces, with one kernel each way,
//     xx = time_shift(x) - x
//     xr = x + xx * x_r   (and the same for x_w, x_k, x_v, x_a, x_g)
//
// Numerics. Every bf16 op is evaluated as PyTorch eager does it: in fp32, rounded to bf16 (round to nearest even)
// after each op. For +, -, * of two bf16 values that equals the correctly rounded bf16 result, so the forward is
// bit-identical to the eager code (as in the official kernel, which uses native bf16x2 ops).
//
// Changes from the official kernel:
// - The input gradient adds the same terms in the same order as PyTorch autograd does for the eager code:
//       dx[t] = (((g_g + g_a + g_v + g_k + g_w + g_r) - dxx[t]) + dxx[t+1]),
//       dxx[t] = (((((g_g*x_g) + g_a*x_a) + g_v*x_v) + g_k*x_k) + g_w*x_w) + g_r*x_r,
//   each op rounded to bf16 (autograd accumulates a tensor's gradient contributions in reverse creation order),
//   so it is bit-identical to eager autograd too. The official v5 sums g*(1-p) + g_next*p in another order (same
//   math, different bf16 rounding).
// - The parameter gradients (sum over B, T of g * xx) are computed only when asked for (the mixing vectors of a
//   frozen model need none, which skips the reduction). When computed, they use the bf16 xx and bf16 products of the
//   eager code and accumulate in fp32; only the summation order differs from eager. The order is fixed: each tile of
//   rows sums its own rows, writes its sums, and a second kernel adds the tiles' sums in their order, so every run
//   gives the same bits (until 2026-12-23 the tiles added theirs with atomics, in whatever order they finished:
//   about 20 of a 1.5B model's 795 gradient tensors differed in the last bit from run to run).
// - V channels per thread with 2V-byte loads (forward V <= 8, backward V <= 4; 1 for odd C), for AMD (HIP) too.
// - The same forward with one branch, and a backward of its own, serve the channel mix's token shift (cmix_shift_*).
// - The rows may come in any order (`prev`, `next`: int32, the row one step earlier or later in the same sequence, -1 for
//   none), for batches of sequences of different lengths without padding. Without these lists: B sequences of T rows.
// - No bf16 vector intrinsics: on ROCm 7 (W7900D, 2026-12-17) the official intrinsics code did not round each op
//   (its cmix token shift differed from eager in 21% of elements). Compiled without fast-math, so fp32 denormals
//   are kept as in PyTorch's own kernels.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <stdint.h>
#include <vector>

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

template <int K> struct Ptrs { const uint16_t* p[K]; };
template <int K> struct MutPtrs { uint16_t* p[K]; };
using Ptr6 = Ptrs<6>;

// ---------------------------------------------------------------------------------------------------------------
// forward: out_k[b, t, c] = x + (x[t-1] - x) * p_k   (x[-1] = 0), for k = r, w, k, v, a, g (K = 6)
// ---------------------------------------------------------------------------------------------------------------
template <int V, int K>
__global__ void __launch_bounds__(THREADS) mix_forward_kernel(
    const uint16_t* __restrict__ x, Ptrs<K> p, MutPtrs<K> o, const int32_t* __restrict__ prev, int64_t n_groups, int64_t T,
    int64_t C) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_groups) return;
    const int64_t groups_per_row = C / V;
    const int64_t bt = i / groups_per_row;
    const int64_t c = (i - bt * groups_per_row) * V;
    const int64_t idx = bt * C + c;
    const int64_t before = prev != nullptr ? prev[bt] : (bt % T) != 0 ? bt - 1 : -1;

    const Pack<V> xn = ld<V>(x + idx);
    Pack<V> xp;
    if (before >= 0) {
        xp = ld<V>(x + before * C + c);
    } else {
#pragma unroll
        for (int j = 0; j < V; j++) xp.h[j] = 0;
    }
    float xnf[V], xxf[V];
#pragma unroll
    for (int j = 0; j < V; j++) {
        xnf[j] = bf2f(xn.h[j]);
        xxf[j] = rnd(bf2f(xp.h[j]) - xnf[j]);
    }
#pragma unroll
    for (int k = 0; k < K; k++) {
        const Pack<V> pk = ld<V>(p.p[k] + c);
        Pack<V> out;
#pragma unroll
        for (int j = 0; j < V; j++) out.h[j] = static_cast<uint16_t>(f2bf(xnf[j] + rnd(xxf[j] * bf2f(pk.h[j]))));
        st<V>(o.p[k] + idx, out);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// backward. Index order of the six branches: 0..5 = r, w, k, v, a, g. Autograd runs the eager graph's nodes in
// reverse creation order, so contributions arrive g, a, v, k, w, r.
// ---------------------------------------------------------------------------------------------------------------
template <int V>
__device__ __forceinline__ void load6(const Ptr6& g, int64_t idx, Pack<V> (&out)[6]) {
#pragma unroll
    for (int k = 0; k < 6; k++) out[k] = ld<V>(g.p[k] + idx);
}

template <int V>
__device__ __forceinline__ void grad_xx(const Pack<V> (&g)[6], const Pack<V> (&p)[6], float (&out)[V]) {
#pragma unroll
    for (int j = 0; j < V; j++) {
        float s = rnd(bf2f(g[5].h[j]) * bf2f(p[5].h[j]));
#pragma unroll
        for (int k = 4; k >= 0; k--) s = rnd(s + rnd(bf2f(g[k].h[j]) * bf2f(p[k].h[j])));
        out[j] = s;
    }
}

// One thread: V channels x `tile` consecutive (b, t) rows; the six incoming gradients of the next row are loaded
// once and carried over (one extra row per tile). With PARAM, the tile's sums of the parameter gradients go to
// part[tile, 6, C] (``sum_tiles_kernel`` adds them up).
template <int V, bool PARAM>
__global__ void __launch_bounds__(THREADS) mix6_backward_kernel(
    Ptr6 g, const uint16_t* __restrict__ x, Ptr6 p, uint16_t* __restrict__ gx, float* __restrict__ part,
    const int32_t* __restrict__ prev, const int32_t* __restrict__ next, int64_t BT, int64_t T, int64_t C, int64_t tile) {
    const int64_t c = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * V;
    if (c >= C) return;
    const int64_t bt0 = static_cast<int64_t>(blockIdx.y) * tile;
    const int64_t bt1 = (bt0 + tile < BT) ? (bt0 + tile) : BT;

    Pack<V> pp[6];
#pragma unroll
    for (int k = 0; k < 6; k++) pp[k] = ld<V>(p.p[k] + c);

    Pack<V> gc[6];
    float dxx_cur[V];
    bool have_cur = false;

    float acc[PARAM ? 6 : 1][V];
    float x_prev[V];
    bool have_prev_x = false;
    if (PARAM) {
#pragma unroll
        for (int k = 0; k < (PARAM ? 6 : 1); k++)
#pragma unroll
            for (int j = 0; j < V; j++) acc[k][j] = 0.f;
    }

    for (int64_t bt = bt0; bt < bt1; bt++) {
        const int64_t idx = bt * C + c;
        const int64_t after = next != nullptr ? next[bt] : (bt + 1) % T != 0 ? bt + 1 : -1;
        if (!have_cur) {
            load6<V>(g, idx, gc);
            grad_xx<V>(gc, pp, dxx_cur);
        }
        const bool has_next = after >= 0, carry = after == bt + 1;
        Pack<V> gn[6];
        float dxx_next[V];
        if (has_next) {
            load6<V>(g, after * C + c, gn);
            grad_xx<V>(gn, pp, dxx_next);
        } else {
#pragma unroll
            for (int j = 0; j < V; j++) dxx_next[j] = 0.f;  // the shift's zero row
        }

        Pack<V> out;
#pragma unroll
        for (int j = 0; j < V; j++) {
            float d = bf2f(gc[5].h[j]);
#pragma unroll
            for (int k = 4; k >= 0; k--) d = rnd(d + bf2f(gc[k].h[j]));
            d = rnd(d - dxx_cur[j]);
            out.h[j] = static_cast<uint16_t>(f2bf(d + dxx_next[j]));
        }
        st<V>(gx + idx, out);

        if (PARAM) {
            const int64_t before = prev != nullptr ? prev[bt] : (bt % T) != 0 ? bt - 1 : -1;
            const Pack<V> xn = ld<V>(x + idx);
            Pack<V> xp;
            const bool load_prev = before >= 0 && !have_prev_x;
            if (load_prev) xp = ld<V>(x + before * C + c);
#pragma unroll
            for (int j = 0; j < V; j++) {
                const float xnf = bf2f(xn.h[j]);
                const float xpf = before < 0 ? 0.f : (load_prev ? bf2f(xp.h[j]) : x_prev[j]);
                const float xx = rnd(xpf - xnf);
#pragma unroll
                for (int k = 0; k < (PARAM ? 6 : 1); k++) acc[k][j] += rnd(bf2f(gc[k].h[j]) * xx);
                x_prev[j] = xnf;
            }
            have_prev_x = carry;
        }

        if (carry) {
#pragma unroll
            for (int k = 0; k < 6; k++) gc[k] = gn[k];
#pragma unroll
            for (int j = 0; j < V; j++) dxx_cur[j] = dxx_next[j];
        }
        have_cur = carry;
    }

    if (PARAM) {
        float* out = part + static_cast<int64_t>(blockIdx.y) * 6 * C + c;
#pragma unroll
        for (int k = 0; k < (PARAM ? 6 : 1); k++)
#pragma unroll
            for (int j = 0; j < V; j++) out[k * C + j] = acc[k][j];
    }
}

// gp[i] = part[0][i] + part[1][i] + ... + part[tiles - 1][i], in this order: i over the 6 * C parameter gradients.
__global__ void __launch_bounds__(THREADS) sum_tiles_kernel(const float* __restrict__ part, float* __restrict__ gp,
                                                            int64_t tiles, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int64_t t = 0; t < tiles; t++) s += part[t * n + i];
    gp[i] = s;
}

// ---------------------------------------------------------------------------------------------------------------
// backward of one branch: gx[t] = (g - dxx) + dxx[t+1], dxx = g * p, in autograd's order. px (may be null): g * xx, the
// per-position terms of p's gradient, for the caller to sum as autograd does.
// ---------------------------------------------------------------------------------------------------------------
template <int V>
__global__ void __launch_bounds__(THREADS) shift_backward_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ x, const uint16_t* __restrict__ p,
    uint16_t* __restrict__ gx, uint16_t* __restrict__ px, const int32_t* __restrict__ prev, const int32_t* __restrict__ next,
    int64_t n_groups, int64_t T, int64_t C) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_groups) return;
    const int64_t groups_per_row = C / V;
    const int64_t bt = i / groups_per_row;
    const int64_t c = (i - bt * groups_per_row) * V;
    const int64_t idx = bt * C + c;
    const int64_t after = next != nullptr ? next[bt] : (bt + 1) % T != 0 ? bt + 1 : -1;

    const Pack<V> pv = ld<V>(p + c), gc = ld<V>(g + idx);
    Pack<V> gn, out;
    const bool has_next = after >= 0;
    if (has_next) gn = ld<V>(g + after * C + c);
#pragma unroll
    for (int j = 0; j < V; j++) {
        const float pf = bf2f(pv.h[j]), gf = bf2f(gc.h[j]);
        const float next = has_next ? rnd(bf2f(gn.h[j]) * pf) : 0.f;
        out.h[j] = static_cast<uint16_t>(f2bf(rnd(gf - rnd(gf * pf)) + next));
    }
    st<V>(gx + idx, out);
    if (px != nullptr) {
        const int64_t before = prev != nullptr ? prev[bt] : (bt % T) != 0 ? bt - 1 : -1;
        const Pack<V> xn = ld<V>(x + idx);
        Pack<V> xp;
        if (before >= 0) xp = ld<V>(x + before * C + c);
#pragma unroll
        for (int j = 0; j < V; j++) {
            const float xx = rnd((before >= 0 ? bf2f(xp.h[j]) : 0.f) - bf2f(xn.h[j]));
            out.h[j] = static_cast<uint16_t>(f2bf(bf2f(gc.h[j]) * xx));
        }
        st<V>(px + idx, out);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------------------------------------------
const uint16_t* cptr(const at::Tensor& t) { return reinterpret_cast<const uint16_t*>(t.data_ptr()); }
uint16_t* mptr(const at::Tensor& t) { return reinterpret_cast<uint16_t*>(t.data_ptr()); }
const int32_t* list(const c10::optional<at::Tensor>& t) { return t.has_value() && t->defined() ? t->data_ptr<int32_t>() : nullptr; }

bool aligned(const std::vector<const void*>& ptrs, int bytes) {
    for (const void* q : ptrs)
        if (reinterpret_cast<uintptr_t>(q) % bytes != 0) return false;
    return true;
}

// Widest V in {8, 4, 2, 1}, at most `vmax`, that divides C and keeps every pointer aligned.
int pick_vec(int64_t C, const std::vector<const void*>& ptrs, int64_t vmax) {
    for (int v : {8, 4, 2}) {
        if (v > vmax) continue;
        if (C % v == 0 && aligned(ptrs, 2 * v)) return v;
    }
    return 1;
}

int64_t ceil_div(int64_t n, int64_t d) { return (n + d - 1) / d; }

template <int V, int K>
void launch_forward(const at::Tensor& x, const Ptrs<K>& p, const MutPtrs<K>& o, const int32_t* prev, int64_t BT, int64_t T,
                    int64_t C, cudaStream_t stream) {
    const int64_t n_groups = BT * (C / V);
    mix_forward_kernel<V, K><<<static_cast<unsigned int>(ceil_div(n_groups, THREADS)), THREADS, 0, stream>>>(
        cptr(x), p, o, prev, n_groups, T, C);
}

template <int V>
void launch_backward(const Ptr6& g, const uint16_t* x, const Ptr6& p, uint16_t* gx, float* part, const int32_t* prev,
                     const int32_t* next, int64_t BT, int64_t T, int64_t C, int64_t tile, cudaStream_t stream) {
    const int64_t groups = C / V;
    const int threads = static_cast<int>(groups < THREADS ? ceil_div(groups, 32) * 32 : THREADS);
    const dim3 grid(static_cast<unsigned int>(ceil_div(groups, threads)),
                    static_cast<unsigned int>(ceil_div(BT, tile)));
    if (part != nullptr)
        mix6_backward_kernel<V, true><<<grid, threads, 0, stream>>>(g, x, p, gx, part, prev, next, BT, T, C, tile);
    else
        mix6_backward_kernel<V, false><<<grid, threads, 0, stream>>>(g, x, p, gx, part, prev, next, BT, T, C, tile);
}

template <int K>
std::vector<at::Tensor> mix_forward(const at::Tensor& x, const std::vector<at::Tensor>& p, int64_t vec, const int32_t* prev) {
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    const int64_t T = x.size(1), C = x.size(2), BT = x.size(0) * T;
    std::vector<at::Tensor> out;
    Ptrs<K> pp;
    MutPtrs<K> oo;
    std::vector<const void*> ptrs{x.data_ptr()};
    for (int k = 0; k < K; k++) {
        out.push_back(at::empty_like(x));
        pp.p[k] = cptr(p[k]);
        oo.p[k] = mptr(out[k]);
        ptrs.push_back(p[k].data_ptr());
        ptrs.push_back(out[k].data_ptr());
    }
    if (BT == 0 || C == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (pick_vec(C, ptrs, vec > 0 ? vec : 8)) {
        case 8: launch_forward<8, K>(x, pp, oo, prev, BT, T, C, stream); break;
        case 4: launch_forward<4, K>(x, pp, oo, prev, BT, T, C, stream); break;
        case 2: launch_forward<2, K>(x, pp, oo, prev, BT, T, C, stream); break;
        default: launch_forward<1, K>(x, pp, oo, prev, BT, T, C, stream); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <int V>
void launch_shift_backward(const at::Tensor& g, const uint16_t* x, const at::Tensor& p, uint16_t* gx, uint16_t* px,
                           const int32_t* prev, const int32_t* next, cudaStream_t stream) {
    const int64_t C = g.size(2), n_groups = g.size(0) * g.size(1) * (C / V);
    shift_backward_kernel<V><<<static_cast<unsigned int>(ceil_div(n_groups, THREADS)), THREADS, 0, stream>>>(
        cptr(g), x, cptr(p), gx, px, prev, next, n_groups, g.size(1), C);
}

} // namespace

std::vector<at::Tensor> tmix_mix6_forward_cuda(const at::Tensor& x, const std::vector<at::Tensor>& p, int64_t vec,
                                               const c10::optional<at::Tensor>& prev) {
    return mix_forward<6>(x, p, vec, list(prev));
}

at::Tensor cmix_shift_forward_cuda(const at::Tensor& x, const at::Tensor& p, int64_t vec, const c10::optional<at::Tensor>& prev) {
    return mix_forward<1>(x, {p}, vec, list(prev))[0];
}

// (gradient of x) or, with x given, (gradient of x, per-position terms of p's gradient)
std::vector<at::Tensor> cmix_shift_backward_cuda(const at::Tensor& g, const c10::optional<at::Tensor>& x,
                                                 const at::Tensor& p, int64_t vec, const c10::optional<at::Tensor>& prev,
                                                 const c10::optional<at::Tensor>& next) {
    const at::cuda::OptionalCUDAGuard device_guard(g.device());
    const bool param = x.has_value() && x->defined();
    std::vector<at::Tensor> out{at::empty_like(g)};
    std::vector<const void*> ptrs{g.data_ptr(), p.data_ptr(), out[0].data_ptr()};
    if (param) {
        out.push_back(at::empty_like(g));
        ptrs.push_back(x->data_ptr());
        ptrs.push_back(out[1].data_ptr());
    }
    if (g.numel() == 0) return out;
    const uint16_t* xp = param ? cptr(*x) : nullptr;
    uint16_t* pxp = param ? mptr(out[1]) : nullptr;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    switch (pick_vec(g.size(2), ptrs, vec > 0 ? vec : 8)) {
        case 8: launch_shift_backward<8>(g, xp, p, mptr(out[0]), pxp, list(prev), list(next), stream); break;
        case 4: launch_shift_backward<4>(g, xp, p, mptr(out[0]), pxp, list(prev), list(next), stream); break;
        case 2: launch_shift_backward<2>(g, xp, p, mptr(out[0]), pxp, list(prev), list(next), stream); break;
        default: launch_shift_backward<1>(g, xp, p, mptr(out[0]), pxp, list(prev), list(next), stream); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<at::Tensor> tmix_mix6_backward_cuda(const std::vector<at::Tensor>& g, const c10::optional<at::Tensor>& x,
                                                const std::vector<at::Tensor>& p, bool param_grad, int64_t vec,
                                                int64_t tile, const c10::optional<at::Tensor>& prev,
                                                const c10::optional<at::Tensor>& next) {
    const at::Tensor& g0 = g[0];
    const at::cuda::OptionalCUDAGuard device_guard(g0.device());
    const int64_t T = g0.size(1), C = g0.size(2), BT = g0.size(0) * T;
    at::Tensor gx = at::empty_like(g0);
    at::Tensor gp;
    if (param_grad) gp = at::zeros({6, C}, g0.options().dtype(at::kFloat));
    if (BT == 0 || C == 0) return param_grad ? std::vector<at::Tensor>{gx, gp} : std::vector<at::Tensor>{gx};
    TORCH_CHECK(tile > 0, "tmix_mix6 backward: tile must be positive");
    const int64_t tiles = ceil_div(BT, tile);
    at::Tensor part;   // every tile's sums of the parameter gradients: every element is written by the kernel
    if (param_grad) part = at::empty({tiles, 6, C}, g0.options().dtype(at::kFloat));

    Ptr6 gg, pp;
    std::vector<const void*> ptrs{gx.data_ptr()};
    for (int k = 0; k < 6; k++) {
        gg.p[k] = cptr(g[k]);
        pp.p[k] = cptr(p[k]);
        ptrs.push_back(g[k].data_ptr());
        ptrs.push_back(p[k].data_ptr());
    }
    const uint16_t* xp = nullptr;
    if (param_grad) {
        xp = cptr(*x);
        ptrs.push_back(x->data_ptr());
    }
    float* partp = param_grad ? part.data_ptr<float>() : nullptr;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    // At most 4 channels per thread: with 8 the kernel needs 180 VGPRs on RDNA3 (256 and scratch spills with the
    // parameter gradients). Measured on W7900D: V=4 (2 with parameter gradients) is as fast as any other choice.
    const int64_t vmax = vec > 0 ? (vec < 4 ? vec : 4) : (param_grad ? 2 : 4);
    switch (pick_vec(C, ptrs, vmax)) {
        case 4: launch_backward<4>(gg, xp, pp, mptr(gx), partp, list(prev), list(next), BT, T, C, tile, stream); break;
        case 2: launch_backward<2>(gg, xp, pp, mptr(gx), partp, list(prev), list(next), BT, T, C, tile, stream); break;
        default: launch_backward<1>(gg, xp, pp, mptr(gx), partp, list(prev), list(next), BT, T, C, tile, stream); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (param_grad) {
        const int64_t n = 6 * C;
        sum_tiles_kernel<<<static_cast<unsigned int>(ceil_div(n, THREADS)), THREADS, 0, stream>>>(
            partp, gp.data_ptr<float>(), tiles, n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return param_grad ? std::vector<at::Tensor>{gx, gp} : std::vector<at::Tensor>{gx};
}
