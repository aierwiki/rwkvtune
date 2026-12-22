// Small bf16 kernels for the fused RWKV-7 block (block_op.cpp): work on selected rows of [B * T, C] tensors (positions with
// a low-rank adapter) and the sums around the low-rank gates. `rows` lists the selected rows (int64, no row twice);
// `slot[row]` is a row's place in that list, -1 for the others (int32).
//
//   shift_rows   out[k][i] = x + (x[t - 1] - x) * p_k  at row i of the list: the token shift, for those rows only
//   take_rows    out[k][i] = x_k[rows[i]], or relu(x_k[rows[i]]) ** 2
//   add_rows     y_k[rows[i]] += d[k][i]
//   add_tap      y += tap, with d[slot] added to tap first at the selected rows
//   gate_sums    y_k = y_k + bias_k, then + offset_k[j] * scale_j at the rows of adapter j
//
// Every op rounds to bf16 (nearest even) after each +, - and *, as PyTorch's eager code does. No fast-math.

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

constexpr int MAXK = 3, MAXJ = 4;   // tensors per call, adapters
struct Srcs { const uint16_t* p[MAXK]; };
struct Dsts { uint16_t* p[MAXK]; };

// Thread i of the launch handles V channels, from c, of row `row`.
template <int V>
struct Place {
    int64_t row, c;
    bool active;
    __device__ __forceinline__ Place(int64_t n_rows, int64_t C) {
        const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x, groups = C / V;
        active = i < n_rows * groups;
        row = i / groups;
        c = (i - row * groups) * V;
    }
};

template <int V>
__global__ void __launch_bounds__(THREADS) shift_rows_kernel(
    const uint16_t* __restrict__ x, const int64_t* __restrict__ rows, Srcs p, uint16_t* __restrict__ out, int K, int64_t n,
    int64_t T, int64_t C) {
    const Place<V> at(n, C);
    if (!at.active) return;
    const int64_t row = rows[at.row], idx = row * C + at.c;
    const Pack<V> xn = ld<V>(x + idx);
    Pack<V> xp;
    if (row % T != 0) {
        xp = ld<V>(x + idx - C);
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
    for (int k = 0; k < K; k++) {
        const Pack<V> pk = ld<V>(p.p[k] + at.c);
        Pack<V> o;
#pragma unroll
        for (int j = 0; j < V; j++) o.h[j] = static_cast<uint16_t>(f2bf(xnf[j] + rnd(xxf[j] * bf2f(pk.h[j]))));
        st<V>(out + (k * n + at.row) * C + at.c, o);
    }
}

template <int V>
__global__ void __launch_bounds__(THREADS) take_rows_kernel(
    Srcs x, const int64_t* __restrict__ rows, uint16_t* __restrict__ out, bool square, int K, int64_t n, int64_t C) {
    const Place<V> at(n, C);
    if (!at.active) return;
    const int64_t idx = rows[at.row] * C + at.c;
    for (int k = 0; k < K; k++) {
        Pack<V> v = ld<V>(x.p[k] + idx);
        if (square) {
#pragma unroll
            for (int j = 0; j < V; j++) {
                const float f = bf2f(v.h[j]), r = f <= 0.f ? 0.f : f;   // NaN stays
                v.h[j] = static_cast<uint16_t>(f2bf(r * r));
            }
        }
        st<V>(out + (k * n + at.row) * C + at.c, v);
    }
}

template <int V>
__global__ void __launch_bounds__(THREADS) add_rows_kernel(
    Dsts y, const int64_t* __restrict__ rows, const uint16_t* __restrict__ d, int K, int64_t n, int64_t C) {
    const Place<V> at(n, C);
    if (!at.active) return;
    const int64_t idx = rows[at.row] * C + at.c;
    for (int k = 0; k < K; k++) {
        Pack<V> v = ld<V>(y.p[k] + idx);
        const Pack<V> dv = ld<V>(d + (k * n + at.row) * C + at.c);
#pragma unroll
        for (int j = 0; j < V; j++) v.h[j] = static_cast<uint16_t>(f2bf(bf2f(v.h[j]) + bf2f(dv.h[j])));
        st<V>(y.p[k] + idx, v);
    }
}

template <int V>
__global__ void __launch_bounds__(THREADS) add_tap_kernel(
    uint16_t* __restrict__ y, const uint16_t* __restrict__ tap, const int32_t* __restrict__ slot,
    const uint16_t* __restrict__ d, int64_t BT, int64_t C) {
    const Place<V> at(BT, C);
    if (!at.active) return;
    const int64_t idx = at.row * C + at.c;
    const int32_t s = slot[at.row];
    Pack<V> v = ld<V>(y + idx), dv;
    const Pack<V> t = ld<V>(tap + idx);
    if (s >= 0) dv = ld<V>(d + s * C + at.c);
#pragma unroll
    for (int j = 0; j < V; j++) {
        const float more = s >= 0 ? rnd(bf2f(t.h[j]) + bf2f(dv.h[j])) : bf2f(t.h[j]);
        v.h[j] = static_cast<uint16_t>(f2bf(bf2f(v.h[j]) + more));
    }
    st<V>(y + idx, v);
}

struct Offsets {
    const uint16_t* p[MAXJ][MAXK];   // adapter j's vector for output k, or null
    float scale[MAXJ];
    int64_t end[MAXJ];               // entry s of the row list belongs to the first adapter with s < end
};

template <int V>
__global__ void __launch_bounds__(THREADS) gate_sums_kernel(
    Dsts y, Srcs bias, Offsets off, const int32_t* __restrict__ slot, int K, int64_t BT, int64_t C) {
    const Place<V> at(BT, C);
    if (!at.active) return;
    const int64_t idx = at.row * C + at.c;
    const int32_t s = slot != nullptr ? slot[at.row] : -1;
    int j = 0;
    if (s >= 0)
        while (s >= off.end[j]) j++;
    for (int k = 0; k < K; k++) {
        Pack<V> v = ld<V>(y.p[k] + idx);
        const Pack<V> b = ld<V>(bias.p[k] + at.c);
        const uint16_t* more = s >= 0 ? off.p[j][k] : nullptr;
        Pack<V> o;
        if (more != nullptr) o = ld<V>(more + at.c);
#pragma unroll
        for (int i = 0; i < V; i++) {
            float f = rnd(bf2f(b.h[i]) + bf2f(v.h[i]));
            if (more != nullptr) f = f + rnd(bf2f(o.h[i]) * off.scale[j]);
            v.h[i] = static_cast<uint16_t>(f2bf(f));
        }
        st<V>(y.p[k] + idx, v);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------------------------------------------
const uint16_t* cptr(const at::Tensor& t) { return t.defined() ? reinterpret_cast<const uint16_t*>(t.data_ptr()) : nullptr; }
uint16_t* mptr(const at::Tensor& t) { return reinterpret_cast<uint16_t*>(t.data_ptr()); }

Srcs srcs(const std::vector<at::Tensor>& t) {
    Srcs s{};
    for (size_t k = 0; k < t.size(); k++) s.p[k] = cptr(t[k]);
    return s;
}

Dsts dsts(const std::vector<at::Tensor>& t) {
    Dsts s{};
    for (size_t k = 0; k < t.size(); k++) s.p[k] = mptr(t[k]);
    return s;
}

// 8 channels per thread where the shape and every pointer allow 16-byte loads, else 1.
bool wide(int64_t C, std::initializer_list<const void*> one, const std::vector<at::Tensor>& more) {
    if (C % 8 != 0) return false;
    for (const void* p : one)
        if (reinterpret_cast<uintptr_t>(p) % 16 != 0) return false;
    for (const at::Tensor& t : more)
        if (t.defined() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 != 0) return false;
    return true;
}

#define LAUNCH(kernel, is_wide, n_rows, C, ...)                                                                          \
    do {                                                                                                                 \
        const int V_ = (is_wide) ? 8 : 1;                                                                                \
        const int64_t groups_ = (n_rows) * ((C) / V_);                                                                   \
        if (groups_ > 0) {                                                                                               \
            const unsigned int blocks_ = static_cast<unsigned int>((groups_ + THREADS - 1) / THREADS);                   \
            cudaStream_t stream_ = at::cuda::getCurrentCUDAStream();                                                     \
            if (V_ == 8) kernel<8><<<blocks_, THREADS, 0, stream_>>>(__VA_ARGS__);                                       \
            else kernel<1><<<blocks_, THREADS, 0, stream_>>>(__VA_ARGS__);                                               \
            C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                              \
        }                                                                                                                \
    } while (0)

} // namespace

at::Tensor block_shift_rows(const at::Tensor& x, const at::Tensor& rows, const std::vector<at::Tensor>& p) {
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    const int64_t n = rows.numel(), T = x.size(1), C = x.size(2);
    const int K = static_cast<int>(p.size());
    at::Tensor out = at::empty({K, n, C}, x.options());
    const bool w = wide(C, {x.data_ptr(), out.data_ptr()}, p);
    LAUNCH(shift_rows_kernel, w, n, C, cptr(x), rows.data_ptr<int64_t>(), srcs(p), mptr(out), K, n, T, C);
    return out;
}

at::Tensor block_take_rows(const std::vector<at::Tensor>& x, const at::Tensor& rows, bool square) {
    const at::cuda::OptionalCUDAGuard device_guard(rows.device());
    const int64_t n = rows.numel(), C = x[0].size(-1);
    const int K = static_cast<int>(x.size());
    at::Tensor out = at::empty({K, n, C}, x[0].options());
    const bool w = wide(C, {out.data_ptr()}, x);
    LAUNCH(take_rows_kernel, w, n, C, srcs(x), rows.data_ptr<int64_t>(), mptr(out), square, K, n, C);
    return out;
}

void block_add_rows(const std::vector<at::Tensor>& y, const at::Tensor& rows, const at::Tensor& d) {
    const at::cuda::OptionalCUDAGuard device_guard(rows.device());
    const int64_t n = rows.numel(), C = y[0].size(-1);
    const int K = static_cast<int>(y.size());
    const bool w = wide(C, {d.data_ptr()}, y);
    LAUNCH(add_rows_kernel, w, n, C, dsts(y), rows.data_ptr<int64_t>(), cptr(d), K, n, C);
}

void block_add_tap(const at::Tensor& y, const at::Tensor& tap, const at::Tensor& slot, const at::Tensor& d) {
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    const int64_t C = y.size(-1), BT = y.numel() / C;
    const bool w = wide(C, {y.data_ptr(), tap.data_ptr(), d.data_ptr()}, {});
    LAUNCH(add_tap_kernel, w, BT, C, mptr(y), cptr(tap), slot.data_ptr<int32_t>(), cptr(d), BT, C);
}

// off: per adapter one tensor (undefined or empty: none) for each y; ends: the row list's end of each adapter.
void block_gate_sums(const std::vector<at::Tensor>& y, const std::vector<at::Tensor>& bias, const std::vector<at::Tensor>& off,
                     at::ArrayRef<double> scales, at::IntArrayRef ends, const at::Tensor& slot) {
    const at::cuda::OptionalCUDAGuard device_guard(y[0].device());
    const int64_t C = y[0].size(-1), BT = y[0].numel() / C;
    const int K = static_cast<int>(y.size()), J = static_cast<int>(ends.size());
    TORCH_CHECK(K <= MAXK && J <= MAXJ && static_cast<int>(off.size()) == J * K, "at most ", MAXJ, " adapters");
    std::vector<at::Tensor> all(y);
    all.insert(all.end(), bias.begin(), bias.end());
    Offsets o{};
    for (int j = 0; j < J; j++) {
        o.scale[j] = static_cast<float>(scales[j]);
        o.end[j] = ends[j];
        for (int k = 0; k < K; k++) {
            const at::Tensor& t = off[j * K + k];
            if (!t.defined() || t.numel() == 0) continue;
            o.p[j][k] = cptr(t);
            all.push_back(t);
        }
    }
    const bool w = wide(C, {}, all);
    const int32_t* s = J > 0 && slot.defined() ? slot.data_ptr<int32_t>() : nullptr;
    LAUNCH(gate_sums_kernel, w, BT, C, dsts(y), srcs(bias), o, s, K, BT, C);
}
