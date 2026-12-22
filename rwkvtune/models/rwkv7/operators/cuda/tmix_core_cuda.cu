// The element-wise arithmetic of RWKV-7 time mix around the WKV kernel, bf16, in four kernels.
//
//   pre_forward   a  = sigmoid(a_pre)                                   per-channel in-context learning rate
//                 kk = normalize(k * k_k) per head;  z = -kk;  b = kk * a
//                 k2 = k * (1 + (a - 1) * k_a)
//                 w  = -softplus(-w_pre) - 0.5
//                 v2 = v + (v_first - v) * sigmoid(v_gate)              (layers > 0)
//   (WKV kernel, group norm: unchanged)
//   post_forward  xg = (y + sum_head(r * k2 * r_k) * v2) * g
//   post_backward, pre_backward: their gradients, as autograd computes them for the eager code.
//
// w_pre, a_pre and v_gate can come without the terms added to the low-rank maps' outputs (struct Sums): a bias per channel,
// and at the rows of low-rank adapters an offset of their own.
//
// Numerics. Every bf16 op of the eager code (model.py, RWKV7TimeMix.forward) is evaluated as PyTorch evaluates it: in
// fp32, rounded to bf16 (nearest even) after each op, with contributions to a tensor's gradient added in autograd's
// order; the formulas are those of PyTorch's kernels and derivatives.yaml (sigmoid_backward rounds after each of its
// three ops, softplus and its backward round once). The three sums over the 64 channels of a head (the norm, the
// bonus, and the gradient that the norm / the bonus broadcast back) are accumulated in fp32 in the order of PyTorch's
// reduction, a binary tree over the channels. That order differs between PyTorch versions and platforms; `order`
// selects it, and operators/fused_tmix.py finds the right one by comparing head_sum with torch.sum.
//
// No fast-math (see _elementwise_cflags in wkv_loader.py).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <stdint.h>
#include <vector>

#if !defined(__HIP_PLATFORM_AMD__)
#include <cuda_bf16.h>
#endif

namespace {

constexpr int N = 64;                 // head size
constexpr int HEADS = 4;              // heads per block
constexpr int THREADS = N * HEADS;    // one channel per thread
constexpr int ROWS = 8;               // (b, t) rows per block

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
__device__ __forceinline__ float ld(const uint16_t* p) { return bf2f(*p); }
__device__ __forceinline__ void st(uint16_t* p, float f) { *p = static_cast<uint16_t>(f2bf(f)); }

__device__ __forceinline__ float sigmoid(float a) { return rnd(1.f / (1.f + expf(-a))); }

// grad * (1 - s) * s, rounded after each op
__device__ __forceinline__ float sigmoid_backward(float g, float s) { return rnd(rnd(g * rnd(1.f - s)) * s); }

// Leaf of the binary tree (adjacent leaves are added first) that channel i of a head is.
//   0: pairs at distance 32, 16, 8, 4, 2, 1      CUDA, PyTorch with decreasing shuffle offsets
//   1: distance 32, then 1, 2, 4, 8, 16          CUDA, PyTorch with increasing shuffle offsets
//   2: distance 1, 2, 4, 8, 16, 32               64-lane subgroups (ROCm)
template <int ORDER>
__device__ __forceinline__ int leaf(int i) {
    if (ORDER == 0) return ((i & 1) << 5) | ((i & 2) << 3) | ((i & 4) << 1) | ((i & 8) >> 1) | ((i & 16) >> 3) | (i >> 5);
    if (ORDER == 1) return ((i & 31) << 1) | (i >> 5);
    return i;
}

__device__ __forceinline__ float tree8(const float* p) {
    return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

// Sum of x over the 64 threads of a head, returned to all of them. `leaves` and `part` are the head's own shared
// memory; two calls in a row need nothing in between.
template <int ORDER>
__device__ __forceinline__ float head_sum(float x, int i, float* leaves, float* part) {
    leaves[leaf<ORDER>(i)] = 0.f + x;
    __syncthreads();
    if ((i & 7) == 0) part[i >> 3] = tree8(leaves + i);
    __syncthreads();
    return tree8(part);
}

struct Place {   // what thread, head and channel a thread works on
    int i, slot, h;
    bool active;
    __device__ __forceinline__ Place(int H) {
        i = threadIdx.x % N;
        slot = threadIdx.x / N;
        h = blockIdx.x * HEADS + slot;
        active = h < H;
    }
};

constexpr int MAXJ = 4;   // adapters

// Terms of w_pre (0), a_pre (1) and v_gate (2): bias (null: it is in there already), then at the rows of adapter j
// off[j] * scale[j] (w_pre and a_pre). slot[row]: the row's place in the adapters' list of rows, whose entries from end[j - 1] to
// end[j] are adapter j's; -1: none. slot null: no adapters.
struct Sums {
    const uint16_t *bias[3], *off[MAXJ][2];
    float scale[MAXJ];
    int64_t end[MAXJ];
    const int32_t* slot;

    __device__ __forceinline__ int adapter(int64_t bt) const {
        const int32_t s = slot != nullptr ? slot[bt] : -1;
        if (s < 0) return -1;
        int j = 0;
        while (s >= end[j]) j++;
        return j;
    }
    __device__ __forceinline__ float add(int k, float x, float b, int j, int c) const {
        if (bias[k] != nullptr) x = rnd(b + x);
        if (k < 2 && j >= 0 && off[j][k] != nullptr) x = rnd(x + rnd(ld(off[j][k] + c) * scale[j]));
        return x;
    }
};

#define FOR_ROWS(bt, BT) \
    for (int64_t bt = static_cast<int64_t>(blockIdx.y) * ROWS, bt##_end = bt + ROWS < (BT) ? bt + ROWS : (BT); bt < bt##_end; bt++)

// ---------------------------------------------------------------------------------------------------------------
struct PreForward {
    const uint16_t *k, *v, *w_pre, *a_pre, *v_gate, *v_first, *k_k, *k_a;
    uint16_t *w, *z, *b, *k2, *v2, *norm;
    Sums sums;
};

// The three biases of channel c.
#define LOAD_BIASES(name) \
    float name[3]; \
    for (int k_ = 0; k_ < 3; k_++) name[k_] = at.active && p.sums.bias[k_] != nullptr ? ld(p.sums.bias[k_] + c) : 0.f

template <int ORDER>
__global__ void __launch_bounds__(THREADS) pre_forward_kernel(PreForward p, int64_t BT, int H) {
    __shared__ float leaves[HEADS][N], part[HEADS][8];
    const Place at(H);
    const int c = at.h * N + at.i;
    const float k_k = at.active ? ld(p.k_k + c) : 0.f, k_a = at.active ? ld(p.k_a + c) : 0.f;
    const float eps = rnd(1e-12f);
    LOAD_BIASES(bias);
    FOR_ROWS(bt, BT) {
        const int64_t j = bt * H * N + c;
        const float k = at.active ? ld(p.k + j) : 0.f;
        const float kk0 = rnd(k * k_k);
        const float n = rnd(sqrtf(head_sum<ORDER>(kk0 * kk0, at.i, leaves[at.slot], part[at.slot])));
        if (!at.active) continue;
        if (at.i == 0) st(p.norm + bt * H + at.h, n);
        const float kk = rnd(kk0 / (n < eps ? eps : n));
        const int lora = p.sums.adapter(bt);
        const float a = sigmoid(p.sums.add(1, ld(p.a_pre + j), bias[1], lora, c));
        st(p.z + j, -kk);
        st(p.b + j, kk * a);
        st(p.k2 + j, k * rnd(1.f + rnd(rnd(a - 1.f) * k_a)));
        const float m = -p.sums.add(0, ld(p.w_pre + j), bias[0], lora, c);
        const float s = rnd(m > 20.f ? m : log1pf(expf(m)));
        st(p.w + j, -s - 0.5f);
        if (p.v_gate != nullptr) {
            const float v = ld(p.v + j);
            st(p.v2 + j, v + rnd(rnd(ld(p.v_first + j) - v) * sigmoid(p.sums.add(2, ld(p.v_gate + j), bias[2], -1, c))));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
struct PostForward {
    const uint16_t *y, *r, *k2, *v2, *g, *r_k;
    uint16_t *xg, *bonus;
};

template <int ORDER>
__global__ void __launch_bounds__(THREADS) post_forward_kernel(PostForward p, int64_t BT, int H) {
    __shared__ float leaves[HEADS][N], part[HEADS][8];
    const Place at(H);
    const int c = at.h * N + at.i;
    const float r_k = at.active ? ld(p.r_k + c) : 0.f;
    FOR_ROWS(bt, BT) {
        const int64_t j = bt * H * N + c;
        const float rk = at.active ? rnd(rnd(ld(p.r + j) * ld(p.k2 + j)) * r_k) : 0.f;
        const float bonus = rnd(head_sum<ORDER>(rk, at.i, leaves[at.slot], part[at.slot]));
        if (!at.active) continue;
        if (at.i == 0) st(p.bonus + bt * H + at.h, bonus);
        st(p.xg + j, rnd(ld(p.y + j) + rnd(bonus * ld(p.v2 + j))) * ld(p.g + j));
    }
}

// ---------------------------------------------------------------------------------------------------------------
struct PostBackward {
    const uint16_t *d_xg, *y, *v2, *g, *bonus;
    uint16_t *d_y, *d_g, *d_bonus;
};

template <int ORDER>
__global__ void __launch_bounds__(THREADS) post_backward_kernel(PostBackward p, int64_t BT, int H) {
    __shared__ float leaves[HEADS][N], part[HEADS][8];
    const Place at(H);
    const int c = at.h * N + at.i;
    FOR_ROWS(bt, BT) {
        const int64_t j = bt * H * N + c;
        float t = 0.f;
        if (at.active) {
            const float d = ld(p.d_xg + j), v2 = ld(p.v2 + j);
            const float d_y = rnd(d * ld(p.g + j));
            const float x = rnd(ld(p.y + j) + rnd(ld(p.bonus + bt * H + at.h) * v2));
            st(p.d_y + j, d_y);
            st(p.d_g + j, d * x);
            t = rnd(d_y * v2);
        }
        const float s = head_sum<ORDER>(t, at.i, leaves[at.slot], part[at.slot]);
        if (at.active && at.i == 0) st(p.d_bonus + bt * H + at.h, s);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// d_*: gradients of the WKV inputs (w, r, k2, v2, z, b), of y (d_y: also of the bonus term's v2 factor) and the bonus.
// Layer 0 has no v gate: v2 is v itself, and v feeds later layers too, so its two contributions stay apart (autograd
// adds them one after the other to what the later layers sent): gv is then the bonus term's alone.
struct PreBackward {
    const uint16_t *d_w, *d_r, *d_k, *d_v, *d_z, *d_b, *d_y, *d_bonus;
    const uint16_t *r, *k, *v, *w_pre, *a_pre, *v_gate, *v_first, *z, *norm, *bonus, *k_k, *k_a, *r_k;
    uint16_t *g_r, *g_k, *g_v, *g_w, *g_a, *g_gate, *g_first;
    uint16_t *p_kk, *p_ka, *p_rk;   // per-position terms of the gradients of k_k, k_a, r_k; or null
    Sums sums;
};

template <int ORDER>
__global__ void __launch_bounds__(THREADS) pre_backward_kernel(PreBackward p, int64_t BT, int H) {
    __shared__ float leaves[HEADS][N], part[HEADS][8];
    const Place at(H);
    const int c = at.h * N + at.i;
    const float k_k = at.active ? ld(p.k_k + c) : 0.f, k_a = at.active ? ld(p.k_a + c) : 0.f;
    const float r_k = at.active ? ld(p.r_k + c) : 0.f;
    const float eps = rnd(1e-12f);
    LOAD_BIASES(bias);
    FOR_ROWS(bt, BT) {
        const int64_t j = bt * H * N + c, jh = bt * H + at.h;
        const int lora = at.active ? p.sums.adapter(bt) : -1;
        float k = 0.f, a = 0.f, kk = 0.f, n = 1.f, n1 = 1.f, d_k2 = 0.f, d_b = 0.f, d_kk = 0.f, t = 0.f, f = 0.f, am1 = 0.f;
        if (at.active) {
            const float r = ld(p.r + j);
            k = ld(p.k + j);
            a = sigmoid(p.sums.add(1, ld(p.a_pre + j), bias[1], lora, c));
            am1 = rnd(a - 1.f);
            f = rnd(1.f + rnd(am1 * k_a));
            const float k2 = rnd(k * f);
            // bonus = sum(r * k2 * r_k)
            const float d_bonus = ld(p.d_bonus + jh);
            const float d_rk = rnd(d_bonus * r_k);
            st(p.g_r + j, rnd(d_rk * k2) + ld(p.d_r + j));
            if (p.p_rk != nullptr) st(p.p_rk + j, d_bonus * rnd(r * k2));
            d_k2 = rnd(rnd(d_rk * r) + ld(p.d_k + j));
            // kk = kk0 / n:  z = -kk, b = kk * a
            kk = -ld(p.z + j);
            n = ld(p.norm + jh);
            n1 = n < eps ? eps : n;
            d_b = ld(p.d_b + j);
            d_kk = rnd(rnd(d_b * a) + -ld(p.d_z + j));
            t = rnd(-d_kk * rnd(kk / n1));
        }
        const float s = rnd(head_sum<ORDER>(t, at.i, leaves[at.slot], part[at.slot]));
        if (!at.active) continue;
        const float kk0 = rnd(k * k_k);
        const float d_n = n > eps ? s : 0.f;
        const float d_kk0 = rnd(rnd(d_kk / n1) + rnd(d_n * (n == 0.f ? 0.f : rnd(kk0 / n))));
        const float d_f = rnd(d_k2 * k);
        st(p.g_k + j, rnd(d_k2 * f) + rnd(d_kk0 * k_k));
        if (p.p_kk != nullptr) st(p.p_kk + j, d_kk0 * k);
        if (p.p_ka != nullptr) st(p.p_ka + j, d_f * am1);
        st(p.g_a + j, sigmoid_backward(rnd(rnd(d_b * kk) + rnd(d_f * k_a)), a));
        // w = -softplus(-w_pre) - 0.5
        const float m = -p.sums.add(0, ld(p.w_pre + j), bias[0], lora, c), d_s = -ld(p.d_w + j), e = expf(m);
        st(p.g_w + j, -rnd(m > 20.f ? d_s : d_s * e / (e + 1.f)));
        // v
        const float d_v2 = rnd(ld(p.d_y + j) * ld(p.bonus + jh));
        if (p.v_gate != nullptr) {
            const float g = rnd(d_v2 + ld(p.d_v + j)), v = ld(p.v + j);
            const float s_v = sigmoid(p.sums.add(2, ld(p.v_gate + j), bias[2], -1, c));
            const float d_diff = rnd(g * s_v);
            st(p.g_gate + j, sigmoid_backward(rnd(g * rnd(ld(p.v_first + j) - v)), s_v));
            st(p.g_first + j, d_diff);
            st(p.g_v + j, g + -d_diff);
        } else {
            st(p.g_v + j, d_v2);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
template <int ORDER>
__global__ void __launch_bounds__(THREADS) head_sum_kernel(const uint16_t* x, uint16_t* sum, uint16_t* norm, int64_t BT, int H) {
    __shared__ float leaves[HEADS][N], part[HEADS][8];
    const Place at(H);
    FOR_ROWS(bt, BT) {
        const float v = at.active ? ld(x + (bt * H + at.h) * N + at.i) : 0.f;
        const float s = head_sum<ORDER>(v, at.i, leaves[at.slot], part[at.slot]);
        const float q = head_sum<ORDER>(v * v, at.i, leaves[at.slot], part[at.slot]);
        if (at.active && at.i == 0) {
            st(sum + bt * H + at.h, s);
            st(norm + bt * H + at.h, sqrtf(q));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------------------------------------------
const uint16_t* cptr(const at::Tensor& t) { return reinterpret_cast<const uint16_t*>(t.data_ptr()); }
const uint16_t* cptr(const c10::optional<at::Tensor>& t) { return t.has_value() && t->defined() ? cptr(*t) : nullptr; }
uint16_t* mptr(const at::Tensor& t) { return t.defined() ? reinterpret_cast<uint16_t*>(t.data_ptr()) : nullptr; }

struct Shape {
    int64_t BT;
    int H;
    dim3 grid;
    explicit Shape(const at::Tensor& x) {
        BT = x.size(0) * x.size(1);
        H = static_cast<int>(x.size(2) / N);
        grid = dim3(static_cast<unsigned int>((H + HEADS - 1) / HEADS), static_cast<unsigned int>((BT + ROWS - 1) / ROWS));
    }
};

Sums make_sums(const std::vector<at::Tensor>& bias, const std::vector<at::Tensor>& off, at::ArrayRef<double> scales,
               at::IntArrayRef ends, const c10::optional<at::Tensor>& slot) {
    Sums s{};
    TORCH_CHECK(bias.size() <= 3 && ends.size() <= MAXJ && off.size() == 2 * ends.size() && scales.size() == ends.size(),
                "expected up to 3 biases and up to ", MAXJ, " adapters with 2 offsets, a scale and an end each");
    for (size_t k = 0; k < bias.size(); k++) s.bias[k] = cptr(bias[k]);
    for (size_t j = 0; j < ends.size(); j++) {
        for (int k = 0; k < 2; k++) s.off[j][k] = off[2 * j + k].defined() && off[2 * j + k].numel() ? cptr(off[2 * j + k]) : nullptr;
        s.scale[j] = static_cast<float>(scales[j]);
        s.end[j] = ends[j];
    }
    s.slot = !ends.empty() && slot.has_value() && slot->defined() ? slot->data_ptr<int32_t>() : nullptr;
    return s;
}

at::Tensor per_head(const at::Tensor& x) { return at::empty({x.size(0), x.size(1), x.size(2) / N}, x.options()); }

#define LAUNCH(kernel, order, s, ...)                                                                              \
    do {                                                                                                           \
        if ((s).BT > 0 && (s).H > 0) {                                                                             \
            cudaStream_t stream = at::cuda::getCurrentCUDAStream();                                                \
            if ((order) == 0) kernel<0><<<(s).grid, THREADS, 0, stream>>>(__VA_ARGS__, (s).BT, (s).H);             \
            else if ((order) == 1) kernel<1><<<(s).grid, THREADS, 0, stream>>>(__VA_ARGS__, (s).BT, (s).H);        \
            else kernel<2><<<(s).grid, THREADS, 0, stream>>>(__VA_ARGS__, (s).BT, (s).H);                          \
            C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                        \
        }                                                                                                          \
    } while (0)

} // namespace

using OptTensor = c10::optional<at::Tensor>;

// (w, z, b, k2, v2 or an undefined tensor, norm)
std::vector<at::Tensor> tmix_pre_forward_cuda(const at::Tensor& k, const OptTensor& v, const at::Tensor& w_pre,
                                              const at::Tensor& a_pre, const OptTensor& v_gate, const OptTensor& v_first,
                                              const at::Tensor& k_k, const at::Tensor& k_a, int64_t order,
                                              const std::vector<at::Tensor>& bias, const std::vector<at::Tensor>& off,
                                              at::ArrayRef<double> scales, at::IntArrayRef ends, const OptTensor& slot) {
    const at::cuda::OptionalCUDAGuard device_guard(k.device());
    const Shape s(k);
    const bool gate = cptr(v_gate) != nullptr;
    std::vector<at::Tensor> o;
    for (int i = 0; i < 4; i++) o.push_back(at::empty_like(k));
    o.push_back(gate ? at::empty_like(k) : at::empty({0}, k.options()));
    o.push_back(per_head(k));
    const PreForward p{cptr(k), cptr(v), cptr(w_pre), cptr(a_pre), cptr(v_gate), cptr(v_first), cptr(k_k), cptr(k_a),
                       mptr(o[0]), mptr(o[1]), mptr(o[2]), mptr(o[3]), mptr(o[4]), mptr(o[5]),
                       make_sums(bias, off, scales, ends, slot)};
    LAUNCH(pre_forward_kernel, order, s, p);
    return o;
}

// (xg, bonus)
std::vector<at::Tensor> tmix_post_forward_cuda(const at::Tensor& y, const at::Tensor& r, const at::Tensor& k2,
                                               const at::Tensor& v2, const at::Tensor& g, const at::Tensor& r_k,
                                               int64_t order) {
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    const Shape s(y);
    std::vector<at::Tensor> o{at::empty_like(y), per_head(y)};
    const PostForward p{cptr(y), cptr(r), cptr(k2), cptr(v2), cptr(g), cptr(r_k), mptr(o[0]), mptr(o[1])};
    LAUNCH(post_forward_kernel, order, s, p);
    return o;
}

// (d_y, d_g, d_bonus)
std::vector<at::Tensor> tmix_post_backward_cuda(const at::Tensor& d_xg, const at::Tensor& y, const at::Tensor& v2,
                                                const at::Tensor& g, const at::Tensor& bonus, int64_t order) {
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    const Shape s(y);
    std::vector<at::Tensor> o{at::empty_like(y), at::empty_like(y), at::empty_like(bonus)};
    const PostBackward p{cptr(d_xg), cptr(y), cptr(v2), cptr(g), cptr(bonus), mptr(o[0]), mptr(o[1]), mptr(o[2])};
    LAUNCH(post_backward_kernel, order, s, p);
    return o;
}

// d: d_w, d_r, d_k, d_v, d_z, d_b, d_y, d_bonus.  Returns g_r, g_k, g_v, g_w, g_a, then g_gate, g_first with a v gate,
// then with param_grad the per-position terms of the gradients of k_k, k_a, r_k.
std::vector<at::Tensor> tmix_pre_backward_cuda(const std::vector<at::Tensor>& d, const at::Tensor& r, const at::Tensor& k,
                                               const OptTensor& v, const at::Tensor& w_pre, const at::Tensor& a_pre,
                                               const OptTensor& v_gate, const OptTensor& v_first, const at::Tensor& z,
                                               const at::Tensor& norm, const at::Tensor& bonus, const at::Tensor& k_k,
                                               const at::Tensor& k_a, const at::Tensor& r_k, bool param_grad, int64_t order,
                                               const std::vector<at::Tensor>& bias, const std::vector<at::Tensor>& off,
                                               at::ArrayRef<double> scales, at::IntArrayRef ends, const OptTensor& slot) {
    const at::cuda::OptionalCUDAGuard device_guard(k.device());
    const Shape s(k);
    const bool gate = cptr(v_gate) != nullptr;
    const int n_out = 5 + (gate ? 2 : 0) + (param_grad ? 3 : 0);
    std::vector<at::Tensor> o;
    for (int i = 0; i < n_out; i++) o.push_back(at::empty_like(k));
    uint16_t* extra[3] = {nullptr, nullptr, nullptr};
    if (param_grad)
        for (int i = 0; i < 3; i++) extra[i] = mptr(o[n_out - 3 + i]);
    const PreBackward p{cptr(d[0]), cptr(d[1]), cptr(d[2]), cptr(d[3]), cptr(d[4]), cptr(d[5]), cptr(d[6]), cptr(d[7]),
                        cptr(r), cptr(k), cptr(v), cptr(w_pre), cptr(a_pre), cptr(v_gate), cptr(v_first), cptr(z),
                        cptr(norm), cptr(bonus), cptr(k_k), cptr(k_a), cptr(r_k),
                        mptr(o[0]), mptr(o[1]), mptr(o[2]), mptr(o[3]), mptr(o[4]),
                        gate ? mptr(o[5]) : nullptr, gate ? mptr(o[6]) : nullptr, extra[0], extra[1], extra[2],
                        make_sums(bias, off, scales, ends, slot)};
    LAUNCH(pre_backward_kernel, order, s, p);
    return o;
}

// x [B, T, C]: per head, x.view(B, T, H, 64).sum(-1) and .norm(2, -1)
std::vector<at::Tensor> tmix_head_sum_cuda(const at::Tensor& x, int64_t order) {
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    const Shape s(x);
    std::vector<at::Tensor> o{per_head(x), per_head(x)};
    LAUNCH(head_sum_kernel, order, s, cptr(x), mptr(o[0]), mptr(o[1]));
    return o;
}
