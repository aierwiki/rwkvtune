#include <stdio.h>
#include <assert.h>
#include "ATen/ATen.h"

// The RWKV-7 recurrence of one head with a state, forward only. S is N x N, row i belongs to value channel i, column j to key
// channel j; per step
//   sa_i = sum_j a_j S_ij;   S_ij = S_ij w_j + v_i k_j + sa_i b_j;   y_i = sum_j S_ij r_j
//   r w k v a b y: (B, T, H * N), the decay is exp(-exp(w));  state: fp32 (B, H, N, N), S before the first step, S after the last
//
// Two implementations with the same operations in the same order, on NVIDIA with the same bits (tests/test_wkv7s_kernel.py):
//   plain      fp16, fp32, unusual head sizes, and the tests' reference (-DWKV7S_PLAIN)
//   arranged   bf16, for NVIDIA 1.1 to 2 times faster, for AMD up to 1.6 times
#if !defined(WKV7S_PLAIN) && _N_ <= 64 && _N_ % 8 == 0
#define WKV7S_ARRANGED
#include <cuda_bf16.h>
#endif

template <typename F>
__global__ void kernel_forward(const int B, const int T, const int C, const int H,
                               float *__restrict__ _state, const F *__restrict__ const _r, const F *__restrict__ const _w, const F *__restrict__ const _k, const F *__restrict__ const _v, const F *__restrict__ const _a, const F *__restrict__ const _b,
                               F *__restrict__ const _y)
{
    const int bbb = blockIdx.x / H;  // batch index
    const int h = blockIdx.x % H;    // head index
    const int i = threadIdx.x;
    _state += bbb*C*_N_ + h*_N_*_N_ + i*_N_;  // now supports B > 1

    float state[_N_];
    #pragma unroll
    for (int j = 0; j < _N_; j++)
        state[j] = _state[j];

    __shared__ float r[_N_], k[_N_], w[_N_], a[_N_], b[_N_];

    for (int _t = 0; _t < T; _t++)
    {
        const int t = bbb*T*C + h*_N_ + i + _t * C;  // use bbb instead of e
        __syncthreads();
        r[i] = float(_r[t]);
        w[i] = __expf(-__expf(float(_w[t])));
        k[i] = float(_k[t]);
        a[i] = float(_a[t]);
        b[i] = float(_b[t]);
        __syncthreads();

        float sa = 0;
        #pragma unroll
        for (int j = 0; j < _N_; j++)
        {
            sa += a[j] * state[j];
        }

        float vv = float(_v[t]);
        float y = 0;
        #pragma unroll
        for (int j = 0; j < _N_; j++)
        {
            float& s = state[j];
            s = s * w[j] + k[j] * vv + sa * b[j];
            y += s * r[j];
        }
        _y[t] = F(y);
    }
    #pragma unroll
    for (int j = 0; j < _N_; j++)
        _state[j] = state[j];    
}

#ifdef WKV7S_ARRANGED

#define EACH(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
using bf = __nv_bfloat16;
typedef const bf * __restrict__ In;
constexpr int GROUP = 4;

__device__ __forceinline__ float up(bf u) { return __bfloat162float(u); }
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ bf down(float u) { return __float2bfloat16(u); }   // to nearest even as well
#else
__device__ __forceinline__ bf down(float u) { return __float2bfloat16_rn(u); }
#endif
__device__ __forceinline__ float pack(bf x, bf y) { return __uint_as_float(__bfloat16_as_ushort(x) | __bfloat16_as_ushort(y) << 16); }
__device__ __forceinline__ float low(float p) { return __uint_as_float(__float_as_uint(p) << 16); }
__device__ __forceinline__ float high(float p) { return __uint_as_float(__float_as_uint(p) & 0xffff0000u); }

struct Vec {   // a head's channels
    float4 x[_N_ / 4];
    __device__ __forceinline__ float& operator[](int j) { return ((float*)x)[j]; }
    __device__ __forceinline__ void get(int j, float* to) const { const float4 z = x[j / 4]; to[0] = z.x; to[1] = z.y; to[2] = z.z; to[3] = z.w; }
};

#if defined(__HIP_PLATFORM_AMD__)

// What costs time on RDNA, and what is done about it (see wkv7_cuda.cu, where the same is done):
//   - __syncthreads also waits for the stores to global memory and empties the cache of the compute unit: meet() orders shared
//     memory alone, which is all these threads share, and once per GROUP steps.
//   - Global memory answers after about as long as a step or two take: loads are made a group ahead.
//   - The compiler would make all the shared-memory loads of a step at once and put the sums off to its end, and spill what no
//     longer fits in the registers: a step goes through its channels a block at a time, one block of loads ahead of the sums.
__device__ __forceinline__ void meet() { __barrier(__CLK_LOCAL_MEM_FENCE); }
// x is ready here, and no load or store is moved across.
__device__ __forceinline__ void stay(float& x) { __asm__ volatile("" : "+v"(x) :: "memory"); }

// p, the same for all threads of a block, in scalar registers: or the compiler adds the thread's part to it first, once and for all,
// and every pointer takes two vector registers.
template <class F> __device__ __forceinline__ F* fixed(F* p) {
    auto q = (__attribute__((address_space(1))) F*)p;   // still known to be global memory: other loads take the slower way
    __asm__("" : "+s"(q)); return (F*)q;
}

// A thread holds a row of S. (Two rows, which take half as many shared-memory loads per head, gain little and only in large batches.)
__global__ void __launch_bounds__(_N_) arranged_kernel(const int T, const int H, float* __restrict__ state, In r_, In w_, In k_, In v_, In a_, In b_, bf* __restrict__ y_) {
    constexpr int C = _N_, BLOCK = 8;
    __shared__ Vec W[2][GROUP], BK[2][GROUP], RA[2][GROUP], V[2][GROUP];   // two bf16 in a word: b and k, r and the next step's a
    const int step = H * C; const unsigned i = threadIdx.x;
    const long base = ((long)blockIdx.y * T * H + blockIdx.x) * C;
    bf r[GROUP], w[GROUP], k[GROUP], v[GROUP], a[GROUP], b[GROUP];
    auto fetch = [&](int t0) {
        EACH(g, GROUP) {
            const int t = min(t0 + g, T - 1); const long o = base + (long)t * step, next = base + (long)min(t + 1, T - 1) * step;
            r[g] = fixed(r_ + o)[i]; w[g] = fixed(w_ + o)[i]; k[g] = fixed(k_ + o)[i]; v[g] = fixed(v_ + o)[i]; b[g] = fixed(b_ + o)[i]; a[g] = fixed(a_ + next)[i];
        }
    };
    auto publish = [&](int slot) {
        EACH(g, GROUP) { W[slot][g][i] = __expf(-__expf(up(w[g]))); V[slot][g][i] = up(v[g]); BK[slot][g][i] = pack(b[g], k[g]); RA[slot][g][i] = pack(r[g], a[g]); }
    };
    float s[C], sa = 0;
    float4* const S = (float4*)(state + ((long)blockIdx.y * H + blockIdx.x) * C * C);
    EACH(f, C / 4) { const float4 z = (S + f)[i * (C / 4)]; s[4 * f] = z.x; s[4 * f + 1] = z.y; s[4 * f + 2] = z.z; s[4 * f + 3] = z.w; }
    {   // the first step's sa, through the vectors of the second slot
        V[1][0][i] = up((a_ + base)[i]);
        fetch(0);
        meet();
        EACH(c, C / BLOCK) {
            float a0[BLOCK];
            EACH(f, BLOCK / 4) V[1][0].get(c * BLOCK + 4 * f, a0 + 4 * f);
            stay(sa);
            EACH(f, BLOCK) sa = __fmaf_rn(a0[f], s[c * BLOCK + f], sa);
        }
        publish(0);
        meet();
    }
    stay(sa);
    if (T > GROUP) fetch(GROUP);
    for (int t0 = 0, slot = 0; t0 < T; t0 += GROUP, slot ^= 1) {
        if (t0) meet();
        if (t0 + GROUP < T) { publish(slot ^ 1); stay(sa); fetch(t0 + 2 * GROUP); }   // not both groups in registers at once
#pragma unroll 1
        for (int g = 0; g < GROUP; g++) {
            if (t0 + g == T) break;
            float wj[2][BLOCK], bk[2][BLOCK], ra[2][BLOCK], y = 0, sn = 0;   // sn: the next step's sa
            const float vi = V[slot][g][i];
            auto read = [&](int c) { EACH(f, BLOCK / 4) { const int j = 4 * f, at = c * BLOCK + j; W[slot][g].get(at, wj[c & 1] + j); BK[slot][g].get(at, bk[c & 1] + j); RA[slot][g].get(at, ra[c & 1] + j); } };
            read(0);
            EACH(c, C / BLOCK) {
                if (c + 1 < C / BLOCK) read(c + 1);
                stay(y); stay(sn);
                EACH(f, BLOCK) {
                    const int j = c * BLOCK + f;
                    const float ww = wj[c & 1][f], bb = low(bk[c & 1][f]), kk = high(bk[c & 1][f]), rr = low(ra[c & 1][f]), aa = high(ra[c & 1][f]);
                    s[j] = __fmaf_rn(sa, bb, __fmaf_rn(s[j], ww, vi * kk));
                    y = __fmaf_rn(s[j], rr, y); sn = __fmaf_rn(aa, s[j], sn);
                }
            }
            fixed(y_ + base + (long)(t0 + g) * step)[i] = down(y); sa = sn;
        }
    }
    EACH(f, C / 4) (S + f)[i * (C / 4)] = make_float4(s[4 * f], s[4 * f + 1], s[4 * f + 2], s[4 * f + 3]);
}

#else   // for NVIDIA

// What costs time on these cards, and what is done about it:
//   - A barrier and the loads behind it cost some 100 cycles: threads meet once per GROUP steps, not twice per step, and fetch
//     from global memory one group ahead.
//   - An SM serves one shared-memory load of a warp every two cycles, whatever its width up to 16 bytes: vectors are read four
//     channels at a time.
//   - The sums run over j one after the other (their order is part of the result), four cycles an addition: y and the next
//     step's sa are summed side by side, right behind the update of S.
// A thread holds ROWS rows of S, or one of SEG segments of a row; then a row's sums pass from thread to thread by shuffles.
//   1 row, 2 segments   fewest cycles for a head that has an SM to itself
//   1 row, 1 segment    two heads per SM
//   2 rows, 1 segment   fewest shared-memory loads per head, for more
template <int ROWS, int SEG>
__global__ void arranged_kernel(const int T, const int H, float* __restrict__ state, In r_, In w_, In k_, In v_, In a_, In b_, bf* __restrict__ y_) {
    constexpr int C = _N_, N = C / ROWS, J = C / SEG, THREADS = N * SEG, WORDS = GROUP * C / THREADS;
    constexpr bool PACK = SEG > 1, AHEAD = SEG > 1;   // b and k in one word; read a step's vectors during the previous hand-over
    __shared__ Vec W[2][GROUP], B[2][GROUP], K[PACK ? 1 : 2][GROUP], RA[2][GROUP], V[2][GROUP];   // RA: r and the next step's a
    const int n = threadIdx.x, row = n / SEG, seg = n % SEG, step = H * C;
    const int part = THREADS > C ? n / C : 0, chan = THREADS > C ? n % C : n;   // the m-th word this thread loads: step part + m * THREADS / C, channel chan + m * THREADS % C
    const long base = ((long)blockIdx.y * T * H + blockIdx.x) * C;
    bf r[WORDS], w[WORDS], k[WORDS], v[WORDS], a[WORDS], b[WORDS];
    auto fetch = [&](int t0) {
        EACH(m, WORDS) {
            const int t = min(t0 + part + m * THREADS / C, T - 1), j = chan + m * THREADS % C;
            const long o = base + (long)t * step + j, next = base + (long)min(t + 1, T - 1) * step + j;
            r[m] = r_[o]; w[m] = w_[o]; k[m] = k_[o]; v[m] = v_[o]; b[m] = b_[o]; a[m] = a_[next];
        }
    };
    auto publish = [&](int slot) {
        EACH(m, WORDS) {
            const int g = part + m * THREADS / C, j = chan + m * THREADS % C;
            W[slot][g][j] = __expf(-__expf(up(w[m]))); V[slot][g][j] = up(v[m]); RA[slot][g][j] = pack(r[m], a[m]);
            if (PACK) B[slot][g][j] = pack(b[m], k[m]); else { B[slot][g][j] = up(b[m]); K[slot][g][j] = up(k[m]); }
        }
    };
    float s[J][ROWS], sa[ROWS];
    float4* const S = (float4*)(state + (((long)blockIdx.y * H + blockIdx.x) * C + row) * C + seg * J);   // this thread's part; its rows are N apart
    EACH(i, ROWS) EACH(f, J / 4) { const float4 z = S[i * N * C / 4 + f]; s[4 * f][i] = z.x; s[4 * f + 1][i] = z.y; s[4 * f + 2][i] = z.z; s[4 * f + 3][i] = z.w; }
    {   // the first step's sa, through the vectors of the second slot
        EACH(m, THREADS < C ? C / THREADS : 1) if (n < C) V[1][0][n + m * THREADS] = up(a_[base + n + m * THREADS]);
        fetch(0);
        __syncthreads();
        float a0[J];
        EACH(f, J / 4) V[1][0].get(seg * J + 4 * f, a0 + 4 * f);
        EACH(i, ROWS) sa[i] = 0;
        EACH(j, J) EACH(i, ROWS) sa[i] = __fmaf_rn(a0[j], s[j][i], sa[i]);
        EACH(p, SEG - 1) {
            EACH(i, ROWS) sa[i] = __shfl_up_sync(~0u, sa[i], 1);
            EACH(j, J) EACH(i, ROWS) sa[i] = __fmaf_rn(a0[j], s[j][i], sa[i]);
        }
        if (SEG > 1) EACH(i, ROWS) sa[i] = __shfl_sync(~0u, sa[i], (n & 31) | (SEG - 1));
        publish(0);
        __syncthreads();
    }
    if (T > GROUP) fetch(GROUP);
    for (int t0 = 0, slot = 0; t0 < T; t0 += GROUP, slot ^= 1) {
        if (t0) __syncthreads();
        if (t0 + GROUP < T) { publish(slot ^ 1); fetch(t0 + 2 * GROUP); }
        float wj[J], bj[J], kj[J], ra[J], vi[ROWS];
        auto read = [&](int g) {
            EACH(i, ROWS) vi[i] = V[slot][g][row + i * N];
            EACH(f, J / 4) {
                const int j = 4 * f, c = seg * J + j;
                W[slot][g].get(c, wj + j); B[slot][g].get(c, bj + j); RA[slot][g].get(c, ra + j); if (!PACK) K[slot][g].get(c, kj + j);
            }
        };
        if (AHEAD) read(0);
        EACH(g, GROUP) {
            if (t0 + g == T) break;
            if (!AHEAD) read(g);
            float rj[J], aj[J], y[ROWS], sn[ROWS];   // sn: the next step's sa
            EACH(i, ROWS) y[i] = sn[i] = 0;
            EACH(j, J) {
                const float bb = PACK ? low(bj[j]) : bj[j], kk = PACK ? high(bj[j]) : kj[j];
                rj[j] = low(ra[j]); aj[j] = high(ra[j]);
                EACH(i, ROWS) {
                    s[j][i] = __fmaf_rn(sa[i], bb, __fmaf_rn(s[j][i], wj[j], vi[i] * kk));
                    y[i] = __fmaf_rn(s[j][i], rj[j], y[i]); sn[i] = __fmaf_rn(aj[j], s[j][i], sn[i]);
                }
            }
            if (AHEAD && g + 1 < GROUP) read(g + 1);
            EACH(p, SEG - 1) {   // the last segment ends up with the first one's sum carried on through all segments
                EACH(i, ROWS) { y[i] = __shfl_up_sync(~0u, y[i], 1); sn[i] = __shfl_up_sync(~0u, sn[i], 1); }
                EACH(j, J) EACH(i, ROWS) { y[i] = __fmaf_rn(s[j][i], rj[j], y[i]); sn[i] = __fmaf_rn(aj[j], s[j][i], sn[i]); }
            }
            EACH(i, ROWS) {
                if (seg == SEG - 1) y_[base + (long)(t0 + g) * step + row + i * N] = down(y[i]);
                sa[i] = SEG == 1 ? sn[i] : __shfl_sync(~0u, sn[i], (n & 31) | (SEG - 1));
            }
        }
    }
    EACH(i, ROWS) EACH(f, J / 4) S[i * N * C / 4 + f] = make_float4(s[4 * f][i], s[4 * f + 1][i], s[4 * f + 2][i], s[4 * f + 3][i]);
}

int multiprocessors() {   // of the current device
    static thread_local int known = -1, count = 0;
    int device; cudaGetDevice(&device);
    if (device != known) { cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device); known = device; }
    return count;
}

#endif   // which card

#endif

template <typename scalar_t>
void cuda_forward_template(int B, int T, int C, int H, float *state, scalar_t *r, scalar_t *w, scalar_t *k, scalar_t *v, scalar_t *a, scalar_t *b, scalar_t *y)
{
    assert(H*_N_ == C);
    // B > 1 is now supported
    kernel_forward<scalar_t><<<dim3(B * H), dim3(_N_)>>>(B, T, C, H, state, r, w, k, v, a, b, y);
}

void cuda_forward_fp16(int B, int T, int C, int H, float *state, at::Half *r, at::Half* w, at::Half *k, at::Half *v, at::Half *a, at::Half *b, at::Half *y)
{
    cuda_forward_template<at::Half>(B, T, C, H, state, r, w, k, v, a, b, y);
}

void cuda_forward_bf16(int B, int T, int C, int H, float *state, at::BFloat16 *r, at::BFloat16* w, at::BFloat16 *k, at::BFloat16 *v, at::BFloat16 *a, at::BFloat16 *b, at::BFloat16 *y)
{
#ifdef WKV7S_ARRANGED
    if (T > 0 && reinterpret_cast<uintptr_t>(state) % sizeof(float4) == 0) {
        const auto launch = [&](auto kernel, int threads) {
            kernel<<<dim3(H, B), dim3(threads)>>>(T, H, state, (In)r, (In)w, (In)k, (In)v, (In)a, (In)b, (bf*)y);
        };
#if defined(__HIP_PLATFORM_AMD__)
        launch(arranged_kernel, _N_);
#else
        const int heads = B * H, sms = multiprocessors();
        if (heads > 2 * sms) launch(arranged_kernel<2, 1>, _N_ / 2);
        else if (heads > sms) launch(arranged_kernel<1, 1>, _N_);
        else launch(arranged_kernel<1, 2>, 2 * _N_);
#endif
        return;
    }
#endif
    cuda_forward_template<at::BFloat16>(B, T, C, H, state, r, w, k, v, a, b, y);
}

void cuda_forward_fp32(int B, int T, int C, int H, float *state, float *r, float* w, float *k, float *v, float *a, float *b, float *y)
{
    cuda_forward_template<float>(B, T, C, H, state, r, w, k, v, a, b, y);
}
