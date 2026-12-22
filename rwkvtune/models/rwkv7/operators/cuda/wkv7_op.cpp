#include <torch/extension.h>
#include <cuda_bf16.h>
using bf = __nv_bfloat16;

void cuda_forward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*y, float*s, float*sa);

void forward(torch::Tensor &w, torch::Tensor &q, torch::Tensor &k, torch::Tensor &v, torch::Tensor &z, torch::Tensor &a, torch::Tensor &y, torch::Tensor &s, torch::Tensor &sa) {
    int B = w.sizes()[0], T = w.sizes()[1], H = w.sizes()[2];
    cuda_forward(B, T, H, (bf*)w.data_ptr(), (bf*)q.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)z.data_ptr(), (bf*)a.data_ptr(), (bf*)y.data_ptr(), (float*)s.data_ptr(), (float*)sa.data_ptr());
}

void cuda_backward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*dy, float*s, float*sa, bf*dw, bf*dq, bf*dk, bf*dv, bf*dz, bf*da);

void backward(torch::Tensor &w, torch::Tensor &q, torch::Tensor &k, torch::Tensor &v, torch::Tensor &z, torch::Tensor &a, torch::Tensor &dy,
        torch::Tensor &s, torch::Tensor &sa, torch::Tensor &dw, torch::Tensor &dq, torch::Tensor &dk, torch::Tensor &dv, torch::Tensor &dz, torch::Tensor &da) {
    int B = w.sizes()[0], T = w.sizes()[1], H = w.sizes()[2];
    cuda_backward(B, T, H, (bf*)w.data_ptr(), (bf*)q.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)z.data_ptr(), (bf*)a.data_ptr(), (bf*)dy.data_ptr(), 
            (float*)s.data_ptr(), (float*)sa.data_ptr(), (bf*)dw.data_ptr(), (bf*)dq.data_ptr(), (bf*)dk.data_ptr(), (bf*)dv.data_ptr(), (bf*)dz.data_ptr(), (bf*)da.data_ptr());
}

void cuda_forward_rows(int B, long rows, int longest, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*y, float*s, float*sa, const int*time, const int*start, const int*chunk);
void cuda_backward_rows(int B, int longest, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*dy, float*s, float*sa, bf*dw, bf*dq, bf*dk, bf*dv, bf*dz, bf*da, const int*time, const int*start, const int*chunk);

// The same for sequences of any lengths whose steps are rows, in any order, of tensors (rows, H, C): `Listed` in wkv7_cuda.cu
// says what the int32 tensors time, start (sequences + 1) and chunk (sequences) hold. longest: steps of the longest one.
static int sequences(const torch::Tensor &w, const torch::Tensor &time, const torch::Tensor &start, const torch::Tensor &chunk) {
    TORCH_CHECK(w.dim() == 3 && w.is_contiguous() && time.numel() >= w.size(0) && time.numel() % 4 == 0 && start.numel() == chunk.numel() + 1, "expected (rows, H, C) and matching lists");
    TORCH_CHECK(time.scalar_type() == at::kInt && start.scalar_type() == at::kInt && chunk.scalar_type() == at::kInt, "the lists must be int32");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(time.data_ptr()) % 16 == 0, "the list of rows must be aligned to 16 bytes");
    return chunk.numel();
}

void forward_rows(torch::Tensor &w, torch::Tensor &q, torch::Tensor &k, torch::Tensor &v, torch::Tensor &z, torch::Tensor &a, torch::Tensor &y, torch::Tensor &s, torch::Tensor &sa,
        const torch::Tensor &time, const torch::Tensor &start, const torch::Tensor &chunk, int64_t longest) {
    const int B = sequences(w, time, start, chunk);
    if (B) cuda_forward_rows(B, w.size(0), longest, w.size(1), (bf*)w.data_ptr(), (bf*)q.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)z.data_ptr(), (bf*)a.data_ptr(), (bf*)y.data_ptr(),
            (float*)s.data_ptr(), (float*)sa.data_ptr(), time.data_ptr<int>(), start.data_ptr<int>(), chunk.data_ptr<int>());
}

void backward_rows(torch::Tensor &w, torch::Tensor &q, torch::Tensor &k, torch::Tensor &v, torch::Tensor &z, torch::Tensor &a, torch::Tensor &dy,
        torch::Tensor &s, torch::Tensor &sa, torch::Tensor &dw, torch::Tensor &dq, torch::Tensor &dk, torch::Tensor &dv, torch::Tensor &dz, torch::Tensor &da,
        const torch::Tensor &time, const torch::Tensor &start, const torch::Tensor &chunk, int64_t longest) {
    const int B = sequences(w, time, start, chunk);
    if (B) cuda_backward_rows(B, longest, w.size(1), (bf*)w.data_ptr(), (bf*)q.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)z.data_ptr(), (bf*)a.data_ptr(), (bf*)dy.data_ptr(),
            (float*)s.data_ptr(), (float*)sa.data_ptr(), (bf*)dw.data_ptr(), (bf*)dq.data_ptr(), (bf*)dk.data_ptr(), (bf*)dv.data_ptr(), (bf*)dz.data_ptr(), (bf*)da.data_ptr(),
            time.data_ptr<int>(), start.data_ptr<int>(), chunk.data_ptr<int>());
}

// The extension loader passes -DRWKVTUNE_OP_NAMESPACE=<name> (package- and head-size-specific, e.g.
// rwkvtune_wkv7_h64), so several head sizes, and other code that builds the official kernels under their stock
// names, can share one process. TORCH_LIBRARY stringifies / token-pastes its namespace argument, which would
// keep the macro's own name; the wrappers below expand the define first.
#ifndef RWKVTUNE_OP_NAMESPACE
#error "RWKVTUNE_OP_NAMESPACE must be defined (see rwkvtune/models/rwkv7/operators/wkv_loader.py)"
#endif
#define RWKVTUNE_TORCH_LIBRARY(ns, m) TORCH_LIBRARY(ns, m)
#define RWKVTUNE_TORCH_LIBRARY_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

RWKVTUNE_TORCH_LIBRARY(RWKVTUNE_OP_NAMESPACE, m) {
    m.def("forward(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor(a!) y, Tensor(b!) s, Tensor(c!) sa) -> ()");
    m.def("backward(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor dy, Tensor s, Tensor sa, Tensor(a!) dw, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv, Tensor(e!) dz, Tensor(f!) da) -> ()");
    m.def("forward_rows(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor(a!) y, Tensor(b!) s, Tensor(c!) sa, Tensor time, Tensor start, Tensor chunk, int longest) -> ()");
    m.def("backward_rows(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor dy, Tensor s, Tensor sa, Tensor(a!) dw, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv, Tensor(e!) dz, Tensor(f!) da, "
          "Tensor time, Tensor start, Tensor chunk, int longest) -> ()");
}

RWKVTUNE_TORCH_LIBRARY_IMPL(RWKVTUNE_OP_NAMESPACE, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
    m.impl("forward_rows", &forward_rows);
    m.impl("backward_rows", &backward_rows);
}
