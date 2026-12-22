// Op registration for the fused RWKV-7 time-mix arithmetic (tmix_core_cuda.cu).
#include <torch/extension.h>

#include <vector>

using OptTensor = c10::optional<at::Tensor>;

std::vector<at::Tensor> tmix_pre_forward_cuda(const at::Tensor& k, const OptTensor& v, const at::Tensor& w_pre,
                                              const at::Tensor& a_pre, const OptTensor& v_gate, const OptTensor& v_first,
                                              const at::Tensor& k_k, const at::Tensor& k_a, int64_t order,
                                              const std::vector<at::Tensor>& bias, const std::vector<at::Tensor>& off,
                                              at::ArrayRef<double> scales, at::IntArrayRef ends, const OptTensor& slot);
std::vector<at::Tensor> tmix_post_forward_cuda(const at::Tensor& y, const at::Tensor& r, const at::Tensor& k2,
                                               const at::Tensor& v2, const at::Tensor& g, const at::Tensor& r_k,
                                               int64_t order);
std::vector<at::Tensor> tmix_post_backward_cuda(const at::Tensor& d_xg, const at::Tensor& y, const at::Tensor& v2,
                                                const at::Tensor& g, const at::Tensor& bonus, int64_t order);
std::vector<at::Tensor> tmix_pre_backward_cuda(const std::vector<at::Tensor>& d, const at::Tensor& r, const at::Tensor& k,
                                               const OptTensor& v, const at::Tensor& w_pre, const at::Tensor& a_pre,
                                               const OptTensor& v_gate, const OptTensor& v_first, const at::Tensor& z,
                                               const at::Tensor& norm, const at::Tensor& bonus, const at::Tensor& k_k,
                                               const at::Tensor& k_a, const at::Tensor& r_k, bool param_grad, int64_t order,
                                               const std::vector<at::Tensor>& bias, const std::vector<at::Tensor>& off,
                                               at::ArrayRef<double> scales, at::IntArrayRef ends, const OptTensor& slot);
std::vector<at::Tensor> tmix_head_sum_cuda(const at::Tensor& x, int64_t order);

namespace {

constexpr int64_t N = 64;

void check(const at::Tensor& t, const at::Tensor& like, int64_t numel, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == like.device(), name, " must be on the CUDA device of the other tensors");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be bf16");
    TORCH_CHECK(t.numel() == numel, name, " has ", t.numel(), " elements, expected ", numel);
}

void check(const OptTensor& t, const at::Tensor& like, int64_t numel, const char* name) {
    if (t.has_value() && t->defined()) check(*t, like, numel, name);
}

void check_shape(const at::Tensor& x) {
    TORCH_CHECK(x.dim() == 3 && x.size(2) % N == 0, "expected [B, T, C] with C a multiple of ", N);
}

bool given(const OptTensor& t) { return t.has_value() && t->defined(); }

// What is added to the pre-activations (struct Sums in tmix_core_cuda.cu): bias, up to three vectors of C channels; per adapter
// two offsets (empty: none), a scale and the end of its rows in the adapters' list; slot, int32 per position.
void check_sums(const at::Tensor& x, const std::vector<at::Tensor>& bias, const std::vector<at::Tensor>& off, const OptTensor& slot) {
    for (const at::Tensor& t : bias) check(t, x, x.size(2), "a bias");
    for (const at::Tensor& t : off)
        if (t.numel()) check(t, x, x.size(2), "an offset");
    if (off.empty()) return;
    TORCH_CHECK(given(slot) && slot->scalar_type() == at::kInt && slot->is_contiguous() && slot->device() == x.device()
                && slot->numel() == x.size(0) * x.size(1), "adapters need slot, one int32 for every position");
}

} // namespace

std::vector<at::Tensor> pre_forward(const at::Tensor& k, const OptTensor& v, const at::Tensor& w_pre, const at::Tensor& a_pre,
                                    const OptTensor& v_gate, const OptTensor& v_first, const at::Tensor& k_k,
                                    const at::Tensor& k_a, int64_t order, const std::vector<at::Tensor>& bias,
                                    const std::vector<at::Tensor>& off, at::ArrayRef<double> scales, at::IntArrayRef ends,
                                    const OptTensor& slot) {
    check_shape(k);
    const int64_t n = k.numel(), C = k.size(2);
    check(k, k, n, "k"); check(w_pre, k, n, "w_pre"); check(a_pre, k, n, "a_pre");
    check(v, k, n, "v"); check(v_gate, k, n, "v_gate"); check(v_first, k, n, "v_first");
    check(k_k, k, C, "k_k"); check(k_a, k, C, "k_a");
    TORCH_CHECK(!given(v_gate) || (given(v) && given(v_first)), "v_gate needs v and v_first");
    check_sums(k, bias, off, slot);
    return tmix_pre_forward_cuda(k, v, w_pre, a_pre, v_gate, v_first, k_k, k_a, order, bias, off, scales, ends, slot);
}

std::vector<at::Tensor> post_forward(const at::Tensor& y, const at::Tensor& r, const at::Tensor& k2, const at::Tensor& v2,
                                     const at::Tensor& g, const at::Tensor& r_k, int64_t order) {
    check_shape(y);
    const int64_t n = y.numel();
    check(y, y, n, "y"); check(r, y, n, "r"); check(k2, y, n, "k2"); check(v2, y, n, "v2"); check(g, y, n, "g");
    check(r_k, y, y.size(2), "r_k");
    return tmix_post_forward_cuda(y, r, k2, v2, g, r_k, order);
}

std::vector<at::Tensor> post_backward(const at::Tensor& d_xg, const at::Tensor& y, const at::Tensor& v2, const at::Tensor& g,
                                      const at::Tensor& bonus, int64_t order) {
    check_shape(y);
    const int64_t n = y.numel();
    check(d_xg, y, n, "d_xg"); check(y, y, n, "y"); check(v2, y, n, "v2"); check(g, y, n, "g"); check(bonus, y, n / N, "bonus");
    return tmix_post_backward_cuda(d_xg, y, v2, g, bonus, order);
}

std::vector<at::Tensor> pre_backward(const std::vector<at::Tensor>& d, const at::Tensor& r, const at::Tensor& k,
                                     const OptTensor& v, const at::Tensor& w_pre, const at::Tensor& a_pre,
                                     const OptTensor& v_gate, const OptTensor& v_first, const at::Tensor& z,
                                     const at::Tensor& norm, const at::Tensor& bonus, const at::Tensor& k_k,
                                     const at::Tensor& k_a, const at::Tensor& r_k, bool param_grad, int64_t order,
                                     const std::vector<at::Tensor>& bias, const std::vector<at::Tensor>& off,
                                     at::ArrayRef<double> scales, at::IntArrayRef ends, const OptTensor& slot) {
    check_shape(k);
    const int64_t n = k.numel(), C = k.size(2);
    TORCH_CHECK(d.size() == 8, "expected the gradients of w, r, k2, v2, z, b, y and the bonus");
    for (size_t i = 0; i < 8; i++) check(d[i], k, i < 7 ? n : n / N, "an incoming gradient");
    check(r, k, n, "r"); check(k, k, n, "k"); check(w_pre, k, n, "w_pre"); check(a_pre, k, n, "a_pre"); check(z, k, n, "z");
    check(v, k, n, "v"); check(v_gate, k, n, "v_gate"); check(v_first, k, n, "v_first");
    check(norm, k, n / N, "norm"); check(bonus, k, n / N, "bonus");
    check(k_k, k, C, "k_k"); check(k_a, k, C, "k_a"); check(r_k, k, C, "r_k");
    TORCH_CHECK(!given(v_gate) || (given(v) && given(v_first)), "v_gate needs v and v_first");
    check_sums(k, bias, off, slot);
    return tmix_pre_backward_cuda(d, r, k, v, w_pre, a_pre, v_gate, v_first, z, norm, bonus, k_k, k_a, r_k, param_grad, order,
                                  bias, off, scales, ends, slot);
}

std::vector<at::Tensor> head_sum(const at::Tensor& x, int64_t order) {
    check_shape(x);
    check(x, x, x.numel(), "x");
    return tmix_head_sum_cuda(x, order);
}

// The extension loader passes -DRWKVTUNE_OP_NAMESPACE=<name> (see wkv7_op.cpp for why the wrappers are needed).
#ifndef RWKVTUNE_OP_NAMESPACE
#error "RWKVTUNE_OP_NAMESPACE must be defined (see rwkvtune/models/rwkv7/operators/wkv_loader.py)"
#endif
#define RWKVTUNE_TORCH_LIBRARY(ns, m) TORCH_LIBRARY(ns, m)
#define RWKVTUNE_TORCH_LIBRARY_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

RWKVTUNE_TORCH_LIBRARY(RWKVTUNE_OP_NAMESPACE, m) {
    m.def("pre_forward(Tensor k, Tensor? v, Tensor w_pre, Tensor a_pre, Tensor? v_gate, Tensor? v_first, Tensor k_k, "
          "Tensor k_a, int order, Tensor[] bias, Tensor[] off, float[] scales, int[] ends, Tensor? slot) -> Tensor[]");
    m.def("post_forward(Tensor y, Tensor r, Tensor k2, Tensor v2, Tensor g, Tensor r_k, int order) -> Tensor[]");
    m.def("post_backward(Tensor d_xg, Tensor y, Tensor v2, Tensor g, Tensor bonus, int order) -> Tensor[]");
    m.def("pre_backward(Tensor[] d, Tensor r, Tensor k, Tensor? v, Tensor w_pre, Tensor a_pre, Tensor? v_gate, "
          "Tensor? v_first, Tensor z, Tensor norm, Tensor bonus, Tensor k_k, Tensor k_a, Tensor r_k, bool param_grad, "
          "int order, Tensor[] bias, Tensor[] off, float[] scales, int[] ends, Tensor? slot) -> Tensor[]");
    m.def("head_sum(Tensor x, int order) -> Tensor[]");
}

RWKVTUNE_TORCH_LIBRARY_IMPL(RWKVTUNE_OP_NAMESPACE, CUDA, m) {
    m.impl("pre_forward", &pre_forward);
    m.impl("post_forward", &post_forward);
    m.impl("post_backward", &post_backward);
    m.impl("pre_backward", &pre_backward);
    m.impl("head_sum", &head_sum);
}
