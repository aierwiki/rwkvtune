// Op registration for the fused RWKV-7 time-mix token shift (tmix_mix6_cuda.cu; ported from BlinkDL's
// RWKV-LM/RWKV-v7/train_temp/cuda/rwkv7_tmix_mix6_bf16_v5.cpp).
#include <torch/extension.h>

#include <vector>

using Opt = c10::optional<at::Tensor>;

std::vector<at::Tensor> tmix_mix6_forward_cuda(const at::Tensor& x, const std::vector<at::Tensor>& p, int64_t vec, const Opt& prev);
std::vector<at::Tensor> tmix_mix6_backward_cuda(const std::vector<at::Tensor>& g, const Opt& x, const std::vector<at::Tensor>& p,
                                                bool param_grad, int64_t vec, int64_t tile, const Opt& prev, const Opt& next);

at::Tensor cmix_shift_forward_cuda(const at::Tensor& x, const at::Tensor& p, int64_t vec, const Opt& prev);
std::vector<at::Tensor> cmix_shift_backward_cuda(const at::Tensor& g, const Opt& x, const at::Tensor& p, int64_t vec, const Opt& prev,
                                                 const Opt& next);

namespace {

void check_bf16_cuda(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be bf16");
}

void check_params(const std::vector<at::Tensor>& p, const at::Tensor& like, int64_t C) {
    static const char* names[6] = {"x_r", "x_w", "x_k", "x_v", "x_a", "x_g"};
    for (int k = 0; k < 6; k++) {
        check_bf16_cuda(p[k], names[k]);
        TORCH_CHECK(p[k].numel() == C, names[k], " must have C elements");
        TORCH_CHECK(p[k].device() == like.device(), names[k], " is on another device");
    }
}

// prev, next: per row of x [B, T, C] the row one step earlier / later, -1 for none (int32); not given: B sequences of T rows.
void check_list(const Opt& t, const at::Tensor& x, const char* name) {
    if (!t.has_value() || !t->defined()) return;
    TORCH_CHECK(t->scalar_type() == at::kInt && t->is_contiguous() && t->device() == x.device() && t->numel() == x.size(0) * x.size(1),
                name, " must list one int32 row for every row of the input");
}

} // namespace

std::vector<at::Tensor> forward(const at::Tensor& x, const at::Tensor& x_r, const at::Tensor& x_w,
                                const at::Tensor& x_k, const at::Tensor& x_v, const at::Tensor& x_a,
                                const at::Tensor& x_g, int64_t vec, const Opt& prev) {
    check_bf16_cuda(x, "x");
    TORCH_CHECK(x.dim() == 3, "x must have shape [B, T, C]");
    std::vector<at::Tensor> p{x_r, x_w, x_k, x_v, x_a, x_g};
    check_params(p, x, x.size(2));
    check_list(prev, x, "prev");
    return tmix_mix6_forward_cuda(x, p, vec, prev);
}

std::vector<at::Tensor> backward(const at::Tensor& g_r, const at::Tensor& g_w, const at::Tensor& g_k,
                                 const at::Tensor& g_v, const at::Tensor& g_a, const at::Tensor& g_g,
                                 const Opt& x, const at::Tensor& x_r, const at::Tensor& x_w,
                                 const at::Tensor& x_k, const at::Tensor& x_v, const at::Tensor& x_a,
                                 const at::Tensor& x_g, bool param_grad, int64_t vec, int64_t tile, const Opt& prev,
                                 const Opt& next) {
    std::vector<at::Tensor> g{g_r, g_w, g_k, g_v, g_a, g_g};
    static const char* names[6] = {"g_r", "g_w", "g_k", "g_v", "g_a", "g_g"};
    for (int k = 0; k < 6; k++) {
        check_bf16_cuda(g[k], names[k]);
        TORCH_CHECK(g[k].sizes() == g_r.sizes() && g[k].dim() == 3, names[k], " must have the shape [B, T, C] of g_r");
        TORCH_CHECK(g[k].device() == g_r.device(), names[k], " is on another device");
    }
    std::vector<at::Tensor> p{x_r, x_w, x_k, x_v, x_a, x_g};
    check_params(p, g_r, g_r.size(2));
    if (param_grad) {
        TORCH_CHECK(x.has_value() && x->defined(), "x is needed for the parameter gradients");
        check_bf16_cuda(*x, "x");
        TORCH_CHECK(x->sizes() == g_r.sizes(), "x must have the shape of g_r");
    }
    TORCH_CHECK(tile > 0, "tile must be positive");
    check_list(prev, g_r, "prev");
    check_list(next, g_r, "next");
    return tmix_mix6_backward_cuda(g, x, p, param_grad, vec, tile, prev, next);
}

void check_shift(const at::Tensor& x, const at::Tensor& p) {
    check_bf16_cuda(x, "x");
    check_bf16_cuda(p, "x_k");
    TORCH_CHECK(x.dim() == 3 && p.numel() == x.size(2) && p.device() == x.device(), "expected x [B, T, C] and C mixing factors on one device");
}

at::Tensor shift_forward(const at::Tensor& x, const at::Tensor& p, int64_t vec, const Opt& prev) {
    check_shift(x, p);
    check_list(prev, x, "prev");
    return cmix_shift_forward_cuda(x, p, vec, prev);
}

std::vector<at::Tensor> shift_backward(const at::Tensor& g, const Opt& x, const at::Tensor& p, int64_t vec, const Opt& prev,
                                       const Opt& next) {
    check_shift(g, p);
    if (x.has_value() && x->defined()) {
        check_shift(*x, p);
        TORCH_CHECK(x->sizes() == g.sizes(), "x must have the shape of its gradient");
    }
    check_list(prev, g, "prev");
    check_list(next, g, "next");
    return cmix_shift_backward_cuda(g, x, p, vec, prev, next);
}

// The extension loader passes -DRWKVTUNE_OP_NAMESPACE=<name> (see wkv7_op.cpp for why the wrappers are needed).
#ifndef RWKVTUNE_OP_NAMESPACE
#error "RWKVTUNE_OP_NAMESPACE must be defined (see rwkvtune/models/rwkv7/operators/wkv_loader.py)"
#endif
#define RWKVTUNE_TORCH_LIBRARY(ns, m) TORCH_LIBRARY(ns, m)
#define RWKVTUNE_TORCH_LIBRARY_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

RWKVTUNE_TORCH_LIBRARY(RWKVTUNE_OP_NAMESPACE, m) {
    m.def("forward(Tensor x, Tensor x_r, Tensor x_w, Tensor x_k, Tensor x_v, Tensor x_a, Tensor x_g, int vec, "
          "Tensor? prev=None) -> Tensor[]");
    m.def("backward(Tensor g_r, Tensor g_w, Tensor g_k, Tensor g_v, Tensor g_a, Tensor g_g, Tensor? x, Tensor x_r, "
          "Tensor x_w, Tensor x_k, Tensor x_v, Tensor x_a, Tensor x_g, bool param_grad, int vec, int tile, Tensor? prev=None, "
          "Tensor? next=None) -> Tensor[]");
    m.def("shift_forward(Tensor x, Tensor x_k, int vec, Tensor? prev=None) -> Tensor");
    m.def("shift_backward(Tensor g, Tensor? x, Tensor x_k, int vec, Tensor? prev=None, Tensor? next=None) -> Tensor[]");
}

RWKVTUNE_TORCH_LIBRARY_IMPL(RWKVTUNE_OP_NAMESPACE, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
    m.impl("shift_forward", &shift_forward);
    m.impl("shift_backward", &shift_backward);
}
