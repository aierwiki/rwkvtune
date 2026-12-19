// Op registration for the fused channel-mix relu(h) ** 2 (relu2_cuda.cu).
#include <torch/extension.h>

at::Tensor relu2_forward_cuda(const at::Tensor& h, int64_t vec);
at::Tensor relu2_backward_cuda(const at::Tensor& g, const at::Tensor& h, int64_t vec);

namespace {

void check_bf16_cuda(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be bf16");
}

} // namespace

at::Tensor forward(const at::Tensor& h, int64_t vec) {
    check_bf16_cuda(h, "h");
    return relu2_forward_cuda(h, vec);
}

at::Tensor backward(const at::Tensor& g, const at::Tensor& h, int64_t vec) {
    check_bf16_cuda(g, "grad");
    check_bf16_cuda(h, "h");
    TORCH_CHECK(g.sizes() == h.sizes(), "grad must have the shape of h");
    TORCH_CHECK(g.device() == h.device(), "grad and h are on different devices");
    return relu2_backward_cuda(g, h, vec);
}

// The extension loader passes -DRWKVTUNE_OP_NAMESPACE=<name> (see wkv7_op.cpp for why the wrappers are needed).
#ifndef RWKVTUNE_OP_NAMESPACE
#error "RWKVTUNE_OP_NAMESPACE must be defined (see rwkvtune/models/rwkv7/operators/wkv_loader.py)"
#endif
#define RWKVTUNE_TORCH_LIBRARY(ns, m) TORCH_LIBRARY(ns, m)
#define RWKVTUNE_TORCH_LIBRARY_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

RWKVTUNE_TORCH_LIBRARY(RWKVTUNE_OP_NAMESPACE, m) {
    m.def("forward(Tensor h, int vec) -> Tensor");
    m.def("backward(Tensor g, Tensor h, int vec) -> Tensor");
}

RWKVTUNE_TORCH_LIBRARY_IMPL(RWKVTUNE_OP_NAMESPACE, CUDA, m) {
    m.impl("forward", &forward);
    m.impl("backward", &backward);
}
