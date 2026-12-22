// Op registration for the rotary position embedding of a bf16 tensor in place (rotary_cuda.cu).
#include <torch/extension.h>

void rotary_cuda(const at::Tensor& x, const at::Tensor& cos, const at::Tensor& sin, int64_t groups);

void rotate(const at::Tensor& x, const at::Tensor& cos, const at::Tensor& sin, int64_t groups) {
    TORCH_CHECK(x.is_cuda() && cos.is_cuda() && sin.is_cuda(), "x, cos and sin must be CUDA tensors");
    TORCH_CHECK(x.device() == cos.device() && x.device() == sin.device(), "x, cos and sin are on different devices");
    TORCH_CHECK(x.is_contiguous() && cos.is_contiguous() && sin.is_contiguous(), "x, cos and sin must be contiguous");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bf16");
    TORCH_CHECK(cos.scalar_type() == at::kFloat && sin.scalar_type() == at::kFloat, "cos and sin must be fp32");
    TORCH_CHECK(x.dim() == 3 && x.size(2) % 2 == 0, "x must be [rows, vectors, an even size]");
    TORCH_CHECK(cos.dim() == 2 && cos.size(0) == x.size(0) && cos.size(1) == x.size(2) && cos.sizes() == sin.sizes(),
                "cos and sin must be [rows, size]");
    TORCH_CHECK(0 <= groups && groups <= x.size(1), "more vectors to rotate than x has");
    TORCH_CHECK(x.numel() < (int64_t(1) << 32), "x is too large");
    rotary_cuda(x, cos, sin, groups);
}

// The extension loader passes -DRWKVTUNE_OP_NAMESPACE=<name> (see models/rwkv7/operators/cuda/wkv7_op.cpp).
#ifndef RWKVTUNE_OP_NAMESPACE
#error "RWKVTUNE_OP_NAMESPACE must be defined (see rwkvtune/models/rwkv7/operators/wkv_loader.py)"
#endif
#define RWKVTUNE_TORCH_LIBRARY(ns, m) TORCH_LIBRARY(ns, m)
#define RWKVTUNE_TORCH_LIBRARY_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

RWKVTUNE_TORCH_LIBRARY(RWKVTUNE_OP_NAMESPACE, m) {
    m.def("rotate(Tensor(a!) x, Tensor cos, Tensor sin, int groups) -> ()");
}

RWKVTUNE_TORCH_LIBRARY_IMPL(RWKVTUNE_OP_NAMESPACE, CUDA, m) {
    m.impl("rotate", &rotate);
}
