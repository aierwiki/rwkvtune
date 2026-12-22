"""transformers' ``Qwen3_5VisionModel`` as a frozen tower: the library's own forward and the same bits, with less waiting
and less memory traffic.

- ``positions``: the library works out from ``grid_thw`` how to resample its learned positions, the rotary positions and
  the images' lengths. With the grid on a GPU that is some 300 small kernels per call, and the host waits for the GPU at
  each image and, for the lengths, in every block. With the grid on the host the same helpers of the library run there,
  and their results are uploaded without a wait.
- ``fuse_rotary``: the library rotates q and k with a dozen kernels over fp32 copies of them. One kernel
  (``cuda/rotary_cuda.cu``) does that arithmetic in place.
"""
import functools
import os
import warnings

import torch
import torch.nn.functional as F

from rwkvtune.utils.transfer import upload


def positions(model, grid_thw):
    """Keyword arguments for ``model(pixels, **positions(model, grid_thw))``."""
    try:
        from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids
        interpolation = dict(num_grid_per_side=model.num_grid_per_side, mode=model.interpolation_mode,
                             align_corners=model.interpolation_align_corners,
                             spatial_merge_size=model.config.spatial_merge_size)
    except (ImportError, AttributeError):   # a version of the library that does this elsewhere
        interpolation = None
    if interpolation is None or model.config._attn_implementation not in ('sdpa', 'eager'):   # flash_attn takes the lengths on the GPU
        return {'grid_thw': grid_thw.to(model.device)}
    grid_thw = grid_thw.cpu()
    indices, weights = get_vision_interpolation_indices_and_weights(grid_thw, **interpolation)
    ids = get_vision_position_ids(grid_thw, model.spatial_merge_size)
    put = lambda t: upload(t, model.device)
    return {'grid_thw': grid_thw, 'interp_indices': put(indices), 'interp_weights': put(weights), 'position_ids': put(ids)}


@functools.lru_cache(maxsize=None)
def _rotary_kernel():
    """The kernel's op, or None where it cannot be built (then the library's own path runs)."""
    from rwkvtune.models.rwkv7.operators.wkv_loader import load_cuda_operator_from
    folder = os.path.join(os.path.dirname(__file__), 'cuda')
    try:
        return load_cuda_operator_from(folder, 'rotary', 'fused rotary position embedding').rotate
    except Exception as e:
        warnings.warn(f'the fused rotary kernel did not build, the vision tower runs without it: {e}')
        return None


@functools.lru_cache(maxsize=None)
def _attention_class():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionAttention

    class FusedRotaryVisionAttention(Qwen3_5VisionAttention):
        def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
            eager = lambda: super(FusedRotaryVisionAttention, self).forward(
                hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings, **kwargs)
            if not hidden_states.is_cuda or torch.is_grad_enabled() or self.config._attn_implementation != 'sdpa' \
                    or cu_seqlens.is_cuda or self.qkv.weight.dtype != torch.bfloat16 or _rotary_kernel() is None:
                return eager()
            n = hidden_states.shape[0]
            qkv = self.qkv(hidden_states).view(n, 3 * self.num_heads, -1)
            _rotary_kernel()(qkv, *position_embeddings, 2 * self.num_heads)
            lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
            q, k, v = (t.transpose(0, 1).unsqueeze(0).split(lengths, 2) for t in qkv.split(self.num_heads, 1))
            out = [F.scaled_dot_product_attention(*image, scale=self.scaling).transpose(1, 2) for image in zip(q, k, v)]
            return self.proj((out[0] if len(out) == 1 else torch.cat(out, 1)).reshape(n, -1))

    return FusedRotaryVisionAttention


def fuse_rotary(model):
    """Let the blocks of ``model`` use the fused kernel where it applies: bf16 on a GPU, no gradients."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionAttention
    for block in model.blocks:
        if type(block.attn) is Qwen3_5VisionAttention:
            block.attn.__class__ = _attention_class()
    return model
