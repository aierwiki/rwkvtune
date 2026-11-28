"""Autograd-compatible RWKV7 recurrence for the chunked MPS training path."""

import torch


def rwkv7_wkv_chunked(r, w, k, v, a, b, head_size, state=None):
    """Consume model decay logits (w <= -0.5) and return output and final state in FP32."""
    batch, length, width = r.shape
    heads = width // head_size
    vectors = [x.float().reshape(batch, length, heads, head_size).transpose(1, 2) for x in (r, w, k, v, a, b)]
    if state is None:
        state = r.new_zeros((batch, heads, head_size, head_size), dtype=torch.float32)
    chunks = []
    for start in range(0, length, 16):
        rr, ww, kk, vv, aa, bb = [x[:, :, start:start + 16] for x in vectors]
        inclusive = (-ww.exp()).cumsum(dim=-2)
        exclusive = torch.cat((torch.zeros_like(inclusive[..., :1, :]), inclusive[..., :-1, :]), dim=-2)
        scale = inclusive.exp()
        activation = aa * exclusive.exp()
        keys = kk / scale
        responses = bb / scale
        # z_t = state_before_t @ a_t. A strictly lower triangular block is nilpotent.
        power = (activation @ responses.transpose(-1, -2)).tril(-1)
        z = activation @ state.transpose(-1, -2) + (activation @ keys.transpose(-1, -2)).tril(-1) @ vv
        steps = (rr.shape[-2] - 1).bit_length()
        for step in range(steps):
            z = z + power @ z
            if step + 1 < steps:
                power = power @ power
        read = rr * scale
        chunks.append(read @ state.transpose(-1, -2) + (read @ responses.transpose(-1, -2)).tril() @ z
                      + (read @ keys.transpose(-1, -2)).tril() @ vv)
        state = (state + z.transpose(-1, -2) @ responses + vv.transpose(-1, -2) @ keys) * scale[..., -1:, :]
    return torch.cat(chunks, dim=-2).transpose(1, 2).reshape(batch, length, width), state
