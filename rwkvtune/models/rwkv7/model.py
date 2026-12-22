"""
RWKV7 Model Definition
"""
import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from typing import Any, cast, List

from .operators.wkv_chunked import rwkv7_wkv_chunked
from .operators.fused_block import fused_block, fused_block_requested, prepare
from .operators.fused_cmix import SquaredRelu, fused_cmix_requested, fused_cmix_supported, squared_relu_linear, token_shift
from .operators.fused_mix import fused_mix_requested, fused_mix_supported, tmix_mix6
from .operators.fused_relu2 import fused_relu2_requested, fused_relu2_supported, relu2
from .operators.fused_tmix import fused_tmix_requested, fused_tmix_supported, time_mix_core
from .packed import PackedPass, packed_pass
from rwkvtune.utils.overlap import pace

try:
    import deepspeed
    DEEPSPEED_AVAILABLE = True
except Exception:
    DEEPSPEED_AVAILABLE = False
    deepspeed = None

def enable_fast_cuda_math():
    """TF32 matmuls and cuDNN autotuning on NVIDIA GPUs (no-op elsewhere). Called by the trainers and servers that
    want it; importing the model no longer changes the numerics of the whole process (it used to, which made one
    process's fp32 matmuls silently TF32 as soon as anything imported this module)."""
    if torch.cuda.is_available() and not getattr(torch.version, "hip", None):
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

try:
    from ..generation_mixin import GenerationMixin
except ImportError:
    from rwkvtune.models.generation_mixin import GenerationMixin

try:
    from .operators import rwkv7_wkv, load_wkv7_operator
except ImportError:
    from rwkvtune.models.rwkv7.operators import rwkv7_wkv, load_wkv7_operator


def blocks_to_recompute(tokens, keep_tokens, n_layer):
    """Gradient checkpointing by budget: how many of ``n_layer`` blocks to recompute in backward for a batch of
    ``tokens`` padded tokens, so that the activations kept are at most those of ``keep_tokens`` tokens in every block.
    0 up to that size; above it only as many blocks as it takes, not all of them."""
    return 0 if tokens <= keep_tokens else n_layer - keep_tokens * n_layer // tokens


class RWKV7TimeMix(nn.Module):
    """RWKV7 Time Mix layer (attention mechanism)."""
    npu_chunked_wkv = False
    # Fused token-shift kernel (operators/fused_mix.py) for bf16 on CUDA/ROCm; bit-identical outputs and input
    # gradient. None: follow the RWKVTUNE_FUSED_MIX environment variable (default off).
    fused_mix = None
    # The arithmetic between the linear maps and the output projection as one autograd node (operators/fused_tmix.py):
    # bit-identical, faster, a fraction of the activation memory. None: follow RWKVTUNE_FUSED_TMIX (default off).
    fused_tmix = None
    
    def __init__(self, config, layer_id):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.head_size = config.head_size_a
        self.n_head = config.dim_att // self.head_size
        self.mps_chunked_wkv = False

        C = config.n_embd
        H = self.n_head
        N = self.head_size

        # Official demo asserts dim_att % head_size == 0 (C must equal H * N)
        assert config.dim_att % self.head_size == 0, (
            f"dim_att ({config.dim_att}) must be divisible by head_size_a ({self.head_size})")
        assert C == H * self.head_size, (
            f"n_embd ({C}) must equal n_head * head_size ({H} * {self.head_size})")

        with torch.no_grad():
            ratio_0_to_1 = layer_id / (config.n_layer - 1)
            ratio_1_to_almost0 = 1.0 - (layer_id / config.n_layer)
            # A list, then one tensor: assigning element by element was 80% of the time a pretrained model took to load.
            ddd = torch.tensor([i / C for i in range(C)]).view(1, 1, C)
            
            self.x_r = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
            self.x_w = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_v = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_a = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_g = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
            
            linear = torch.tensor([n / (C - 1) - 0.5 for n in range(C)])
            zigzag = torch.tensor([((n % N) - ((N - 1) / 2)) / ((N - 1) / 2) for n in range(C)])
            zigzag = zigzag * abs(zigzag)
            www = torch.tensor([-6 + 6 * (n / (C - 1)) ** (1 + 1 * ratio_0_to_1 ** 0.3) for n in range(C)])
            
            if hasattr(config, 'dim_att_lora') and config.dim_att_lora > 0:
                D_DECAY_LORA = config.dim_att_lora
            else:
                D_DECAY_LORA = max(32, int(round((2.0 * (C ** 0.5)) / 32) * 32))
            
            self.w1 = nn.Parameter(torch.zeros(C, D_DECAY_LORA))
            self.w2 = nn.Parameter(self._ortho_init(torch.zeros(D_DECAY_LORA, C), 0.1))
            self.w0 = nn.Parameter(www.reshape(1, 1, C) + 0.5 + zigzag * 2.5)
            
            D_AAA_LORA = D_DECAY_LORA
            self.a1 = nn.Parameter(torch.zeros(C, D_AAA_LORA))
            self.a2 = nn.Parameter(self._ortho_init(torch.zeros(D_AAA_LORA, C), 0.1))
            self.a0 = nn.Parameter(torch.zeros(1, 1, C) - 0.19 + zigzag * 0.3 + linear * 0.4)
            
            if layer_id > 0:
                if hasattr(config, 'dim_mv_lora') and config.dim_mv_lora > 0:
                    D_MV_LORA = config.dim_mv_lora
                else:
                    D_MV_LORA = max(32, int(round((1.4 * (C ** 0.5)) / 32) * 32))
                
                self.v1 = nn.Parameter(torch.zeros(C, D_MV_LORA))
                self.v2 = nn.Parameter(self._ortho_init(torch.zeros(D_MV_LORA, C), 0.1))
                self.v0 = nn.Parameter(torch.zeros(1, 1, C) + 0.73 - linear * 0.4)
            
            if hasattr(config, 'dim_gate_lora') and config.dim_gate_lora > 0:
                D_GATE_LORA = config.dim_gate_lora
            else:
                D_GATE_LORA = max(32, int(round((5.6 * (C ** 0.5)) / 32) * 32))
            self.g1 = nn.Parameter(torch.zeros(C, D_GATE_LORA))
            self.g2 = nn.Parameter(self._ortho_init(torch.zeros(D_GATE_LORA, C), 0.1))
            
            self.k_k = nn.Parameter(torch.zeros(1, 1, C) + 0.71 - linear * 0.1)
            self.k_a = nn.Parameter(torch.zeros(1, 1, C) + 1.02)
            self.r_k = nn.Parameter(torch.zeros(H, N) - 0.04)
        
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
        self.receptance = nn.Linear(C, C, bias=False)
        self.key = nn.Linear(C, C, bias=False)
        self.value = nn.Linear(C, C, bias=False)
        self.output = nn.Linear(C, C, bias=False)
        self.ln_x = nn.GroupNorm(H, C, eps=64e-5)
        
        with torch.no_grad():
            self.receptance.weight.data.uniform_(-0.5 / (C ** 0.5), 0.5 / (C ** 0.5))
            self.key.weight.data.uniform_(-0.05 / (C ** 0.5), 0.05 / (C ** 0.5))
            self.value.weight.data.uniform_(-0.5 / (C ** 0.5), 0.5 / (C ** 0.5))
            self.output.weight.data.zero_()
    
    def _ortho_init(self, x, scale):
        """Orthogonal initialization (supports 2D and 3D tensors)."""
        with torch.no_grad():
            shape = x.shape
            if len(shape) == 2:
                gain = math.sqrt(shape[0] / shape[1]) if shape[0] > shape[1] else 1
                nn.init.orthogonal_(x, gain=gain * scale)
            elif len(shape) == 3:
                gain = math.sqrt(shape[1] / shape[2]) if shape[1] > shape[2] else 1
                for i in range(shape[0]):
                    nn.init.orthogonal_(x[i], gain=gain * scale)
            else:
                raise ValueError(f"ortho_init only supports 2D or 3D tensors, got {len(shape)}D")
            return x
    
    def forward(self, x, v_first, img=None):
        """img: optional ImageContext (image-position additions; text positions are unchanged)."""
        B, T, C = x.size()
        H = self.n_head

        mix = (self.x_r, self.x_w, self.x_k, self.x_v, self.x_a, self.x_g)
        fused = self.fused_mix if self.fused_mix is not None else fused_mix_requested()
        if fused and fused_mix_supported(x, mix):
            xr, xw, xk, xv, xa, xg = tmix_mix6(x, *mix)
        else:
            xx = self.time_shift(x) - x
            xr = x + xx * self.x_r
            xw = x + xx * self.x_w
            xk = x + xx * self.x_k
            xv = x + xx * self.x_v
            xa = x + xx * self.x_a
            xg = x + xx * self.x_g

        if img is None:
            r, k, v = self.receptance(xr), self.key(xk), self.value(xv)
        else:   # xv has one more consumer below (the gate of v): tap, see ImageContext.project
            r, k = img.project('r', self.layer_id, xr, self.receptance), img.project('k', self.layer_id, xk, self.key)
            v, xv = img.project('v', self.layer_id, xv, self.value, tap=True)
        w_pre = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        a_pre = self.a0 + (xa @ self.a1) @ self.a2
        if img is not None:
            w_pre, a_pre = img.offset('w0', self.layer_id, w_pre), img.offset('a0', self.layer_id, a_pre)
        if self.layer_id == 0:
            v_first, v_gate = v, None
        else:
            v_gate = self.v0 + (xv @ self.v1) @ self.v2
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        fused = self.fused_tmix if self.fused_tmix is not None else fused_tmix_requested()
        params = (self.k_k, self.k_a, self.r_k, self.ln_x.weight, self.ln_x.bias)
        if fused and fused_tmix_supported(r, (r, k, v, w_pre, a_pre, v_gate, g, v_first), params, self.head_size):
            xg = time_mix_core(r, k, v, w_pre, a_pre, v_gate, g, v_first, self.k_k, self.k_a, self.r_k, self.ln_x)
            return (self.output(xg) if img is None else img.project('o', self.layer_id, xg, self.output)), v_first

        w = -F.softplus(-w_pre) - 0.5
        if v_gate is not None:
            v = v + (v_first - v) * torch.sigmoid(v_gate)
        a = torch.sigmoid(a_pre)

        kk = k * self.k_k
        kk = F.normalize(kk.view(B, T, H, -1), dim=-1, p=2.0).view(B, T, C)
        k = k * (1 + (a - 1) * self.k_a)
        
        if self.training and ((self.mps_chunked_wkv and x.device.type == "mps")
                              or (self.npu_chunked_wkv and x.device.type == "npu")):
            x_any, _ = rwkv7_wkv_chunked(r, w, k, v, -kk, kk * a, self.head_size)
        else:
            x_any = rwkv7_wkv(r, w, k, v, -kk, kk * a, self.head_size)
        x = cast(torch.Tensor, x_any)
        
        x = self.ln_x(x.reshape(B * T, C)).view(B, T, C)

        x = x + ((r.view(B, T, H, -1) * k.view(B, T, H, -1) * self.r_k).sum(dim=-1, keepdim=True) *
                 v.view(B, T, H, -1)).view(B, T, C)
        xg = x * g
        x = self.output(xg) if img is None else img.project('o', self.layer_id, xg, self.output)

        return x, v_first
    
    def forward_with_state(self, x, v_first, x_prev, att_kv, img=None):
        """
        Forward pass with state (for inference).

        Args:
            x: Input [B, T, C]
            v_first: v_first state
            x_prev: Previous x [B, 1, C]
            att_kv: WKV state [B, H, N, N]
            img: optional ImageContext (image-position additions)

        Returns:
            y: Output [B, T, C]
            v_first: Updated v_first
            new_x: Current x (as next x_prev)
            new_att_kv: Updated WKV state
        """
        B, T, C = x.size()
        H = self.n_head
        
        def _cast_prev(t: torch.Tensor) -> torch.Tensor:
            return t.to(x.dtype) if t.dtype != x.dtype else t
        
        if T == 1:
            xx = _cast_prev(x_prev).unsqueeze(1) - x
        else:
            x_prev_expanded = _cast_prev(x_prev).unsqueeze(1)
            shifted = torch.cat([x_prev_expanded, x[:, :-1, :]], dim=1)
            xx = shifted - x
        
        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g
        
        if img is None:
            r, k, v = self.receptance(xr), self.key(xk), self.value(xv)
        else:   # xv has one more consumer below (the gate of v): tap, see ImageContext.project
            r, k = img.project('r', self.layer_id, xr, self.receptance), img.project('k', self.layer_id, xk, self.key)
            v, xv = img.project('v', self.layer_id, xv, self.value, tap=True)
        w_pre = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        a_pre = self.a0 + (xa @ self.a1) @ self.a2
        if img is not None:
            w_pre, a_pre = img.offset('w0', self.layer_id, w_pre), img.offset('a0', self.layer_id, a_pre)

        if self.layer_id == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)

        a = torch.sigmoid(a_pre)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = k * self.k_k
        kk = F.normalize(kk.view(B, T, H, -1), dim=-1, p=2.0).view(B, T, C)
        k = k * (1 + (a - 1) * self.k_a)

        w = -F.softplus(-w_pre) - 0.5

        if r.device.type == "cuda":
            wkv7s_op = load_wkv7_operator(head_size=self.head_size, device='cuda', for_inference=True)
            
            dtype = r.dtype
            
            r_batch = r.to(dtype).contiguous()
            w_batch = w.to(dtype).contiguous()
            k_batch = k.to(dtype).contiguous()
            v_batch = v.to(dtype).contiguous()
            kk_batch = kk.to(dtype).contiguous()
            a_batch = a.to(dtype).contiguous()

            if att_kv is not None:
                att_kv = att_kv.to(torch.float32).contiguous()
            
            op_any = cast(Any, wkv7s_op)
            y_state = op_any(r_batch, w_batch, k_batch, v_batch, -kk_batch, kk_batch * a_batch, 
                            state=att_kv, return_state=True)
            assert isinstance(y_state, tuple) and len(y_state) == 2
            y = cast(torch.Tensor, y_state[0])
            new_att_kv = y_state[1]
        else:
            result_any = rwkv7_wkv(r, w, k, v, -kk, kk * a, 
                                  self.head_size, state=att_kv, return_state=True)
            assert isinstance(result_any, tuple) and len(result_any) == 2
            y = cast(torch.Tensor, result_any[0])
            new_att_kv = result_any[1]

        y_norm_in = y.reshape(B * T, C)
        weight = self.ln_x.weight if self.ln_x.weight is not None else None
        bias = self.ln_x.bias if self.ln_x.bias is not None else None
        if weight is not None and weight.dtype != y_norm_in.dtype:
            weight = weight.to(y_norm_in.dtype)
        if bias is not None and bias.dtype != y_norm_in.dtype:
            bias = bias.to(y_norm_in.dtype)
        y = F.group_norm(y_norm_in, num_groups=H, weight=weight, bias=bias, eps=64e-5).view(B, T, C)

        y = y + ((r.view(B, T, H, -1) * k.view(B, T, H, -1) * self.r_k).sum(dim=-1, keepdim=True) *
                 v.view(B, T, H, -1)).view(B, T, C)
        yg = y * g
        y = self.output(yg) if img is None else img.project('o', self.layer_id, yg, self.output)

        new_x_prev = x[:, -1, :]

        if isinstance(new_x_prev, torch.Tensor) and new_x_prev.dtype != torch.float32:
            new_x_prev = new_x_prev.to(torch.float32)
        if isinstance(new_att_kv, torch.Tensor) and new_att_kv.dtype != torch.float32:
            new_att_kv = new_att_kv.to(torch.float32)
        
        return y, v_first, new_x_prev, new_att_kv


class RWKV7ChannelMix(nn.Module):
    """RWKV7 Channel Mix layer (feed-forward network)."""
    # Fused relu(h) ** 2 kernel (operators/fused_relu2.py) for bf16 on CUDA/ROCm; bit-identical output and input
    # gradient. None: follow the RWKVTUNE_FUSED_RELU2 environment variable (default off).
    fused_relu2 = None
    # The token shift in one kernel and the squared ReLU inside the value projection's node (operators/fused_cmix.py):
    # bit-identical, less activation memory; takes in fused_relu2. None: follow RWKVTUNE_FUSED_CMIX (default off).
    fused_cmix = None

    def __init__(self, config, layer_id):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
        
        with torch.no_grad():
            ratio_1_to_almost0 = 1.0 - (layer_id / config.n_layer)
            ddd = torch.tensor([i / config.n_embd for i in range(config.n_embd)]).view(1, 1, config.n_embd)
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0 ** 4))
        
        # dim_ffn: official train.py defaults to 3.5x for brand-new training, but all
        # released World/G1 checkpoints use 4x. Honor an explicit config value and
        # default to 4x so released checkpoints always load.
        ffn_dim = int(getattr(config, 'dim_ffn', 0) or 0) or config.n_embd * 4
        self.key = nn.Linear(config.n_embd, ffn_dim, bias=False)
        self.value = nn.Linear(ffn_dim, config.n_embd, bias=False)
        
        with torch.no_grad():
            self.key.weight.data.uniform_(-0.5 / (config.n_embd ** 0.5), 0.5 / (config.n_embd ** 0.5))
            self.value.weight.data.zero_()
    
    def forward(self, x, img=None):
        fused = self.fused_cmix if self.fused_cmix is not None else fused_cmix_requested()
        if fused and fused_cmix_supported(x, self.x_k):
            k = token_shift(x, self.x_k)
            if img is None:
                return squared_relu_linear(self.key(k), self.value)
            h = img.project('fk', self.layer_id, k, self.key)
            return img.project('fv', self.layer_id, h, self.value, act=SquaredRelu)
        xx = self.time_shift(x) - x
        k = x + xx * self.x_k
        fused = ((self.fused_relu2 if self.fused_relu2 is not None else fused_relu2_requested())
                 and fused_relu2_supported(k))
        if img is None:   # the eager expressions are kept verbatim (same tensor lifetimes)
            k = relu2(self.key(k)) if fused else torch.relu(self.key(k)) ** 2
            return self.value(k)
        k = img.project('fk', self.layer_id, k, self.key)
        k = relu2(k) if fused else torch.relu(k) ** 2
        return img.project('fv', self.layer_id, k, self.value)
    
    def forward_with_state(self, x, x_prev, img=None):
        """
        Forward pass with state (for inference).
        
        Args:
            x: Input [B, T, C]
            x_prev: Previous x [B, 1, C]
            img: optional ImageContext (image-position additions)
        
        Returns:
            y: Output [B, T, C]
            new_x: Current x (as next x_prev)
        """
        B, T, C = x.size()
        
        def _cast_prev(t: torch.Tensor) -> torch.Tensor:
            return t.to(x.dtype) if t.dtype != x.dtype else t
        
        if T == 1:
            xx = _cast_prev(x_prev).unsqueeze(1) - x
        else:
            x_prev_expanded = _cast_prev(x_prev).unsqueeze(1)
            shifted = torch.cat([x_prev_expanded, x[:, :-1, :]], dim=1)
            xx = shifted - x
        
        k = x + xx * self.x_k
        if img is None:
            k = torch.relu(self.key(k)) ** 2
            y = self.value(k)
        else:
            k = torch.relu(img.project('fk', self.layer_id, k, self.key)) ** 2
            y = img.project('fv', self.layer_id, k, self.value)
        
        new_x_prev = x[:, -1, :]

        if isinstance(new_x_prev, torch.Tensor) and new_x_prev.dtype != torch.float32:
            new_x_prev = new_x_prev.to(torch.float32)
        
        return y, new_x_prev


class RWKV7Block(nn.Module):
    """RWKV7 Block."""
    # Everything after ln0 as one autograd node, launched from C++ (operators/fused_block.py): bit-identical to the
    # fused paths of the two halves, far fewer calls, about half their activation memory. None: follow
    # RWKVTUNE_FUSED_BLOCK (default off).
    fused_block = None

    def __init__(self, config, layer_id):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.skip_ln0 = False
        
        if layer_id == 0:
            self.ln0 = nn.LayerNorm(config.n_embd)
        
        self.att = RWKV7TimeMix(config, layer_id)
        self.ffn = RWKV7ChannelMix(config, layer_id)
    
    @staticmethod
    def _apply_layer_norm(ln_module: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
        """Apply LayerNorm directly (consistent with official RWKV)."""
        return ln_module(x)
    
    def forward(self, x, v_first, img=None):
        if self.layer_id == 0 and not self.skip_ln0:
            x = self._apply_layer_norm(self.ln0, x)
        if img is not None:
            x = img.entry(self.layer_id, x)

        if type(img) is PackedPass or (self.fused_block if self.fused_block is not None else fused_block_requested()) \
                and type(self.att) is RWKV7TimeMix and type(self.ffn) is RWKV7ChannelMix:
            out = fused_block(self, x, v_first, img)
            if out is not None:
                return out
        x_ln1 = self._apply_layer_norm(self.ln1, x)
        x_att, v_first = (self.att(x_ln1, v_first) if img is None else self.att(x_ln1, v_first, img))
        x = x + x_att

        x_ln2 = self._apply_layer_norm(self.ln2, x)
        x = x + (self.ffn(x_ln2) if img is None else self.ffn(x_ln2, img))
        
        return x, v_first
    
    def prepare(self, x, v_first, img=None, rows=None):
        """What computes this block in one call (``operators.fused_block.prepare``), or None where that does not apply."""
        if type(self.att) is not RWKV7TimeMix or type(self.ffn) is not RWKV7ChannelMix:
            return None
        return prepare(self, x, v_first, img, rows)

    def forward_with_state(self, x, v_first, layer_state, img=None):
        """
        Forward pass with state (for inference).
        x_prev stores the value after LayerNorm.
        
        Args:
            x: Input [B, T, C]
            v_first: v_first state
            layer_state: Dict containing att_x_prev, att_kv, ffn_x_prev
        
        Returns:
            x: Output [B, T, C]
            v_first: Updated v_first
            new_layer_state: Updated layer_state dict
        """
        if self.layer_id == 0 and not self.skip_ln0:
            x = self._apply_layer_norm(self.ln0, x)
        if img is not None:
            x = img.entry(self.layer_id, x)

        x_ln1 = self._apply_layer_norm(self.ln1, x)
        x_att, v_first, new_att_x, new_att_kv = self.att.forward_with_state(
            x_ln1, v_first, 
            layer_state['att_x_prev'],
            layer_state['att_kv'],
            img,
        )
        x = x + x_att
        
        x_ln2 = self._apply_layer_norm(self.ln2, x)
        x_ffn, new_ffn_x = self.ffn.forward_with_state(x_ln2, layer_state['ffn_x_prev'], img)
        x = x + x_ffn
        
        new_layer_state = {
            'att_x_prev': new_att_x.to(torch.float32),
            'att_kv': new_att_kv.to(torch.float32) if isinstance(new_att_kv, torch.Tensor) and new_att_kv.dtype != torch.float32 else new_att_kv,
            'ffn_x_prev': new_ffn_x.to(torch.float32)
        }
        
        return x, v_first, new_layer_state


class RWKV7Model(GenerationMixin, nn.Module):
    """RWKV7 Complete Model (supports Transformers-style .generate() method)."""
    # Compute a batch given with ``lengths`` without its padding (packed.py): the same arithmetic, other rounding. None:
    # follow RWKVTUNE_PACKED (default off).
    packed_rows = None

    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([RWKV7Block(config, i) for i in range(config.n_layer)])
        self.ln_out = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        self._emb_preprocessed = False
    
    def forward(self, idx, logits_to_keep=None, lengths=None):
        """
        Forward pass.
        
        Args:
            idx: Input token IDs [B, T]
            logits_to_keep: Only keep last N tokens' logits (for memory saving)
                           None means return all tokens' logits
        
        Returns:
            logits: [B, T, vocab_size] or [B, logits_to_keep, vocab_size]
        """
        B, T = idx.size()
        ctx_len = getattr(self.config, 'ctx_len', None)
        if ctx_len is not None and T > ctx_len:
            # Official RWKV RNN/GPT mode can run beyond the trained context with
            # degraded quality; warn instead of raising.
            import warnings
            warnings.warn(f"Sequence length {T} exceeds trained context {ctx_len}; "
                          f"output quality may degrade.", RuntimeWarning, stacklevel=2)

        return self.forward_from_embeddings(self.emb(idx), logits_to_keep=logits_to_keep, lengths=lengths)

    def forward_from_embeddings(self, x, logits_to_keep=None, logit_mask=None, logit_positions=None,
                                img=None, grad_ckpt=None, return_hidden=False, grad_ckpt_layers=None, lengths=None):
        """Run the text stack on embeddings supplied by the caller.

        img: optional ImageContext (vision readers): additions at image positions only.
        grad_ckpt: recompute blocks in backward; None follows ``config.grad_cp`` in training mode.
        grad_ckpt_layers: with it, recompute only the first this many blocks and keep the activations of the others
            (``blocks_to_recompute`` picks the number for a budget); -1: all, None follows ``config.grad_cp_layers``.
            The last blocks are the ones to keep: backward frees theirs before it recomputes the first block.
        return_hidden: return the last block's output [B, T, C] (before ``ln_out``) instead of logits.
        lengths: steps of every sequence of a batch padded on the right. What comes out behind them means nothing, and with
            ``packed_rows`` it is not computed."""
        if logit_positions is not None and (logits_to_keep is not None or logit_mask is not None
                or logit_positions.shape != (x.shape[0],) or logit_positions.dtype != torch.long):
            raise ValueError("Logit positions require one integer index per batch row and no other selector")
        packed = None if lengths is None else packed_pass(self, x, lengths, img)
        if packed is not None:
            img, x = packed
        v_first = torch.empty_like(x)
        if grad_ckpt is None:
            grad_ckpt = getattr(self.config, 'grad_cp', 0) == 1 and self.training
        if grad_ckpt_layers is None:
            grad_ckpt_layers = getattr(self.config, 'grad_cp_layers', -1)
        n_ckpt = 0 if not (grad_ckpt and torch.is_grad_enabled()) else \
            len(self.blocks) if grad_ckpt_layers < 0 else grad_ckpt_layers

        for i, block in enumerate(self.blocks):
            pace()
            if i < n_ckpt:
                if img is None:
                    x, v_first = torch_checkpoint(block, x, v_first, use_reentrant=False)
                else:
                    x, v_first = torch_checkpoint(block, x, v_first, img, use_reentrant=False)
            else:
                x, v_first = block(x, v_first) if img is None else block(x, v_first, img)
            if img is not None:
                img.keep(x)
        pace()   # before the logits, here or at the caller
        if packed is not None:
            if not return_hidden and logit_positions is None and logit_mask is None and logits_to_keep is None:
                return img.rows.unpack(self.head(self.ln_out(x)))
            x = img.rows.unpack(x)
        if return_hidden:
            return x
        
        x = self.ln_out(x)
        
        if logit_positions is not None:
            indices = logit_positions.reshape(-1, 1, 1).expand(-1, 1, x.shape[2])
            x = x.gather(1, indices).squeeze(1)
        elif logit_mask is not None:
            x = x[logit_mask]
        elif logits_to_keep is not None and logits_to_keep < x.size(1):
            x = x[:, -logits_to_keep:, :]
        
        x = self.head(x)
        
        return x
    
    def forward_with_state(self, idx, states=None):
        """
        Forward pass with state (for inference).
        
        Args:
            idx: Input tokens [B, T]
            states: List of states for all layers, each state [B, H, N, N]
        
        Returns:
            logits: Output logits [B, T, vocab_size]
            new_states: Updated states list
        """
        return self.forward_from_embeddings_with_state(self.emb(idx), states)

    def forward_from_embeddings_with_state(self, x, states=None, img=None, logits_to_keep=None):
        """Stateful forward on caller-supplied embeddings [B, T, C], e.g. a prompt holding image embeddings.

        img: optional ImageContext (additions at image positions only). Returns (logits, new_states)."""
        B = x.shape[0]
        v_first = torch.empty_like(x)
        
        if states is None:
            states = self.init_state(B)
        
        new_states = []
        for i, block in enumerate(self.blocks):
            blk = cast(RWKV7Block, block)
            x, v_first, new_layer_state = blk.forward_with_state(x, v_first, states[i], img)
            new_states.append(new_layer_state)
            if img is not None:
                img.keep(x)
        
        if logits_to_keep is not None and logits_to_keep < x.shape[1]:
            x = x[:, -logits_to_keep:]
        x = self.ln_out(x)
        x = self.head(x)
        
        return x, new_states
    
    def init_state(self, batch_size):
        """
        Initialize states for all layers.
        Each layer has 3 states:
        - att_x_prev: Attention x_prev [B, C]
        - att_kv: WKV state [B, H, N, N]
        - ffn_x_prev: FFN x_prev [B, C]
        """
        N = getattr(self.config, 'head_size_a', 64)
        H = self.config.dim_att // N
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        
        states = []
        for _ in range(self.config.n_layer):
            layer_state = {
                'att_x_prev': torch.zeros(batch_size, self.config.n_embd, dtype=dtype, device=device),
                'att_kv': torch.zeros(batch_size, H, N, N, dtype=torch.float32, device=device),
                'ffn_x_prev': torch.zeros(batch_size, self.config.n_embd, dtype=dtype, device=device)
            }
            states.append(layer_state)
        return states
    
    def forward_batch_dynamic(self, tokens_list: List[List[int]], states=None, full_output=False):
        """
        Dynamic batch forward pass - process sequences of different lengths.
        
        Core idea:
        1. Maintain processing position for each sequence
        2. Find active (unfinished) sequences
        3. Compute minimum step size for batch processing
        4. Process batch and update states
        5. Repeat until all sequences are done
        
        Args:
            tokens_list: List of token sequences [[tok1, tok2, ...], [tok1, ...], ...]
            states: Initial states, auto-initialized if None
            full_output: Whether to return all positions' output (default: only last)
        
        Returns:
            logits: Output logits
                - full_output=False: List[Tensor] - [B], each [vocab_size]
                - full_output=True: List[Tensor] - [B], each [T_i, vocab_size]
            states: Updated states
        """
        assert isinstance(tokens_list, list), "tokens_list must be a list of token sequences"
        
        batch_size = len(tokens_list)
        lengths = [len(tokens) for tokens in tokens_list]
        
        if states is None:
            states = self.init_state(batch_size)
        
        pos = [0] * batch_size
        
        if full_output:
            outputs = [torch.empty((0, self.config.vocab_size), 
                                  dtype=next(self.parameters()).dtype,
                                  device=next(self.parameters()).device) 
                      for _ in range(batch_size)]
        else:
            outputs = [None] * batch_size
        
        while True:
            active = [i for i in range(batch_size) if pos[i] < lengths[i]]
            if not active:
                break
            
            step = min(lengths[i] - pos[i] for i in active)
            batch_tokens = [tokens_list[i][pos[i]:pos[i]+step] for i in active]
            
            batch_ids = torch.tensor(batch_tokens, dtype=torch.long, 
                                    device=next(self.parameters()).device)
            
            batch_states = self._extract_batch_states(states, active)
            batch_logits, batch_new_states = self.forward_with_state(batch_ids, batch_states)
            
            for k, i in enumerate(active):
                if full_output:
                    outputs[i] = torch.cat([outputs[i], batch_logits[k]], dim=0)
                else:
                    outputs[i] = batch_logits[k, -1, :]
                
                self._update_batch_state(states, i, batch_new_states, k)
                pos[i] += step
        
        return outputs, states
    
    def _extract_batch_states(self, states, indices):
        """Extract batch states for given indices."""
        batch_states = []
        for layer_state in states:
            batch_layer_state = {}
            for key, value in layer_state.items():
                if isinstance(value, torch.Tensor):
                    batch_layer_state[key] = value[indices]
                else:
                    batch_layer_state[key] = value
            batch_states.append(batch_layer_state)
        return batch_states
    
    def _update_batch_state(self, states, target_idx, batch_states, source_idx):
        """Update states[target_idx] with batch_states[source_idx]."""
        for layer_idx in range(len(states)):
            for key, value in batch_states[layer_idx].items():
                if isinstance(value, torch.Tensor):
                    states[layer_idx][key][target_idx] = value[source_idx]
    
    def load_state_dict(self, state_dict, strict=True, assign: bool = False):
        """Load weights in any of the ways RWKV-7 files store them: a flat ``r_k``, ``v`` parameters of the first layer (no
        model uses them), an embedding that is normalized already (there is no ``blocks.0.ln0`` then, and the model keeps
        none: ``state_dict()`` gives what was loaded).

        strict: as for any module, tensors that are missing or not the model's are an error that names them. With
        strict=False the caller has to look at the names returned: what is missing keeps the value it has."""
        # A shallow copy is enough: entries are only replaced or dropped, never modified in place
        # (a deep copy doubled peak host memory while loading).
        new_state_dict = cast(dict[str, Any], dict(state_dict))

        emb_key = 'emb.weight'
        ln0_weight_key = 'blocks.0.ln0.weight'
        ln0_bias_key = 'blocks.0.ln0.bias'

        source_has_ln0 = ln0_weight_key in state_dict or ln0_bias_key in state_dict
        # Whether the dict says how the embedding is stored: a whole checkpoint does. A partial one does not (a layer, an
        # adapter's saved modules, a new embedding by itself), and must not switch the first LayerNorm on or off.
        whole = emb_key in state_dict and 'blocks.0.ln1.weight' in state_dict and len(self.blocks) > 0

        # Handle r_k flatten to match module parameters
        for key in list(new_state_dict.keys()):
            if key.endswith('att.r_k'):
                tensor = new_state_dict[key]
                if tensor.ndim == 1:
                    H = self.config.dim_att // self.config.head_size_a
                    N = self.config.head_size_a
                    new_state_dict[key] = tensor.view(H, N)

        # Layer 0 v params are ignored in official implementation
        drop_layer0_v_params = False
        if len(self.blocks) > 0:
            first_block = cast(RWKV7Block, self.blocks[0])
            drop_layer0_v_params = not hasattr(first_block.att, 'v1')

        for suffix in ('0', '1', '2'):
            v_key = f'blocks.0.att.v{suffix}'
            if v_key in new_state_dict and drop_layer0_v_params:
                # Official implementation ignores layer-0 v params (v_first = v there)
                new_state_dict.pop(v_key, None)

        if whole:
            # A model whose embedding is normalized already has no first LayerNorm, among its modules as in its file: what
            # it saves is then read back as the same model. (It kept the LayerNorm it does not use, saved its tensors, and
            # was read back as a model whose embedding is still to be normalized.)
            first = cast(RWKV7Block, self.blocks[0])
            if not source_has_ln0:
                first.ln0 = nn.Identity()
            elif not isinstance(first.ln0, nn.LayerNorm):
                first.ln0 = nn.LayerNorm(self.config.n_embd, device=self.emb.weight.device, dtype=self.emb.weight.dtype)
            self._emb_preprocessed = first.skip_ln0 = not source_has_ln0

        return super().load_state_dict(new_state_dict, strict=strict, assign=assign)
