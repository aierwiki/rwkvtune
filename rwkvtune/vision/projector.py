# -*- coding: utf-8 -*-
"""视觉→语言投影器（可训）。

v96 起 ModRWKV VisualAdapter 对齐（参考 lg_train/projector/modules.py）:
  Linear(embed_dim → 4×n_embd) → ReLU → Linear(4×n_embd → n_embd) + 残差 + LayerNorm(n_embd)
单层 Linear 版本容量不足（A-OKVQA 实验 v95: MC 准确率=随机）。
"""
import torch
import torch.nn as nn


class LinearProjector(nn.Module):
    """Normalized linear projection used by the low-compute vision recipe."""

    def __init__(self, embed_dim: int, n_embd: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(x))


class VisionProjector(nn.Module):
    """ModRWKV VisualAdapter 同构投影器。

    forward: x = mlp(x); return x + pre_norm(x)
    （mlp: Linear(embed_dim→hidden) → ReLU → Linear(hidden→n_embd);
      pre_norm: LayerNorm(n_embd) 加在残差之后 —— 与参考实现逐行一致）
    """

    def __init__(self, embed_dim: int, n_embd: int, hidden_dim: int = None):
        super().__init__()
        self.hidden_dim = hidden_dim or n_embd * 4
        self.pre_norm = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, n_embd))
        # 初始化: 末层 std=0.02(参考 ModalityProjector 惯例)
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        return x + self.pre_norm(x)
