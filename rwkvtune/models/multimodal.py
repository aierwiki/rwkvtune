# -*- coding: utf-8 -*-
"""多模态 RWKV7 模型: 视觉塔(冻结) + 投影器(可训) + RWKV7(可训/LoRA)。

约定:
- input_ids 中出现 image_token_id 的位置 = 图像占位; 其 embedding 会被
  投影器输出按顺序替换（pixel_values/grid_thw 的图像顺序必须与占位顺序一致）
- 多帧: grid_thw 每行 [t, h_p, w_p]; 像素 [B_total_frames?, ...] 按原生约定打包
  (单图多帧: pixel_values[B=1 图, t帧, 3, H, W], grid 行 [t, h_p, w_p])
"""
import torch
import torch.nn as nn


class MultimodalRWKV7Model(nn.Module):
    def __init__(self, rwkv: nn.Module, vision_encoder: nn.Module,
                 projector: nn.Module, image_token_id: int):
        super().__init__()
        self.rwkv = rwkv
        self.config = rwkv.config
        self.vision_encoder = vision_encoder
        self.projector = projector
        self.image_token_id = image_token_id
        self._expand_embedding_for_image_token()

    def _expand_embedding_for_image_token(self):
        """在词表尾部追加 image_token 行（均值初始化）。"""
        old = self.rwkv.emb
        if self.image_token_id < old.num_embeddings:
            return  # 已存在（如复用罕见 token）
        new_vocab = self.image_token_id + 1
        new_emb = nn.Embedding(new_vocab, old.embedding_dim,
                               device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            mean = old.weight.mean(dim=0, keepdim=True)
            new_emb.weight[: old.num_embeddings] = old.weight
            new_emb.weight[old.num_embeddings:] = mean
        new_emb.weight.requires_grad_(old.weight.requires_grad)
        self.rwkv.emb = new_emb

    def embed_images(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        tower_dtype = next(self.vision_encoder.parameters()).dtype
        projector_dtype = next(self.projector.parameters()).dtype
        feats = self.vision_encoder(pixel_values.to(dtype=tower_dtype), grid_thw)
        return self.projector(feats.to(dtype=projector_dtype))

    def embed_inputs(self, input_ids: torch.Tensor, pixel_values: torch.Tensor = None,
                     grid_thw: torch.Tensor = None, image_feats: torch.Tensor = None,
                     image_token_count: int = None) -> torch.Tensor:
        """image_feats: 预计算的塔特征 [n_merged, embed_dim](塔冻结时可离线缓存,
        跳过塔前向与像素搬运 —— v54 提效路径); 与 pixel_values 二选一。

        image_token_count: number of image placeholders in input_ids when the caller already counted them on
        the host (the training collate does); otherwise they are counted on the device, which costs a host sync."""
        x = self.rwkv.emb(input_ids)                              # [B, T, C]
        if (pixel_values is None) != (grid_thw is None) or (pixel_values is not None and image_feats is not None):
            raise ValueError("Supply pixels and their grid together, or supply cached image features")
        if image_feats is not None:
            # 先对齐投影器参数 dtype(LN/Linear 不能混精度), 再对齐 x 的 dtype
            # (Lightning bf16 = fp32 主权重 + autocast, x 是 fp32; v54 教训)
            img = self.projector(
                image_feats.to(next(self.projector.parameters()).dtype)).to(x.dtype)
        elif pixel_values is not None:
            img = self.embed_images(pixel_values, grid_thw).to(x.dtype)  # 对齐 dtype(塔/投影器可能与 LLM 精度不同)
        else:
            img = None
        mask = input_ids == self.image_token_id
        feature_count = img.shape[0] if img is not None else 0
        token_count = int(mask.sum()) if image_token_count is None else int(image_token_count)
        if token_count != feature_count:
            raise ValueError("Image token count must match the number of projected visual features")
        if img is not None:
            x = x.masked_scatter(mask.unsqueeze(-1), img)
        return x

    def forward(self, input_ids: torch.Tensor, pixel_values: torch.Tensor = None,
                grid_thw: torch.Tensor = None, image_feats: torch.Tensor = None,
                logits_to_keep=None, logit_mask=None, logit_positions=None, image_token_count=None,
                **kw) -> torch.Tensor:
        x = self.embed_inputs(input_ids, pixel_values, grid_thw, image_feats, image_token_count)
        if logit_positions is not None:
            return self.rwkv.forward_from_embeddings(x, logits_to_keep=logits_to_keep, logit_mask=logit_mask,
                                                    logit_positions=logit_positions)
        return self.rwkv.forward_from_embeddings(x, logits_to_keep=logits_to_keep, logit_mask=logit_mask)
