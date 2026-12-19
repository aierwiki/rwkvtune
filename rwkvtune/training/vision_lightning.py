# -*- coding: utf-8 -*-
"""多模态（视觉）Lightning 模块: 继承 RWKV7LightningModule, 注入 pixel 字段。

batch 契约: {"input_ids", "labels", "pixel_values" [Σt,3,H,W], "grid_thw" [Σn_img,3]}
模型契约: MultimodalRWKV7Model(input_ids, pixel_values, grid_thw) -> logits
"""
import torch
from torch.nn import functional as F

from rwkvtune.training.lightning_module import RWKV7LightningModule
from rwkvtune.vision.adapter import is_vision_adapter_parameter, save_vision_adapter


def counterpart_loss(logits, labels, mask, pair_rows, offsets=None, *, per_image=False):
    """Require the relative token score to move with the paired evidence."""
    counts = mask.sum(dim=1)
    first_positions = counts.cumsum(0) - counts
    pair_positions = first_positions[pair_rows]
    if offsets is not None:
        pair_positions = pair_positions + offsets[:, None]
    a, b = pair_positions.unbind(dim=1)
    flat_labels = labels[mask]
    gold_a, gold_b = flat_labels[a], flat_labels[b]
    margin_a = logits[a, gold_a] - logits[a, gold_b]
    margin_b = logits[b, gold_b] - logits[b, gold_a]
    if per_image:
        return F.softplus(1.0 - torch.stack((margin_a, margin_b))).mean()
    return F.softplus(2.0 - (margin_a + margin_b)).mean()


def completion_counterpart_loss(token_nll, mask, crossed_rows):
    """Require each correct completion to beat the alternatives on both axes."""
    lengths = mask.sum(dim=1)
    ends = lengths.cumsum(0)
    cumulative = F.pad(token_nll.cumsum(0), (1, 0))
    scores = -(cumulative[ends] - cumulative[ends - lengths]) / lengths
    correct = scores[crossed_rows[:, :2]]
    crossed = scores[crossed_rows[:, 2:]]
    margins = torch.cat((correct - crossed, correct - crossed.flip(dims=(1,))), dim=1)
    return F.softplus(0.2 - margins).mean()


def reference_answer_margins(logits, labels, mask, rows, alternatives):
    counts = mask.sum(dim=1)
    positions = (counts.cumsum(0) - counts)[rows]
    gold = labels[mask][positions]
    return logits[positions, gold] - logits[positions, alternatives]


class RWKV7VisionLightningModule(RWKV7LightningModule):
    """RWKV7 多模态训练模块（复用基类的优化器分组/恢复/L2Wrap, 只改前向）。"""

    def __init__(self, config, model):
        super().__init__(config, model)
        self.vision_recipe = getattr(model, "vision_recipe", None)
        if self.vision_recipe is not None:
            self.strict_loading = False
            if getattr(config, "npu_host_loss_mean", False):
                if (self.vision_recipe.get("counterpart_weight") or self.vision_recipe.get("reference_margin_weight")
                        or self.vision_recipe.get("counterpart_mode") == "completion"):
                    raise ValueError("npu_host_loss_mean requires unweighted vision cross-entropy")
                from rwkvtune.training.ascend import AscendVisionCrossEntropy

                self.criterion = AscendVisionCrossEntropy()

    def _forward_batch(self, batch, logit_mask=None) -> torch.Tensor:
        return self.model(
            batch["input_ids"],
            pixel_values=batch.get("pixel_values"),
            grid_thw=batch.get("grid_thw"),
            image_feats=batch.get("image_feats"),
            logit_mask=logit_mask,
            image_token_count=batch.get("image_token_count"),
        )

    _NONFINITE_LOSS = "Non-finite vision SFT loss"

    def _compute_loss(self, batch):
        if self.vision_recipe is None:
            return super()._compute_loss(batch)
        labels = batch["labels"]
        mask = labels != -100
        logits = self._forward_batch(batch, logit_mask=mask).float()
        loss = self._vision_loss(logits, labels, mask, batch)
        trainer = self._trainer
        if (self.training and torch.is_grad_enabled() and self.automatic_optimization
                and trainer is not None and trainer.training):
            # Checked with the gradients right before the optimizer step (one host sync per step, see
            # configure_gradient_clipping) instead of a sync before backward; the step never applies.
            finite = torch.isfinite(loss.detach())
            self._loss_finite = finite if self._loss_finite is None else self._loss_finite & finite
        elif not torch.isfinite(loss):
            raise RuntimeError(self._NONFINITE_LOSS)
        return loss

    _loss_finite = None

    def on_train_start(self):
        self._loss_finite = None   # nothing carried over from an interrupted fit
        self._progress_loss = None

    def _pre_step_checks(self):
        flag, self._loss_finite = self._loss_finite, None
        return super()._pre_step_checks() + ([] if flag is None else [(flag, self._NONFINITE_LOSS)])

    def _vision_loss(self, logits, labels, mask, batch):
        weight = self.vision_recipe.get("counterpart_weight", 0)
        mode = self.vision_recipe.get("counterpart_mode")
        if mode == "completion" and batch["completion_pairs"].numel():
            token_nll = F.cross_entropy(logits, labels[mask], reduction="none")
            positive = mask[:batch["sft_rows"]].reshape(-1).sum()
            positions = torch.arange(token_nll.numel(), device=logits.device)
            positive_loss = token_nll.masked_fill(positions >= positive, 0).sum() / positive
            loss = positive_loss + weight * completion_counterpart_loss(token_nll, mask, batch["completion_pairs"])
        else:
            loss = self.criterion(logits, labels[mask])
            if weight and "counterparts" in batch and batch["counterparts"].numel():
                loss = loss + weight * counterpart_loss(
                    logits, labels, mask, batch["counterparts"], batch["counterpart_offsets"],
                    per_image=mode == "per_image_token",
                )
        reference_weight = self.vision_recipe.get("reference_margin_weight", 0)
        if reference_weight and batch["reference_rows"].numel():
            margins = reference_answer_margins(logits, labels, mask, batch["reference_rows"], batch["reference_alternatives"])
            loss = loss + reference_weight * F.smooth_l1_loss(margins, batch["reference_targets"])
        return loss

    def configure_optimizers(self):
        if self.vision_recipe is None:
            return super().configure_optimizers()
        groups = []
        projector = [p for p in self.model.projector.parameters() if p.requires_grad]
        lora = [p for name, p in self.model.named_parameters() if p.requires_grad and ".lora_" in name]
        if projector:
            scale = self.vision_recipe.get("projector_lr_scale", 1.0)
            groups.append({"params": projector, "my_lr_scale": scale, "lr": self.config.lr_init * scale})
        if lora:
            scale = self.vision_recipe.get("lora_lr_scale", 0.2)
            groups.append({"params": lora, "my_lr_scale": scale, "lr": self.config.lr_init * scale})
        return torch.optim.AdamW(groups, lr=self.config.lr_init, weight_decay=self.config.weight_decay,
                                 betas=(self.config.beta1, self.config.beta2), eps=self.config.adam_eps)

    def save_adapter(self, output_dir):
        return save_vision_adapter(self.model, output_dir, {
            **self.vision_recipe, "steps": self.global_step, "lr": self.config.lr_init,
            "ctx_len": self.config.ctx_len, "micro_bsz": self.config.micro_bsz,
            "lr_final": self.config.lr_final, "warmup_steps": self.config.warmup_steps,
            "weight_decay": self.config.weight_decay, "precision": self.config.precision,
        })

    def on_save_checkpoint(self, checkpoint):
        if self.vision_recipe is None:
            return super().on_save_checkpoint(checkpoint)
        checkpoint["state_dict"] = {name: value for name, value in checkpoint["state_dict"].items()
                                    if is_vision_adapter_parameter(name[len("model."):])}
        checkpoint["vision_recipe"] = self.vision_recipe
        if getattr(self.config, "npu_host_loss_mean", False):
            checkpoint["npu_host_loss_mean"] = True
        checkpoint.pop("hyper_parameters", None)

    def on_load_checkpoint(self, checkpoint):
        if self.vision_recipe is None:
            return
        if checkpoint.get("npu_host_loss_mean", False) != getattr(self.config, "npu_host_loss_mean", False):
            raise ValueError("Vision trainer state uses a different Ascend loss reduction")
        recipe = checkpoint.get("vision_recipe", {})
        required = ("base", "tower", "pool_grid", "pixel_tokens", "image_placement", "projector_kind",
                    "lora_rank", "lora_alpha", "freeze_projector")
        if any(recipe.get(key) != self.vision_recipe[key] for key in required):
            raise ValueError("Vision trainer state does not match the current recipe")
        if recipe.get("official_short_answer", False) != self.vision_recipe.get("official_short_answer", False):
            raise ValueError("Vision trainer state uses a different short-answer mode")
        if recipe.get("freeze_lora", False) != self.vision_recipe.get("freeze_lora", False):
            raise ValueError("Vision trainer state uses a different LoRA freeze setting")
        if recipe.get("counterpart_weight", 0) != self.vision_recipe.get("counterpart_weight", 0):
            raise ValueError("Vision trainer state uses a different counterpart loss weight")
        if (recipe.get("reference_margin_weight", 0) != self.vision_recipe.get("reference_margin_weight", 0)
                or recipe.get("reference_margin_sha256") != self.vision_recipe.get("reference_margin_sha256")):
            raise ValueError("Vision trainer state uses different reference margins")
        if recipe.get("counterpart_mode", "token") != self.vision_recipe.get("counterpart_mode", "token"):
            raise ValueError("Vision trainer state uses a different counterpart mode")
        if recipe.get("uses_image_regions", False) != self.vision_recipe.get("uses_image_regions", False):
            raise ValueError("Vision trainer state uses different image region handling")
        if recipe.get("training_pool_grid_sha256") != self.vision_recipe.get("training_pool_grid_sha256"):
            raise ValueError("Vision trainer state uses a different per-example visual pooling schedule")
        legacy_groups = [2] if self.vision_recipe.get("counterpart_weight") else []
        if recipe.get("counterpart_group_sizes", legacy_groups) != self.vision_recipe.get(
                "counterpart_group_sizes", legacy_groups):
            raise ValueError("Vision trainer state uses different counterpart group sizes")
        if recipe.get("projector_lr_scale", 1.0) != self.vision_recipe.get("projector_lr_scale", 1.0):
            raise ValueError("Vision trainer state uses a different projector learning rate scale")
        if recipe.get("lora_lr_scale", 0.2) != self.vision_recipe.get("lora_lr_scale", 0.2):
            raise ValueError("Vision trainer state uses a different LoRA learning rate scale")
        expected = {f"model.{name}" for name, _ in self.model.named_parameters()
                    if is_vision_adapter_parameter(name)}
        if set(checkpoint["state_dict"]) != expected:
            raise ValueError("Vision trainer state has missing or unexpected adapter weights")

    _progress_loss = None

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # Printed here rather than in training_step: reading the value there synchronised the host with the
        # device before backward was queued; at batch end the logging callback has already synchronised.
        if self._progress_loss is not None:
            loss, self._progress_loss = self._progress_loss, None
            v = float(loss.item()) if torch.is_tensor(loss) else float(loss)
            print(f"[step {batch_idx}] loss={v:.4f} finite={v == v}", flush=True)

    def training_step(self, batch, batch_idx):
        import os
        loss = super().training_step(batch, batch_idx)
        # 步级进度(stdout 块缓冲下无 flush 的进度条整体不可见 —— v50 教训)
        if batch_idx % 10 == 0:
            self._progress_loss = loss.detach() if torch.is_tensor(loss) else loss
        if os.environ.get("RWKV_DEBUG_NAN") == "1":
            v = float(loss.item()) if torch.is_tensor(loss) else float(loss)
            print(f"[nan-debug] step {batch_idx} loss={v} finite={v == v and abs(v) != float('inf')}",
                  flush=True)
            if v != v:
                # 首个 NaN 步: 权重检查 + 对同一 batch 逐层定位
                bad_params = [n for n, p in self.named_parameters()
                              if p.requires_grad and not torch.isfinite(p).all()]
                print(f"[nan-debug] 非有限参数: {bad_params[:8]}", flush=True)
                with torch.no_grad():
                    logits2 = self._forward_batch(batch)
                    ce2 = torch.nn.functional.cross_entropy(
                        logits2.view(-1, logits2.size(-1)).float(),
                        batch["labels"].view(-1), ignore_index=-100)
                    print(f"[nan-debug] 重算 logits max={logits2.abs().max().item():.1f} "
                          f"CE={ce2.item():.4f} 类数={logits2.shape[-1]} "
                          f"labels 范围=[{batch['labels'].min().item()}, {batch['labels'].max().item()}]",
                          flush=True)
                    core = self.model   # LoRA is applied in place: there is no PEFT wrapper to unwrap
                    x = core.rwkv.emb(batch["input_ids"])
                    print(f"[nan-debug] emb: finite={torch.isfinite(x).all().item()} "
                          f"max|x|={x.abs().max().item():.1f}")
                    img = None
                    if batch.get("pixel_values") is not None:
                        img = core.embed_images(batch["pixel_values"], batch["grid_thw"]).to(x.dtype)
                    elif batch.get("image_feats") is not None:   # cached tower features (the recipe path)
                        feats = batch["image_feats"].to(next(core.projector.parameters()).dtype)
                        img = core.projector(feats).to(x.dtype)
                    if img is not None:
                        print(f"[nan-debug] 投影输出: finite={torch.isfinite(img).all().item()} "
                              f"max={img.abs().max().item():.1f} shape={tuple(img.shape)}")
                        mask = (batch["input_ids"] == core.image_token_id)
                        x = x.masked_scatter(mask.unsqueeze(-1), img)
                    v_first = torch.empty_like(x)
                    for i, block in enumerate(core.rwkv.blocks):
                        x0 = x
                        if block.layer_id == 0 and not block.skip_ln0:   # same rule as RWKV7Block.forward
                            x0 = block.ln0(x0)
                        att_out, v_first = block.att(block.ln1(x0), v_first)
                        x = x0 + att_out
                        fin = torch.isfinite(x).all().item()
                        print(f"[nan-debug] L{i} att: finite={fin} max|x|={x.abs().max().item():.1f}")
                        if not fin:
                            break
                        x = x + block.ffn(block.ln2(x))
                        fin = torch.isfinite(x).all().item()
                        print(f"[nan-debug] L{i} ffn: finite={fin} max|x|={x.abs().max().item():.1f}")
                        if not fin:
                            break
        return loss

    @torch.no_grad()
    def generate_greedy(self, input_ids, pixel_values=None, grid_thw=None,
                        max_new_tokens: int = 16, *, image_feats=None):
        """训练后贪心生成（单样本 input_ids [1, T]）。

        RNN mode: one stateful prefill over the prompt embeddings (visual features injected at the image
        positions, exactly as in the full forward), then one stateful step per new token. Same greedy tokens as
        re-running the whole sequence for every token, in O(T + new) instead of O(T * new)."""
        self.model.eval()
        dev = next(self.model.parameters()).device
        if pixel_values is not None:
            pixel_values = pixel_values.to(dev)
        if grid_thw is not None:
            grid_thw = grid_thw.to(dev)
        if image_feats is not None:
            image_feats = image_feats.to(dev)
        out = []
        if max_new_tokens <= 0:
            return out
        rwkv = self.model.rwkv
        x = self.model.embed_inputs(input_ids.to(dev), pixel_values, grid_thw, image_feats)
        logits, state = rwkv.forward_from_embeddings_with_state(x, logits_to_keep=1)
        while True:
            t = int(logits[0, -1].float().argmax().item())
            out.append(t)
            if len(out) == max_new_tokens:
                return out
            logits, state = rwkv.forward_with_state(torch.tensor([[t]], device=dev), state)
