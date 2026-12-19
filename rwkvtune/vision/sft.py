"""Build the low-compute vision recipe for the normal SFT trainer."""

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from rwkvtune.data.tokenizers.auto_tokenizer import RWKVTokenizer
from rwkvtune.models.auto_model import AutoModel
from rwkvtune.models.multimodal import MultimodalRWKV7Model
from rwkvtune.peft import LoraConfig, get_peft_model
from rwkvtune.vision.adapter import apply_vision_adapter, read_vision_adapter
from rwkvtune.vision.encoders import VisionEncoderRegistry
from rwkvtune.vision.processing import VisionProcessor, official_short_answer_prefix, validate_counterpart_rows
from rwkvtune.vision.projector import LinearProjector, VisionProjector


class _ParkedTower(torch.nn.Module):
    """Parameterless stand-in for the frozen tower while a recipe trains on cached tower features."""

    def __init__(self, tower):
        super().__init__()
        self.embed_dim = tower.embed_dim
        self.spatial_merge_size = getattr(tower, "spatial_merge_size", None)

    def forward(self, *args, **kwargs):
        raise RuntimeError("The frozen vision tower is kept off the accelerator while training on cached "
                           "features; training batches must carry image_feats, not pixels")


@contextmanager
def parked_tower(model):
    """Take the frozen tower out of the module tree for the duration of a fit on cached features.

    The trainer then neither moves its weights to the accelerator nor hands them to DDP or DeepSpeed; the
    collate still reads its feature width and merge size from the stand-in. The same tower object is put back
    afterwards, weights untouched and where it was (``build_vision_sft`` leaves it on the host)."""
    tower = model.vision_encoder
    model.vision_encoder = _ParkedTower(tower)
    try:
        yield model
    finally:
        model.vision_encoder = tower


def vision_rows(data):
    from datasets import Dataset

    if isinstance(data, (str, Path)):
        return Dataset.from_parquet(str(data))
    return data


def anchor_targets(embedding, tokenizer, rows, use_idf=False, frequency_rows=None):
    frequency_rows = rows if frequency_rows is None else frequency_rows
    labels = {row["answer"] for row in rows} | {row["answer"] for row in frequency_rows}
    tokens = {label: tokenizer.encode(label) for label in sorted(labels)}
    if not use_idf:
        anchors = {label: embedding[ids].float().mean(0) for label, ids in tokens.items()}
        return torch.stack([anchors[row["answer"]] for row in rows])
    frequency = Counter(token for row in frequency_rows for token in set(tokens[row["answer"]]))
    anchors = {}
    for label, ids in tokens.items():
        vectors = embedding[ids].float()
        weights = vectors.new_tensor([
            1 + math.log((len(frequency_rows) + 1) / (frequency[token] + 1)) for token in ids
        ])
        anchors[label] = (vectors * weights[:, None]).sum(0) / weights.sum()
    targets = torch.stack([anchors[row["answer"]] for row in rows])
    return F.normalize(targets, dim=1) * (math.sqrt(targets.shape[1]) * targets.square().mean().sqrt())


def align_projector(model, processor, rows, steps, lr, ridge, use_idf):
    """Align a fresh linear projector to frozen RWKV word embeddings."""
    rows = list(rows)
    if not rows or any(len(row.get("images") or ()) != 1 or not str(row.get("answer") or "").strip() for row in rows):
        raise ValueError("Word alignment needs nonempty labels and one image per example")
    projector = model.projector.to(next(processor.encoder.parameters()).device)
    processor.encoder.eval()
    with torch.no_grad():
        targets = anchor_targets(model.rwkv.emb.weight.detach(), processor.tokenizer, rows, use_idf)
        targets = targets.to(projector.fc.weight.device)
        inputs = torch.stack([processor.image_features(row["images"])[0].float().mean(0) for row in rows])
        inputs = inputs.to(projector.fc.weight.device)
        rms = targets.square().mean().sqrt().clamp_min(1e-8)
        normalized = targets / rms
    projector.requires_grad_(False)
    projector.fc.requires_grad_(True)
    optimizer = torch.optim.AdamW(projector.fc.parameters(), lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        penalty = projector.fc.weight.square().mean() * projector.fc.in_features
        loss = F.mse_loss(projector(inputs), normalized) + ridge * penalty
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite word alignment loss")
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        projector.fc.weight.mul_(rms)
        projector.fc.bias.mul_(rms)
    return len(rows)


def build_vision_sft(base, tower, rows, args, *, tokenizer=None, encoder_name="qwen3_5",
                     pixel_tokens=64, pool_grid=1, image_placement="before-question",
                     projector_kind=None, init_adapter=None, lora_rank=None, lora_alpha=None,
                     freeze_projector=False, freeze_lora=False, anchor_dataset=None, anchor_steps=300,
                     anchor_lr=0.001, anchor_ridge=0.1, idf_anchors=False, counterpart_weight=0.0,
                     projector_lr_scale=1.0, lora_lr_scale=0.2, counterpart_mode="token", mps_chunked_wkv=False,
                     reference_margin_weight=0.0, official_short_answer=None, feature_cache_file=None,
                     feature_cache_dtype="float32", clear_image_cache_after_arrow_batch=False, feature_cache_sha256=None):
    from transformers import AutoProcessor

    if args.train_type != "normal" or args.strategy == "deepspeed_stage_3":
        raise ValueError("Vision SFT requires normal training with unpartitioned adapter parameters")
    if mps_chunked_wkv and args.accelerator != "mps":
        raise ValueError("Chunked WKV is available for MPS vision training")
    if pixel_tokens < 1 or (pool_grid is not None and pool_grid < 1) or args.ctx_len < 16:
        raise ValueError("Vision budgets must be positive and context must fit at least 16 tokens")
    if image_placement not in ("before-question", "after-question"):
        raise ValueError("Unknown vision image placement")
    if init_adapter and anchor_dataset is not None:
        raise ValueError("Choose word alignment or an existing adapter as the initialization")
    if not math.isfinite(counterpart_weight) or counterpart_weight < 0:
        raise ValueError("Counterpart weight must be finite and nonnegative")
    if not math.isfinite(reference_margin_weight) or reference_margin_weight < 0:
        raise ValueError("Reference margin weight must be finite and nonnegative")
    if counterpart_mode not in ("token", "per_image_token", "completion"):
        raise ValueError("Counterpart mode must be token, per_image_token, or completion")
    if counterpart_mode == "completion" and not counterpart_weight:
        raise ValueError("Completion counterpart mode needs a positive weight")
    if not math.isfinite(projector_lr_scale) or projector_lr_scale <= 0:
        raise ValueError("Projector learning rate scale must be finite and positive")
    if not math.isfinite(lora_lr_scale) or lora_lr_scale <= 0:
        raise ValueError("LoRA learning rate scale must be finite and positive")
    if counterpart_weight and (args.dataloader_shuffle or args.micro_bsz < 2 or args.devices != 1):
        raise ValueError("Counterpart loss needs one device and pre-grouped local batches with shuffle disabled")

    weights, previous = read_vision_adapter(init_adapter) if init_adapter else ({}, {})
    if official_short_answer is None:
        official_short_answer = previous.get("official_short_answer", False)
    if not isinstance(official_short_answer, bool):
        raise ValueError("official_short_answer must be a boolean")
    prior_kind = "linear" if "projector.fc.weight" in weights else "mlp"
    kind = projector_kind or (prior_kind if weights else "linear")
    if kind not in ("linear", "mlp") or (weights and kind != prior_kind):
        raise ValueError("The projector kind must be linear or mlp and match the adapter")
    ranks = {value.shape[0] for name, value in weights.items() if name.endswith(".lora_A")}
    if len(ranks) > 1:
        raise ValueError("The vision adapter must have a single LoRA rank")
    rank = next(iter(ranks), 0) if lora_rank is None else lora_rank
    alpha = previous.get("lora_alpha", 32) if lora_alpha is None else lora_alpha
    if rank < 0 or alpha <= 0 or (ranks and ranks != {rank}):
        raise ValueError("Invalid LoRA configuration or rank different from the adapter")
    if freeze_projector and not (rank and (init_adapter or anchor_dataset is not None)):
        raise ValueError("A frozen projector requires initialization and positive LoRA rank")
    if freeze_lora and (not ranks or freeze_projector):
        raise ValueError("Freezing LoRA requires an initialized LoRA adapter and a trainable projector")
    if anchor_dataset is not None and (kind != "linear" or anchor_steps < 1 or anchor_lr <= 0 or anchor_ridge < 0):
        raise ValueError("Word alignment requires a linear projector and valid learning settings")

    base = Path(base)
    tower = Path(tower)
    if official_short_answer:
        official_short_answer_prefix(base)
    if tokenizer is None:
        directory = base.parent if base.is_file() else base
        if any((directory / name).is_file() for name in ("vocab.txt", "rwkv_vocab_v20230424.txt")):
            tokenizer = RWKVTokenizer.from_pretrained(str(directory))
        else:
            vocab = Path(__file__).resolve().parents[1] / "data" / "tokenizers" / "vocab" / "rwkv_vocab_v20230424.txt"
            tokenizer = RWKVTokenizer(str(vocab))
    rows = vision_rows(rows)
    counterpart_group_sizes = []
    if counterpart_weight:
        rows = list(rows)
        counterpart_group_sizes = validate_counterpart_rows(rows, tokenizer, args.micro_bsz, pool_grid=pool_grid,
                                                          official_short_answer=official_short_answer)
    rwkv = AutoModel.from_pretrained(str(base), dtype=torch.float32, strict=True)
    if mps_chunked_wkv:
        for block in rwkv.blocks:
            block.att.mps_chunked_wkv = True
    if args.accelerator == "npu":
        from rwkvtune.training.ascend import ascend_device

        device = ascend_device()
    else:
        device = {"gpu": "cuda", "cpu": "cpu", "mps": "mps"}[args.accelerator]
    encoder = VisionEncoderRegistry.build(encoder_name, tower_dir=str(tower), freeze=True).eval().to(device)
    projector_type = LinearProjector if kind == "linear" else VisionProjector
    model = MultimodalRWKV7Model(rwkv, encoder, projector_type(encoder.embed_dim, rwkv.config.n_embd),
                                 rwkv.config.vocab_size)
    area = (encoder.tower.config.patch_size * encoder.spatial_merge_size) ** 2
    image_processor = AutoProcessor.from_pretrained(str(tower), min_pixels=area, max_pixels=area * pixel_tokens,
                                                    local_files_only=True)
    processor = VisionProcessor(encoder, image_processor, tokenizer, model.image_token_id, pool_grid, image_placement,
                                official_short_answer=official_short_answer)
    aligned = 0
    if anchor_dataset is not None:
        aligned = align_projector(model, processor, vision_rows(anchor_dataset), anchor_steps, anchor_lr,
                                  anchor_ridge, idf_anchors)
    dataset = processor.prepare(rows, args.ctx_len, allow_text_only=bool(rank and not freeze_lora),
                                include_counterparts=bool(counterpart_weight), counterpart_mode=counterpart_mode,
                                include_reference_margins=bool(reference_margin_weight), feature_cache_file=feature_cache_file,
                                feature_cache_dtype=feature_cache_dtype,
                                clear_image_cache_after_arrow_batch=clear_image_cache_after_arrow_batch,
                                feature_cache_sha256=feature_cache_sha256)
    reference_recipe = {}
    pooling_recipe = {}
    if processor.has_pool_overrides:
        grids = processor.example_grids
        pooling_recipe = {
            "training_pool_grid_counts": dict(Counter(str(grid) for grid in grids)),
            "training_pool_grid_sha256": hashlib.sha256(json.dumps(grids).encode()).hexdigest(),
        }
    if reference_margin_weight:
        references = list(zip(dataset["reference_margin"], dataset["reference_alternative"], strict=True))
        count = sum(value is not None for value, _ in references)
        if not count:
            raise ValueError("Reference margin loss needs at least one reference example")
        reference_recipe = {"reference_margin_weight": reference_margin_weight, "reference_margin_examples": count,
                            "reference_margin_sha256": hashlib.sha256(json.dumps(references).encode()).hexdigest()}
    model.cpu().requires_grad_(False)
    if rank:
        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, modules_to_save=[]))
    if weights:
        apply_vision_adapter(model, weights)
    if freeze_lora:
        for name, parameter in model.named_parameters():
            if ".lora_" in name:
                parameter.requires_grad_(False)
    model.projector.requires_grad_(not freeze_projector)
    model.vision_recipe = {
        "base": str(base.resolve()), "tower": str(tower.resolve()), "encoder_name": encoder_name,
        "vision_feature_width": encoder.embed_dim, "pixels_per_token": area, "pixel_tokens": pixel_tokens,
        "exact_pixel_budget": True, "pool_images": pool_grid == 1, "pool_grid": pool_grid,
        "numbered_images": True, "image_placement": image_placement, "projector_kind": kind,
        "lora_rank": rank, "lora_alpha": alpha, "freeze_projector": freeze_projector, "freeze_lora": freeze_lora,
        "projector_lr_scale": projector_lr_scale,
        "lora_lr_scale": lora_lr_scale,
        "counterpart_weight": counterpart_weight, "counterpart_group_sizes": counterpart_group_sizes,
        "counterpart_mode": counterpart_mode,
        "mps_chunked_wkv": mps_chunked_wkv,
        "init_adapter": str(Path(init_adapter).resolve()) if init_adapter else None,
        "anchor_examples": aligned, "anchor_steps": anchor_steps if aligned else 0,
        "anchor_lr": anchor_lr if aligned else None, "anchor_ridge": anchor_ridge if aligned else None,
        "idf_anchors": idf_anchors, "seed": args.seed, "train_examples": len(dataset),
        # From the processor's own record: the Arrow paths have emptied its caches by now.
        "unique_images": len(processor.image_keys),
        "uses_image_regions": processor.uses_regions,
        **reference_recipe,
        **pooling_recipe,
    }
    if official_short_answer:
        model.vision_recipe["official_short_answer"] = True
    return model, tokenizer, dataset
