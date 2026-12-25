"""Local, self-contained RWKV7 vision checkpoint directories."""

import json
from dataclasses import dataclass
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

MODEL_TYPE = "rwkv7_vision"


@dataclass(frozen=True)
class VisionCheckpoint:
    base: Path
    tower: Path
    adapter: Path
    recipe: dict

    @classmethod
    def from_pretrained(cls, directory, *, config=None):
        directory = Path(directory)
        if config is None:
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") != MODEL_TYPE or config.get("format_version") != 1:
            raise ValueError("Expected a version 1 rwkv7_vision checkpoint")

        def component(name):
            relative = Path(config[name])
            if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Vision component {name!r} must use a path relative to config.json")
            return directory / relative

        base, tower, adapter = (component(name) for name in ("text_model", "vision_tower", "adapter"))
        sidecar = adapter.with_suffix(".json")
        for file in (base / "config.json", tower / "config.json", adapter, sidecar):
            if not file.is_file():
                raise FileNotFoundError(f"Missing vision checkpoint component: {file}")
        recipe = json.loads(sidecar.read_text(encoding="utf-8"))
        if type(recipe.get("pixel_tokens")) is not int or recipe["pixel_tokens"] < 1:
            raise ValueError("A vision checkpoint needs a positive pixel_tokens value")
        pool = recipe.get("pool_grid")
        if pool is not None and (type(pool) is not int or pool < 1):
            raise ValueError("pool_grid must be null or a positive integer")
        if recipe.get("image_placement") not in {"before-question", "after-question"}:
            raise ValueError("Unsupported vision image placement")
        if recipe.get("projector_kind") not in {"linear", "mlp"}:
            raise ValueError("Unsupported vision projector kind")
        rank, alpha = recipe.get("lora_rank"), recipe.get("lora_alpha")
        if type(rank) is not int or rank < 0 or type(alpha) not in (int, float) or not 0 < alpha < float("inf"):
            raise ValueError("Invalid vision LoRA rank or alpha")
        if not isinstance(recipe.get("official_short_answer", False), bool):
            raise ValueError("official_short_answer must be a boolean")
        return cls(base, tower, adapter, recipe)

    def training_options(self):
        recipe = self.recipe
        return {"init_adapter": self.adapter, "encoder_name": recipe.get("encoder_name", "qwen3_5"),
                "pixel_tokens": recipe["pixel_tokens"], "pool_grid": recipe.get("pool_grid"),
                "image_placement": recipe["image_placement"], "projector_kind": recipe["projector_kind"],
                "lora_rank": recipe["lora_rank"], "lora_alpha": recipe["lora_alpha"],
                "freeze_lora": bool(recipe["lora_rank"]),
                "official_short_answer": recipe.get("official_short_answer", False)}

    def load_model(self, *, device="cpu", dtype=None):
        from rwkvtune.models import AutoModel
        from rwkvtune.models.multimodal import MultimodalRWKV7Model
        from rwkvtune.peft import LoraConfig, get_peft_model
        from rwkvtune.vision.adapter import apply_vision_adapter, read_vision_adapter
        from rwkvtune.vision.encoders import VisionEncoderRegistry
        from rwkvtune.vision.projector import LinearProjector, VisionProjector

        model = AutoModel.from_pretrained(str(self.base), dtype=dtype, strict=True, low_cpu_mem_usage=True)
        dtype = next(model.parameters()).dtype
        recipe = self.recipe
        tower = VisionEncoderRegistry.build(recipe.get("encoder_name", "qwen3_5"),
                                            tower_dir=str(self.tower), freeze=True).eval()
        projector_class = LinearProjector if recipe["projector_kind"] == "linear" else VisionProjector
        projector = projector_class(tower.embed_dim, model.config.n_embd).to(dtype=dtype)
        model = MultimodalRWKV7Model(model, tower, projector, model.config.vocab_size)
        rank = recipe["lora_rank"]
        weights, _ = read_vision_adapter(self.adapter)
        actual_ranks = {tensor.shape[0] for name, tensor in weights.items() if name.endswith(".lora_A")}
        if actual_ranks != ({rank} if rank else set()):
            raise ValueError("Vision checkpoint LoRA tensors disagree with adapter.json")
        if rank:
            model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=recipe["lora_alpha"], modules_to_save=[]))
        apply_vision_adapter(model, weights)
        return model.requires_grad_(False).eval().to(device or "cpu")


def vision_checkpoint(directory):
    """Return the vision descriptor for a model directory, or None for a text model."""
    config_path = Path(directory) / "config.json"
    if not config_path.is_file():
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") == MODEL_TYPE:
        return VisionCheckpoint.from_pretrained(directory, config=config)
    return None


def save_vision_checkpoint(model, directory, recipe):
    """Export the frozen components and the current trainable weights together."""
    from rwkvtune.utils.safetensors_io import save_safetensors
    from rwkvtune.vision.adapter import is_vision_adapter_parameter

    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"Vision checkpoint output already exists: {directory}")
    base, tower = Path(recipe["base"]), Path(recipe["tower"])
    base_dir = base if base.is_dir() else base.parent
    index = base_dir / "model.safetensors.index.json"
    if base.is_file():
        text_weights = [base.name]
    elif index.is_file():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        text_weights = sorted(set(mapping.values())) + [index.name]
    else:
        text_weights = [name for name in ("model.safetensors", "model.pth", "pytorch_model.pth")
                        if (base / name).is_file()]
    tower_weights = next((file for file in (tower / "tower" / "tower.safetensors", tower / "tower.safetensors")
                          if file.is_file()), None)
    if not text_weights or tower_weights is None or any(Path(name).name != name for name in text_weights):
        raise ValueError("Full export requires local RWKV weights and the extracted vision tower")

    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".vision-model-", dir=directory.parent) as temporary:
        stage = Path(temporary) / "model"
        text_out, tower_out, adapter_out = (stage / name for name in ("text_model", "vision_tower", "adapter"))
        for out in (text_out, tower_out, adapter_out):
            out.mkdir(parents=True)
        for name in text_weights:
            target = "model.pth" if base.is_file() and base.suffix == ".pth" else name
            if base.is_file() and base.suffix == ".safetensors":
                target = "model.safetensors"
            copy2(base_dir / name, text_out / target)
        copy2(tower_weights, tower_out / "tower.safetensors")
        names = ("config.json", "generation_config.json", "chat_template.jinja", "tokenizer_config.json",
                 "tokenizer.json", "vocab.txt", "rwkv_vocab_v20230424.txt", "vocab.json", "merges.txt",
                 "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
                 "special_tokens_map.json", "added_tokens.json", "configuration_rwkv7.py",
                 "modeling_rwkv7.py", "tokenization_rwkv7.py", "LICENSE", "NOTICE")
        for original, target in ((base_dir, text_out), (tower, tower_out)):
            for name in names:
                if (original / name).is_file():
                    copy2(original / name, target / name)
        if not any((text_out / name).is_file() for name in ("vocab.txt", "rwkv_vocab_v20230424.txt")):
            vocab = Path(__file__).resolve().parents[1] / "data/tokenizers/vocab/rwkv_vocab_v20230424.txt"
            copy2(vocab, text_out / "vocab.txt")
        weights = {name: parameter.detach().cpu().contiguous() for name, parameter in model.named_parameters()
                   if is_vision_adapter_parameter(name)}
        save_safetensors(weights, adapter_out / "adapter.safetensors")
        metadata = {key: value for key, value in recipe.items() if key not in ("base", "tower", "init_adapter")}
        (adapter_out / "adapter.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        config = {"model_type": MODEL_TYPE, "format_version": 1, "text_model": "text_model",
                  "vision_tower": "vision_tower", "adapter": "adapter/adapter.safetensors"}
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        VisionCheckpoint.from_pretrained(stage)
        stage.rename(directory)
    return directory
