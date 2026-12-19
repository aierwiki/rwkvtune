"""Exercise the vision SFT path without pretrained assets."""

import io
import json
from types import SimpleNamespace

from PIL import Image
import pytest
from safetensors.torch import save_file
import torch
from transformers import AutoProcessor

from rwkvtune import AutoModel, SFTConfig, SFTTrainer
from rwkvtune.models.configuration import RWKVConfig
from rwkvtune.models.rwkv7 import model as rwkv7_model
from rwkvtune.training.vision_lightning import completion_counterpart_loss, counterpart_loss, reference_answer_margins
from rwkvtune.vision import VisionEncoderRegistry
from rwkvtune.vision import processing as vision_processing
from rwkvtune.vision.adapter import read_vision_adapter, save_vision_adapter
from rwkvtune.vision.processing import OFFICIAL_SHORT_ANSWER_PREFIX, numbered_prompt_ids


class TinyTokenizer:
    def encode(self, text):
        return [ord(char) % 63 for char in text]


class TinyTower(torch.nn.Module):
    embed_dim = 3
    spatial_merge_size = 2

    def __init__(self):
        super().__init__()
        self.marker = torch.nn.Parameter(torch.ones(()), requires_grad=False)
        self.tower = SimpleNamespace(config=SimpleNamespace(patch_size=16))

    def forward(self, pixels, grid):
        return pixels * self.marker


class TinyProcessor:
    def __call__(self, *, text, images, return_tensors):
        return {"pixel_values": torch.tensor([image.getpixel((0, 0)) for image in images]).float() / 255,
                "image_grid_thw": torch.tensor([[1, 2, 2]] * len(images))}


class GridProcessor:
    def __init__(self):
        self.encoded_images = 0

    def __call__(self, *, text, images, return_tensors):
        self.encoded_images += len(images)
        pixels = [image.getpixel((x, y)) for image in images for y in (0, 1) for x in (0, 1)]
        return {"pixel_values": torch.tensor(pixels).float() / 255,
                "image_grid_thw": torch.tensor([[1, 4, 4]] * len(images))}


def test_evicted_region_grid_keeps_existing_pooled_view(monkeypatch):
    monkeypatch.setattr(vision_processing, "_REGION_GRID_CACHE_SIZE", 1)
    image = Image.new("RGB", (8, 8), "blue")
    image.putpixel((0, 0), (255, 0, 0))
    encoder = TinyTower()
    media = GridProcessor()
    processor = vision_processing.VisionProcessor(encoder, media, TinyTokenizer(), 0)
    original = vision_processing.VisionProcessor._image_bytes(image)
    left = {"bytes": original, "region": [0, 0, 0.5, 0.5]}
    right = {"bytes": original, "region": [0.5, 0, 1, 0.5]}
    other = {"bytes": image_bytes("green"), "region": left["region"]}

    left_features, _ = processor.image_features([left, other])
    assert len(processor.region_cache) == 1
    assert media.encoded_images == 2
    assert torch.equal(processor.image_features([left])[0], left_features)
    assert media.encoded_images == 2
    assert left_features.tolist() == [[1, 0, 0]]
    assert processor.image_features([right])[0].tolist() == [[0, 0, 1]]
    assert media.encoded_images == 3
    assert len(processor.region_cache) == 1


def image_bytes(color):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def vision_fixture(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    metadata = {"model_type": "rwkv7", "num_hidden_layers": 2, "hidden_size": 64,
                "vocab_size": 64, "head_dim": 64, "intermediate_size": 256,
                "decay_low_rank_dim": 8, "gate_low_rank_dim": 16, "v_low_rank_dim": 8}
    (base / "config.json").write_text(json.dumps(metadata))
    model = AutoModel.from_config(RWKVConfig(n_layer=2, n_embd=64, vocab_size=64,
                                               dim_att_lora=8, dim_gate_lora=16, dim_mv_lora=8))
    weights = {f"rwkv7.{key}": tensor.contiguous() for key, tensor in model.state_dict().items()}
    names = list(weights)
    mapping = {}
    for shard, segment in enumerate((names[::2], names[1::2]), 1):
        filename = f"shard-{shard}.safetensors"
        save_file({name: weights[name] for name in segment}, base / filename)
        mapping.update(dict.fromkeys(segment, filename))
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    monkeypatch.setattr(VisionEncoderRegistry, "build", lambda *args, **kwargs: TinyTower())
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *args, **kwargs: TinyProcessor())
    red, blue = image_bytes("red"), image_bytes("blue")
    rows = [{"images": [red, blue], "question": "Color in Image 1?", "answer": "red"},
            {"images": [blue, red], "question": "Color in Image 1?", "answer": "blue"}]
    return base, rows


def make_trainer(tmp_path, fixture, run, max_steps, **options):
    base, rows = fixture
    resume = options.pop("resume_from_checkpoint", None)
    micro_batch = options.pop("micro_batch", 2)
    accelerator = options.pop("accelerator", "cpu")
    config = SFTConfig(accelerator=accelerator, precision="fp32", ctx_len=128, micro_bsz=micro_batch,
                       epoch_count=3, max_steps=max_steps, dataloader_shuffle=False,
                       lr_init=1e-3, lr_final=1e-3, warmup_steps=0, grad_cp=0,
                       proj_dir=str(tmp_path / run), resume_from_checkpoint=resume)
    return SFTTrainer.for_vision(base, tmp_path / "tower", rows, config, tokenizer=TinyTokenizer(), **options)


def test_complete_vision_export_and_reload(tmp_path, vision_fixture):
    tower = tmp_path / "tower"
    tower.mkdir()
    (tower / "config.json").write_text("{}")
    save_file(TinyTower().state_dict(), tower / "tower.safetensors")
    trainer = make_trainer(tmp_path, vision_fixture, "original", 1, lora_rank=2, pool_grid=None)
    exported = trainer.save_model(tmp_path / "export", complete_vision=True)
    weights, recipe = read_vision_adapter(exported / "adapter")
    assert len(weights) > 4 and recipe["lora_rank"] == 2
    assert recipe["pool_grid"] is None and "base" not in recipe
    assert (exported / "text_model/model.safetensors.index.json").is_file()
    assert (exported / "vision_tower/tower.safetensors").is_file()
    reloaded = AutoModel.from_pretrained(exported)
    assert reloaded.training is False
    for key, tensor in trainer.lightning_module.model.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[key], tensor)

    config = SFTConfig(accelerator="cpu", precision="fp32", ctx_len=128, micro_bsz=2,
                       max_steps=1, grad_cp=0, proj_dir=str(tmp_path / "resume"))
    resumed = SFTTrainer.for_vision(exported, train_dataset=vision_fixture[1], args=config,
                                    tokenizer=TinyTokenizer())
    assert resumed.vision_recipe["pool_grid"] is None and resumed.vision_recipe["freeze_lora"]
    for key, tensor in weights.items():
        torch.testing.assert_close(resumed.lightning_module.model.state_dict()[key], tensor)


def test_chunked_wkv_requires_mps(tmp_path, vision_fixture):
    with pytest.raises(ValueError, match="MPS vision training"):
        make_trainer(tmp_path, vision_fixture, "wrong-device", 1, mps_chunked_wkv=True)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS training path")
def test_chunked_wkv_dispatch_and_portable_reload(tmp_path, vision_fixture, monkeypatch):
    calls = []
    chunked = rwkv7_model.rwkv7_wkv_chunked

    def count_dispatch(*args):
        calls.append(args[0].device.type)
        return chunked(*args)

    monkeypatch.setattr(rwkv7_model, "rwkv7_wkv_chunked", count_dispatch)
    trainer = make_trainer(tmp_path, vision_fixture, "mps-chunked", 1, accelerator="mps", mps_chunked_wkv=True)
    trainer.train()
    adapter = trainer.save_model()
    assert calls == ["mps", "mps"]
    _, recipe = read_vision_adapter(adapter)
    assert recipe["mps_chunked_wkv"] and recipe["steps"] == 1
    reloaded = make_trainer(tmp_path, vision_fixture, "cpu-reload", 1, init_adapter=adapter)
    assert not reloaded.model.vision_recipe["mps_chunked_wkv"]
    batch = reloaded._collate_fn([reloaded.dataset[0], reloaded.dataset[1]])
    with torch.inference_mode():
        ids, features = batch["input_ids"], batch["image_feats"]
        portable = reloaded.model(ids, image_feats=features)
        source = trainer.model.eval().cpu()(ids, image_feats=features)
    torch.testing.assert_close(portable, source)


def test_cached_vision_batches_and_adapter_export(tmp_path, vision_fixture):
    _, rows = vision_fixture
    anchors = [dict(row, images=row["images"][:1]) for row in rows]
    trainer = make_trainer(tmp_path, vision_fixture, "align", 2, anchor_dataset=anchors, anchor_steps=3)
    batch = trainer._collate_fn([trainer.dataset[0], trainer.dataset[1]])
    assert batch["image_feats"].tolist() == [[1, 0, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0]]
    prompt = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        expected = trainer.model.rwkv(prompt).clone()
        torch.testing.assert_close(trainer.model(prompt), expected, rtol=0, atol=0)
    trainer.train()
    artifact = trainer.save_model()
    weights, metadata = read_vision_adapter(artifact)
    assert len(weights) == 4
    assert metadata["anchor_examples"] == metadata["unique_images"] == 2
    assert metadata["steps"] == 2
    with torch.no_grad():
        torch.testing.assert_close(trainer.model(prompt), expected, rtol=0, atol=0)
    reloaded = make_trainer(tmp_path, vision_fixture, "reload", 1, init_adapter=artifact)
    with torch.no_grad():
        ids, feats = batch["input_ids"], batch["image_feats"]
        torch.testing.assert_close(reloaded.model(ids, image_feats=feats), trainer.model(ids, image_feats=feats))
    with pytest.raises(ValueError, match="shape"):
        reloaded._collate_fn([dict(reloaded.dataset[0], image_feats=[[0, 0, 0]])])


@pytest.mark.parametrize("storage_dtype", ["float32", "float16"])
def test_memory_mapped_features_preserve_native_counterparts(tmp_path, vision_fixture, storage_dtype):
    base, rows = vision_fixture
    rows = [dict(row, counterpart_id="color") for row in rows]
    options = {"pool_grid": None, "counterpart_mode": "completion", "counterpart_weight": 1.0}
    regular = make_trainer(tmp_path, (base, rows), "regular", 1, **options)
    cache = tmp_path / "vision.arrow"
    mapped = make_trainer(tmp_path, (base, rows), "mapped", 1, feature_cache_file=cache, feature_cache_dtype=storage_dtype, **options)
    assert mapped.dataset.cache_files == [{"filename": str(cache)}]
    assert mapped.dataset.to_list() == regular.dataset.to_list()
    assert cache.is_file()
    assert mapped.dataset.features["image_feats"].feature.feature.dtype == storage_dtype
    batch = mapped._collate_fn(mapped.dataset.to_list())
    expected = regular._collate_fn(regular.dataset.to_list())
    torch.testing.assert_close(batch["image_feats"], expected["image_feats"], rtol=0, atol=0)
    assert mapped.dataset[0]["counterpart_example"] is not None


def test_vision_feature_cache_removes_partial_output(tmp_path):
    processor = vision_processing.VisionProcessor(TinyTower(), TinyProcessor(), TinyTokenizer(), 0)
    sample = {"images": [image_bytes("red")], "question": "Color?", "answer": "red"}
    rows = [sample] * 32 + [dict(sample, question=None)]
    output = tmp_path / "incomplete.arrow"
    with pytest.raises(ValueError, match="requires a question"):
        processor.prepare(rows, 128, feature_cache_file=output)
    assert not output.exists()


def test_arrow_cache_can_release_images_between_written_batches(tmp_path, monkeypatch):
    encode = vision_processing.encode_image_grids
    pictures = [image_bytes("red"), image_bytes("blue")]
    rows = [{"images": [pictures[index % 2]], "question": "Color?", "answer": "red"} for index in range(66)]
    expected = vision_processing.VisionProcessor(TinyTower(), TinyProcessor(), TinyTokenizer(), 0).prepare(rows, 128)
    calls = []

    def track_encoder(*args, **kwargs):
        calls.append(len(processor.cache))
        return encode(*args, **kwargs)

    processor = vision_processing.VisionProcessor(TinyTower(), TinyProcessor(), TinyTokenizer(), 0)
    monkeypatch.setattr(vision_processing, "encode_image_grids", track_encoder)
    fitted = processor.prepare(rows, 128, feature_cache_file=tmp_path / "bounded.arrow",
                               feature_cache_dtype="float16", clear_image_cache_after_arrow_batch=True)
    assert calls == [0, 1, 0, 1, 0, 1]
    assert fitted.to_list() == expected.to_list()
    assert not (processor.cache or processor.region_cache or processor.region_features)


@pytest.mark.parametrize("storage_dtype", ["float32", "float16"])
def test_arrow_tensor_writer_preserves_nullable_rows_and_exact_feature_values(tmp_path, storage_dtype):
    import pyarrow as pa

    processor = vision_processing.VisionProcessor(TinyTower(), TinyProcessor(), TinyTokenizer(), 0)
    values = torch.tensor([[0.125, -0.75, 0.0123], [0.0034, -0.0045, 1.625]], dtype=torch.float16)
    tensors = [None] * 32 + [values, None, values[:1]]
    rows = [{"input_ids": [index, 42], "labels": [-100, 42], "image_feats": tensor,
             "reference_margin": None, "reference_alternative": None} for index, tensor in enumerate(tensors)]
    path = tmp_path / "tensor.arrow"
    mapped = processor._write_feature_dataset(iter(rows), path, False, "token", True, storage_dtype)
    expected = [row | {"image_feats": tensor.tolist() if tensor is not None else None}
                for row, tensor in zip(rows, tensors)]
    assert mapped.to_list() == expected
    with path.open("rb") as stream, pa.ipc.open_stream(stream) as reader:
        schema = reader.schema
        assert [len(batch) for batch in reader] == [32, 3]
    original = pa.BufferOutputStream()
    with pa.ipc.new_stream(original, schema) as writer:
        writer.write_table(pa.Table.from_pylist(expected[:32], schema=schema))
        writer.write_table(pa.Table.from_pylist(expected[32:], schema=schema))
    assert path.read_bytes() == original.getvalue().to_pybytes()
    order = [34, 0, 32, 33, 34]
    direct = vision_processing.ArrowVisionRows(mapped.select(order))
    assert len(direct) == len(order)
    batch = direct.__getitems__(list(range(len(order))))
    for index, (row, original_index) in enumerate(zip(batch, order, strict=True)):
        features = row.pop("image_feats")
        old = expected[original_index].copy()
        old_features = old.pop("image_feats")
        assert row == old
        assert direct[index]["input_ids"] == row["input_ids"]
        if old_features is None:
            assert features is None
        else:
            legacy = torch.as_tensor(old_features)
            assert features.dtype == legacy.dtype
            assert torch.equal(features, legacy)


def test_official_short_answer_round_trips_the_native_training_prompt(tmp_path, vision_fixture):
    base, original = vision_fixture
    marker = repr("Assistant:" + OFFICIAL_SHORT_ANSWER_PREFIX)
    (base / "chat_template.jinja").write_text("{{ " + marker + " }}")
    rows = [row | {"answer": " " + row["answer"], "counterpart_id": "pair"} for row in original]
    rows[0]["answer_prefix"] = OFFICIAL_SHORT_ANSWER_PREFIX
    trainer = make_trainer(tmp_path, (base, rows), "short-answer", 1, official_short_answer=True,
                           counterpart_weight=1.0, counterpart_mode="per_image_token")
    tokenizer = TinyTokenizer()
    sample = trainer.dataset[0]
    expected = numbered_prompt_ids(tokenizer, rows[0]["question"], [1, 1], trainer.model.image_token_id,
                                   "before-question") + tokenizer.encode(OFFICIAL_SHORT_ANSWER_PREFIX)
    assert sample["input_ids"][:len(expected)] == expected
    assert [label for label in sample["labels"] if label != -100] == tokenizer.encode("red\n\n")
    assert sample["labels"][:len(expected) - 1] == [-100] * (len(expected) - 1)
    assert trainer.vision_recipe["official_short_answer"] is True
    adapter = save_vision_adapter(trainer.model, tmp_path / "portable-short-answer", trainer.vision_recipe)
    reloaded = make_trainer(tmp_path, (base, rows), "short-answer-reload", 1, init_adapter=adapter)
    assert reloaded.dataset[0]["input_ids"] == sample["input_ids"]
    assert reloaded.dataset[0]["labels"] == sample["labels"]
    checkpoint = {"state_dict": trainer.lightning_module.state_dict()}
    trainer.lightning_module.on_save_checkpoint(checkpoint)
    trainer.lightning_module.on_load_checkpoint(checkpoint)
    checkpoint["vision_recipe"] = checkpoint["vision_recipe"] | {"official_short_answer": False}
    with pytest.raises(ValueError, match="different short-answer mode"):
        trainer.lightning_module.on_load_checkpoint(checkpoint)


def test_frozen_projector_survives_lora_and_optimizer_resume(tmp_path, vision_fixture):
    source = make_trainer(tmp_path, vision_fixture, "source", 1)
    initial = source.save_model()
    adapter, _ = read_vision_adapter(initial)
    lora = make_trainer(tmp_path, vision_fixture, "lora", 2,
                        init_adapter=initial, lora_rank=2, freeze_projector=True, lora_lr_scale=0.75)
    lora.train()
    weights, trained_recipe = read_vision_adapter(lora.save_model())
    optimizer_group, = lora.trainer.optimizers[0].param_groups
    assert optimizer_group["my_lr_scale"] == trained_recipe["lora_lr_scale"] == 0.75
    assert optimizer_group["lr"] == pytest.approx(trained_recipe["lr"] * 0.75)
    assert all(torch.equal(weights[name], tensor) for name, tensor in adapter.items())
    assert any(name.endswith(".lora_B") and value.count_nonzero() for name, value in weights.items())
    checkpoint = tmp_path / "lora" / "rwkv7-epoch2"
    assert (checkpoint / "trainer_state.ckpt").is_file()
    incompatible = make_trainer(tmp_path, vision_fixture, "different-lr", 3, init_adapter=initial,
                                lora_rank=2, freeze_projector=True, resume_from_checkpoint=str(checkpoint))
    with pytest.raises(ValueError, match="different LoRA learning rate scale"):
        incompatible.train()
    resumed = make_trainer(tmp_path, vision_fixture, "resume", 3, init_adapter=initial,
                           lora_rank=2, freeze_projector=True, lora_lr_scale=0.75,
                           resume_from_checkpoint=str(checkpoint))
    resumed.train()
    resumed_weights, metadata = read_vision_adapter(resumed.save_model())
    assert metadata["steps"] == 3
    assert all(torch.equal(resumed_weights[name], tensor) for name, tensor in adapter.items())


def test_projector_updates_preserve_initialized_lora(tmp_path, vision_fixture):
    source = make_trainer(tmp_path, vision_fixture, "source-lora", 1, lora_rank=2)
    source.train()
    initial = source.save_model()
    before, _ = read_vision_adapter(initial)
    assert any(name.endswith(".lora_B") and value.count_nonzero() for name, value in before.items())
    with pytest.raises(ValueError, match="initialized LoRA adapter"):
        make_trainer(tmp_path, vision_fixture, "missing-lora", 1, lora_rank=2, freeze_lora=True)
    with pytest.raises(ValueError, match="trainable projector"):
        make_trainer(tmp_path, vision_fixture, "all-frozen", 1, init_adapter=initial,
                     freeze_lora=True, freeze_projector=True)
    adaptation = make_trainer(tmp_path, vision_fixture, "projector-with-frozen-lora", 2,
                              init_adapter=initial, freeze_lora=True)
    prompt = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        text_before = adaptation.model.eval()(prompt)
    adaptation.train()
    after, recipe = read_vision_adapter(adaptation.save_model())
    optimizer_group, = adaptation.trainer.optimizers[0].param_groups
    assert {id(p) for p in optimizer_group["params"]} == {id(p) for p in adaptation.model.projector.parameters()}
    assert recipe["freeze_lora"] and recipe["lora_rank"] == 2 and recipe["steps"] == 2
    assert all(torch.equal(before[name], value) for name, value in after.items() if ".lora_" in name)
    assert any(not torch.equal(before[name], value) for name, value in after.items() if name.startswith("projector."))
    with torch.no_grad():
        torch.testing.assert_close(adaptation.model.eval()(prompt), text_before, rtol=0, atol=0)
    checkpoint = tmp_path / "projector-with-frozen-lora" / "rwkv7-epoch2"
    incompatible = make_trainer(tmp_path, vision_fixture, "train-lora-on-resume", 3,
                                init_adapter=initial, resume_from_checkpoint=str(checkpoint))
    with pytest.raises(ValueError, match="different LoRA freeze setting"):
        incompatible.train()
    resumed = make_trainer(tmp_path, vision_fixture, "frozen-lora-resume", 3, init_adapter=initial,
                           freeze_lora=True, resume_from_checkpoint=str(checkpoint))
    resumed.train()
    restored, metadata = read_vision_adapter(resumed.save_model())
    assert metadata["steps"] == 3
    assert all(torch.equal(before[name], value) for name, value in restored.items() if ".lora_" in name)


def test_counterpart_uses_first_supervised_position_with_unequal_completion_lengths():
    labels = torch.tensor([[-100, 0, 2], [1, -100, -100]])
    mask = labels != -100
    pairs = torch.tensor([[0, 1]])
    constant = torch.tensor([[4.0, 1.0, 0.0], [2.0, 4.0, 1.0], [4.0, 1.0, 0.0]])
    grounded = torch.tensor([[4.0, 1.0, 0.0], [2.0, 4.0, 1.0], [1.0, 4.0, 0.0]], requires_grad=True)
    loss = counterpart_loss(grounded, labels, mask, pairs)
    assert loss < counterpart_loss(constant, labels, mask, pairs)
    loss.backward()
    assert torch.equal(grounded.grad[1], torch.zeros(3))
    assert grounded.grad[0, 0] < 0 and grounded.grad[2, 1] < 0


def test_counterpart_loss_only_differentiates_at_the_first_divergence():
    labels = torch.tensor([[-100, 0, 1, 3], [0, 2, -100, -100]])
    mask = labels != -100
    logits = torch.zeros(5, 4, requires_grad=True)
    loss = counterpart_loss(logits, labels, mask, torch.tensor([[0, 1]]), torch.tensor([1]))
    loss.backward()
    assert torch.equal(logits.grad[[0, 2, 3]], torch.zeros(3, 4))
    assert logits.grad[1, 1] < 0 and logits.grad[4, 2] < 0


def test_reference_margin_uses_shifted_first_answer_even_with_padding():
    labels = torch.tensor([[-100, 0, 2], [1, -100, -100], [-100, 2, 3]])
    logits = torch.arange(20, dtype=torch.float32).reshape(5, 4).requires_grad_()
    margins = reference_answer_margins(logits, labels, labels != -100, torch.tensor([0, 2]), torch.tensor([1, 0]))
    assert margins.tolist() == [-1, 2]
    margins.sum().backward()
    assert logits.grad[0].tolist() == [1, -1, 0, 0]
    assert logits.grad[3].tolist() == [-1, 0, 1, 0]
    assert not logits.grad[[1, 2, 4]].any()


def test_reference_margin_is_optional_and_persists_on_native_training_path(tmp_path, vision_fixture):
    base, source = vision_fixture
    rows = [dict(source[0], answer="a", reference_margin={"alternative": "b", "value": -1.5}),
            dict(source[1], answer="b")]
    trainer = make_trainer(tmp_path, (base, rows), "replay", 1, reference_margin_weight=1.0)
    batch = trainer._collate_fn([trainer.dataset[0], trainer.dataset[1]])
    assert batch["reference_rows"].tolist() == [0]
    assert batch["reference_alternatives"].tolist() == TinyTokenizer().encode("b")
    assert batch["reference_targets"].tolist() == [-1.5]
    empty = trainer._collate_fn([trainer.dataset[1]])
    assert empty["reference_rows"].numel() == 0
    trainer.train()
    _, metadata = read_vision_adapter(trainer.save_model())
    assert metadata["reference_margin_examples"] == 1
    assert metadata["reference_margin_weight"] == 1.0
    with pytest.raises(ValueError, match="different reference margins"):
        trainer.lightning_module.on_load_checkpoint({"vision_recipe": metadata | {"reference_margin_sha256": "changed"}})
    invalid = [dict(rows[0], reference_margin={"alternative": "a", "value": 0}), rows[1]]
    with pytest.raises(ValueError, match="distinct single-token reference answers"):
        make_trainer(tmp_path, (base, invalid), "invalid-reference", 1, reference_margin_weight=1.0)


def test_mixed_pooling_reuses_the_tower_and_persists_the_schedule(tmp_path, vision_fixture, monkeypatch):
    base, source = vision_fixture
    processor = GridProcessor()
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    rows = [dict(source[0], answer="a", reference_margin={"alternative": "b", "value": -1.0}),
            dict(source[1], answer="b", vision_pool_grid=2)]
    trainer = make_trainer(tmp_path, (base, rows), "mixed-pooling", 1, reference_margin_weight=1.0)
    prepared = [trainer.dataset[0], trainer.dataset[1]]
    assert [len(row["image_feats"]) for row in prepared] == [2, 8]
    assert [row["input_ids"].count(trainer.model.image_token_id) for row in prepared] == [2, 8]
    assert processor.encoded_images == 2
    assert trainer._collate_fn(prepared)["image_feats"].shape == (10, 3)
    trainer.train()
    _, recipe = read_vision_adapter(trainer.save_model())
    assert recipe["pool_grid"] == 1
    assert recipe["training_pool_grid_counts"] == {"1": 1, "2": 1}
    assert recipe["unique_images"] == 2
    with pytest.raises(ValueError, match="different per-example visual pooling schedule"):
        trainer.lightning_module.on_load_checkpoint(
            {"vision_recipe": recipe | {"training_pool_grid_sha256": "different"}})
    with pytest.raises(ValueError, match="same visual pooling budget"):
        make_trainer(tmp_path, (base, [dict(row, counterpart_id="same") for row in rows]),
                     "unmatched-grid", 1, counterpart_weight=1.0)


@pytest.mark.parametrize("mode", ("token", "per_image_token"))
def test_counterpart_uses_normal_trainer_and_serializes_recipe(tmp_path, vision_fixture, mode):
    _, rows = vision_fixture
    for row in rows:
        row["counterpart_id"] = "red-blue"
        row["answer_prefix"] = "Answer:"
        row["answer"] = f"A: {row['answer']}"
    trainer = make_trainer(tmp_path, vision_fixture, "paired", 1, counterpart_weight=1.0, counterpart_mode=mode)
    batch = trainer._collate_fn([trainer.dataset[0], trainer.dataset[1]])
    assert batch["counterparts"].tolist() == [[0, 1]]
    assert batch["counterpart_offsets"].tolist() == [len("A: ")]
    first_target = next(i for i, token in enumerate(trainer.dataset[0]["labels"]) if token != -100)
    fixed_tokens = TinyTokenizer().encode("Answer:")
    assert trainer.dataset[0]["input_ids"][first_target + 1 - len(fixed_tokens):first_target + 1] == fixed_tokens
    assert trainer.dataset[0]["labels"][first_target:] == TinyTokenizer().encode(rows[0]["answer"] + "\n\n")
    different_prefix = rows[:1] + [dict(rows[1], answer_prefix="Result:")]
    with pytest.raises(ValueError, match="answer prefix"):
        make_trainer(tmp_path, (vision_fixture[0], different_prefix), "mismatched", 1, counterpart_weight=1.0)
    with pytest.raises(ValueError, match="twice"):
        trainer._collate_fn([trainer.dataset[0]])
    trainer.train()
    _, metadata = read_vision_adapter(trainer.save_model())
    assert metadata["steps"] == 1
    assert metadata["counterpart_weight"] == 1.0
    assert metadata["counterpart_mode"] == mode


def test_counterpart_quartet_compares_both_axes(tmp_path, vision_fixture):
    base, source = vision_fixture
    red, blue = source[0]["images"]
    rows = [{"counterpart_id": "color", "question": question, "images": [image], "answer": answer}
            for question, image, answer in [
                ("Is it red?", red, "yes"), ("Is it red?", blue, "no"),
                ("Is this image blue?", red, "no"), ("Is this image blue?", blue, "yes")]]
    trainer = make_trainer(tmp_path, (base, rows), "matrix", 1, micro_batch=4,
                           counterpart_weight=1.0, projector_lr_scale=0.05)
    batch = trainer._collate_fn([trainer.dataset[index] for index in range(4)])
    assert batch["counterparts"].tolist() == [[0, 1], [2, 3], [0, 2], [1, 3]]
    assert batch["counterpart_offsets"].tolist() == [0, 0, 0, 0]
    with pytest.raises(ValueError, match="Repeated counterpart_id"):
        make_trainer(tmp_path, (base, rows), "split", 1, counterpart_weight=1.0)
    wrong = rows[:3] + [dict(rows[3], answer="no")]
    with pytest.raises(ValueError, match="opposite answers"):
        make_trainer(tmp_path, (base, wrong), "wrong", 1, micro_batch=4, counterpart_weight=1.0)
    trainer.train()
    _, metadata = read_vision_adapter(trainer.save_model())
    assert metadata["counterpart_group_sizes"] == [4]
    assert metadata["projector_lr_scale"] == 0.05
    projector = trainer.trainer.optimizers[0].param_groups[0]
    assert projector["my_lr_scale"] == 0.05
    assert projector["lr"] == pytest.approx(5e-5)


def test_per_image_counterpart_penalizes_one_wrong_verdict_with_same_total_margin():
    labels = torch.tensor([[0], [1]])
    mask = torch.ones_like(labels, dtype=torch.bool)
    pairs = torch.tensor([[0, 1]])
    balanced = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    biased = torch.tensor([[6.0, 0.0], [2.0, 0.0]], requires_grad=True)
    assert counterpart_loss(balanced, labels, mask, pairs) == counterpart_loss(biased, labels, mask, pairs)
    loss = counterpart_loss(biased, labels, mask, pairs, per_image=True)
    assert loss > counterpart_loss(balanced, labels, mask, pairs, per_image=True)
    loss.backward()
    assert biased.grad[1, 1] < 0
    assert biased.grad[1, 1].abs() > biased.grad[0, 0].abs()


def test_completion_counterpart_checks_each_margin_and_averages_token_lengths():
    mask = torch.tensor([[True, True, True], [True, False, False],
                         [True, True, True], [True, False, False]])
    pairs = torch.tensor([[0, 1, 2, 3]])
    copied = torch.tensor([1., 1., 1., 2., 1., 1., 1., 2.])
    grounded = torch.tensor([1., 1., 1., 1., 3., 3., 3., 3.], requires_grad=True)
    loss = completion_counterpart_loss(grounded, mask, pairs)
    assert loss < completion_counterpart_loss(copied, mask, pairs)
    loss.backward()
    assert grounded.grad[:4].gt(0).all() and grounded.grad[4:].lt(0).all()
    assert grounded.grad[0] * 3 == pytest.approx(float(grounded.grad[3]))


def test_completion_counterpart_swaps_images_on_native_training_path(tmp_path, vision_fixture):
    _, rows = vision_fixture
    for row in rows:
        row["counterpart_id"] = "red-blue"
    trainer = make_trainer(tmp_path, vision_fixture, "completion", 1,
                           counterpart_weight=1, counterpart_mode="completion")
    batch = trainer._collate_fn([trainer.dataset[0], trainer.dataset[1]])
    assert batch["sft_rows"] == 2
    assert batch["completion_pairs"].tolist() == [[0, 1, 2, 3]]
    torch.testing.assert_close(batch["labels"][:2], batch["labels"][2:])
    torch.testing.assert_close(batch["image_feats"][4:6], batch["image_feats"][2:4])
    torch.testing.assert_close(batch["image_feats"][6:8], batch["image_feats"][:2])
    trainer.train()
    _, metadata = read_vision_adapter(trainer.save_model())
    assert metadata["counterpart_mode"] == "completion" and metadata["steps"] == 1


def test_same_render_with_distinct_regions_is_a_valid_counterpart(tmp_path, vision_fixture, monkeypatch):
    base, _ = vision_fixture
    image = Image.new("RGB", (2, 2), "black")
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((1, 0), (0, 0, 255))
    stream = io.BytesIO()
    image.save(stream, "PNG")
    pixels = stream.getvalue()
    processor = GridProcessor()
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    rows = [{"question": "Selected color?", "answer": name, "counterpart_id": "same-image",
             "images": [{"bytes": pixels, "region": [left, 0, left + 0.5, 0.5]}]}
            for left, name in ((0, "red"), (0.5, "blue"))]
    trainer = make_trainer(tmp_path, (base, rows), "regions", 1,
                           counterpart_weight=1, counterpart_mode="completion")
    batch = trainer._collate_fn([trainer.dataset[0], trainer.dataset[1]])
    assert batch["image_feats"].tolist() == [[1, 0, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0]]
    assert processor.encoded_images == 1
    assert trainer.vision_recipe["uses_image_regions"]
    trainer.train()
    _, recipe = read_vision_adapter(trainer.save_model())
    assert recipe["uses_image_regions"] and recipe["unique_images"] == 1
    rows[1]["images"][0]["region"] = [1, 0, 0, 1]
    with pytest.raises(ValueError, match="positive area"):
        make_trainer(tmp_path, (base, rows), "invalid-region", 1, counterpart_weight=1)


def perturb_text_model(model, seed=0):
    """Random frozen weights: the fixture's freshly initialised blocks output zeros, which hides the recurrence."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.rwkv.named_parameters():
            if parameter.ndim >= 2 and ".lora_" not in name:
                parameter.normal_(std=1.0 if name.startswith("emb.") else 0.3 / parameter.shape[-1] ** 0.5)
        for parameter in model.projector.parameters():
            parameter.normal_(std=0.5)


def test_stateful_greedy_generation_matches_rerunning_the_sequence(tmp_path, vision_fixture):
    trainer = make_trainer(tmp_path, vision_fixture, "generate", 1, lora_rank=2)
    model = trainer.model
    perturb_text_model(model)
    for name, parameter in model.named_parameters():
        if name.endswith(".lora_B"):
            torch.nn.init.normal_(parameter, std=0.2)
    row = trainer.dataset[0]
    ids, feats = torch.tensor([row["input_ids"]]), torch.tensor(row["image_feats"])
    steps = 12
    fast = trainer.lightning_module.generate_greedy(ids, max_new_tokens=steps, image_feats=feats)
    seq, slow, margins = ids, [], []
    with torch.no_grad():
        for _ in range(steps):   # the previous implementation: the whole sequence again for every token
            logits = model(seq, image_feats=feats, logits_to_keep=1)[0, -1].float()
            top = logits.topk(2).values
            margins.append(float(top[0] - top[1]))
            slow.append(int(logits.argmax()))
            seq = torch.cat([seq, torch.tensor([[slow[-1]]])], dim=1)
    assert fast == slow
    assert len(set(slow)) > 1 and min(margins) > 1e-4   # a nontrivial sequence, not decided by rounding
    assert trainer.lightning_module.generate_greedy(ids, max_new_tokens=0, image_feats=feats) == []


def test_recipe_metadata_survives_arrow_cache_clears(tmp_path, vision_fixture, monkeypatch):
    import hashlib

    base, _ = vision_fixture
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *args, **kwargs: GridProcessor())
    red, blue = image_bytes("red"), image_bytes("blue")
    rows = [{"question": "Selected color?", "answer": "red", "images": [{"bytes": red, "region": [0, 0, 0.5, 0.5]}]},
            {"question": "Color?", "answer": "blue", "images": [blue]},
            {"question": "Color again?", "answer": "red", "images": [red]}]
    cache = tmp_path / "features.arrow"
    options = dict(feature_cache_file=cache, clear_image_cache_after_arrow_batch=True)
    written = make_trainer(tmp_path, (base, rows), "arrow-write", 1, **options)
    assert written.vision_recipe["unique_images"] == 2 and written.vision_recipe["uses_image_regions"] is True
    digest = hashlib.sha256(cache.read_bytes()).hexdigest()
    reused = make_trainer(tmp_path, (base, rows), "arrow-reuse", 1, feature_cache_sha256=digest, **options)
    assert reused.vision_recipe["unique_images"] == 2 and reused.vision_recipe["uses_image_regions"] is True
    plain = make_trainer(tmp_path, (base, rows[1:]), "no-regions", 1)
    assert plain.vision_recipe["unique_images"] == 2 and plain.vision_recipe["uses_image_regions"] is False


def test_frozen_tower_stays_off_the_module_tree_during_the_fit(tmp_path, vision_fixture):
    from lightning.pytorch.callbacks import Callback

    class Inspect(Callback):
        seen = None

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            tower_ids = {id(p) for p in original.parameters()}
            Inspect.seen = (type(pl_module.model.vision_encoder).__name__,
                            sum(id(p) in tower_ids for p in pl_module.parameters()))

    trainer = make_trainer(tmp_path, vision_fixture, "parked", 1)
    original = trainer.model.vision_encoder
    weights = {name: value.clone() for name, value in original.state_dict().items()}
    trainer.trainer.callbacks.append(Inspect())
    trainer.train()
    assert Inspect.seen == ("_ParkedTower", 0)   # no tower weight was handed to the trainer
    assert trainer.model.vision_encoder is original
    assert all(torch.equal(value, weights[name]) for name, value in original.state_dict().items())
    with torch.no_grad():   # the restored tower runs again (TinyTower passes its "pixels" through)
        batch = trainer._collate_fn([trainer.dataset[0]])
        feats = batch["image_feats"]
        grid = torch.tensor([[1, 2, 2]] * len(feats))
        torch.testing.assert_close(trainer.model(batch["input_ids"], pixel_values=feats, grid_thw=grid),
                                   trainer.model(batch["input_ids"], image_feats=feats), rtol=0, atol=0)


def test_non_finite_vision_loss_stops_before_the_optimizer_step(tmp_path, vision_fixture, monkeypatch):
    trainer = make_trainer(tmp_path, vision_fixture, "nan-loss", 1)
    module = trainer.lightning_module
    projector = {name: value.clone() for name, value in module.model.projector.state_dict().items()}
    monkeypatch.setattr(module, "_vision_loss", lambda logits, *args: logits.sum() * float("nan"))
    with pytest.raises(RuntimeError, match="Non-finite vision SFT loss"):
        trainer.train()
    assert all(torch.equal(value, projector[name]) for name, value in module.model.projector.state_dict().items())
    assert trainer.model.vision_encoder.__class__.__name__ == "TinyTower"   # restored after the failed fit
    with pytest.raises(RuntimeError, match="Non-finite vision SFT loss"):   # outside a fit: checked at once
        module._compute_loss(trainer._collate_fn([trainer.dataset[0], trainer.dataset[1]]))
