"""Prepare ordered visual features and shifted supervision for RWKV7 SFT."""

from collections import OrderedDict
import hashlib
import io
from itertools import accumulate, islice
import math
from pathlib import Path
import re

import torch


OFFICIAL_SHORT_ANSWER_PREFIX = " <think></think>\n"
_REGION_GRID_CACHE_SIZE = 64


def official_short_answer_prefix(base):
    path = Path(base)
    template = (path.parent if path.is_file() else path) / "chat_template.jinja"
    expected = "Assistant:" + OFFICIAL_SHORT_ANSWER_PREFIX.replace("\n", "\\n")
    if not template.is_file() or expected not in template.read_text(encoding="utf-8"):
        raise ValueError("Official short-answer mode requires the checkpoint's published RWKV chat template")
    return OFFICIAL_SHORT_ANSWER_PREFIX


def short_answer_prefix(prefix):
    prefix = prefix or ""
    if not isinstance(prefix, str):
        raise ValueError("An answer_prefix must be text")
    return prefix if prefix.startswith(OFFICIAL_SHORT_ANSWER_PREFIX) else OFFICIAL_SHORT_ANSWER_PREFIX + prefix


def rgb_on_ground(image):
    """The picture in RGB, its clear parts on a ground.

    Dropping the alpha channel leaves whatever colour is stored under the clear parts, mostly black: the black writing of
    a diagram saved without a background is gone. White is the ground, or black when little is drawn and what is drawn
    is so light that it would be gone on white (a white logo). Pictures without clear parts are converted as ever."""
    from PIL import Image, ImageStat

    if image.mode not in ("RGBA", "LA", "PA", "RGBa", "La") and "transparency" not in image.info:
        return image.convert("RGB")
    image = image.convert("RGBA")
    alpha = image.getchannel("A")
    if alpha.getextrema()[0] == 255:
        return image.convert("RGB")
    drawn = alpha.point(lambda a: 255 if a >= 128 else 0)
    cover = ImageStat.Stat(drawn).mean[0] / 255
    light = 0 < cover < 0.5 and ImageStat.Stat(image.convert("L"), drawn).mean[0] > 200
    return Image.alpha_composite(Image.new("RGBA", image.size, "black" if light else "white"), image).convert("RGB")


@torch.no_grad()
def encode_image_grids(encoder, processor, device, images, merge):
    """Encode a list of RGB images, retaining each merged spatial grid."""
    if not images:
        return ()
    marker = "<|vision_start|><|image_pad|><|vision_end|>"
    batch = processor(text=[marker * len(images)], images=images, return_tensors="pt")
    grid = batch["image_grid_thw"]
    sizes = grid.tolist()
    if len(sizes) != len(images) or any(min(t, h, w) < 1 or h % merge or w % merge for t, h, w in sizes):
        raise ValueError(f"Image grids {sizes} are incompatible with merge size {merge}")
    merged = [(t, h // merge, w // merge) for t, h, w in sizes]
    counts = [t * h * w for t, h, w in merged]
    dtype = next(encoder.parameters()).dtype
    features = encoder(batch["pixel_values"].to(device, dtype=dtype), grid.to(device))
    expected = (sum(counts), encoder.embed_dim)
    if tuple(features.shape) != expected:
        raise ValueError(f"Visual features have shape {tuple(features.shape)}, expected {expected}")
    return tuple(feats.reshape(t, h, w, encoder.embed_dim)
                 for feats, (t, h, w) in zip(features.split(counts), merged, strict=True))


def normalize_image_region(region):
    if region is None:
        return None
    if (not isinstance(region, (tuple, list)) or len(region) != 4
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in region)):
        raise ValueError("Image region must be four finite normalized coordinates [x0, y0, x1, y1]")
    x0, y0, x1, y1 = region
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("Image region must have positive area within the normalized full image")
    return tuple(region)


def pool_image_grid(grid, pool_grid, region=None):
    if region is not None:
        _, height, width, _ = grid.shape
        x0, y0, x1, y1 = region
        left = min(math.floor(x0 * width), width - 1)
        top = min(math.floor(y0 * height), height - 1)
        right = max(left + 1, math.ceil(x1 * width))
        bottom = max(top + 1, math.ceil(y1 * height))
        grid = grid[:, top:bottom, left:right]
    if not pool_grid:
        return grid.flatten(0, 2)
    if pool_grid == 1:
        return grid.flatten(0, 2).mean(dim=0, keepdim=True)
    spatial = grid.mean(0)
    height, width, _ = spatial.shape
    rows = torch.tensor_split(spatial, min(height, pool_grid), dim=0)
    return torch.stack([cell.mean(dim=(0, 1)) for row in rows
                        for cell in torch.tensor_split(row, min(width, pool_grid), dim=1)])


def encode_image_features(encoder, processor, device, images, merge, pool_grid):
    return tuple(pool_image_grid(grid, pool_grid)
                 for grid in encode_image_grids(encoder, processor, device, images, merge))


def numbered_prompt_ids(tokenizer, question, counts, image_token_id, image_placement):
    ids = tokenizer.encode("User: ")
    after_question = image_placement == "after-question" and bool(counts)
    if after_question:
        ids += tokenizer.encode(question + "\n")
    for i, count in enumerate(counts, 1):
        ids += tokenizer.encode(f"Image {i}: ") + [image_token_id] * count + tokenizer.encode("\n")
    if after_question:
        return ids + tokenizer.encode("Assistant:")
    return ids + tokenizer.encode(question + "\n\nAssistant:")


def example_pool_grid(row, default):
    grid = row.get("vision_pool_grid")
    if grid is None:
        return default
    if type(grid) is not int or grid < 1:
        raise ValueError("vision_pool_grid must be a positive integer or null")
    return grid


class VisionProcessor:
    """Cache frozen tower features by image content for repeated multi-image rows."""

    def __init__(self, encoder, processor, tokenizer, image_token_id, pool_grid=1,
                 image_placement="before-question", *, official_short_answer=False):
        self.encoder = encoder
        self.processor = processor
        self.tokenizer = tokenizer
        self.image_token_id = image_token_id
        self.pool_grid = pool_grid
        self.official_short_answer = official_short_answer
        self.image_placement = image_placement
        self.cache = {}
        self.region_cache = OrderedDict()
        self.region_features = {}
        self.example_grids = []
        self.has_pool_overrides = False
        # Recipe metadata, kept apart from the caches (the Arrow paths clear those): content hashes of every
        # image requested, and whether any request selected a region.
        self.image_keys = set()
        self.uses_regions = False

    def _note_images(self, rows):
        """Record the images of rows that are not encoded here (verified Arrow reuse) for the recipe metadata."""
        for row in rows:
            for image in row.get("images") or ():
                if isinstance(image, dict) and normalize_image_region(image.get("region")) is not None:
                    self.uses_regions = True
                self.image_keys.add(hashlib.sha256(self._image_bytes(image)).digest())

    @staticmethod
    def _image_bytes(image):
        from PIL import Image

        if isinstance(image, Image.Image):
            buffer = io.BytesIO()
            rgb_on_ground(image).save(buffer, format="PNG")
            return buffer.getvalue()
        if isinstance(image, dict):
            image = image.get("bytes") or image.get("path")
        if isinstance(image, bytes) and image:
            return image
        if isinstance(image, str) and image.startswith("zip://"):
            from rwkvtune.vision.image_archive import read_archive_image

            return read_archive_image(image)
        if isinstance(image, (str, Path)) and image:
            return Path(image).read_bytes()
        raise ValueError("Images must be nonempty bytes, local paths, or Pillow images")

    def image_features(self, images, *, pool_grid=None, cache_grids=()):
        from PIL import Image

        requested_grid = self.pool_grid if pool_grid is None else pool_grid
        requests = []
        region_keys = set()
        missing = {}
        for image in images:
            region = normalize_image_region(image.get("region")) if isinstance(image, dict) else None
            payload = self._image_bytes(image)
            key = hashlib.sha256(payload).digest()
            requests.append((key, region))
            self.image_keys.add(key)
            if region is not None:
                self.uses_regions = True
                region_keys.add(key)
                cached = (key, requested_grid, region) in self.region_features
            else:
                cached = (key, requested_grid) in self.cache
            needs_grid = not cached and key not in self.region_cache
            if needs_grid and key not in missing:
                with Image.open(io.BytesIO(payload)) as opened:
                    missing[key] = rgb_on_ground(opened)
        if missing:
            grids = encode_image_grids(self.encoder, self.processor, next(self.encoder.parameters()).device,
                                       list(missing.values()), self.encoder.spatial_merge_size)
            for key, grid in zip(missing, grids, strict=True):
                for size in {*cache_grids, requested_grid}:
                    if (key, size) not in self.cache:
                        self.cache[key, size] = pool_image_grid(grid, size).to(device="cpu", dtype=torch.float16)
                if key in region_keys:
                    self.region_cache[key] = grid.cpu()
        results = []
        for key, region in requests:
            slot = key, requested_grid
            if key in self.region_cache:
                self.region_cache.move_to_end(key)
            if region is not None:
                view = key, requested_grid, region
                if view not in self.region_features:
                    grid = self.region_cache[key]
                    self.region_features[view] = pool_image_grid(grid, requested_grid, region).to(dtype=torch.float16, copy=True)
                results.append(self.region_features[view])
            else:
                if slot not in self.cache:
                    self.cache[slot] = pool_image_grid(self.region_cache[key], requested_grid).to(dtype=torch.float16)
                results.append(self.cache[slot])
        # Keep pooled views for reuse without retaining every full tower grid.
        while len(self.region_cache) > _REGION_GRID_CACHE_SIZE:
            self.region_cache.popitem(last=False)
        return tuple(results)

    def prepare(self, rows, ctx_len, *, allow_text_only=True, include_counterparts=False,
                counterpart_mode="token", include_reference_margins=False, feature_cache_file=None,
                feature_cache_dtype="float32", clear_image_cache_after_arrow_batch=False, feature_cache_sha256=None):
        from datasets import Dataset

        if feature_cache_dtype not in ("float32", "float16"):
            raise ValueError("Feature cache dtype must be float32 or float16")
        if (feature_cache_dtype != "float32" or clear_image_cache_after_arrow_batch) and feature_cache_file is None:
            raise ValueError("Arrow cache options require a cache file")
        if feature_cache_sha256 is not None:
            if (feature_cache_file is None or allow_text_only or include_counterparts or include_reference_margins
                    or not clear_image_cache_after_arrow_batch or any(row.get("vision_pool_grid") is not None for row in rows)):
                raise ValueError("Verified Arrow reuse requires the same projector-only preparation recipe")
            dataset = self._read_feature_dataset(feature_cache_file, feature_cache_sha256, len(rows), feature_cache_dtype)
            self._note_images(rows)
            self.cache.clear()
            self.region_cache.clear()
            self.region_features.clear()
            self.example_grids = [self.pool_grid] * len(dataset)
            self.has_pool_overrides = False
            return dataset
        samples = self._samples(rows, ctx_len, allow_text_only=allow_text_only,
                                include_counterparts=include_counterparts, counterpart_mode=counterpart_mode,
                                include_reference_margins=include_reference_margins)
        if feature_cache_file is not None:
            return self._write_feature_dataset(samples, feature_cache_file, include_counterparts,
                                               counterpart_mode, include_reference_margins, feature_cache_dtype,
                                               clear_image_cache_after_arrow_batch)
        buffered = []
        for sample in samples:
            if sample["image_feats"] is not None:
                sample["image_feats"] = sample["image_feats"].tolist()
            buffered.append(sample)
        if not buffered:
            raise ValueError("Vision SFT requires at least one example")
        return Dataset.from_list(buffered)

    def _read_feature_dataset(self, filename, expected_sha256, rows, dtype):
        """Reopen the exact frozen features bound to the optimizer checkpoint."""
        import pyarrow as pa
        from datasets import Dataset

        if not isinstance(expected_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", expected_sha256):
            raise ValueError("Expected the verified Arrow SHA-256 from the previous training pass")
        checksum = hashlib.sha256()
        with Path(filename).open("rb") as stream:
            while block := stream.read(1 << 20):
                checksum.update(block)
        if checksum.hexdigest() != expected_sha256:
            raise ValueError("The prepared Arrow features differ from the optimizer checkpoint")
        values = pa.float16() if dtype == "float16" else pa.float32()
        features = pa.list_(pa.list_(values, list_size=self.encoder.embed_dim))
        schema = pa.schema([("input_ids", pa.list_(pa.int64())), ("labels", pa.list_(pa.int64())), ("image_feats", features)])
        dataset = Dataset.from_file(str(filename), in_memory=False)
        if not dataset.data.schema.equals(schema) or len(dataset) != rows or dataset.data.column("image_feats").null_count:
            raise ValueError("The verified Arrow file does not match the training shape or visual storage dtype")
        return dataset

    def _samples(self, rows, ctx_len, *, allow_text_only, include_counterparts, counterpart_mode, include_reference_margins):
        self.example_grids = []
        self.has_pool_overrides = False
        cache_grids = set()
        if isinstance(rows, (list, tuple)):
            cache_grids = {example_pool_grid(row, self.pool_grid) for row in rows}
        elif "vision_pool_grid" in getattr(rows, "column_names", ()):
            cache_grids = {example_pool_grid({"vision_pool_grid": grid}, self.pool_grid)
                           for grid in rows["vision_pool_grid"]}
        max_len = ctx_len // 16 * 16
        swaps = {}
        if include_counterparts and counterpart_mode == "completion":
            for first, second in counterpart_indices(rows, image_only=True):
                swaps[first] = second
                swaps[second] = first
        for index, row in enumerate(rows):
            answer = row.get("answer")
            question = row.get("question")
            answer_prefix = row.get("answer_prefix")
            if not isinstance(answer, str) or not answer.strip() or not isinstance(question, str):
                raise ValueError(f"Example {index} requires a question and a nonempty answer")
            if answer_prefix is not None and not isinstance(answer_prefix, str):
                raise ValueError(f"Example {index} requires a string answer_prefix")
            if self.official_short_answer:
                answer = answer.lstrip()
                answer_prefix = short_answer_prefix(answer_prefix)
            grid = example_pool_grid(row, self.pool_grid)
            self.example_grids.append(grid)
            self.has_pool_overrides |= row.get("vision_pool_grid") is not None
            features = self.image_features(row.get("images") or (), pool_grid=grid, cache_grids=cache_grids)
            if not features and not allow_text_only:
                raise ValueError(f"Projector-only SFT requires images on every row (example {index})")
            completion = self.tokenizer.encode(answer + "\n\n")
            sample = self._example(question, answer_prefix, completion, features, max_len, index)
            sample["image_feats"] = torch.cat(features) if features else None
            if include_counterparts:
                sample["counterpart_id"] = row.get("counterpart_id")
            if include_reference_margins:
                margin = row.get("reference_margin")
                sample["reference_margin"], sample["reference_alternative"] = (
                    self._reference_margin(margin, answer, completion, index) if margin is not None else (None, None))
            if swaps:
                donor = rows[swaps[index]] if index in swaps else None
                alternate = (self.image_features(donor["images"], pool_grid=example_pool_grid(donor, self.pool_grid),
                                                 cache_grids=cache_grids)
                             if donor is not None else None)
                sample["counterpart_example"] = (self._example(question, answer_prefix, completion, alternate,
                                                               max_len, index) if alternate else None)
            yield sample

    def _write_feature_dataset(self, samples, feature_cache_file, include_counterparts, counterpart_mode,
                               include_reference_margins, feature_cache_dtype, clear_image_cache_after_arrow_batch=False):
        import pyarrow as pa
        from datasets import Dataset

        batch = list(islice(samples, 32))
        if not batch:
            raise ValueError("Vision SFT requires at least one example")
        # Both Arrow types preserve the already-float16 frozen tower values.
        tokens = [("input_ids", pa.list_(pa.int64())), ("labels", pa.list_(pa.int64()))]
        tensor_dtype = torch.float16 if feature_cache_dtype == "float16" else torch.float32
        feature_type = pa.float16() if tensor_dtype == torch.float16 else pa.float32()
        feature_width = self.encoder.embed_dim
        feature_column = pa.field("image_feats", pa.list_(pa.list_(feature_type, list_size=feature_width)))
        fields = list(tokens)
        if include_counterparts:
            fields.append(("counterpart_id", pa.string()))
            if counterpart_mode == "completion" and "counterpart_example" in batch[0]:
                fields.append(("counterpart_example", pa.struct(tokens)))
        if include_reference_margins:
            fields += [("reference_margin", pa.float64()), ("reference_alternative", pa.int64())]
        metadata = pa.schema(fields)
        schema = metadata.insert(2, feature_column)
        output = Path(feature_cache_file)
        stream = output.open("xb")
        try:
            with stream, pa.ipc.new_stream(stream, schema) as writer:
                while batch:
                    tensors = [row["image_feats"] for row in batch]
                    offsets = pa.array([0, *accumulate(0 if value is None else len(value) for value in tensors)],
                                       type=pa.int32())
                    present = [value for value in tensors if value is not None]
                    flat = []
                    if present:
                        vectors = torch.cat(present)
                        if vectors.ndim != 2 or vectors.shape[1] != feature_width:
                            raise ValueError("Invalid cached visual feature width")
                        flat = vectors.detach().to(device="cpu", dtype=tensor_dtype).reshape(-1).numpy()
                    values = pa.array(flat, type=feature_type)
                    mask = pa.array([value is None for value in tensors], type=pa.bool_())
                    features = pa.ListArray.from_arrays(offsets, pa.FixedSizeListArray.from_arrays(values, feature_width), mask=mask)
                    writer.write_table(pa.Table.from_pylist(batch, schema=metadata).add_column(2, feature_column, features))
                    if clear_image_cache_after_arrow_batch:
                        self.cache.clear()
                        self.region_cache.clear()
                        self.region_features.clear()
                    batch = list(islice(samples, 32))
            return Dataset.from_file(str(output), in_memory=False)
        except BaseException:
            output.unlink()
            raise

    def _reference_margin(self, reference, answer, completion, index):
        value = reference.get("value") if isinstance(reference, dict) else None
        alternative = reference.get("alternative") if isinstance(reference, dict) else None
        if type(value) not in (int, float) or abs(value) >= torch.finfo(torch.float32).max or not math.isfinite(value):
            raise ValueError(f"Example {index} requires a finite reference margin")
        if not isinstance(alternative, str) or not alternative.strip():
            raise ValueError(f"Example {index} requires a reference alternative answer")
        if self.official_short_answer:
            alternative = alternative.lstrip()
        gold, other = self.tokenizer.encode(answer), self.tokenizer.encode(alternative)
        if (len(gold) != 1 or len(other) != 1 or gold == other or gold[0] != completion[0]
                or other[0] != self.tokenizer.encode(alternative + "\n\n")[0]):
            raise ValueError(f"Example {index} requires distinct single-token reference answers")
        return float(value), other[0]

    def _example(self, question, answer_prefix, completion, features, max_len, index):
        prefix = numbered_prompt_ids(self.tokenizer, question, [len(feat) for feat in features],
                                     self.image_token_id, self.image_placement)
        if answer_prefix:
            prefix += self.tokenizer.encode(answer_prefix)
        tokens = prefix + completion[:-1]
        if len(tokens) > max_len:
            raise ValueError(f"Vision example {index} requires {len(tokens)} tokens, context fits {max_len}")
        return {"input_ids": tokens, "labels": [-100] * (len(prefix) - 1) + completion}


def counterpart_groups(rows):
    """Locate complete two-row and four-row groups in one local batch."""
    groups = {}
    for index, row in enumerate(rows):
        key = row.get("counterpart_id")
        if key is None:
            continue
        if not isinstance(key, str) or not key:
            raise ValueError("counterpart_id must be a nonempty string or null")
        groups.setdefault(key, []).append(index)
    if any(len(group) not in (2, 4) for group in groups.values()):
        raise ValueError("Each counterpart_id must occur twice or four times in its local batch")
    return list(groups.values())


def counterpart_indices(rows, *, image_only=False):
    """For a four-row group, compare both questions and both image inputs."""
    pairs = []
    for group in counterpart_groups(rows):
        if len(group) == 2:
            pairs.append(group)
        else:
            a, b, c, d = group
            pairs.extend(([a, b], [c, d]))
            if not image_only:
                pairs.extend(([a, c], [b, d]))
    return pairs


def append_counterpart_examples(rows):
    expanded = list(rows)
    pairs = []
    for first, second in counterpart_indices(rows, image_only=True):
        alternatives = [rows[index].get("counterpart_example") for index in (first, second)]
        if any(example is None for example in alternatives):
            raise ValueError("Missing crossed completion for a visual counterpart")
        start = len(expanded)
        expanded.extend(example | {"image_feats": rows[donor]["image_feats"]}
                        for example, donor in zip(alternatives, (second, first), strict=True))
        pairs.append([first, second, start, start + 1])
    return expanded, pairs


def first_answer_difference(first, second):
    """Return the first shared position with two different supervised tokens."""
    for offset, (token_a, token_b) in enumerate(zip(first, second)):
        if token_a != token_b:
            return offset
    raise ValueError("Counterpart completions need different answer tokens at a common position")


def validate_counterpart_rows(rows, tokenizer, batch_size, *, pool_grid=None, official_short_answer=False):
    seen = set()
    sizes = set()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        for indices in counterpart_groups(batch):
            group = [batch[index] for index in indices]
            key = group[0]["counterpart_id"]
            if key in seen:
                raise ValueError(f"Repeated counterpart_id: {key}")
            seen.add(key)
            sizes.add(len(group))
            images = [[(VisionProcessor._image_bytes(image),
                        normalize_image_region(image.get("region")) if isinstance(image, dict) else None)
                       for image in row.get("images") or ()]
                      for row in group]
            questions = [row["question"] for row in group]
            prefixes = [row.get("answer_prefix") or "" for row in group]
            prefix_count = len(set(map(short_answer_prefix, prefixes) if official_short_answer else prefixes))
            if (questions[0] != questions[1] or prefix_count != 1 or not images[0]
                    or len(images[0]) != len(images[1]) or images[0] == images[1]):
                raise ValueError(f"Counterpart {key} needs the same question, answer prefix and image count with different images")
            if len({example_pool_grid(row, pool_grid) for row in group}) != 1:
                raise ValueError(f"Counterpart {key} requires the same visual pooling budget")
            answers = [row["answer"].lstrip() if official_short_answer else row["answer"] for row in group]
            tokens = [tokenizer.encode(answer + "\n\n") for answer in answers]
            first_answer_difference(tokens[0], tokens[1])
            if len(group) == 4:
                if (questions[2] != questions[3] or questions[0] == questions[2]
                        or images[2:] != images[:2]
                        or tokens[0] != tokens[3] or tokens[1] != tokens[2]):
                    raise ValueError(f"Counterpart {key} needs two questions crossed with the same images and opposite answers")
    if not seen:
        raise ValueError("Counterpart loss requires at least one paired example")
    return sorted(sizes)


class ArrowVisionRows:
    """Read cached image features without materializing a Python float for every value."""

    def __init__(self, dataset):
        from pyarrow import types

        if "image_feats" not in dataset.column_names:
            raise ValueError("Direct Arrow feature reads require a native vision feature cache")
        if dataset.format["type"] is not None:
            raise ValueError("Direct Arrow feature reads require the original native cache formatting")
        column = dataset.data.schema.field("image_feats").type
        if (not types.is_list(column) or not types.is_fixed_size_list(column.value_type)
                or not types.is_floating(column.value_type.value_type)):
            raise ValueError("Unexpected Arrow layout for cached image features")
        self.dataset = dataset.with_format("arrow")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row, = self._rows(self.dataset[index])
        return row

    def __getitems__(self, indices):
        return self._rows(self.dataset[indices])

    @staticmethod
    def _rows(table):
        rows = table.drop(["image_feats"]).to_pylist()
        for row, features in zip(rows, table["image_feats"], strict=True):
            matrix = None
            if features.is_valid:
                vectors = features.values
                # The list scalar can start inside a larger Arrow value buffer.
                width = vectors.type.list_size
                if len(vectors):
                    flat = vectors.values.slice(vectors.offset * width, len(vectors) * width)
                    array = flat.to_numpy(zero_copy_only=True).reshape(-1, width)
                    # Match Python-list conversion for both cache precisions.
                    matrix = torch.tensor(array, dtype=torch.get_default_dtype())
                else:
                    matrix = []
            row["image_feats"] = matrix
        return rows


def collate_vision_fields(batch, tokens, image_token_id, feature_width, merge):
    """Pack feature and pixel rows in the same order as their image placeholders."""
    features, pixels, grids = [], [], []
    for index, (item, ids) in enumerate(zip(batch, tokens)):
        cached, pixel, grid = (item.get(key) for key in ("image_feats", "pixel_values", "grid_thw"))
        expected = int((ids == image_token_id).sum())
        if (pixel is None) != (grid is None) or (pixel is not None and cached is not None):
            raise ValueError(f"Example {index} must supply either cached features or pixels and their grid")
        if cached is not None:
            matrix = torch.as_tensor(cached)
            if matrix.shape != (expected, feature_width):
                raise ValueError(f"Example {index} needs cached features of shape {(expected, feature_width)}")
            features.append(matrix)
        elif pixel is not None:
            grid = torch.as_tensor(grid, dtype=torch.long).reshape(-1, 3)
            if merge is not None:
                counts = grid.prod(dim=1) // (merge * merge)
                if not torch.all(grid > 0) or (grid[:, 1:] % merge).any() or int(counts.sum()) != expected:
                    raise ValueError(f"Example {index} has a grid incompatible with its image placeholders")
            pixels.append(torch.as_tensor(pixel))
            grids.append(grid)
        elif expected:
            raise ValueError(f"Example {index} has image placeholders without features or pixels")
    if pixels and features:
        raise ValueError("Use one visual input representation per training batch")
    if pixels:
        return {"pixel_values": torch.cat(pixels), "grid_thw": torch.cat(grids)}
    return {"image_feats": torch.cat(features)} if features else {}
