"""Question-first vision reader for a frozen RWKV-7 (the 2026-12 vision RWKV project).

The RWKV-7 language model and the Qwen3.5 vision tower stay frozen. A ~110M-parameter reader turns the tower's
features into RWKV input embeddings after reading the question through the frozen model, adds state-channel vectors
and an optional image-position LoRA; all of it acts at image positions only, so text-only inputs are bit-identical
to the base model.

- ``modules``: Reader, ImageLoRA, ImageBoundary (learned vectors at the image delimiters' positions)
- ``model``: VisionReaderRWKV (sequence format, reading, loss, stateful generation), ReaderRecipe
- ``data``: parquet shards, cleaning, weighted mixing, length-aware micro-batches
- ``train``: the trainer (``python -m rwkvtune.vision.reader.train``)
- ``parallel`` / ``pipeline``: data parallel and pipeline parallel (--pp, the RWKV's layers over several GPUs) for it
- ``export``: complete model directories (``python -m rwkvtune.vision.reader.export``), loaded by rwkvserve too
"""
from .modules import K_CHOICES, ImageBoundary, ImageLoRA, Reader
from .model import ReaderRecipe, VisionReaderRWKV, clean_question, load_reader, multi_k, pick_k, sample_images

__all__ = ["K_CHOICES", "ImageBoundary", "ImageLoRA", "Reader", "ReaderRecipe", "VisionReaderRWKV", "clean_question",
           "load_reader", "multi_k", "pick_k", "sample_images"]
