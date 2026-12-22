"""Frozen Qwen3.5-0.8B vision tower for the reader (transformers Qwen3_5VisionModel) and its image processor.
(Ported from the vision RWKV project, ``vrwkv/tower.py``.)

Resolution rule (same for training and inference, decided by the image only):
Qwen pixel budget [min_pixels, max_pixels], by default [448^2, 1344^2] (the reader recipe's values; the trainer's
--max-pixels raises the upper one); images inside keep their size (rounded to 32 px), larger ones are scaled down to
fit. Output per image: merged feature grid [h, w, 1024], one feature per 32x32 pixels (at most max_pixels / 1024).
"""
import glob
import os

import torch
import torch.nn as nn

from rwkvtune.vision.qwen_tower import fuse_rotary, positions

MIN_PIXELS = 448 * 448
MAX_PIXELS = 1344 * 1344


class Tower(nn.Module):
    def __init__(self, qwen_dir, dtype=torch.bfloat16, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
        super().__init__()
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoImageProcessor
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

        cfg = AutoConfig.from_pretrained(qwen_dir)
        self.model = Qwen3_5VisionModel._from_config(cfg.vision_config, torch_dtype=dtype)
        sd = {}
        for f in sorted(glob.glob(os.path.join(qwen_dir, '*.safetensors'))):
            for k, v in load_file(f).items():
                if k.startswith('model.visual.'):
                    sd[k[len('model.visual.'):]] = v.to(dtype)
                elif os.path.basename(f) == 'tower.safetensors':   # exported tower: keys already stripped
                    sd[k] = v.to(dtype)
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (missing[:4], unexpected[:4])
        fuse_rotary(self.model.requires_grad_(False).eval())
        self.merge = cfg.vision_config.spatial_merge_size
        self.out_dim = cfg.vision_config.out_hidden_size
        self.proc = AutoImageProcessor.from_pretrained(qwen_dir)
        self.set_pixels(min_pixels, max_pixels)

    def set_pixels(self, min_pixels, max_pixels):
        """The pixel budget per image (pixel counts) of everything prepared from now on: the processor's resize
        range. Called by __init__, and by the trainer when a resumed checkpoint carries another max_pixels."""
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        self.proc.size = {'shortest_edge': min_pixels, 'longest_edge': max_pixels}
        if hasattr(self.proc, 'min_pixels'):
            self.proc.min_pixels, self.proc.max_pixels = min_pixels, max_pixels

    def train(self, mode=True):  # always frozen / eval
        return super().train(False)

    def grid_size(self, image):
        """Merged grid (h, w) this image will produce, without running the tower: the processor's own resize (the
        smart_resize of its module, with its patch size, merge size and pixel budget), its patch grid, then the merge
        ``forward`` applies. The module of the processor class in use, so it also works with transformers' PIL
        backend (no torchvision), where the torchvision module cannot be imported."""
        import sys
        p, size = self.proc, self.proc.size
        smart_resize = sys.modules[type(p).__module__].smart_resize
        h, w = smart_resize(image.height, image.width, factor=p.patch_size * p.merge_size,
                            min_pixels=size['shortest_edge'], max_pixels=size['longest_edge'])
        return h // p.patch_size // self.merge, w // p.patch_size // self.merge

    def prepare(self, images):
        """CPU preprocessing (safe to run in a worker thread)."""
        return self.proc(images=images, return_tensors='pt')

    @torch.no_grad()
    def forward(self, images, prepared=None):
        """images: list of PIL RGB (or prepared=self.prepare(images)). Returns [h, w, out_dim] grids."""
        if prepared is None:
            if not images:
                return []
            prepared = self.prepare(images)
        batch = prepared
        dev = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        grid = batch['image_grid_thw']
        out = self.model(batch['pixel_values'].to(dev, dtype), **positions(self.model, grid))
        feats = out.pooler_output if hasattr(out, 'pooler_output') and out.pooler_output is not None else out
        sizes = [(int(t), int(h) // self.merge, int(w) // self.merge) for t, h, w in grid.tolist()]
        chunks = feats.split([t * h * w for t, h, w in sizes])
        return [c.view(t, h, w, -1)[0] for c, (t, h, w) in zip(chunks, sizes)]
