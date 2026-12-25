"""Complete checkpoint directory of a reader model, loadable by rwkvtune and rwkvserve.

Layout (config.json "model_type": "rwkv7_vision_reader"):
  config.json            format version, recipe (input format), reader shape, relative paths below
  reader.safetensors     reader weights (moving average by default), incl. prefix, image boundary vectors and
                         image-position LoRA
  text_model/model.pth   the frozen official RWKV-7 weights (copied, or the path to them with --link)
  vision_tower/          tower.safetensors (Qwen3.5 visual weights) + config.json + preprocessor_config.json

python -m rwkvtune.vision.reader.export --ckpt runs/reader/last.pt --rwkv g1m-1.5b.pth --qwen Qwen3.5-0.8B/ --out out/

--rwkv and --qwen also take the text_model/model.pth and the vision_tower/ of such a directory, and the trainer starts from
the whole directory with --init (``as_checkpoint``).
"""
import argparse
import glob
import json
import os
import shutil

import torch

from .model import ReaderRecipe, reader_state_dict
from .modules import Reader

MODEL_TYPE = 'rwkv7_vision_reader'
FORMAT_VERSION = 1


def reader_config(sd, n_layer, d_rwkv, d_vis):
    """Shape of a reader state dict (what Reader / ImageLoRA / ImageBoundary / prefix must be built with).
    'boundary': [opening, closing] image boundary vectors, present only when the reader has them (a reader without
    them is described exactly as before they existed)."""
    heads = sorted(int(k.split('.')[1]) for k in sd if k.startswith('state_heads.') and k.endswith('.weight'))
    cfg = {'rwkv_layers': n_layer, 'd_rwkv': d_rwkv, 'd_vis': d_vis, 'd': sd['vis_in.1.weight'].shape[0],
           'n_refine': 1 + max(int(k.split('.')[1]) for k in sd if k.startswith('refine.')),
           'n_state_heads': len(heads),
           'prefix': int(sd['prefix'].shape[0]) if 'prefix' in sd else 0,
           'lora_rank': int(sd['lora.A_r'].shape[1]) if 'lora.A_r' in sd else 0,
           'ffn_dim': int(sd['lora.A_fv'].shape[2]) if 'lora.A_fv' in sd else 0}
    if 'boundary.open' in sd:
        cfg['boundary'] = [int(sd['boundary.open'].shape[0]), int(sd['boundary.close'].shape[0])]
    if 'look2_lora.A_r' in sd:   # like 'boundary': only when the reader has it
        cfg['look2_lora_rank'], cfg['ffn_dim'] = int(sd['look2_lora.A_r'].shape[1]), int(sd['look2_lora.A_fv'].shape[2])
    if 'changes.out.weight' in sd:
        cfg['changes'] = True
    if 'past' in sd:
        cfg['past'] = True
    return cfg


def build_reader(cfg, state_layers):
    reader = Reader(cfg['rwkv_layers'], cfg['d_rwkv'], cfg['d_vis'], cfg['d'], cfg['n_refine'],
                    state_layers=tuple(state_layers))
    if cfg['prefix']:
        reader.enable_prefix(torch.zeros(cfg['prefix'], cfg['d_rwkv']))
    if cfg.get('boundary'):
        reader.enable_boundary(*(torch.zeros(n, cfg['d_rwkv']) for n in cfg['boundary']))
    if cfg['lora_rank']:
        reader.enable_lora(cfg['rwkv_layers'], cfg['d_rwkv'], cfg['ffn_dim'], cfg['lora_rank'])
    if cfg.get('look2_lora_rank'):
        reader.enable_look2_lora(cfg['rwkv_layers'], cfg['d_rwkv'], cfg['ffn_dim'], cfg['look2_lora_rank'])
    if cfg.get('changes'):
        reader.enable_changes()
    if cfg.get('past'):
        reader.enable_past()
    return reader


def tower_weights(qwen_dir):
    """The vision tower's weights of a Qwen3.5 directory, or of an exported directory's vision_tower/ (names already cut)."""
    from safetensors.torch import load_file
    tower = {}
    for f in sorted(glob.glob(os.path.join(qwen_dir, '*.safetensors'))):
        for k, v in load_file(f).items():
            if k.startswith('model.visual.'):
                tower[k[len('model.visual.'):]] = v
            elif os.path.basename(f) == 'tower.safetensors':
                tower[k] = v
    if not tower:
        raise ValueError(f'{qwen_dir} holds no weights of a Qwen3.5 vision tower')
    return tower


def export(ckpt, rwkv_path, qwen_dir, out, ema=True, link=False, state_layers=(2, 5, 8, 11, 14, 17, 20, 23)):
    from rwkvtune.utils.safetensors_io import save_safetensors
    from transformers import AutoConfig

    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    sd = {k: v.detach().float().contiguous() for k, v in reader_state_dict(ck, ema).items()}
    if any(k.startswith('vocab.') for k in sd):
        raise ValueError('Checkpoints with the experimental vocabulary head are not supported')
    recipe = ReaderRecipe(**ck['recipe']) if 'recipe' in ck else ReaderRecipe(two_look_k=ck['args'].get('two_look', 0))
    recipe.boundary = 'boundary.open' in sd   # the recipe says what the exported weights hold
    recipe.image_changes = 'changes.out.weight' in sd
    base = torch.load(rwkv_path, map_location='cpu', weights_only=True)
    n_layer = 1 + max(int(k.split('.')[1]) for k in base if k.startswith('blocks.'))
    d_rwkv = base['emb.weight'].shape[1]
    del base
    vcfg = AutoConfig.from_pretrained(qwen_dir).vision_config
    cfg = reader_config(sd, n_layer, d_rwkv, vcfg.out_hidden_size)
    reader = build_reader(cfg, state_layers)   # strict shape check before writing anything
    reader.load_state_dict(sd, strict=True)
    tower = tower_weights(qwen_dir)

    os.makedirs(os.path.join(out, 'text_model'), exist_ok=True)
    os.makedirs(os.path.join(out, 'vision_tower'), exist_ok=True)
    save_safetensors(sd, os.path.join(out, 'reader.safetensors'))
    if link:
        text_model = os.path.abspath(rwkv_path)
    else:
        text_model = 'text_model/model.pth'
        shutil.copyfile(rwkv_path, os.path.join(out, text_model))
    save_safetensors(tower, os.path.join(out, 'vision_tower', 'tower.safetensors'))
    for name in ('config.json', 'preprocessor_config.json'):
        shutil.copyfile(os.path.join(qwen_dir, name), os.path.join(out, 'vision_tower', name))
    config = {'model_type': MODEL_TYPE, 'format_version': FORMAT_VERSION, 'text_model': text_model,
              'vision_tower': 'vision_tower', 'reader': 'reader.safetensors', 'recipe': recipe.to_dict(),
              'reader_config': cfg, 'state_layers': list(state_layers),
              'source': {'checkpoint': os.path.abspath(ckpt), 'step': ck.get('step'), 'ema': bool(ema and 'reader_ema' in ck)}}
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    return config


def is_reader_checkpoint(path):
    p = os.path.join(path, 'config.json')
    if not os.path.isfile(p):
        return False
    with open(p) as f:
        return json.load(f).get('model_type') == MODEL_TYPE


def read_config(path):
    with open(os.path.join(path, 'config.json')) as f:
        cfg = json.load(f)
    if cfg.get('model_type') != MODEL_TYPE or cfg.get('format_version') != FORMAT_VERSION:
        raise ValueError(f'{path} is not a {MODEL_TYPE} checkpoint (format {FORMAT_VERSION})')
    return cfg


def resolve(path, rel):
    return rel if os.path.isabs(rel) else os.path.join(path, rel)


def as_checkpoint(path):
    """An exported directory in the form of a training checkpoint, for ``model.load_reader``: its reader weights and its recipe."""
    from safetensors.torch import load_file
    cfg = read_config(path)
    return {'reader': load_file(resolve(path, cfg['reader'])), 'recipe': cfg['recipe'], 'step': (cfg.get('source') or {}).get('step')}


def load_reader_parts(path, device='cpu'):
    """(config, reader module with its weights, recipe, text-model weight path, tower directory)."""
    from safetensors.torch import load_file
    cfg = read_config(path)
    reader = build_reader(cfg['reader_config'], cfg['state_layers'])
    reader.load_state_dict(load_file(resolve(path, cfg['reader'])), strict=True)
    recipe = ReaderRecipe(**cfg['recipe'])
    if recipe.boundary != (reader.boundary is not None):   # the inputs follow the weights: no silent mismatch
        raise ValueError(f'{path}: the recipe says boundary={recipe.boundary}, but the reader weights '
                         f'{"have" if reader.boundary is not None else "have no"} image boundary vectors')
    if recipe.image_changes != (reader.changes is not None):
        raise ValueError(f'{path}: the recipe says image_changes={recipe.image_changes}, but the reader weights '
                         f'{"have" if reader.changes is not None else "do not have"} the comparison of images')
    if bool(recipe.context) != (reader.past is not None):
        raise ValueError(f'{path}: the recipe says context={recipe.context}, but the reader weights '
                         f'{"have" if reader.past is not None else "do not have"} the mark of the conversation')
    return (cfg, reader.to(device).eval().requires_grad_(False), recipe,
            resolve(path, cfg['text_model']), resolve(path, cfg['vision_tower']))


def load_model(path, device='cuda', dtype=torch.bfloat16):
    """VisionReaderRWKV from a complete directory (rwkvtune's stateful generate works on it)."""
    from .model import VisionReaderRWKV
    from .tower import Tower
    from .train import load_frozen_rwkv, official_tokenizer
    cfg, reader, recipe, text_model, tower_dir = load_reader_parts(path, device)
    rwkv = load_frozen_rwkv(text_model, device, dtype)
    tower = Tower(tower_dir, min_pixels=recipe.min_pixels, max_pixels=recipe.max_pixels).to(device)
    return VisionReaderRWKV(rwkv, tower, official_tokenizer(), reader, recipe).eval()


def main():
    ap = argparse.ArgumentParser(description='Export a reader training checkpoint as a complete model directory')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--rwkv', required=True)
    ap.add_argument('--qwen', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--raw', action='store_true', help='raw weights instead of the moving average')
    ap.add_argument('--link', action='store_true', help='refer to the RWKV weights by path instead of copying them')
    args = ap.parse_args()
    cfg = export(args.ckpt, args.rwkv, args.qwen, args.out, ema=not args.raw, link=args.link)
    print(json.dumps({k: cfg[k] for k in ('recipe', 'reader_config', 'source')}, indent=2))


if __name__ == '__main__':
    main()
