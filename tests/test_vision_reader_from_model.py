"""Training that starts from a complete model directory (``--init DIR``, 2026-12-24): the directory ``export`` writes, e.g. a released model, gives the
RWKV weights, the vision tower, the reader's weights and the input format; options given on the command line win. Small random models on the CPU."""
import json
import os

import pytest
import torch

from rwkvtune.vision.reader import ReaderRecipe, export, load_reader, train

from test_vision_reader import tiny_rwkv
from test_vision_reader_boundary import make_model
from test_vision_reader_max_pixels import HI, load, tiny_qwen_dir, tiny_trainer   # noqa: F401

pytestmark = pytest.mark.filterwarnings('ignore:CUDA is not available')
NEED = ['--data', 'unused', '--out', 'o']


@pytest.fixture
def model_dir(tiny_trainer, tmp_path):   # noqa: F811
    """A directory exported from a short run with every optional part of the reader on."""
    tiny_trainer(tmp_path / 'run', '--steps', '2', '--boundary', '--image-changes', '--image-numbers', '1', '--context', '64', '--min-pixels', '672x672')
    rwkv = str(tmp_path / 'rwkv.pth')
    torch.save(tiny_rwkv().state_dict(), rwkv)
    (tmp_path / 'qwen').mkdir()
    export.export(str(tmp_path / 'run' / 'last.pt'), rwkv, tiny_qwen_dir(tmp_path / 'qwen'), str(tmp_path / 'model'), state_layers=(1, 2))
    return str(tmp_path / 'model')


def test_options_come_from_the_directory(model_dir, tmp_path):
    args = train.parse_args([*NEED, '--init', model_dir])
    assert (args.rwkv, args.qwen) == (os.path.join(model_dir, 'text_model/model.pth'), os.path.join(model_dir, 'vision_tower'))
    assert os.path.isfile(args.rwkv) and os.path.isfile(os.path.join(args.qwen, 'tower.safetensors'))
    assert (args.two_look, args.min_pixels, args.max_pixels, args.image_numbers, args.context) == (6, 672 * 672, 1344 * 1344, 1, 64)
    given = train.parse_args([*NEED, f'--init={model_dir}', '--two-look', '8', '--max-pixels', '1792x1792', '--rwkv', 'mine.pth', '--image-numbers', '0'])
    assert (given.two_look, given.max_pixels, given.rwkv, given.image_numbers) == (8, HI, 'mine.pth', 0) and given.qwen == args.qwen
    # a training checkpoint stands for its reader weights only, as before
    plain = train.parse_args([*NEED, '--rwkv', 'r', '--qwen', 'q', '--init', str(tmp_path / 'run' / 'last.pt')])
    assert (plain.rwkv, plain.two_look, plain.min_pixels, plain.context) == ('r', 144, None, 0)


def test_what_is_missing_is_said(model_dir, tmp_path, capsys):
    for bad, said in ((NEED, '--rwkv and --qwen are required'), ([*NEED, '--rwkv', 'r'], '--rwkv and --qwen are required'),
                      ([*NEED, '--init', str(tmp_path / 'run' / 'last.pt')], '--rwkv and --qwen are required'),
                      ([*NEED, '--init', str(tmp_path / 'qwen')], 'is not a rwkv7_vision_reader checkpoint'),
                      ([*NEED, '--init', str(tmp_path / 'run')], 'config.json')):
        with pytest.raises(SystemExit):
            train.parse_args(bad)
        assert said in capsys.readouterr().err


def test_a_strip_order_of_the_directory_needs_no_other_option(model_dir):
    path = os.path.join(model_dir, 'config.json')
    cfg = json.load(open(path))
    cfg['recipe']['reread_strip'] = 4
    json.dump(cfg, open(path, 'w'))
    assert train.parse_args([*NEED, '--init', model_dir]).reread_strip == 4
    with pytest.raises(SystemExit):
        train.parse_args([*NEED, '--rwkv', 'r', '--qwen', 'q', '--reread-strip', '4'])


def test_training_goes_on_from_it(model_dir, tiny_trainer, tmp_path):   # noqa: F811
    """Without a learning rate the run's weights stay the directory's, and its checkpoint has the directory's format."""
    out = tmp_path / 'mine'
    train.main(['--data', 'unused', '--init', model_dir, '--out', str(out), '--steps', '1', '--batch', '4', '--lr', '0', '--ema', '0.9', '--log-every', '1',
                '--workers', '1'])
    ck, base = load(out / 'last.pt'), load(tmp_path / 'run' / 'last.pt')
    assert ck['reader'].keys() == base['reader_ema'].keys()
    for k, v in base['reader_ema'].items():
        assert torch.equal(ck['reader'][k], v), k
    assert ck['recipe'] == base['recipe'] == ReaderRecipe(two_look_k=6, boundary=True, image_numbers=True, image_changes=True, context=64,
                                                          min_pixels=672 * 672).to_dict()

    # and it can be exported again with the frozen parts of the directory it came from
    again = str(tmp_path / 'again')
    export.export(str(out / 'last.pt'), os.path.join(model_dir, 'text_model/model.pth'), os.path.join(model_dir, 'vision_tower'), again, state_layers=(1, 2))
    for part in ('reader.safetensors', 'text_model/model.pth', 'vision_tower/tower.safetensors', 'vision_tower/config.json'):
        assert open(os.path.join(again, part), 'rb').read() == open(os.path.join(model_dir, part), 'rb').read(), part


def test_a_directory_without_a_tower_is_refused(model_dir, tmp_path):
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(ValueError, match='no weights of a Qwen3.5 vision tower'):
        export.tower_weights(str(empty))


def test_reader_weights_of_a_directory(model_dir, tmp_path):
    ck = load(tmp_path / 'run' / 'last.pt')
    model = make_model(tiny_rwkv(), train.official_tokenizer())
    got = load_reader(model, model_dir)
    assert model.recipe.context == 64 and got['step'] == 2 and got['recipe'] == ck['recipe']
    for k, v in model.reader.state_dict().items():
        assert torch.equal(v, ck['reader_ema'][k]), k
