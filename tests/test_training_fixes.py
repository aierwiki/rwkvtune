"""Training-loop fixes on CPU: kernel extension names, optimizer-step LR schedule, weight-decay-free resume steps,
the fused finiteness check before the optimizer step."""
import math
import os
from types import SimpleNamespace

import pytest
import torch

from rwkvtune.models.configuration import RWKVConfig
from rwkvtune.models.rwkv7.model import RWKV7Model
from rwkvtune.models.rwkv7.operators import wkv_loader
from rwkvtune.training.callbacks import TrainingCallback
from rwkvtune.training.sft_config import SFTConfig


def tiny_rwkv(seed=0, vocab=64):
    torch.manual_seed(seed)
    model = RWKV7Model(RWKVConfig(n_layer=2, n_embd=64, vocab_size=vocab, head_size_a=64, dim_att_lora=8,
                                  dim_gate_lora=16, dim_mv_lora=8, dim_ffn=256))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim >= 2:
                p.normal_(std=1.0 if n == 'emb.weight' else 0.3 / p.shape[-1] ** 0.5)
    return model


def token_rows(n, length=16, vocab=64, seed=1):
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(n):
        ids = torch.randint(1, vocab, (length,), generator=g).tolist()
        rows.append({'input_ids': ids, 'labels': ids[1:] + [-100]})
    return rows


def test_the_kernel_of_infinite_context_training_is_built_for_the_cards_that_are_there(monkeypatch):
    """Its flags named the architectures to build for, compute_70 first, which CUDA 13 no longer has: the kernel was not
    built there, and training went on with the PyTorch recurrence after one line of output."""
    for hip in (False, True):
        monkeypatch.setattr(wkv_loader, '_is_hip', lambda: hip)
        flags = wkv_loader._infctx_cuda_cflags()
        assert flags and not any('arch' in flag or 'sm_' in flag for flag in flags)   # 'arch' stops PyTorch's own choice


# ------------------------------------------------------------------------------------------------ 1. kernel names
def test_extension_names_are_package_and_head_size_specific():
    names = {wkv_loader.extension_name(kind, hs) for kind in ('wkv7', 'wkv7s') for hs in (32, 64)}
    assert names == {'rwkvtune_wkv7_h32', 'rwkvtune_wkv7_h64', 'rwkvtune_wkv7s_h32', 'rwkvtune_wkv7s_h64'}
    assert wkv_loader.extension_name('wkv7_infctx') == 'rwkvtune_wkv7_infctx'
    assert all(name.isidentifier() and name not in ('wind_backstepping', 'wkv7s_custom') for name in names)
    assert wkv_loader._namespace_define('rwkvtune_wkv7_h64') == '-DRWKVTUNE_OP_NAMESPACE=rwkvtune_wkv7_h64'
    for bad in (0, -64, 1.5, True):
        with pytest.raises(ValueError):
            wkv_loader.extension_name('wkv7', bad)
    with pytest.raises(ValueError):
        wkv_loader.extension_name('wind_backstepping', 64)


def test_cache_check_looks_where_load_builds(tmp_path, monkeypatch):
    monkeypatch.setenv('TORCH_EXTENSIONS_DIR', str(tmp_path))
    name = wkv_loader.extension_name('wkv7', 64)
    assert not wkv_loader._check_cache_exists(name)
    (tmp_path / name).mkdir(exist_ok=True)
    assert not wkv_loader._check_cache_exists(name)       # a directory without a built library
    (tmp_path / name / f'{name}.so').write_bytes(b'')
    assert wkv_loader._check_cache_exists(name)
    assert not wkv_loader._check_cache_exists(wkv_loader.extension_name('wkv7', 32))
    # without TORCH_EXTENSIONS_DIR: torch's per-Python/accelerator sub-folder of the default root
    monkeypatch.delenv('TORCH_EXTENSIONS_DIR')
    monkeypatch.setattr('torch.utils.cpp_extension.get_default_build_root', lambda: str(tmp_path / 'root'))
    nested = tmp_path / 'root' / 'py3_cu0' / name
    nested.mkdir(parents=True)
    monkeypatch.setattr('torch.utils.cpp_extension._get_build_directory', lambda n, verbose: str(nested))
    assert not wkv_loader._check_cache_exists(name)
    (nested / f'{name}.so').write_bytes(b'')
    assert wkv_loader._check_cache_exists(name)


def test_copies_of_the_package_share_one_build(tmp_path, monkeypatch):
    """The build is named after the kernels' text, the flags and torch, not after where the package lies: two code
    directories with the same kernels do not take turns in recompiling one cache, two with different kernels neither."""
    monkeypatch.setenv('TORCH_EXTENSIONS_DIR', str(tmp_path / 'cache'))
    loads = []
    monkeypatch.setattr('torch.utils.cpp_extension.load', lambda **kw: loads.append(kw))
    for d, text in (('a', 'kernel'), ('b', 'kernel'), ('c', 'other')):
        (tmp_path / d).mkdir()
        (tmp_path / d / 'x.cu').write_text(text)
        (tmp_path / d / 'x.cpp').write_text('op')

    def build(d, flag='-O3'):
        wkv_loader._load_extension('m', [str(tmp_path / d / f) for f in ('x.cu', 'x.cpp')], extra_cflags=[flag])
        return loads[-1]['build_directory'], loads[-1]['sources']

    first, sources = build('a')
    times = [os.stat(f).st_mtime_ns for f in sources]
    assert [open(f).read() for f in sources] == ['kernel', 'op'] and str(tmp_path / 'a') not in ' '.join(sources)
    assert build('b') == (first, sources) and [os.stat(f).st_mtime_ns for f in sources] == times   # nothing to build
    other, copies = build('c')
    assert other != first and open(copies[0]).read() == 'other' and open(sources[0]).read() == 'kernel'
    assert build('a', '-O2')[0] not in (first, other)
    assert not wkv_loader._check_cache_exists('m')
    open(os.path.join(first, 'm.so'), 'w').close()
    assert wkv_loader._check_cache_exists('m') and not wkv_loader._check_cache_exists('n')


def _fake_builds(monkeypatch):
    """Record load() calls and the names the cache check looks for; nothing is compiled."""
    loads, checked = [], []
    monkeypatch.setattr('torch.utils.cpp_extension.load', lambda **kw: loads.append(kw))
    real_check = wkv_loader._check_cache_exists
    monkeypatch.setattr(wkv_loader, '_check_cache_exists', lambda name: checked.append(name) or real_check(name))
    return loads, checked


def test_training_op_builds_and_calls_its_own_namespace(tmp_path, monkeypatch):
    monkeypatch.setenv('TORCH_EXTENSIONS_DIR', str(tmp_path))
    loads, checked = _fake_builds(monkeypatch)
    hs = 48
    name = wkv_loader.extension_name('wkv7', hs)
    # another package's stock library is in the process already
    stock = torch.library.Library('wind_backstepping', 'DEF')
    stock.define('forward(Tensor w) -> ()')
    # stand-in for the compiled library: same schema as cuda/wkv7_op.cpp, CPU kernels
    lib = torch.library.Library(name, 'DEF')
    lib.define('forward(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor(a!) y, Tensor(b!) s, '
               'Tensor(c!) sa) -> ()')
    lib.define('backward(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor dy, Tensor s, Tensor sa, '
               'Tensor(a!) dw, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv, Tensor(e!) dz, Tensor(f!) da) -> ()')

    def forward(w, q, k, v, z, a, y, s, sa):
        y.copy_(v + q)

    def backward(w, q, k, v, z, a, dy, s, sa, dw, dq, dk, dv, dz, da):
        for t in (dw, dk, dz, da):
            t.zero_()
        dq.copy_(dy)
        dv.copy_(dy)

    lib.impl('forward', forward, 'CPU')
    lib.impl('backward', backward, 'CPU')
    try:
        op = wkv_loader.load_cuda_operator_train(hs)
        (kw,) = loads
        assert kw['name'] == name and checked == [name]
        assert f'-DRWKVTUNE_OP_NAMESPACE={name}' in kw['extra_cflags']      # the .cpp registers the namespace
        assert f'-DRWKVTUNE_OP_NAMESPACE={name}' in kw['extra_cuda_cflags']
        assert f'-D_C_={hs}' in kw['extra_cuda_cflags'] and not kw['is_python_module']
        B, T, C = 1, 16, 2 * hs
        q, v = torch.randn(B, T, C, requires_grad=True), torch.randn(B, T, C, requires_grad=True)
        zeros = [torch.zeros(B, T, C) for _ in range(4)]
        y = op(q, zeros[0], zeros[1], v, zeros[2], zeros[3])
        assert torch.equal(y, v.detach().bfloat16() + q.detach().bfloat16())   # the kernel computes in bf16
        y.float().sum().backward()
        assert torch.equal(q.grad, torch.ones_like(q)) and torch.equal(v.grad, torch.ones_like(v))
        assert wkv_loader.load_cuda_operator_train(hs) is op and len(loads) == 1
    finally:
        wkv_loader._cuda_operator_train.pop(hs, None)
        del lib, stock


def test_inference_op_builds_and_calls_its_own_namespace(tmp_path, monkeypatch):
    monkeypatch.setenv('TORCH_EXTENSIONS_DIR', str(tmp_path))
    loads, checked = _fake_builds(monkeypatch)
    hs = 48
    name = wkv_loader.extension_name('wkv7s', hs)
    lib = torch.library.Library(name, 'DEF')
    lib.define('forward_fp32(int B, int T, int C, int H, Tensor(a!) state, Tensor r, Tensor w, Tensor k, Tensor v, '
               'Tensor a, Tensor b, Tensor(b!) y) -> ()')

    def forward_fp32(B, T, C, H, state, r, w, k, v, a, b, y):
        y.copy_(r * 2)
        state.add_(1)

    lib.impl('forward_fp32', forward_fp32, 'CPU')
    try:
        op = wkv_loader.load_cuda_operator_inference(hs)
        (kw,) = loads
        assert kw['name'] == name and checked == [name]
        assert f'-DRWKVTUNE_OP_NAMESPACE={name}' in kw['extra_cflags']
        r = torch.randn(1, 3, 2 * hs)
        state = torch.zeros(1, 2, hs, hs)
        y, new_state = op(r, r, r, r, r, r, state=state, return_state=True)
        assert torch.equal(y, r * 2) and torch.equal(new_state, torch.ones_like(state))
        assert torch.equal(state, torch.zeros_like(state))     # the caller's state is not modified
    finally:
        wkv_loader._cuda_operator_inference.pop(hs, None)
        del lib


def test_every_rank_builds_under_the_lock_without_a_collective(tmp_path, monkeypatch):
    """12-19: the loader used to build on rank 0, then call a global dist.barrier() before the other ranks loaded:
    a deadlock whenever ranks reach their first WKV call at different times (pipeline parallelism; see
    test_wkv_loader_no_collective.py). Now every rank loads under the interprocess build lock, with no collective."""
    monkeypatch.setenv('TORCH_EXTENSIONS_DIR', str(tmp_path))   # the interprocess lock file lives there
    events = []
    monkeypatch.setattr('torch.utils.cpp_extension.load', lambda **kw: events.append(('load', kw['name'])))

    def no_collective(*a, **k):
        raise AssertionError('the operator loader must not call a collective')

    monkeypatch.setattr('torch.distributed.barrier', no_collective)
    for rank in ('0', '2'):
        monkeypatch.setenv('RANK', rank)
        events.clear()
        _, elapsed = wkv_loader._load_extension('rwkvtune_wkv7_h64', [], extra_cflags=['-DX'])
        assert events == [('load', 'rwkvtune_wkv7_h64')] and elapsed >= 0
    assert (tmp_path / '.rwkvtune_wkv7_h64.lock').exists()   # built under the lock


# ------------------------------------------------------------------------------------------------ 2. LR schedule
def schedule_config(**kw):
    base = dict(epoch_count=2, epoch_begin=0, epoch_steps=None, devices=1, warmup_steps=0, lr_init=1.0,
                lr_final=0.1)
    base.update(kw)
    return SimpleNamespace(**base)


def fake_trainer(batches, accumulate=1, max_steps=-1, global_step=0, deepspeed=False):
    return SimpleNamespace(num_training_batches=batches, accumulate_grad_batches=accumulate, max_steps=max_steps,
                           global_step=global_step,
                           strategy=SimpleNamespace(handles_gradient_accumulation=deepspeed))


def position(config, trainer):
    callback = TrainingCallback.__new__(TrainingCallback)
    callback.config = config
    return callback, callback.schedule_position(trainer)


def test_schedule_counts_optimizer_steps_with_accumulation():
    callback, (step, total) = position(schedule_config(), fake_trainer(10, accumulate=4))
    assert (step, total) == (1, 2 * math.ceil(10 / 4))    # Lightning also steps on the final partial window
    _, (step, total) = position(schedule_config(), fake_trainer(10, accumulate=4, global_step=5))
    assert step == total == 6 and callback.lr_at(step, total) == pytest.approx(0.1)
    _, (_, total) = position(schedule_config(), fake_trainer(10, accumulate=4, deepspeed=True))
    assert total == 4                                       # DeepSpeed carries the remainder instead


def test_schedule_ends_at_max_steps_and_uses_per_device_batches():
    callback, (step, total) = position(schedule_config(epoch_count=10), fake_trainer(8, max_steps=5, global_step=4))
    assert (step, total) == (5, 5) and callback.lr_at(step, total) == pytest.approx(0.1)
    # epoch_steps counts batches over all devices; each device runs epoch_steps // devices (= num_training_batches)
    config = schedule_config(epoch_steps=40, devices=4)
    _, (_, total) = position(config, fake_trainer(10))
    assert total == 2 * 10
    _, (_, total) = position(config, fake_trainer(float('inf')))    # iterable data: fall back to the same count
    assert total == 2 * 10
    _, (step, _) = position(schedule_config(epoch_begin=1), fake_trainer(10, accumulate=2, global_step=3))
    assert step == 5 + 3 + 1


def test_warmup_and_cosine_values():
    callback = TrainingCallback.__new__(TrainingCallback)
    callback.config = schedule_config(warmup_steps=4)
    assert callback.lr_at(1, 20) == pytest.approx(0.25)
    assert callback.lr_at(4, 20) == pytest.approx(1.0)
    assert callback.lr_at(12, 20) == pytest.approx(0.1 + 0.9 * 0.5)
    assert callback.lr_at(20, 20) == pytest.approx(0.1)


def test_lr_follows_optimizer_steps_in_a_real_fit(tmp_path):
    from datasets import Dataset
    from lightning.pytorch.callbacks import Callback
    from rwkvtune.training.sft_trainer import SFTTrainer

    class Record(Callback):
        def __init__(self):
            self.batch_lr, self.step_lr = [], []

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            self.batch_lr.append((trainer.global_step, trainer.optimizers[0].param_groups[0]['lr']))

        def on_before_optimizer_step(self, trainer, pl_module, optimizer):
            self.step_lr.append(optimizer.param_groups[0]['lr'])

    config = SFTConfig(accelerator='cpu', precision='fp32', ctx_len=16, micro_bsz=1, epoch_count=2,
                       accumulate_grad_batches=2, warmup_steps=2, lr_init=1e-3, lr_final=1e-4, grad_cp=0,
                       dataloader_shuffle=False, epoch_save=0, save_total_limit=0, proj_dir=str(tmp_path))
    trainer = SFTTrainer(model=tiny_rwkv(), args=config, train_dataset=Dataset.from_list(token_rows(7)),
                         processing_class=SimpleNamespace())
    record = Record()
    trainer.trainer.callbacks.append(record)
    trainer.train()
    callback = next(c for c in trainer.trainer.callbacks if isinstance(c, TrainingCallback))
    total = 2 * math.ceil(7 / 2)                            # 4 optimizer steps per epoch (the last one partial)
    assert trainer.trainer.global_step == total == len(record.step_lr)
    expected = [callback.lr_at(step, total) for step in range(1, total + 1)]
    assert record.step_lr == pytest.approx(expected)
    assert record.step_lr[-1] == pytest.approx(config.lr_final)
    # both micro-batches of a window see the rate of the step they feed
    for global_step, lr in record.batch_lr:
        assert lr == pytest.approx(expected[global_step])


# ------------------------------------------------------------------------------------------------ 6. resume steps
def fit_module(module, rows, max_steps):
    import lightning as pl

    loader = torch.utils.data.DataLoader(
        [{k: torch.tensor(v) for k, v in row.items()} for row in rows], batch_size=1)
    trainer = pl.Trainer(accelerator='cpu', max_steps=max_steps, logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0)
    trainer.fit(module, loader)
    return trainer


def test_dummy_resume_steps_leave_weights_untouched_with_weight_decay():
    from rwkvtune.training.lightning_module import RWKV7LightningModule

    config = SFTConfig(accelerator='cpu', precision='fp32', lr_init=1e-2, weight_decay=0.1, grad_cp=0)
    module = RWKV7LightningModule(config, model=tiny_rwkv())
    module.set_skip_steps(3)
    before = {n: p.detach().clone() for n, p in module.named_parameters()}
    trainer = fit_module(module, token_rows(3), max_steps=3)
    assert trainer.global_step == 3
    changed = [n for n, p in module.named_parameters() if not torch.equal(p, before[n])]
    assert not changed, changed[:4]                         # AdamW decayed emb.weight before the fix
    groups = trainer.optimizers[0].param_groups
    assert [g['lr'] for g in groups] == [config.lr_init] * len(groups)
    assert sorted(g['weight_decay'] for g in groups)[-1] == config.weight_decay

    # real steps after the skipped ones do train
    module = RWKV7LightningModule(config, model=tiny_rwkv())
    module.set_skip_steps(1)
    before = {n: p.detach().clone() for n, p in module.named_parameters()}
    fit_module(module, token_rows(2), max_steps=2)
    assert any(not torch.equal(p, before[n]) for n, p in module.named_parameters())


# ------------------------------------------------------------------------------------------------ 8. fused check
def test_gradient_sanitizer_and_pre_step_checks_share_one_check():
    from rwkvtune.training.lightning_module import RWKV7LightningModule

    module = RWKV7LightningModule(SFTConfig(accelerator='cpu', precision='fp32', grad_cp=0), model=tiny_rwkv())
    clipped = []
    module.clip_gradients = lambda optimizer, gradient_clip_val, gradient_clip_algorithm: clipped.append(
        gradient_clip_val)
    params = [p for p in module.parameters()]
    for p in params:
        p.grad = torch.ones_like(p)
    params[3].grad[0] = float('nan')
    params[5].grad.view(-1)[1] = float('inf')
    module.configure_gradient_clipping(None, 1.0)
    assert torch.equal(params[3].grad, torch.zeros_like(params[3])) and not params[5].grad.any()
    assert all(torch.equal(p.grad, torch.ones_like(p)) for i, p in enumerate(params) if i not in (3, 5))
    assert clipped == [1.0]
    module._pre_step_checks = lambda: [(torch.tensor(True), 'fine'), (torch.tensor(False), 'loss went bad')]
    with pytest.raises(RuntimeError, match='loss went bad'):
        module.configure_gradient_clipping(None, 1.0)
    assert clipped == [1.0]                                 # nothing is clipped or stepped after the error


def test_infctx_dummy_resume_steps_advance_and_leave_weights_untouched():
    """Manual optimization: the dummy steps must step the optimizer or global_step never advances (skips forever)."""
    from rwkvtune.training.lightning_module_infctx import RWKV7InfctxLightningModule

    src = tiny_rwkv()
    config = SFTConfig(accelerator='cpu', precision='fp32', lr_init=1e-2, weight_decay=0.1, grad_cp=0)
    for k in ('n_layer', 'n_embd', 'vocab_size', 'head_size_a', 'dim_ffn', 'dim_att_lora', 'dim_gate_lora',
              'dim_mv_lora'):
        if hasattr(src.config, k):
            setattr(config, k, getattr(src.config, k))
    config.dim_att = src.config.n_embd
    config.ctx_len, config.chunk_ctx = 16, 8
    module = RWKV7InfctxLightningModule(config, model=src)
    module.set_skip_steps(2)
    before = {n: p.detach().clone() for n, p in module.named_parameters()}
    trainer = fit_module(module, token_rows(2), max_steps=2)
    assert trainer.global_step == 2
    changed = [n for n, p in module.named_parameters() if not torch.equal(p, before[n])]
    assert not changed, changed[:4]
