"""multi_k per_image_cap (2026-12-19): the multi-image training K. Cap 0 keeps the shared budget exactly as before; a
cap gives every image its own single-image draw, at most cap tokens (the multi-image probe needs more resolution per
image than the shared budget's 441 for 4 images)."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rwkvtune.vision.reader import model as M  # noqa: E402


def old_multi_k(n_features, rng=random, dense=False):
    return M.split_k(M.pick_k(min(sum(n_features), M.LARGEST_IMAGE_FEATURES), rng, dense=dense), n_features)


def test_default_is_the_shared_budget_unchanged():
    for dense in (False, True):
        for seed in range(50):
            feats = [1764, 1764, 900, 400][: 2 + seed % 3]
            a, b = random.Random(seed), random.Random(seed)
            assert M.multi_k(feats, a, dense=dense) == old_multi_k(feats, b, dense=dense)


def test_shared_budget_caps_four_large_images_at_441():
    rng = random.Random(0)
    for _ in range(200):
        ks = M.multi_k([1764] * 4, rng, dense=True)
        assert max(ks) <= 441 and sum(ks) <= 1764


def test_per_image_cap_bounds_and_independent_draws():
    rng = random.Random(1)
    seen = set()
    for _ in range(300):
        feats = [1764, 1764, 1764, 300]
        ks = M.multi_k(feats, rng, dense=True, per_image_cap=1024)
        assert len(ks) == 4 and all(1 <= k <= min(1024, f) for k, f in zip(ks, feats))
        seen.add(tuple(ks[:3]))
    assert any(len(set(t)) > 1 for t in seen)            # images draw independently
    assert any(max(t) > 441 for t in seen)               # above the shared budget's per-image ceiling


def test_per_image_cap_follows_single_image_draws():
    feats = [1764, 900]
    a, b = random.Random(7), random.Random(7)
    got = M.multi_k(feats, a, dense=False, per_image_cap=4096)
    want = [M.pick_k(f, b, dense=False) for f in feats]
    assert got == want


def test_trainer_flag_defaults_to_shared():
    from rwkvtune.vision.reader import train
    base = ['--rwkv', 'x', '--qwen', 'y', '--data', 'z', '--out', 'o']
    assert train.parse_args(base).multi_k_cap == 0
    assert train.parse_args(base + ['--multi-k-cap', '1024']).multi_k_cap == 1024
