"""Which rows each process of a training run reads, and in which order (CPU).

A trainer that is told not to shuffle reads its rows in the order they are in, with several processes as with one. Before
2026-12-23, where a strategy ran several processes (DDP, DeepSpeed, with one device as well), Lightning put a
``DistributedSampler`` of its own in the place of the loader's sampler, and for training that one shuffles whatever the
loader was told: rows given in an order were read in another, a new one every epoch, and the trainer said "DataLoader
shuffle: False". Found with two processes of DeepSpeed (2026-12-23): the first step read the seventh row.

The GRPO trainer shares its prompts between its processes itself. It made the sampler of every process with the rank 0
(the rank is not known where the loader is made): with two devices both read the same half of the prompts, and the other
half was never read."""
import itertools
import pickle
import types

import pytest
import torch
import torch.distributed as dist
from datasets import Dataset
from torch.utils.data import DataLoader, DistributedSampler, IterableDataset, RandomSampler

from rwkvtune.data.order import RowsByRank, RowsInOrder, sampler_for
from rwkvtune.training.pretrain_config import PretrainConfig
from rwkvtune.training.pretrain_trainer import PretrainTrainer
from rwkvtune.training.sft_config import SFTConfig
from rwkvtune.training.sft_trainer import SFTTrainer
from test_training_fixes import tiny_rwkv, token_rows

TRAINERS = {'sft': (SFTTrainer, SFTConfig), 'pretrain': (PretrainTrainer, PretrainConfig)}


def test_the_rows_in_order_are_those_of_a_distributed_sampler_that_does_not_shuffle(monkeypatch):
    for n in (8, 7, 1):
        rows = list(range(n))
        assert list(RowsInOrder(rows)) == rows and len(RowsInOrder(rows)) == n   # one process: as they are
        with monkeypatch.context() as m:
            m.setattr(dist, 'is_initialized', lambda: True)
            for world in (2, 3):
                m.setattr(dist, 'get_world_size', lambda world=world: world)
                shares = []
                for rank in range(world):
                    m.setattr(dist, 'get_rank', lambda rank=rank: rank)
                    sampler = RowsInOrder(rows)
                    sampler.set_epoch(3)   # Lightning tells it the epoch: the order stays
                    want = DistributedSampler(rows, num_replicas=world, rank=rank, shuffle=False)
                    assert list(sampler) == list(want) and len(sampler) == len(want)
                    shares.append(list(sampler))
                assert sorted(set(sum(shares, []))) == rows   # between them, every row
    # a loader that goes to processes that are spawned takes its sampler along
    assert list(pickle.loads(pickle.dumps(RowsInOrder(list(range(5)))))) == list(range(5))


def as_process(m, rank, world):
    """Within the context ``m``: torch.distributed as the process ``rank`` of ``world`` sees it."""
    m.setattr(dist, 'is_initialized', lambda: True)
    m.setattr(dist, 'get_rank', lambda: rank)
    m.setattr(dist, 'get_world_size', lambda: world)


def test_rows_by_rank_are_those_of_a_distributed_sampler_with_the_rank_of_the_process(monkeypatch):
    rows = list(range(10))
    for world in (2, 3):
        for rank in range(world):
            for drop_last in (False, True):
                want = DistributedSampler(rows, num_replicas=world, rank=rank, shuffle=True, seed=7, drop_last=drop_last)
                for given in (world, None):   # the number of processes: given, or learnt with the rank
                    sampler = RowsByRank(rows, num_replicas=given, shuffle=True, seed=7, drop_last=drop_last)   # made before
                    with monkeypatch.context() as m:
                        as_process(m, rank, world)
                        for epoch in (0, 2):
                            sampler.set_epoch(epoch), want.set_epoch(epoch)
                            assert list(sampler) == list(want) and len(sampler) == len(want)
    # without torch.distributed: the rank it is given; and the rows of an epoch are known before the rank is
    assert list(RowsByRank(rows, num_replicas=2, rank=1, shuffle=False)) == [1, 3, 5, 7, 9]
    assert len(RowsByRank(rows, num_replicas=2)) == 5 and len(RowsByRank(rows)) == 10


def test_the_rows_in_order_are_not_listed_before_they_are_read():
    """As the loader's own sampler for rows in order, it holds no list of the rows of a long dataset."""
    class Long:
        def __len__(self):
            return 10 ** 12
    sampler = RowsInOrder(Long())
    assert list(itertools.islice(iter(sampler), 3)) == [0, 1, 2] and len(sampler) == 10 ** 12


def test_which_loaders_get_the_sampler():
    rows = list(range(4))

    class Stream(IterableDataset):
        def __iter__(self):
            return iter(rows)
    assert isinstance(sampler_for(rows, False), RowsInOrder)
    assert sampler_for(rows, True) is None       # shuffled: the loader's own, which Lightning shares between the processes
    assert sampler_for(Stream(), False) is None  # a stream of rows takes no sampler
    assert [int(batch) for batch in DataLoader(Stream(), batch_size=1, sampler=sampler_for(Stream(), False))] == rows


class Stop(Exception):
    pass


def loader_of(kind, out, shuffle, rows=None):
    """The loader that the trainer hands to Lightning, and the trainer."""
    Trainer, Config = TRAINERS[kind]
    config = Config(accelerator='cpu', precision='fp32', ctx_len=16, micro_bsz=1, epoch_count=1, grad_cp=0, num_workers=0,
                    dataloader_shuffle=shuffle, proj_dir=str(out))
    trainer = Trainer(model=tiny_rwkv(), args=config, train_dataset=Dataset.from_list(token_rows(8)) if rows is None else rows,
                      processing_class=types.SimpleNamespace())
    seen = {}

    def fit(module, loader, *args, **kwargs):
        seen['loader'] = loader
        raise Stop
    trainer.trainer.fit = fit
    with pytest.raises(Stop):
        trainer.train()
    return seen['loader'], trainer


@pytest.mark.parametrize('kind', TRAINERS)
def test_a_trainer_that_is_not_to_shuffle_gives_lightning_no_sampler_to_replace(kind, tmp_path, monkeypatch):
    loader, trainer = loader_of(kind, tmp_path / 'ordered', False)
    rows = token_rows(8)
    assert [batch['input_ids'][0].tolist() for batch in loader] == [row['input_ids'] for row in rows]
    # with several processes: Lightning replaces a loader's own sampler, and not this one
    connector = trainer.trainer._data_connector
    monkeypatch.setattr(type(trainer.trainer._accelerator_connector), 'is_distributed', property(lambda self: True))
    assert isinstance(loader.sampler, RowsInOrder)
    assert connector._requires_distributed_sampler(DataLoader(loader.dataset, batch_size=1))
    assert not connector._requires_distributed_sampler(loader)
    shuffled, _ = loader_of(kind, tmp_path / 'shuffled', True)   # as before: Lightning's to share between the processes
    assert isinstance(shuffled.sampler, RandomSampler) and connector._requires_distributed_sampler(shuffled)


def test_pretraining_from_a_stream_of_rows_has_no_sampler(tmp_path):
    """A dataset without a length is read as it comes: a loader cannot be given a sampler for it. (The SFT trainer asks
    for the length of its dataset when it is made, and has never taken a stream.)"""
    try:
        stream = Dataset.from_list(token_rows(4)).to_iterable_dataset()
    except RuntimeError as e:   # it shares memory with loader workers, which is not permitted everywhere (a sandbox)
        pytest.skip(f'no iterable dataset here: {str(e)[:60]}')
    loader, _ = loader_of('pretrain', tmp_path, False, stream)
    assert not isinstance(loader.sampler, DistributedSampler)
    assert [batch['input_ids'][0].tolist() for batch in loader] == [row['input_ids'] for row in token_rows(4)]
    assert torch.is_tensor(next(iter(loader))['labels'])


def grpo_loader(out, monkeypatch, accelerator, devices):
    """The loader that the GRPO trainer hands to Lightning when it is to train on ``devices`` of ``accelerator``."""
    from rwkvtune.training.grpo_config import GRPOConfig
    from rwkvtune.training.grpo_trainer import GRPOTrainer
    tokenizer = types.SimpleNamespace(encode=lambda text: [1, 2], decode=lambda ids: 'x', eos_token_id=0, pad_token_id=0)
    trainer = GRPOTrainer(model=tiny_rwkv(), reward_funcs=lambda prompts, completions, **more: [0.0] * len(completions),
                          args=GRPOConfig(accelerator='cpu', precision='fp32', devices=1, micro_bsz=1, proj_dir=str(out)),
                          train_dataset=Dataset.from_list([{'prompt': str(i), 'input_ids': [1, 2, 3]} for i in range(8)]),
                          processing_class=tokenizer)
    trainer.config.accelerator, trainer.config.devices = accelerator, devices
    seen = {}

    def fit(module, loader, *args, **kwargs):
        seen['loader'] = loader
        raise Stop
    monkeypatch.setattr(trainer, '_create_trainer', lambda: types.SimpleNamespace(fit=fit))   # no GPU is needed for the loader
    with pytest.raises(Stop):
        trainer.train()
    return seen['loader']


def prompts_read(loader):
    return sorted({int(prompt) for batch in loader for prompt in batch['prompts']})


def test_grpo_gives_every_process_its_own_prompts(tmp_path, monkeypatch):
    loader = grpo_loader(tmp_path, monkeypatch, 'gpu', 2)   # made as in every process: before torch.distributed is set up
    assert len(loader) * 2 == len(grpo_loader(tmp_path, monkeypatch, 'gpu', 1))   # the steps of an epoch: half of them each
    shares = []
    for rank in (0, 1):
        with monkeypatch.context() as m:
            as_process(m, rank, 2)
            shares.append(prompts_read(loader))
    assert len(shares[0]) == len(shares[1]) == 4 and sorted(shares[0] + shares[1]) == list(range(8))
    # on the CPU one process trains, whatever the number of devices asked for: it reads every prompt
    assert prompts_read(grpo_loader(tmp_path, monkeypatch, 'cpu', 2)) == list(range(8))
