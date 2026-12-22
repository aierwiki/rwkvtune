"""Which rows each process of a training run reads, and in which order."""
import math

import torch.distributed as dist
from torch.utils.data import DistributedSampler, IterableDataset


def _distributed():
    return dist.is_available() and dist.is_initialized()


class RowsByRank(DistributedSampler):
    """A ``DistributedSampler`` that learns its rank at the time the rows are read, and the number of processes as well
    unless it is given: each process takes its share of the rows, every ``num_replicas``-th one from its rank on.

    When a trainer makes its loader the rank is not known yet: ``torch.distributed`` is set up later, by Lightning, in
    every process. A sampler made with the rank known at that time has the rank 0 in every process, and they all read the
    same rows. Without ``torch.distributed`` the rank is ``rank`` and, where it is not given, there is one process."""

    def __init__(self, dataset, num_replicas=None, rank=0, shuffle=True, seed=0, drop_last=False):
        self.dataset, self.shuffle, self.seed, self.drop_last, self.epoch = dataset, shuffle, seed, drop_last, 0
        self._replicas, self._rank = num_replicas, rank

    @property
    def num_replicas(self):
        return self._replicas or (dist.get_world_size() if _distributed() else 1)

    @property
    def rank(self):
        return dist.get_rank() if _distributed() else self._rank

    @property
    def num_samples(self):
        rows, world = len(self.dataset), self.num_replicas
        return math.ceil((rows - world if self.drop_last and rows % world else rows) / world)

    @property
    def total_size(self):
        return self.num_samples * self.num_replicas


class RowsInOrder(RowsByRank):
    """The rows in the order they are in. With several processes each takes its share of them, every ``world``-th row from
    its rank on: a ``DistributedSampler`` that does not shuffle.

    For a loader that is told not to shuffle. Where a strategy runs several processes (DDP, DeepSpeed, with one device as
    well), Lightning puts a ``DistributedSampler`` of its own in the place of the loader's sampler, and for training that
    one shuffles whatever the loader was told: rows given in an order were read in another, a new one every epoch, while
    the trainer said that it did not shuffle. A sampler that is a ``DistributedSampler`` already stays in its place."""

    def __init__(self, dataset):
        super().__init__(dataset, shuffle=False)

    def __iter__(self):
        # What DistributedSampler reads when it does not shuffle, without its list of every row (a long dataset): past the
        # last row it goes on from the first, so that every process reads as many
        rows = len(self.dataset)
        return (i % rows for i in range(self.rank, self.total_size, self.num_replicas))


def sampler_for(dataset, shuffle):
    """The sampler to give the loader of ``dataset``: ``RowsInOrder`` where it is not to shuffle. None, the loader's own,
    where it shuffles (Lightning shares the rows between the processes) and for a stream of rows, which takes no sampler."""
    if shuffle or isinstance(dataset, IterableDataset) or not hasattr(dataset, '__len__'):
        return None
    return RowsInOrder(dataset)
