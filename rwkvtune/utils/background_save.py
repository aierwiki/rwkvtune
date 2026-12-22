"""Checkpoints written by a thread: training waits neither for the disk nor for the copy out of the GPU."""
import copy
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch


def save_whole(obj, path):
    """``torch.save`` through a temporary file: ``path`` holds the old checkpoint or the new one, never a part of one."""
    torch.save(obj, f'{path}.tmp')
    os.replace(f'{path}.tmp', path)


def snapshot(obj, copies=None, streams=None):
    """``obj`` with every tensor in its dicts, lists and tuples copied to host memory. Tensors that are the same memory
    stay the same memory, so the file is not larger than one written directly.

    The copies out of a GPU are queued on its current stream like kernels: work queued later may change the tensors,
    and the copies are there once ``streams`` (a set, filled here) have come this far. They go to pinned memory, which
    PyTorch keeps for the next time (5.7 GB took 0.4 s, 3.9 s to ordinary memory)."""
    copies, streams = {} if copies is None else copies, set() if streams is None else streams
    if isinstance(obj, torch.Tensor):
        key = obj.untyped_storage()._cdata, obj.storage_offset(), obj.shape, obj.stride(), obj.dtype
        if key not in copies:
            copies[key] = obj.detach().to('cpu', non_blocking=True, copy=True)
            if obj.is_cuda:
                streams.add(torch.cuda.current_stream(obj.device))
        return copies[key]
    if isinstance(obj, dict):
        new = copy.copy(obj)   # keeps the type, and the version metadata a state dict carries
        for k, v in obj.items():
            new[k] = snapshot(v, copies, streams)
        return new
    if isinstance(obj, (list, tuple)):
        items = [snapshot(v, copies, streams) for v in obj]
        return type(obj)(*items) if hasattr(obj, '_fields') else type(obj)(items)
    return obj


class BackgroundSaver:
    """``save(obj, path)`` writes what ``obj`` holds now; the caller may change its tensors as soon as the call returns.

    One checkpoint at a time: a call first waits for the write before it. Host memory: the size of the checkpoint, kept
    for the next one if its tensors are on a GPU. An error of a write is raised by the next ``save`` or ``wait``; call
    ``wait`` before the file is used and at the end (a normal exit of the interpreter waits as well)."""

    def __init__(self):
        self._pool, self._last = ThreadPoolExecutor(1, thread_name_prefix='checkpoint'), None

    def save(self, obj, path):
        with self.files() as add:
            add(obj, path)

    @contextmanager
    def files(self, done=None):
        """``with saver.files(done) as add: add(obj, path); ...``: the files of one checkpoint. Each ``add`` takes what ``obj``
        holds at that moment. The thread writes the last one first and calls ``done()`` after the first one: a file added
        first, there only once all others are, marks the checkpoint as whole. If the block raises, nothing is written; an
        error of a write leaves out what comes after it, ``done`` included."""
        self.wait()
        streams, parts = set(), []
        yield lambda obj, path: parts.append((snapshot(obj, streams=streams), path))
        self._last = self._pool.submit(self._write, parts, [s.record_event() for s in streams], done)

    @staticmethod
    def _write(parts, events, done):
        for e in events:
            e.synchronize()
        while parts:
            save_whole(*parts.pop())   # (its copies are freed before the next file)
        if done is not None:
            done()

    def wait(self):
        last, self._last = self._last, None
        if last is not None:
            last.result()
