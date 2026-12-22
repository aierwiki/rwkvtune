"""Backward passes in a thread of their own, for gradient accumulation."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait

import torch

_held = threading.local()
_limited = None   # the BackwardThread with a memory limit that started a backward pass last


def _hold_autocast(grad):
    # Leaving the outermost autocast region of any thread clears the process-wide cache of weight casts. A block that is
    # computed again in backward enters and leaves one, in the engine's thread, and the forward pass running meanwhile
    # would cast its weights a second time: their gradients would then be summed in another dtype and order, depending on
    # the threads' timing. A nesting level held for the life of the engine's thread keeps its regions from clearing.
    if not getattr(_held, 'autocast', False):
        torch.autocast_increment_nesting()
        _held.autocast = True


def pace():
    """A model's forward pass calls this before each block and before its head, where activations are about to be kept:
    it waits while a ``BackwardThread`` with a ``limit`` runs a backward pass and more memory than that is in use."""
    if _limited is not None and torch.is_grad_enabled():
        _limited.pace()


class BackwardThread:
    """``run(loss)`` is ``loss.backward()`` in a thread, one at a time and in the order of the calls, while the caller
    goes on to the next micro-batch's forward pass.

    For steps of several micro-batches on a GPU that runs kernels about as fast as the host launches them: the launches
    of one micro-batch's backward and of the next one's forward overlap. On the GPU nothing overlaps: both threads put
    their kernels on the same stream. The gradients are those of the plain loop, bit for bit: a backward pass starts when
    the one before it has ended, and a forward pass only reads the weights.

    Memory: the activations of the next forward pass grow while this backward pass frees its own, so two micro-batches
    share the GPU, how much of each depends on the threads' timing. limit: bytes of allocated memory above which the
    forward pass waits at its next block until the backward pass has freed enough or has ended (``pace``); None: it
    never waits. Leave room above it for one block's activations and for the logits. ``paused``: seconds spent waiting.

    ``run`` waits for the backward pass before it, ``wait`` for the last one: call it before the gradients are read. An
    error of a backward pass is raised by the call that waits for it."""

    def __init__(self, limit=None):
        self._pool, self._last = ThreadPoolExecutor(1, thread_name_prefix='backward'), None
        self.limit, self.paused = limit, 0.0

    def run(self, loss):
        global _limited
        self.wait()
        loss.register_hook(_hold_autocast)
        self._last = self._pool.submit(loss.backward)
        _limited = None if self.limit is None else self

    def pace(self):
        last, t = self._last, None
        while last is not None and not last.done() and torch.cuda.memory_allocated() > self.limit:
            t = t or time.perf_counter()
            wait([last], timeout=0.001)   # an error of the backward pass is left to ``wait``
        if t is not None:
            self.paused += time.perf_counter() - t

    def wait(self):
        last, self._last = self._last, None
        if last is not None:
            last.result()
