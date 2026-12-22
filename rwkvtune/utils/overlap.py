"""Backward passes in a thread of their own, for gradient accumulation."""
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

_held = threading.local()


def _hold_autocast(grad):
    # Leaving the outermost autocast region of any thread clears the process-wide cache of weight casts. A block that is
    # computed again in backward enters and leaves one, in the engine's thread, and the forward pass running meanwhile
    # would cast its weights a second time: their gradients would then be summed in another dtype and order, depending on
    # the threads' timing. A nesting level held for the life of the engine's thread keeps its regions from clearing.
    if not getattr(_held, 'autocast', False):
        torch.autocast_increment_nesting()
        _held.autocast = True


class BackwardThread:
    """``run(loss)`` is ``loss.backward()`` in a thread, one at a time and in the order of the calls, while the caller
    goes on to the next micro-batch's forward pass.

    For steps of several micro-batches on a GPU that runs kernels about as fast as the host launches them: the launches
    of one micro-batch's backward and of the next one's forward overlap. On the GPU nothing overlaps: both threads put
    their kernels on the same stream. The gradients are those of the plain loop, bit for bit: a backward pass starts when
    the one before it has ended, and a forward pass only reads the weights. Memory: the activations of the next forward
    pass grow while this backward pass frees its own.

    ``run`` waits for the backward pass before it, ``wait`` for the last one: call it before the gradients are read. An
    error of a backward pass is raised by the call that waits for it."""

    def __init__(self):
        self._pool, self._last = ThreadPoolExecutor(1, thread_name_prefix='backward'), None

    def run(self, loss):
        self.wait()
        loss.register_hook(_hold_autocast)
        self._last = self._pool.submit(loss.backward)

    def wait(self):
        last, self._last = self._last, None
        if last is not None:
            last.result()
