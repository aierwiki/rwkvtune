"""Which modules a fused path may replace by their weights."""


def is_plain(module, kind) -> bool:
    """``module`` is exactly a ``kind`` and calling it runs its ``forward`` and nothing else, so its weights can be used
    without calling it. Hooks may do anything: DeepSpeed's ZeRO stage 3 gathers a module's weights in them and frees the
    weights again after the call."""
    return type(module) is kind and not (module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
                                         or module._backward_pre_hooks)
