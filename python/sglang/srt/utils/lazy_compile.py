# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Lazy ``torch.compile`` decorator to avoid loading ``torch._dynamo`` /
``torch._inductor`` (~600ms) at module import time when ``SGLANG_FAST_FRONT=1``.
"""

from __future__ import annotations

import functools
import os


def lazy_torch_compile(*c_args, **c_kwargs):
    import torch

    if os.getenv("SGLANG_FAST_FRONT") != "1":
        return torch.compile(*c_args, **c_kwargs)

    def _decorator(fn):
        compiled = None

        @functools.wraps(fn)
        def _wrapper(*args, **kwargs):
            nonlocal compiled
            if compiled is None:
                compiled = torch.compile(fn, *c_args, **c_kwargs)
            return compiled(*args, **kwargs)

        return _wrapper

    if len(c_args) == 1 and callable(c_args[0]) and not c_kwargs:
        fn = c_args[0]
        c_args = ()
        return _decorator(fn)
    return _decorator


def lazy_torch_compiler_disable(fn):
    """Defer ``torch.compiler.disable`` until ``torch._dynamo`` is loaded."""
    import sys

    if os.getenv("SGLANG_FAST_FRONT") != "1" or "torch._dynamo" in sys.modules:
        import torch

        return torch.compiler.disable(fn)

    disabled_fn = None

    @functools.wraps(fn)
    def _lazy_disabled(*args, **kwargs):
        nonlocal disabled_fn
        if "torch._dynamo" in sys.modules:
            if disabled_fn is None:
                import torch

                disabled_fn = torch.compiler.disable(fn)
            return disabled_fn(*args, **kwargs)
        return fn(*args, **kwargs)

    _lazy_disabled._torchdynamo_disable = True
    _lazy_disabled._torchdynamo_disable_msg = None
    _lazy_disabled._torchdynamo_orig_callable = fn
    _lazy_disabled._torchdynamo_wrapper_id = id(_lazy_disabled)
    _lazy_disabled._torchdynamo_disable_recursive = True
    return _lazy_disabled
