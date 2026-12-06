from __future__ import annotations

import functools
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@contextmanager
def torch_dtype(dtype: torch.dtype):
    import torch  # real import when used

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def is_musa() -> bool:
    """True when this torch build targets MUSA (Moore Threads GPUs)."""
    import torch

    return getattr(torch.version, "musa", None) is not None


def stream_handle(stream: "torch.cuda.Stream") -> int:
    """Raw stream handle: torch_musa streams expose musa_stream, CUDA ones cuda_stream."""
    handle = getattr(stream, "musa_stream", None)
    return handle if handle is not None else stream.cuda_stream


def nvtx_annotate(name: str, layer_id_field: str | None = None):
    try:
        import torch.cuda.nvtx as nvtx
    except ImportError:
        # torch_musa exposes no torch.cuda.nvtx; keep the annotation a no-op
        def identity(fn):
            return fn

        return identity

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            display_name = name
            if layer_id_field and hasattr(self, layer_id_field):
                display_name = name.format(getattr(self, layer_id_field))
            with nvtx.range(display_name):
                return fn(self, *args, **kwargs)

        return wrapper

    return decorator
