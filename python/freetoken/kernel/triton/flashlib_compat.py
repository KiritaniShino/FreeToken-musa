"""MUSA compatibility shim for flashlib's slot-cache LRU kernel.

flashlib's ``_num_warps_for`` sizes the block as if a warp were 32 threads, so a
16384-slot cache asks for 16 warps. MUSA warps are 128 threads and a block caps at
1024 threads, so 16 warps is a 2048-thread launch the driver rejects with
``Triton Error [MUSA]: invalid argument``. Cap the warp count to the block limit.
"""
from __future__ import annotations

import importlib

from freetoken.utils.arch import is_musa

MUSA_MAX_WARPS = 8  # 1024-thread blocks / 128-thread warps


def patch_lru_ensure_for_musa() -> None:
    if not is_musa():
        return
    mod = importlib.import_module("flashlib.kernels.slot_cache.triton.lru_ensure")
    if getattr(mod, "_freetoken_musa_warps_patched", False):
        return
    original = mod._num_warps_for

    def _num_warps_for(block_c: int) -> int:
        return min(original(block_c), MUSA_MAX_WARPS)

    mod._num_warps_for = _num_warps_for
    mod._freetoken_musa_warps_patched = True
