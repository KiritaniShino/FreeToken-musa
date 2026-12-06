"""Fallback for ``triton.runtime.jit.constexpr_function`` (absent in triton 3.2).

The decorator only marks host-side constexpr helpers for triton's JIT; plain
functions behave the same for those call sites.
"""

import os

try:
    from triton.runtime.jit import constexpr_function
except ImportError:
    # triton 3.2 (the MUSA wheel) refuses to read *any* global from a @triton.jit
    # kernel unless this escape hatch is set; the kernels here call host constexpr
    # helpers (e4m3_native_cx, _bf16x2_mul_native, ...) exactly that way
    os.environ.setdefault("TRITON_ALLOW_NON_CONSTEXPR_GLOBALS", "1")

    def constexpr_function(fn):
        return fn
