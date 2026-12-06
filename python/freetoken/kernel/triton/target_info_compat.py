"""MUSA/triton 3.2 fallback for ``triton.language.target_info``.

Triton 3.2 has no target_info module. MUSA has no native fp8/fp4 either, so the
fallback reports no CUDA target and the kernel code takes its emulated paths.
Compilers that ship the real module keep it.
"""

try:
    from triton.language import target_info as target_info
except ImportError:

    class _TargetInfoCompat:
        def is_cuda(self):
            return False

        def is_hip(self):
            return False

        def is_musa(self):
            return False

        def cuda_capability_geq(self, *_):
            return False

    target_info = _TargetInfoCompat()
