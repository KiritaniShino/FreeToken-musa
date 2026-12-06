"""Fallback for the GDC (graph-level dependency control) triton intrinsics.

GDC is a newer-triton CUDA feature; triton 3.2 on MUSA has no
``triton.language.extra.cuda``. The no-ops only drop a scheduling hint, not
correctness. Builds with the real intrinsics keep them.
"""

try:
    from triton.language.extra.cuda import gdc_wait, gdc_launch_dependents
except ImportError:
    import triton

    @triton.jit
    def gdc_wait():
        pass

    @triton.jit
    def gdc_launch_dependents():
        pass
