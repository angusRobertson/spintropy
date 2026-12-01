"""
Gives Python a good smack every time the parallel pool gets its
knickers in a twist. Syntax:

    smack()

This function shuts down the parallel pool, clears the
workspace, clears the GPUs, and makes sure there are no
crashed jobs left over. This function should only be
used from the command line.

Translated from smack.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=smack.m

"""

from __future__ import annotations

import gc

from spintropy.kernel.utilities.parallel import _shutdown_pool

# Guarded CuPy import
try:
    import cupy

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


def smack() -> None:
    """Shuts down the parallel pool, clears the workspace and the GPUs.

    The session pool is terminated, which also kills any task still
    running on it. Unreferenced objects are then collected, which is
    what closes a file handle that nothing holds any more. Finally the
    memory CuPy has cached on every visible device is released.

    Returns
    -------
    None
        The function is called for its effect.
    """

    # Kill the parallel pool
    # DIV: bc6e27c0de406a7833118e
    _shutdown_pool()

    # Clear the workspace
    # DIV: 4bec24208aa2363f2c7fbe
    gc.collect()

    # Reset all GPUs
    # DIV: bf474ea2dc96846d0397dc
    for n in range(_gpu_device_count()):
        with cupy.cuda.Device(n):
            cupy.get_default_memory_pool().free_all_blocks()
            cupy.get_default_pinned_memory_pool().free_all_blocks()


def _gpu_device_count() -> int:
    """The number of GPUs: zero when CuPy is absent or CUDA finds no device.

    Returns
    -------
    int
        The number of CUDA devices CuPy can see.
    """

    # Without CuPy there is no GPU arithmetic to reset
    if not HAS_CUPY:
        return 0

    # Count the devices CUDA can see
    try:
        return int(cupy.cuda.runtime.getDeviceCount())
    except cupy.cuda.runtime.CUDARuntimeError:
        return 0
