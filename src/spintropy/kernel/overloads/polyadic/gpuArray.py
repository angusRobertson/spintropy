"""
Uploads all components of a polyadic object to the GPU. In the Python
translation, this is a no-op that returns the polyadic unchanged, since
GPU operations are handled differently in Python (e.g., via CuPy). Syntax:

    p = gpu_array(p)

Parameters:

    p   - Polyadic object

Outputs:

    p   - Polyadic object (unchanged in Python)

Note: GPUs are not good at permuting array dimensions. If you find
      yourself using polyadics, do check that the CPU isn't faster.

Translated from @polyadic/gpuArray.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/gpuArray.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import warnings

if TYPE_CHECKING:
    from spintropy import Polyadic


def gpu_array(p: Polyadic) -> Polyadic:
    """Upload all components of a polyadic to the GPU.

    In the Python translation, this is a no-op that returns the
    polyadic unchanged. GPU acceleration in Python should be handled
    via CuPy or similar libraries at a higher level.

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.

    Returns
    -------
    Polyadic
        The same Polyadic object (unchanged).
    """
    from spintropy import Polyadic

    # Check consistency
    if not isinstance(p, Polyadic):
        raise ValueError('p must be a Polyadic.')

    # Issue a warning about GPU not being available in this translation
    warnings.warn('gpuArray is a no-op in the Python translation. Use CuPy or similar for GPU acceleration.')

    return p
