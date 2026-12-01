"""
A distortion function that applies no distortion and therefore
has a unit Jacobian.

Syntax:

                       w, J = no_dist(w)

Parameters:

   w         - waveform, a numerical array

Outputs:

   w         - the same waveform as the input

   J         - a sparse unit matrix with the dimension
               matching the vectorisation of the input

Translated from no_dist.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=no_dist.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def no_dist(
    w: np.ndarray, n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM
) -> tuple[np.ndarray, sps.spmatrix | None]:
    """Identity distortion function (no distortion applied).

    Parameters
    ----------
    w : np.ndarray
        Waveform array.
    n_outputs : DistortionOutputs
        WAVEFORM for the waveform alone, JACOBIAN to have the unit
        Jacobian built as well.

    Returns
    -------
    w : np.ndarray
        Unchanged waveform.
    J : sparse matrix or None
        Unit Jacobian, None when n_outputs is WAVEFORM.
    """
    # Check consistency
    _grumble(w)

    # Build a unit Jacobian if asked
    J: sps.spmatrix | None = None
    if n_outputs > 1:
        J = sps.eye(w.size, format='csc')

    return w, J


def _grumble(w: np.ndarray) -> None:
    """Consistency enforcement."""
    if not np.isrealobj(w):
        raise ValueError('w must be an array of reals.')
