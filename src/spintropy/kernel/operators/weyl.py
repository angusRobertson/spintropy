"""
Weyl boson operators (sparse, see below for normalisation
convention) for a bosonic mode with a user-specified popu-
lation number truncation. Syntax:

    A = weyl(nlevels)

Parameters:

    nlevels - an integer specifying the
              number of population levels

Outputs:

    A['u'] - unit operator

    A['c'] - creation operator

    A['a'] - annihilation operator

    A['n'] - population number operator

Note: the matrices are normalised to obey the following
      relations for all energy level counts

                 A['c'] @ A['a'] == A['n']
                 [A['n'], A['c']] == A['c']
                 [A['n'], A['a']] == -A['a']
                 [A['a'], A['c']] == A['u']

      except for the edge state at which the [A['a'],A['c']]
      element is (1 - nlevels), this is unavoidable.

Note: arrays are declared complex at build time to avoid
      expensive reallocation operations later on.

Translated from weyl.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=weyl.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def weyl(nlevels: int | float | np.integer | np.floating | np.ndarray) -> dict:
    """Weyl boson operators for a truncated bosonic mode.

    Returns a dict with keys 'u', 'c', 'a' and 'n' holding sparse
    complex matrices.

    Parameters
    ----------
    nlevels : int
        Number of population levels in the mode (positive integer).
        A size-one array is accepted.

    Returns
    -------
    a : dict
        Dictionary with sparse complex matrices for the unit ('u'),
        creation ('c'), annihilation ('a') and population number
        ('n') operators, each nlevels x nlevels.
    """

    # Ensure internal consistency, then take the level count as a plain
    # integer so that a size-one array never reaches the matrix builders
    _grumble(nlevels)
    nlevels = int(np.asarray(nlevels).item())

    # Preallocate the output dict
    a = {}

    # Creation operator
    # DIV: 871472a676c5573b5a1f70
    a['c'] = sps.diags(np.sqrt(np.arange(1, nlevels)), -1, shape=(nlevels, nlevels), dtype=complex, format='csc')

    # Number operator
    a['n'] = sps.diags(np.arange(0, nlevels), 0, shape=(nlevels, nlevels), dtype=complex, format='csc')

    # Annihilation operator
    # DIV: 871472a676c5573b5a1f70
    a['a'] = sps.diags(np.sqrt(np.arange(1, nlevels)), +1, shape=(nlevels, nlevels), dtype=complex, format='csc')

    # Unit operator
    a['u'] = sps.eye(nlevels, dtype=complex, format='csc')

    return a


def _grumble(nlevels: int | float | np.integer | np.floating | np.ndarray) -> None:
    """Consistency enforcement for weyl inputs.

    Parameters
    ----------
    nlevels : int
        Must be a positive real integer.
    """

    # nlevels must be a real numeric scalar, a size-one array included
    if not isinstance(nlevels, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('nlevels must be a positive real integer.')
    array = np.asarray(nlevels)
    if not _is_real_numeric(array) or array.size != 1:
        raise ValueError('nlevels must be a positive real integer.')

    # nlevels must be a finite whole number, and there must be at least one level
    value = array.ravel()[0]
    if not np.isfinite(value) or value != int(value) or value < 1:
        raise ValueError('nlevels must be a positive real integer.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    Realness is a property of the dtype, so a complex array with a zero
    imaginary part is not real, and a boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
