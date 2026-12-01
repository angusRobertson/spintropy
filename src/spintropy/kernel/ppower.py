"""
Computes integer propagator powers via an efficient powers-of-two
based strategy. Syntax:

    P = ppower(spin_system, P, N)

Parameters:

    spin_system - Spinach spin system object

    P   - propagator matrix

    N   - non-negative integer propagator power

Outputs:

    P   - propagator matrix raised to the power of N

Note: the algorithm expands N into binary powers, squares P succes-
      sively, and multiplies only the active powers into the result.
      This avoids explicit repeated multiplication. Propagator pow-
      ers are cleaned up using spin_system['tols']['prop_chop'].

Translated from ppower.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ppower.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import clean_up, mtimes_fallback
from spintropy.kernel.backend import is_gpu, issparse_any, to_gpu

# The bound up to which a double holds every integer exactly
_FLINTMAX = 2.0**53


def ppower(
    spin_system: dict,
    P: np.ndarray | sps.spmatrix,
    N: int | float | np.integer | np.floating | np.ndarray,
) -> np.ndarray | sps.spmatrix:
    """Raises a propagator matrix to a non-negative integer power.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object; only tols['prop_chop'] is read here,
        the rest is consumed by clean_up().
    P : ndarray, scipy sparse matrix, or a GPU array of the active backend
        Square propagator matrix.
    N : int
        Non-negative integer propagator power. A size-one array is
        accepted.

    Returns
    -------
    ndarray, scipy sparse matrix, or a GPU array of the active backend
        The propagator matrix raised to the power of N. A GPU array stays
        on the device, except that the zero power of a sparse one is a
        scipy sparse identity.
    """

    # Check consistency
    _grumble(spin_system, P, N)

    # Convert the step count into a bit-addressable integer
    n_power = int(N.item()) if isinstance(N, np.ndarray) else int(N)

    # Return the identity for the zero power
    # DIV: dce6d11fb0783bb6652508
    if n_power == 0:
        if issparse_any(P):
            return sps.eye(P.shape[0], format='csc')
        else:
            return to_gpu(np.eye(P.shape[0], dtype=P.dtype)) if is_gpu(P) else np.eye(P.shape[0], dtype=P.dtype)

    # First power shortcut
    # DIV: 51e7e8d75459941fb5decd
    if n_power == 1:
        return P

    # Initialise the propagator accumulator
    # DIV: dce6d11fb0783bb6652508
    if issparse_any(P):
        Q = sps.eye(P.shape[0], format='csc')
    else:
        Q = np.eye(P.shape[0], dtype=P.dtype)

    # Put the identity on the device of a GPU propagator, which the product would not do
    # DIV: 4880471d4e9e7374a100a5
    if is_gpu(P):
        Q = to_gpu(Q)

    # Process the binary expansion of the step count
    while n_power > 0:
        # Multiply the current binary power into the result if present
        # DIV: 487fa6a486303a1aed9749
        if n_power & 1:
            Q = clean_up(spin_system, mtimes_fallback(spin_system, Q, P), spin_system['tols']['prop_chop'])

        # Shift to the next binary digit
        n_power = n_power >> 1

        # Square the propagator only if higher powers remain
        # DIV: 487fa6a486303a1aed9749
        if n_power > 0:
            P = clean_up(spin_system, mtimes_fallback(spin_system, P, P), spin_system['tols']['prop_chop'])

    # Return the accumulated propagator power
    return Q


def _grumble(
    spin_system: dict,
    P: np.ndarray | sps.spmatrix,
    N: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for ppower inputs.

    Parameters
    ----------
    spin_system : dict
        Must carry a non-negative real numeric tols['prop_chop'].
    P : ndarray or scipy sparse matrix
        Must be a finite square numeric matrix.
    N : int
        Must be a non-negative real integer.
    """

    # The clean-up tolerance must be reachable, so a tols field that is not a dict is refused
    if (
        not isinstance(spin_system, dict)
        or 'tols' not in spin_system
        or not isinstance(spin_system['tols'], dict)
        or 'prop_chop' not in spin_system['tols']
    ):
        raise ValueError('spin_system.tols.prop_chop must exist.')

    # The clean-up tolerance must be a non-negative real numeric scalar; a
    # NaN passes, because NaN < 0 is false
    prop_chop = _matlab_scalar(spin_system['tols']['prop_chop'])
    if prop_chop is None or prop_chop[0] < 0:
        raise ValueError('spin_system.tols.prop_chop must be a non-negative real number.')

    # P must be a square numeric matrix
    # DIV: 04c76e013d446eb6e562e2
    if not (isinstance(P, np.ndarray) or sps.issparse(P) or is_gpu(P)):
        raise ValueError('P must be a square matrix.')
    if not np.issubdtype(P.dtype, np.number) or P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError('P must be a square matrix.')

    # N must be a real numeric scalar
    n_scalar = _matlab_scalar(N)
    if n_scalar is None:
        raise ValueError('N must be a non-negative real integer.')

    # An integer-class power is whole, finite and bounded by construction, so
    # only its sign is checked; a double-class one is checked on all four
    # DIV: 9dbc0a7f892685111be1c8
    n_value, n_is_integer_class = n_scalar
    if n_is_integer_class:
        if n_value < 0:
            raise ValueError('N must be a non-negative real integer.')
    elif (not _is_whole(n_value)) or (n_value < 0) or (n_value > _FLINTMAX):
        raise ValueError('N must be a non-negative real integer not exceeding flintmax.')

    # P must be finite
    if not _all_finite(P):
        raise ValueError('P must be finite.')


def _matlab_scalar(x: object) -> tuple[int | float, bool] | None:
    """Value and integer-class flag of a real numeric scalar, or None.

    The tests read the TYPE, so a boolean is not numeric and a complex value
    is not real even when its imaginary part is zero; a size-one array is a
    scalar. The flag reports whether the argument has an integer type, which
    decides how the grumble checks the power.
    """

    # A Python bool is an int, but a boolean is not numeric
    if isinstance(x, bool):
        return None

    # Plain Python numbers, int included, count as floating-point values
    if isinstance(x, int):
        return x, False
    if isinstance(x, float):
        return float(x), False

    # NumPy scalars carry their class in their type
    if isinstance(x, np.integer):
        return int(x), True
    if isinstance(x, np.floating):
        return float(x), False

    # A size-one array is a scalar, and its dtype carries the class
    if isinstance(x, np.ndarray) and x.size == 1:
        if np.issubdtype(x.dtype, np.integer):
            return int(x.ravel()[0]), True
        if np.issubdtype(x.dtype, np.floating):
            return float(x.ravel()[0]), False

    return None


def _is_whole(value: int | float) -> bool:
    """True for a finite value that has no fractional part.

    The test reads the VALUE rather than the type, and rejects the
    non-finite values as well.
    """

    # A Python int is finite and whole by construction, and can be far too
    # large to survive a float conversion, so it never reaches numpy
    if isinstance(value, int):
        return True

    return bool(np.isfinite(value)) and float(value) % 1 == 0


def _all_finite(P: np.ndarray | sps.spmatrix) -> bool:
    """True when every element of the array is finite.

    A sparse matrix is tested through its stored values, because its implicit
    zeros are finite by construction and scipy's .size counts stored elements
    rather than all elements.
    """

    # Sparse matrices keep their values in a dense .data buffer
    if issparse_any(P):
        return bool(np.all(np.isfinite(P.data)))

    return bool(np.all(np.isfinite(P)))


# There are six species of deer in Britain,
# all of which make good eating.
#
# Melanie McDonagh,
# in The Spectator
