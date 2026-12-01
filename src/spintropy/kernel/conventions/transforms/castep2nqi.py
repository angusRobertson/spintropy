"""
Converts CASTEP EFG tensor (printed in atomic units) to
NQI 3x3 tensor in Hz that is required by Spinach.

Syntax:

    nqi = castep2nqi(V, Q, I)

Parameters:

    V   - EFG tensor from CASTEP output, a.u. (3x3 matrix)

    Q   - nuclear quadrupole moment, barn

    I   - nuclear spin quantum number

Outputs:

    nqi - 3x3 matrix in Hz, ready for input into the
          create function

Translated from castep2nqi.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=castep2nqi.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def castep2nqi(
    V: np.ndarray, Q: int | float | np.integer | np.floating, I: int | float | np.integer | np.floating
) -> np.ndarray:
    """Converts CASTEP EFG tensor (atomic units) to NQI 3x3 tensor
    in Hz."""

    # Check consistency
    _grumble(V, Q, I)

    # Make the tensor an array, whatever sequence it arrived as
    V = np.asarray(V)

    # Fundamental constants
    efg_atomic = 9.717362e21
    e_charge = 1.60217657e-19
    h_planck = 6.62606957e-34

    # Calculation
    nqi = V * efg_atomic * (Q * 1e-28) * e_charge / (h_planck * 2 * I * (2 * I - 1))

    return nqi


def _grumble(
    V: np.ndarray, Q: int | float | np.integer | np.floating, I: int | float | np.integer | np.floating
) -> None:
    """Input validation for castep2nqi."""

    # All inputs must be numeric
    V_arr = np.asarray(V)
    if not np.issubdtype(V_arr.dtype, np.number):
        raise ValueError('all inputs must be numeric.')
    if not isinstance(Q, (int, float, np.integer, np.floating)) or not isnumeric(Q):
        raise ValueError('all inputs must be numeric.')
    if not isinstance(I, (int, float, np.integer, np.floating)) or not isnumeric(I):
        raise ValueError('all inputs must be numeric.')

    # All inputs must be real
    if np.any(np.iscomplex(V_arr)):
        raise ValueError('all inputs must be real.')
    if np.iscomplex(Q):
        raise ValueError('all inputs must be real.')
    if np.iscomplex(I):
        raise ValueError('all inputs must be real.')

    # V must be a 3x3 matrix
    if V_arr.shape != (3, 3):
        raise ValueError('V argument must be a 3x3 matrix.')

    # Q must be a scalar
    if not np.isscalar(Q):
        raise ValueError('Q argument must have a single element.')

    # I must be integer or half-integer >= 1
    if not np.isscalar(I) or I < 1 or (2 * I + 1) % 1 != 0:
        raise ValueError('I must be an integer or half-integer greater or equal to 1.')
