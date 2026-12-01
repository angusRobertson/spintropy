"""
Irreducible spherical tensor expansion of specific Zeeman
energy level projectors. Syntax:

    (states, coeffs) = enlev2ist(mult, lvl_num, particle)

Parameters:

    mult    - multiplicity of the spin in question, a
              positive integer

    lvl_num - energy level number, counting from the
              bottom up; the lowest level is number 1
              for spins and for bosons alike

    particle - particle type, 'S' for a spin and 'B'
              for a boson

Outputs:

    states  - states, in the Spinach IST basis indexing,
              that contribute to the operator in question;
              use lin2lm to convert to L,M spherical tensor
              indices

    coeffs  - coefficients with which the ISTs enter
              the linear combination

Translated from enlev2ist.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=enlev2ist.m

"""

from __future__ import annotations

import numpy as np

from spintropy import oper2ist


def enlev2ist(
    mult: int | float | np.integer | np.floating | np.ndarray,
    lvl_num: int | float | np.integer | np.floating | np.ndarray,
    particle: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Irreducible spherical tensor expansion of a specific Zeeman
    energy level projector.

    Parameters
    ----------
    mult : int
        Multiplicity of the spin or the number of levels retained in
        the bosonic mode, a positive integer. A size-one array is
        accepted.

    lvl_num : int
        Energy level number, starting at ONE for the lowest level.
        A size-one array is accepted.

    particle : str
        Particle type, 'S' for a spin and 'B' for a boson. Anything
        else raises.

    Returns
    -------
    states : numpy.ndarray
        Zero-based Spinach IST linear indices contributing to the
        operator. Use lin2lm to convert to (L, M) indices.

    coeffs : numpy.ndarray
        Complex coefficients with which the ISTs enter the linear
        combination, aligned with states.
    """

    # Check consistency, then take both numbers as plain integers so that
    # a size-one array never reaches the shape or the subscript
    _grumble(mult, lvl_num)
    mult = int(np.asarray(mult).item())
    lvl_num = int(np.asarray(lvl_num).item())

    # Energy level projector
    p = np.zeros((mult, mult))

    # A particle type that is not a string matches no branch
    # DIV: b6e5c0c8452d7dd3498bb6
    if not isinstance(particle, str):
        raise ValueError('unknown particle type.')

    # Energy level counting
    if particle == 'S':
        # From the bottom up, and the Zeeman basis runs the other way
        # DIV: c49b059cd9c5368e55ee49
        p[mult - lvl_num, mult - lvl_num] = 1.0

    elif particle == 'B':
        # From the bottom up, and the Fock basis runs the same way
        # DIV: 965d23fc48825794db63be
        p[lvl_num - 1, lvl_num - 1] = 1.0

    else:
        # Complain and bomb out
        raise ValueError('unknown particle type.')

    # Spherical tensor expansion
    return oper2ist(p)


def _grumble(
    mult: int | float | np.integer | np.floating | np.ndarray,
    lvl_num: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for enlev2ist inputs.

    Parameters
    ----------
    mult : int
        Must be a positive integer.

    lvl_num : int
        Must be a real scalar between 1 and mult inclusive.
    """

    # mult must be a real numeric scalar of at least one level, a size-one
    # array included
    if not isinstance(mult, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('mult must be a positive integer.')
    mult_array = np.asarray(mult)
    if not _is_real_numeric(mult_array) or mult_array.size != 1:
        raise ValueError('mult must be a positive integer.')
    mult_value = mult_array.ravel()[0]
    if mult_value < 1:
        raise ValueError('mult must be a positive integer.')

    # Both arguments size or subscript the projector, so neither may be a
    # fraction that would be floored on the way in, nor non-finite
    # DIV: 67e8d2438ca7319e606448
    if not np.isfinite(mult_value) or mult_value != int(mult_value):
        raise ValueError('mult must be a positive integer.')

    # lvl_num must be a real numeric scalar naming an existing level
    if not isinstance(lvl_num, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('the specified Zeeman energy level does not exist.')
    lvl_num_array = np.asarray(lvl_num)
    if not _is_real_numeric(lvl_num_array) or lvl_num_array.size != 1:
        raise ValueError('the specified Zeeman energy level does not exist.')
    lvl_num_value = lvl_num_array.ravel()[0]
    if lvl_num_value < 1 or lvl_num_value > mult_value:
        raise ValueError('the specified Zeeman energy level does not exist.')
    # DIV: 67e8d2438ca7319e606448
    if not np.isfinite(lvl_num_value) or lvl_num_value != int(lvl_num_value):
        raise ValueError('the specified Zeeman energy level does not exist.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
