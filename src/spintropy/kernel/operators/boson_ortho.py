"""
Orthogonal bosonic monomials calculated from the bosonic
monomial basis produced by boson_mono(nlevels). Gram-Schmidt
orthogonalisation is used without normalisation. Syntax:

    B = boson_ortho(nlevels)

Parameters:

    nlevels - number of bosonic ladder population levels

Outputs:

    B       - a list of orthogonal bosonic monomials, in
              the same serpentine order boson_mono returns

Translated from boson_ortho.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    sarbojoy.das@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=boson_ortho.m

"""

from __future__ import annotations

import numpy as np

from spintropy import boson_mono, hdot


def boson_ortho(nlevels: int | float | np.integer | np.floating | np.ndarray) -> list:
    """Gram-Schmidt orthogonalised bosonic monomials, not normalised.

    Parameters
    ----------
    nlevels : int
        Number of bosonic ladder population levels (positive integer).
        A size-one array is accepted.

    Returns
    -------
    b : list
        A list of nlevels**2 mutually orthogonal sparse complex
        matrices spanning the same space as boson_mono(nlevels).
    """

    # Check consistency, then take the level count as a plain integer so
    # that a size-one array never reaches the callee
    _grumble(nlevels)
    nlevels = int(np.asarray(nlevels).item())

    # Bosonic monomials
    b = boson_mono(nlevels)

    # Gram-Schmidt
    # KEEP: baabf269b3ca5b19ed1396
    for n in range(len(b)):
        for k in range(n):
            b[n] = b[n] - b[k] * (hdot(b[k], b[n]) / hdot(b[k], b[k]))

    return b


def _grumble(nlevels: int | float | np.integer | np.floating | np.ndarray) -> None:
    """Consistency enforcement for boson_ortho inputs.

    Parameters
    ----------
    nlevels : int
        Must be a positive integer.
    """

    # nlevels must be a real numeric scalar, a size-one array included
    if not isinstance(nlevels, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('nlevels must be a positive integer.')
    array = np.asarray(nlevels)
    if not _is_real_numeric(array) or array.size != 1:
        raise ValueError('nlevels must be a positive integer.')

    # nlevels must be a whole number, and there must be at least one level;
    # Inf and NaN fail the whole-number test
    value = array.ravel()[0]
    if not np.isfinite(value) or value != int(value) or value < 1:
        raise ValueError('nlevels must be a positive integer.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
