"""
Bosonic monomial operators of the following structure:

    B(k,q) = (Cr**k) @ (An**q)

obeying the following commutation relations with the popu-
lation number operator N:

    [N, B(k,q)] = (k-q) * B(k,q)

Syntax:

    B = boson_mono(nlevels)

Parameters:

    nlevels - number of bosonic ladder population
              levels, k and q go from 0 to nlevels-1

Outputs:

    B       - a list with the following numbering map
              between (k,q) and a single index, the
              index counted from one:

                  (0,0)(0,1)(0,2)     (1)(3)(6)
                  (1,0)(1,1)(1,2) <=> (2)(5)(8)
                  (2,0)(2,1)(2,2)     (4)(7)(9)

              the returned list is indexed from 0, so
              subtract one from every number on the right

Translated from boson_mono.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=boson_mono.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import weyl


def boson_mono(nlevels: int | float | np.integer | np.floating | np.ndarray) -> list:
    """Bosonic monomial operators in Spinach serpentine order.

    Parameters
    ----------
    nlevels : int
        Number of bosonic ladder population levels (positive integer).
        A size-one array is accepted.

    Returns
    -------
    b : list
        A list of nlevels**2 sparse complex matrices, ordered by
        increasing total degree k+q and, within a degree, by
        decreasing creation-operator power k.
    """

    # Check consistency, then take the level count as a plain integer so
    # that a size-one array never reaches the loop bounds
    _grumble(nlevels)
    nlevels = int(np.asarray(nlevels).item())

    # Get generators
    a = weyl(nlevels)

    # Powers of the two ladder operators, lowest first
    creation_powers = [sps.eye(nlevels, dtype=complex, format='csc')]
    annihilation_powers = [sps.eye(nlevels, dtype=complex, format='csc')]
    for n in range(1, nlevels):
        creation_powers.append(creation_powers[n - 1] @ a['c'])
        annihilation_powers.append(annihilation_powers[n - 1] @ a['a'])

    # Generate monomials, laid out column-major
    b_grid = []
    for q in range(nlevels):
        for k in range(nlevels):
            b_grid.append(creation_powers[k] @ annihilation_powers[q])

    # Build the serpentine index over the same column-major layout
    rows, cols = np.meshgrid(np.arange(1, nlevels + 1), np.arange(1, nlevels + 1), indexing='ij')
    rows = rows.ravel(order='F')
    cols = cols.ravel(order='F')
    # DIV: 96e1efaa60308bc5585fd5
    idx = np.lexsort((-rows, rows + cols))

    # Arrange
    return [b_grid[n] for n in idx]


def _grumble(nlevels: int | float | np.integer | np.floating | np.ndarray) -> None:
    """Consistency enforcement for boson_mono inputs.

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
