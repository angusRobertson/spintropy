"""
Irreducible spherical tensor expansion of a user-specified
bosonic operator product. Syntax:

    (states, coeffs) = bos2ist(prod_spec, nlevels)

Parameters:

    prod_spec - bosonic operator product specification in
                which 'C' stands for creation operator, 'A'
                for annihilation operator and 'N' for the
                population number operator, for example
                'CCAA'

    nlevels   - number of energy levels in the truncated
                bosonic mode

Outputs:

    states    - states, in the Spinach IST basis indexing,
                that contribute to the operator in question;
                use lin2lm to convert to L,M spherical
                tensor indices

    coeffs    - coefficients with which the ISTs enter
                the linear combination

Translated from bos2ist.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=bos2ist.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import oper2ist, weyl


def bos2ist(
    prod_spec: str,
    nlevels: int | float | np.integer | np.floating | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expands a product of bosonic ladder operators over ISTs.

    Parameters
    ----------
    prod_spec : str
        Operator product specification, read left to right, with
        'C' for creation, 'A' for annihilation and 'N' for the
        population number operator.

    nlevels : int
        Number of energy levels in the truncated bosonic mode.
        A size-one array is accepted.

    Returns
    -------
    states : ndarray
        Zero-based Spinach IST linear indices contributing to the
        operator. Use lin2lm to convert to (L, M) indices.

    coeffs : ndarray
        Complex coefficients with which the ISTs enter the linear
        combination, aligned with states.
    """

    # Check consistency
    _grumble(prod_spec, nlevels)

    # Weyl operators
    w = weyl(nlevels)

    # Compute the product, weyl having now vouched for the level count
    nlevels = int(np.asarray(nlevels).item())
    p = sps.eye(nlevels, nlevels, format='csc')
    for n in range(len(prod_spec)):
        if prod_spec[n] == 'C':
            # Creation
            p = p @ w['c']

        elif prod_spec[n] == 'A':
            # Annihilation
            p = p @ w['a']

        elif prod_spec[n] == 'N':
            # Number
            p = p @ w['n']

        else:
            # Complain and bomb out
            raise ValueError('unknown operator specification.')

    # Spherical tensor expansion
    return oper2ist(p)


def _grumble(
    prod_spec: str,
    nlevels: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for bos2ist inputs.

    Parameters
    ----------
    prod_spec : str
        Must be a character string.

    nlevels : int
        Must be a positive real integer.
    """

    # prod_spec must be a character string
    # DIV: 7ee0f684e3562fee7ede36
    if not isinstance(prod_spec, str):
        raise ValueError('prod_spec must be a character string.')

    # nlevels must be a real numeric scalar, a size-one array included
    if not isinstance(nlevels, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('nlevels must be a positive real integer.')
    array = np.asarray(nlevels)
    if not _is_real_numeric(array) or array.size != 1:
        raise ValueError('nlevels must be a positive real integer.')

    # There must be at least one energy level; integrality and finiteness are
    # left to weyl
    if array.ravel()[0] < 1:
        raise ValueError('nlevels must be a positive real integer.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
