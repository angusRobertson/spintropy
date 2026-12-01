"""
Kronecker products involving an Opium object. Syntax:

    c = kron(a, b)

Parameters:

    a, b - Kronecker operands, can be matrices or Opium objects

Outputs:

    c    - resulting product

Translated from @opium/kron.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=opium/kron.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import Opium


def kron(a: Opium | np.ndarray | sps.spmatrix, b: Opium | np.ndarray | sps.spmatrix) -> Opium | sps.spmatrix:
    """Kronecker product involving at least one Opium object.

    When both operands are Opium objects, the result is a
    larger Opium. When one operand is a numeric matrix, the
    Opium is inflated to a sparse identity before computing
    the standard Kronecker product.

    Parameters
    ----------
    a : Opium or np.ndarray or sps.spmatrix
        First Kronecker operand.

    b : Opium or np.ndarray or sps.spmatrix
        Second Kronecker operand.

    Returns
    -------
    Opium or sps.spmatrix
        The Kronecker product result.
    """

    a_is_opium = isinstance(a, Opium)
    b_is_opium = isinstance(b, Opium)

    # When both are opia
    if a_is_opium and b_is_opium:
        # Return a bigger opium
        return Opium(a.dim * b.dim, a.coeff * b.coeff)

    # When A is an opium
    if a_is_opium:
        # Inflate and do the kron
        return sps.kron(a.coeff * sps.eye(a.dim, format='csr'), b)

    # When B is an opium
    if b_is_opium:
        # Inflate and do the kron
        return sps.kron(a, b.coeff * sps.eye(b.dim, format='csr'))

    # Complain and bomb out
    raise ValueError('operands must be either numeric or opium objects.')
