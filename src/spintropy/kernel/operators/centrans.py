"""
Central transition operators of half-integer spins in the
Pauli basis. Syntax:

                   A = centrans(mult, op_type)

Parameters:

    mult    - multiplicity of the spin in question, an
              even positive integer

    op_type - operator type: 'z' for polarisation, '+'
              for raising, '-' for lowering, 'x' and 'y'
              also available

Outputs:

    A       - central transition operator

Translated from centrans.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=centrans.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def centrans(mult: int, op_type: str) -> sps.csc_matrix:
    """
    Central transition operators of half-integer spins.

    Parameters
    ----------
    mult : int
        Multiplicity of the spin in question (even positive integer).

    op_type : str
        Operator type: 'x', 'y', 'z', '+', or '-'.

    Returns
    -------
    a : scipy.sparse.csc_matrix
        Central transition operator as a sparse complex matrix.
    """

    # Check consistency
    _grumble(mult, op_type)
    mult = int(mult)

    # Build CT operator as a sparse matrix, on the two middle levels
    r = mult // 2 - 1
    c = mult // 2

    if op_type == 'x':
        # Sx on central transition
        a = sps.csc_matrix(([0.5 + 0j, 0.5 + 0j], ([r, c], [c, r])), shape=(mult, mult), dtype=complex)

    elif op_type == 'y':
        # Sy on central transition
        a = sps.csc_matrix(([-0.5j, 0.5j], ([r, c], [c, r])), shape=(mult, mult), dtype=complex)

    elif op_type == 'z':
        # Sz on central transition
        a = sps.csc_matrix(([0.5 + 0j, -0.5 + 0j], ([r, c], [r, c])), shape=(mult, mult), dtype=complex)

    elif op_type == '+':
        # S+ on central transition
        a = sps.csc_matrix(([1.0 + 0j], ([r], [c])), shape=(mult, mult), dtype=complex)

    elif op_type == '-':
        # S- on central transition
        a = sps.csc_matrix(([1.0 + 0j], ([c], [r])), shape=(mult, mult), dtype=complex)

    else:
        # Complain and bomb out
        raise ValueError('unknown CT operator type.')

    return a


def _grumble(mult: int, op_type: str) -> None:
    """Consistency enforcement for centrans inputs."""
    if not isinstance(mult, (int, float, np.integer, np.floating)):
        raise ValueError('mult must be an even positive integer.')
    if not np.isscalar(mult) or not np.isreal(mult):
        raise ValueError('mult must be an even positive integer.')
    if mult < 2 or mult % 2 != 0:
        raise ValueError('mult must be an even positive integer.')
    if not isinstance(op_type, str):
        raise ValueError("type must be 'x', 'y', 'z', '+', or '-'.")
    if op_type not in ('x', 'y', 'z', '+', '-'):
        raise ValueError("type must be 'x', 'y', 'z', '+', or '-'.")
