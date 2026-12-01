"""
Irreducible spherical tensor expansion of central transition
operators of half-integer spins. Syntax:

              (states, coeffs) = ct2ist(mult, op_type)

Parameters:

    mult    - multiplicity of the spin in question, an
              even positive integer

    op_type - operator type: 'z' for polarisation, '+'
              for raising, '-' for lowering

Outputs:

    states  - states, in the Spinach IST basis indexing,
              that contribute to the operator in question;
              use lin2lm to convert to L,M spherical tensor
              indices

    coeffs  - coefficients with which the ISTs enter
              the linear combination

Translated from ct2ist.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ct2ist.m

"""

from __future__ import annotations

import numpy as np

from spintropy import centrans, oper2ist


def ct2ist(mult: int, op_type: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Irreducible spherical tensor expansion of central transition
    operators of half-integer spins.

    Parameters
    ----------
    mult : int
        Multiplicity of the spin in question (even positive integer).

    op_type : str
        Operator type: 'x', 'y', 'z', '+', or '-'.

    Returns
    -------
    states : numpy.ndarray
        States (0-based IST linear indices) that contribute to
        the operator. Use lin2lm to convert to (L, M) indices.

    coeffs : numpy.ndarray
        Coefficients with which the ISTs enter the linear
        combination.
    """

    # Check consistency
    _grumble(mult, op_type)

    # Get the CT operator
    ct_z = centrans(mult, op_type)

    # Run IST expansion
    states, coeffs = oper2ist(ct_z)

    return states, coeffs


def _grumble(mult: int, op_type: str) -> None:
    """Consistency enforcement for ct2ist inputs."""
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
