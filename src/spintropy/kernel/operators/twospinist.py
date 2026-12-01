"""
Two-spin irreducible spherical tensor operators. Syntax:

    T = twospinist(spin_system, spin_a, spin_b, indices, op_type)

Parameters:

    spin_a   - number of the first spin (0-based)

    spin_b   - number of the second spin (0-based)

    indices  - two-element list [L, M] containing rank and
               projection index; L=1,2 are available

In Liouville space, op_type can be set to:

    'left'  - produces left side product superoperator

    'right' - produces right side product superoperator

    'comm'  - produces commutation superoperator (default)

    'acomm' - produces anticommutation superoperator

In Hilbert space calculations, the op_type parameter is ig-
nored, and the operator itself is always returned.

Outputs:

    T  - irreducible spherical tensor operator

Translated from twospinist.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=twospinist.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator


def twospinist(
    spin_system: dict,
    spin_a: int,
    spin_b: int,
    indices: list,
    op_type: str = 'comm',
) -> sps.spmatrix:
    """
    Two-spin irreducible spherical tensor operators.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system object.

    spin_a : int
        Index of the first spin (0-based).

    spin_b : int
        Index of the second spin (0-based).

    indices : list or array-like
        Two-element [L, M] with rank and projection index.

    op_type : str, optional
        Superoperator type: 'left', 'right', 'comm', or 'acomm'.
        Default is 'comm'.

    Returns
    -------
    T : sparse matrix
        Irreducible spherical tensor operator (CSC format).
    """

    # Check consistency
    _grumble(spin_system, spin_a, spin_b, indices, op_type)

    L = indices[0]
    M = indices[1]

    # Indexing switches
    if L == 1:
        # Three first rank operators
        if M == +1:
            T = -(1 / 2) * (
                operator(spin_system, ['L+', 'Lz'], [spin_a, spin_b], op_type, 'csc')
                - operator(spin_system, ['Lz', 'L+'], [spin_a, spin_b], op_type, 'csc')
            )

        elif M == 0:
            T = -(1 / 8) * (
                operator(spin_system, ['L+', 'L-'], [spin_a, spin_b], op_type, 'csc')
                - operator(spin_system, ['L-', 'L+'], [spin_a, spin_b], op_type, 'csc')
            )

        elif M == -1:
            T = -(1 / 2) * (
                operator(spin_system, ['L-', 'Lz'], [spin_a, spin_b], op_type, 'csc')
                - operator(spin_system, ['Lz', 'L-'], [spin_a, spin_b], op_type, 'csc')
            )

        else:
            # Complain and bomb out
            raise ValueError('incorrect spherical tensor indices.')

    elif L == 2:
        # Five second rank operators
        if M == +2:
            T = +(1 / 2) * operator(spin_system, ['L+', 'L+'], [spin_a, spin_b], op_type, 'csc')

        elif M == +1:
            T = -(1 / 2) * (
                operator(spin_system, ['Lz', 'L+'], [spin_a, spin_b], op_type, 'csc')
                + operator(spin_system, ['L+', 'Lz'], [spin_a, spin_b], op_type, 'csc')
            )

        elif M == 0:
            T = +np.sqrt(2 / 3) * (
                operator(spin_system, ['Lz', 'Lz'], [spin_a, spin_b], op_type, 'csc')
                - (1 / 4)
                * (
                    operator(spin_system, ['L+', 'L-'], [spin_a, spin_b], op_type, 'csc')
                    + operator(spin_system, ['L-', 'L+'], [spin_a, spin_b], op_type, 'csc')
                )
            )

        elif M == -1:
            T = +(1 / 2) * (
                operator(spin_system, ['Lz', 'L-'], [spin_a, spin_b], op_type, 'csc')
                + operator(spin_system, ['L-', 'Lz'], [spin_a, spin_b], op_type, 'csc')
            )

        elif M == -2:
            T = +(1 / 2) * operator(spin_system, ['L-', 'L-'], [spin_a, spin_b], op_type, 'csc')

        else:
            # Complain and bomb out
            raise ValueError('incorrect spherical tensor indices.')

    else:
        # Complain and bomb out
        raise ValueError('incorrect spherical tensor indices.')

    return T


def _grumble(
    spin_system: dict,
    spin_a: int,
    spin_b: int,
    indices: list,
    op_type: str,
) -> None:
    """Consistency enforcement for twospinist inputs."""
    nspins = spin_system['comp']['nspins']

    if not isinstance(spin_a, (int, np.integer)) or spin_a < 0 or spin_a >= nspins:
        raise ValueError('spin_a must be a non-negative integer smaller than the number of spins in the system.')
    if not isinstance(spin_b, (int, np.integer)) or spin_b < 0 or spin_b >= nspins:
        raise ValueError('spin_b must be a non-negative integer smaller than the number of spins in the system.')
    if spin_a == spin_b:
        raise ValueError('spin_a and spin_b cannot be equal.')
    if not isinstance(op_type, str):
        raise ValueError('type must be a character string.')
    if not hasattr(indices, '__len__') or len(indices) != 2:
        raise ValueError('indices must be a two-element real vector.')
    if not np.isreal(indices[0]) or not np.isreal(indices[1]):
        raise ValueError('indices must be a two-element real vector.')
    if indices[0] not in [1, 2]:
        raise ValueError('spherical ranks other than 1 and 2 are not implemented.')
    if indices[1] != int(indices[1]):
        raise ValueError('projection index must be an integer.')
