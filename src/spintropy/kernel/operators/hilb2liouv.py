"""
Converts Hilbert space operators into Liouville space super-
operators or state vectors. Syntax:

    L = hilb2liouv(H, conv_type)

Parameters:

    H         - a Hilbert space operator

    conv_type - the type of Liouville space superoperator
                to return:

                    'left' - left side product
                             superoperator

                   'right' - right side product
                             superoperator

                    'comm' - commutation superoperator

                   'acomm' - anticommutation
                             superoperator

                'statevec' - stretches the operator
                             into a state vector

Outputs:

    L         - the resulting superoperator or state vector

Translated from hilb2liouv.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hilb2liouv.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def hilb2liouv(
    h: np.ndarray | sps.spmatrix,
    conv_type: str,
) -> np.ndarray | sps.spmatrix:
    """Convert a Hilbert space operator to a Liouville space
    superoperator or state vector.

    Parameters
    ----------
    h : np.ndarray or sps.spmatrix
        A Hilbert space operator (square matrix, dense or sparse).

    conv_type : str
        The type of conversion to perform. One of:
        'comm'     - commutation superoperator
        'acomm'    - anticommutation superoperator
        'left'     - left side product superoperator
        'right'    - right side product superoperator
        'statevec' - stretches operator into a state vector

    Returns
    -------
    result : sps.spmatrix or np.ndarray
        The resulting superoperator (sparse matrix) or state
        vector (dense array for 'statevec').
    """

    # Check consistency
    _grumble(h, conv_type)

    # Prepare a unit matrix
    dim = h.shape[0]
    unit = sps.eye(dim, dtype=complex, format='csc')

    # Ensure H is sparse for Kronecker products
    if not sps.issparse(h):
        h_sp = sps.csc_matrix(h)
    else:
        h_sp = h

    # Decide how to proceed
    if conv_type == 'comm':
        # Compute a commutation superoperator
        result = sps.kron(unit, h_sp, format='csc') - sps.kron(h_sp.T, unit, format='csc')

    elif conv_type == 'acomm':
        # Compute an anticommutation superoperator
        result = sps.kron(unit, h_sp, format='csc') + sps.kron(h_sp.T, unit, format='csc')

    elif conv_type == 'left':
        # Compute a left side product superoperator
        result = sps.kron(unit, h_sp, format='csc')

    elif conv_type == 'right':
        # Compute a right side product superoperator
        result = sps.kron(h_sp.T, unit, format='csc')

    elif conv_type == 'statevec':
        # Stretch into a state vector (column-major, Fortran order)
        if sps.issparse(h):
            result = h.toarray().flatten(order='F')
        else:
            result = h.flatten(order='F')

    else:
        # Complain and bomb out
        raise ValueError('unknown conversion type specification.')

    return result


def _grumble(
    h: np.ndarray | sps.spmatrix,
    conv_type: str,
) -> None:
    """Consistency enforcement for hilb2liouv function inputs."""

    # H must be a numeric array
    if not isinstance(h, (np.ndarray, sps.spmatrix)):
        raise ValueError('H parameter must be numeric.')

    # conv_type must be a string
    if not isinstance(conv_type, str):
        raise ValueError('conv_type parameter must be a character string.')
