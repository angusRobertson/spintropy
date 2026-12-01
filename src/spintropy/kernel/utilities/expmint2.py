"""
Computes the nested matrix exponential double integral:

    Integrate[expm(-i*A*(T-t))*B*
    Integrate[expm(-i*C*(t-x))*D*expm(-i*E*x),{x,0,t}],{t,0,T}]

This corresponds to the (1,3) block of the exponential of the auxiliary
matrix (http://dx.doi.org/10.1109/TAC.1978.1101743). Syntax:

    I = expmint2(spin_system, A, B, C, D, E, T)

Parameters:

    A,B,C,D,E - square matrices

    T         - upper limit of the outer integral

Output:

    I         - the integral as above

Translated from expmint2.m

MATLAB implementation author(s):

    aditya.dev@weizmann.ac.il
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=expmint2.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, propagator


@add_citation('VanLoan1978', 'Matrix exponential integrals')
def expmint2(
    spin_system: dict,
    A: np.ndarray | sps.spmatrix,
    B: np.ndarray | sps.spmatrix,
    C: np.ndarray | sps.spmatrix,
    D: np.ndarray | sps.spmatrix,
    E: np.ndarray | sps.spmatrix,
    T: int | float | np.integer | np.floating,
) -> np.ndarray | sps.spmatrix:
    """Nested matrix exponential double integral by the auxiliary matrix method.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure, passed through to propagator.
    A, B, C, D, E : ndarray or sparse matrix
        Square matrices, all of the same dimension.
    T : float
        Upper limit of the outer integral.

    Returns
    -------
    I : ndarray or sparse matrix
        The integral, read off as the (1,3) block of the exponentiated
        auxiliary matrix.
    """

    # Check consistency
    _grumble(A, B, C, D, E, T)

    # Zero filler block
    # KEEP: 32585a7f9ceb1b62def855
    Z = sps.csc_matrix((A.shape[0], A.shape[1]))

    # Auxiliary matrix
    auxmat = sps.bmat([[A, -1j * B, Z], [Z, C, -1j * D], [Z, Z, E]], format='csc')

    # Exponentiate the auxiliary matrix
    P = propagator(spin_system, auxmat, T)

    # Build block extractors
    unit_block = sps.eye(A.shape[0], A.shape[1], format='csc')
    BE1 = sps.hstack([unit_block, Z, Z], format='csc')
    BE3 = sps.vstack([Z, Z, unit_block], format='csc')

    # Extract
    I = BE1 @ P @ BE3

    return I


def _grumble(
    A: np.ndarray | sps.spmatrix,
    B: np.ndarray | sps.spmatrix,
    C: np.ndarray | sps.spmatrix,
    D: np.ndarray | sps.spmatrix,
    E: np.ndarray | sps.spmatrix,
    T: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for expmint2 inputs.

    Parameters
    ----------
    A, B, C, D, E : ndarray or sparse matrix
        Must be numeric square matrices of a common dimension.
    T : float
        Must be a real scalar.
    """

    # Every argument must be of a numeric type, the five matrices included
    for argument in (A, B, C, D, E, T):
        if not _is_numeric(argument):
            raise ValueError('all arguments must be numeric.')

    # The five matrices must be two-dimensional
    # DIV: 73d7cdbc2c2170d1835503
    for matrix in (A, B, C, D, E):
        if not (sps.issparse(matrix) or (isinstance(matrix, np.ndarray) and matrix.ndim == 2)):
            raise ValueError('A, B, C, D, E must be matrices.')

    # The five matrices must be square
    for matrix in (A, B, C, D, E):
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError('all matrices must be square.')

    # The five matrices must all have the same dimension
    if len({matrix.shape[0] for matrix in (A, B, C, D, E)}) > 1:
        raise ValueError('all matrices must have the same dimension.')

    # T must be of a real type and must hold exactly one element
    # DIV: 12603db349019b62de7d97
    if isinstance(T, (complex, np.complexfloating)) or not np.isscalar(T):
        raise ValueError('T must be a real scalar.')


def _is_numeric(argument: object) -> bool:
    """True when the argument is of a numeric type.

    Being numeric is a property of the TYPE rather than of the value: it holds
    for integer, floating and complex scalars and arrays, dense or sparse, and
    fails for booleans, strings and lists.

    Parameters
    ----------
    argument : object
        The object under test.

    Returns
    -------
    verdict : bool
        True when the argument is of a numeric type.
    """

    # A bool is not numeric, although Python's bool subclasses int
    if isinstance(argument, (bool, np.bool_)):
        return False

    # Plain and numpy numeric scalars, complex ones included
    if isinstance(argument, (int, float, complex, np.number)):
        return True

    # Dense and sparse arrays are judged by their element type
    if isinstance(argument, np.ndarray) or sps.issparse(argument):
        return bool(np.issubdtype(argument.dtype, np.number))

    return False
