"""
Computes matrix exponential integrals of the following general type:

    Integrate[expm(-i*A*t)*B*expm(i*C*t), {t, 0, T}]

Matrix A must be Hermitian. For further info see the paper by Charles
van Loan (http://dx.doi.org/10.1109/TAC.1978.1101743). Syntax:

    R = expmint(spin_system, A, B, C, T)

Parameters:

    A, B, C - the three matrices involved in the integral

    T       - integration time

Output:

    R       - the resulting integral

Note: the auxiliary matrix method is massively faster than either
      commutator series or diagonalisation.

Note: this is the most memory-intensive stage in a lot of calculations;
      memory recycling is aggressive.

Translated from expmint.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    david.goodwin@inano.au.dk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=expmint.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, propagator, report, clean_up


@add_citation('VanLoan1978', 'Matrix exponential integrals')
def expmint(
    spin_system: dict,
    A: np.ndarray | sps.spmatrix,
    B: np.ndarray | sps.spmatrix,
    C: np.ndarray | sps.spmatrix,
    T: int | float | np.integer | np.floating,
) -> np.ndarray | sps.spmatrix:
    """Computes matrix exponential integral via auxiliary matrix method.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure.
    A : ndarray or sparse matrix
        First Hamiltonian (must be Hermitian).
    B : ndarray or sparse matrix
        Coupling matrix.
    C : ndarray or sparse matrix
        Second Hamiltonian.
    T : float
        Integration time.

    Returns
    -------
    R : ndarray or sparse matrix
        The matrix exponential integral result.
    """

    # Check consistency
    _grumble(A, B, C, T)

    # Zero argument shortcut
    b_nonzeros = B.count_nonzero() if sps.issparse(B) else np.count_nonzero(B)
    if T == 0 or b_nonzeros == 0:
        return sps.csc_matrix((B.shape[0], B.shape[1]))

    # Get dimension
    dim = A.shape[0]

    # Build auxiliary matrix: [[-A, 1i*B], [0*A, -C]]
    # DIV: 37e63aaca57f978ab1a657
    if sps.issparse(A):
        top_left = -A
        top_right = 1j * B
        bot_left = sps.csc_matrix((dim, dim))
        bot_right = -C
        auxmat = sps.bmat([[top_left, top_right], [bot_left, bot_right]], format='csc')
    else:
        A_arr = A.toarray() if sps.issparse(A) else np.asarray(A)
        B_arr = B.toarray() if sps.issparse(B) else np.asarray(B)
        C_arr = C.toarray() if sps.issparse(C) else np.asarray(C)
        auxmat = np.block([[-A_arr, 1j * B_arr], [np.zeros_like(A_arr), -C_arr]])

    # Get block extraction multipliers
    BE1 = sps.diags(np.ones(dim), offsets=0, shape=(2 * dim, dim), format='csc')
    BE2 = sps.diags(np.ones(dim), offsets=-dim, shape=(2 * dim, dim), format='csc')

    # Exponentiate the auxiliary matrix
    auxmat = propagator(spin_system, auxmat, T)

    # Inform the user
    report(spin_system, 'processing auxiliary matrix blocks...')

    # Cut the blocks out
    if sps.issparse(auxmat):
        P = (BE1.T @ auxmat @ BE1).conj().T
        Q = BE1.T @ auxmat @ BE2
    else:
        P = (BE1.T @ auxmat @ BE1.toarray()).conj().T
        Q = BE1.T @ auxmat @ BE2.toarray()

    # Multiply up the blocks
    R = clean_up(spin_system, P @ Q, spin_system['tols']['prop_chop'])

    return R


def _grumble(
    A: np.ndarray | sps.spmatrix,
    B: np.ndarray | sps.spmatrix,
    C: np.ndarray | sps.spmatrix,
    T: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for expmint inputs."""
    for name, mat in [('A', A), ('B', B), ('C', C)]:
        if not (isinstance(mat, np.ndarray) or sps.issparse(mat)):
            raise ValueError('A, B and C arguments must be matrices.')
        if mat.ndim != 2:
            raise ValueError('A, B and C arguments must be matrices.')
    if A.shape != B.shape or B.shape != C.shape:
        raise ValueError('A, B and C matrices must have the same dimension.')
    # Check that A is exactly Hermitian, keeping a sparse A sparse
    if A.shape[0] != A.shape[1]:
        is_hermitian = False
    elif sps.issparse(A):
        is_hermitian = (A != A.conj().T).nnz == 0
    else:
        is_hermitian = np.array_equal(A, A.conj().T)
    if not is_hermitian:
        raise ValueError('A matrix must be Hermitian.')
    if not isinstance(T, (int, float, np.integer, np.floating)) or not np.isreal(T) or not np.isscalar(T):
        raise ValueError('T must be a real scalar.')
