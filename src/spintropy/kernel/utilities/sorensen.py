"""
Sorensen bound for the maximum transfer efficiency between
two states under arbitrary control operators. Equation 186
from https://doi.org/10.1016/0079-6565(89)80006-8. Syntax:

    b = sorensen(rho_init, rho_targ)

Parameters:

    rho_init  - initial density matrix, Hilbert space

    rho_targ  - target density matrix, Hilbert space

Output:

    b         - Sorensen bound

Note: this is an exact unitary bound; the amount reachable
      with realistically available instrumental controls
      may be smaller, see the detailed analysis here:
      https://doi.org/10.1080/00268979909483117

Translated from sorensen.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sorensen.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import add_citation


@add_citation('Sorensen1989', 'Product operator formalism')
@add_citation('Untidt1999', 'Unitary bounds on NMR evolution')
def sorensen(rho_init: np.ndarray | sps.spmatrix, rho_targ: np.ndarray | sps.spmatrix) -> float:
    """Computes the Sorensen bound for transfer efficiency.

    Parameters
    ----------
    rho_init : ndarray or sparse matrix
        Initial density matrix (must be Hermitian).
    rho_targ : ndarray or sparse matrix
        Target density matrix (must be Hermitian, same size).

    Returns
    -------
    float
        Sorensen bound value.
    """

    # Check consistency
    _grumble(rho_init, rho_targ)

    # Convert to dense if sparse
    if sps.issparse(rho_init):
        rho_init = rho_init.toarray()
    if sps.issparse(rho_targ):
        rho_targ = rho_targ.toarray()

    # Diagonalise both matrices
    sigma_init = np.linalg.eigvalsh(rho_init)
    sigma_targ = np.linalg.eigvalsh(rho_targ)

    # Sort eigenvalues
    sigma_init = np.sort(sigma_init)
    sigma_targ = np.sort(sigma_targ)

    # Compute Sorensen bound
    b = np.dot(sigma_init, sigma_targ) / np.real(np.trace(rho_targ @ rho_targ))

    return b


def _grumble(rho_init: np.ndarray | sps.spmatrix, rho_targ: np.ndarray | sps.spmatrix) -> None:
    """Input validation for sorensen."""

    # Look at the operands as they are stored, without densifying
    ri = rho_init if sps.issparse(rho_init) else np.asarray(rho_init)
    rt = rho_targ if sps.issparse(rho_targ) else np.asarray(rho_targ)

    if ri.ndim != 2 or rt.ndim != 2:
        raise ValueError('the inputs must be Hermitian matrices of the same size.')
    if ri.shape[0] != ri.shape[1] or rt.shape[0] != rt.shape[1]:
        raise ValueError('the inputs must be Hermitian matrices of the same size.')
    if ri.shape != rt.shape:
        raise ValueError('the inputs must be Hermitian matrices of the same size.')

    # Exact Hermiticity test, as ishermitian does, keeping a sparse operand sparse
    for operand in (ri, rt):
        if sps.issparse(operand):
            is_hermitian = (operand != operand.conj().T).nnz == 0
        else:
            is_hermitian = np.array_equal(operand, operand.conj().T)
        if not is_hermitian:
            raise ValueError('the inputs must be Hermitian matrices of the same size.')
