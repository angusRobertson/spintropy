"""
Generates sets of vector-covector pairs for the parallel
implementation of the time propagation algorithm described in
http://dx.doi.org/10.1063/1.3679656 (Equation 9). Syntax:

    vec, cov = svd_shrink(spin_system, rho, tol)

Parameters:

    rho   -   density matrix

    tol   -   singular value drop tolerance

Outputs:

    vec   -   vectors as columns of a matrix

    cov   -   covectors as columns of a matrix

Translated from svd_shrink.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=svd_shrink.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, num2str, report


@add_citation('Edwards2012', 'Parallel density matrix propagation')
def svd_shrink(
    spin_system: dict, rho: np.ndarray | sps.spmatrix, tol: int | float | np.integer | np.floating
) -> tuple[np.ndarray, np.ndarray]:
    """Decomposes a density matrix into vector-covector pairs via SVD.

    Parameters
    ----------
    spin_system : dict
        Spinach data object (used for reporting).
    rho : ndarray or sparse matrix
        Square density matrix.
    tol : float
        Singular values below this threshold are dropped.

    Returns
    -------
    vec : ndarray
        Vectors as columns, scaled by sqrt(singular values).
    cov : ndarray
        Covectors as columns, scaled by sqrt(singular values).
    """

    # Check consistency
    _grumble(rho, tol)

    # Convert to dense if sparse
    if sps.issparse(rho):
        rho = rho.toarray()
    else:
        rho = np.array(rho, copy=True)

    # Run the singular value decomposition
    vec, S, VH = np.linalg.svd(rho, full_matrices=True)
    cov = VH.conj().T

    # Get the drop mask
    drop_mask = S < tol

    # Update the user
    report(
        spin_system,
        'dropped ' + num2str(np.sum(drop_mask)) + ' insignificant vector-covector pairs from the density matrix.',
    )

    # Eliminate small singular values
    keep_mask = ~drop_mask
    vec = vec[:, keep_mask]
    cov = cov[:, keep_mask]
    S = S[keep_mask]

    # Spread the coefficients
    sqrt_S = np.sqrt(S)
    vec = vec * sqrt_S[np.newaxis, :]
    cov = cov * sqrt_S[np.newaxis, :]

    return vec, cov


def _grumble(rho: np.ndarray | sps.spmatrix, tol: int | float | np.integer | np.floating) -> None:
    """Input validation for svd_shrink."""

    if sps.issparse(rho):
        m, n = rho.shape
    else:
        rho = np.asarray(rho)
        if rho.ndim != 2:
            raise ValueError('rho must be a square matrix.')
        m, n = rho.shape
    if m != n:
        raise ValueError('rho must be a square matrix.')

    # The numeric-type test is first, so a list or an array is rejected before any comparison
    if (
        not isinstance(tol, (int, float, np.integer, np.floating))
        or not np.isreal(tol)
        or not np.isscalar(tol)
        or not np.isfinite(tol)
        or tol < 0
    ):
        raise ValueError('tol must be a finite non-negative real scalar.')
