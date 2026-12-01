"""
Rayleigh-Schrodinger perturbation theory to arbitrary order, Eqs
2.21-2.23 from Stefan Stoll's PhD thesis, with the typo fixed in
the numerator of Eq 2.21. Syntax:

    Ep, Vp = rspert(E0, H1, order)

Parameters:

    E0    - eigenvalues of H0, a column vector of real
            numbers

    H1    - perturbation, written in the basis that di-
            agonalises H0

    order - order of perturbation theory to be used, 6
            is the sensible maximum

Outputs:

    Ep    - eigenvalues of H0+H1 to the specified order,
            a vector of reals, not necessarily sorted in
            the same way as the input

    Vp    - normalised eigenvectors of H0+H1 to the spe-
            cified order in perturbation theory, a squa-
            re unitary matrix with eigenvectors in cols
            in the same order as the eigenvalues in Ep

Notes: there must be no degeneracies in H0; H1 must be Hermitian,
       the theory only converges when norm(H1, 2) is much smaller
       than the smallest energy gap in H0; numerical artefacts
       appear beyond sixth order; complexity is linear in the or-
       der and cubic in the matrix dimension.

Translated from rspert.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rspert.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import add_citation


@add_citation('Stoll2003', 'Solid-state EPR spectral simulation')
def rspert(E0: np.ndarray, H1: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Rayleigh-Schrodinger perturbation theory to arbitrary order.

    Parameters
    ----------
    E0 : numpy.ndarray
        Eigenvalues of H0, a 1D array of real numbers.
    H1 : numpy.ndarray
        Perturbation matrix written in the H0 eigenbasis. Must be Hermitian.
    order : int
        Order of perturbation theory (positive integer, 6 is sensible max).

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        Ep : perturbed eigenvalues (1D array)
        Vp : normalised perturbed eigenvectors (columns of 2D array)
    """

    # Check consistency
    _grumble(E0, H1, order)

    # A whole-valued float is a normal form of this argument, and the loop
    # bounds below need a Python int
    order = int(np.asarray(order).ravel()[0])

    # Ensure E0 is 1D
    E0 = np.asarray(E0, dtype=float).ravel()
    # Densify a sparse perturbation only here, where the body needs it
    H1 = H1.toarray() if sps.issparse(H1) else np.asarray(H1)

    # Auxiliary arrays
    E = [None] * order
    V = [None] * order

    # Reciprocal energy differences
    # Q[i,j] = 1/(E0[j] - E0[i]), with Q[i,i] = 0
    Q = 1.0 / (E0[np.newaxis, :] - E0[:, np.newaxis])
    np.fill_diagonal(Q, 0.0)
    if not np.all(np.isfinite(Q)):
        raise ValueError('H0 has degenerate energy levels.')

    # First order
    E[0] = np.diag(H1).real.copy()
    V[0] = Q * H1

    # Higher orders
    for k in range(1, order):
        # Expensive
        R = H1 @ V[k - 1]

        # Eigenvalues
        E[k] = np.diag(R).real.copy()

        # Eigenvectors
        V[k] = R.copy()
        for m in range(k):
            V[k] = V[k] - V[k - 1 - m] * E[m][np.newaxis, :]
        V[k] = Q * V[k]

    # Summation
    Ep = E0.copy()
    for n_ord in range(order):
        Ep = Ep + E[n_ord]

    Vp = np.eye(H1.shape[0], dtype=complex)
    for n_ord in range(order):
        Vp = Vp + V[n_ord]

    # Normalisation
    Vp = Vp / np.sqrt(np.sum(np.abs(Vp) ** 2, axis=0))

    return Ep, Vp


def _grumble(E0: np.ndarray, H1: np.ndarray, order: int) -> None:
    """Consistency enforcement for rspert inputs."""

    E0_arr = np.asarray(E0)
    if not np.isrealobj(E0_arr) or E0_arr.ndim > 1 and E0_arr.shape[1] != 1:
        raise ValueError('E0 must be a real column vector.')

    # Test the perturbation for exact Hermitian symmetry, as it is stored
    H1_arr = H1 if sps.issparse(H1) else np.asarray(H1)
    if H1_arr.ndim != 2 or H1_arr.shape[0] != H1_arr.shape[1]:
        raise ValueError('H1 must be a Hermitian matrix.')
    if sps.issparse(H1_arr):
        is_hermitian = (H1_arr != H1_arr.conj().T).nnz == 0
    else:
        is_hermitian = np.array_equal(H1_arr, H1_arr.conj().T)
    if not is_hermitian:
        raise ValueError('H1 must be a Hermitian matrix.')

    E0_flat = E0_arr.ravel()
    if E0_flat.size != H1_arr.shape[0]:
        raise ValueError('dimensions of E0 and H1 must be consistent.')

    # DIV: 6ec9f6b75c8b6390086bec
    order_arr = np.asarray(order)
    if (
        not np.issubdtype(order_arr.dtype, np.number)
        or np.issubdtype(order_arr.dtype, np.complexfloating)
        or order_arr.size != 1
    ):
        raise ValueError('order must be a positive real integer.')
    order_val = order_arr.ravel()[0]
    if not np.isfinite(order_val) or order_val % 1 != 0 or order_val < 1:
        raise ValueError('order must be a positive real integer.')
