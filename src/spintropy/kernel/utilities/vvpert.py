"""
Van Vleck perturbation theory, following Shavitt and Redmon, but
excluding the quasi-degenerate split. Syntax:

    Ep, G = vvpert(E0, H1, order)

Parameters:

    E0    - eigenvalues of H0, a column vector of real numbers
            (1D numpy array)

    H1    - perturbation, written in the basis that diagonalises
            H0 (2D numpy array, Hermitian)

    order - order of perturbation theory to be used; numerical
            artefacts appear beyond about 10-12 for typical
            problems

Outputs:

    Ep    - eigenvalues of H0+H1 to the specified order,
            a 1D array of reals, not necessarily sorted in
            the same way as the input

    G     - Van Vleck transformation generator, such that
            expm(G) is a square unitary matrix with eigen-
            vectors in columns, in the same order as the
            eigenvalues in Ep

Notes: no degeneracies in H0; H1 must be finite and Hermitian,
       the theory only converges when norm(H1,2) is much smaller
       than the smallest energy gap in H0; complexity is cubic
       both in the order and in the matrix dimension.

Translated from vvpert.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=vvpert.m

"""

from __future__ import annotations

import numpy as np
import scipy.special as spec

from spintropy import add_citation, comm


@add_citation('Shavitt1980', 'Canonical Van Vleck perturbation theory')
def vvpert(
    E0: np.ndarray,
    H1: np.ndarray,
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Van Vleck perturbation theory to the specified order.

    Parameters
    ----------
    E0 : numpy.ndarray
        Eigenvalues of H0, 1D real array of length n.

    H1 : numpy.ndarray
        Perturbation matrix, shape (n, n), finite and Hermitian.

    order : int
        Order of perturbation theory, a positive integer.

    Returns
    -------
    Ep : numpy.ndarray
        Eigenvalues to the specified order, 1D real array.

    G : numpy.ndarray
        Van Vleck transformation generator, shape (n, n).
    """

    # Check consistency
    _grumble(E0, H1, order)

    # Enforce exact hermiticity
    H1 = np.asarray(H1)
    H1 = H1 / 2 + H1.conj().T / 2

    # Flatten E0
    E0 = np.asarray(E0).ravel()

    # Reciprocal energy differences
    # Q[i,j] = 1/(E0[j] - E0[i]), with Q[i,i] = 0
    with np.errstate(divide='ignore', invalid='ignore'):
        Q = 1.0 / (E0[np.newaxis, :] - E0[:, np.newaxis])
    np.fill_diagonal(Q, 0.0)
    if not np.all(np.isfinite(Q)):
        raise ValueError('H0 has degenerate energy levels.')

    # Energy differences
    delta = E0[:, np.newaxis] - E0[np.newaxis, :]

    # Baker-Campbell-Hausdorff coefficients
    bch = 1.0 / spec.factorial(np.arange(0, order + 1))

    # Allocate recursion storage
    # DIV: 6f6afe2ddf725356f9f8a1
    gen_terms: dict[int, np.ndarray] = {}
    ham_terms: dict[int, np.ndarray] = {}
    nested: dict[tuple[int, int], np.ndarray] = {}

    # Compute each perturbation order
    for n in range(1, order + 1):
        # Build higher nested commutators independent of the current generator
        for m in range(2, n + 1):
            block = np.zeros(H1.shape, dtype=H1.dtype)
            for k in range(m - 1, n):
                block = block + comm(nested[m, k], gen_terms[n - k])
            nested[m + 1, n] = block

        # Build the transformed Hamiltonian term without the H0 commutator
        if n == 1:
            block = np.asarray(H1)
        else:
            block = comm(H1, gen_terms[n - 1])
        for m in range(2, n + 1):
            block = block + bch[m] * nested[m + 1, n]

        # Split the term into the effective Hamiltonian and generator
        ham_terms[n] = np.diag(np.diag(block))
        gen_terms[n] = Q * (block - ham_terms[n])

        # Store the first nested commutator for future orders
        nested[2, n] = delta * gen_terms[n]
        if n > 1:
            nested[2, n] = nested[2, n] + comm(H1, gen_terms[n - 1])

    # Sum the energy corrections
    Ep = E0.astype(float)
    for n in range(1, order + 1):
        Ep = Ep + np.real(np.diag(ham_terms[n]))

    # Sum the generator corrections
    G = np.sum(np.stack([gen_terms[n] for n in range(1, order + 1)], axis=2), axis=2)

    return Ep, G


def _grumble(E0: np.ndarray, H1: np.ndarray, order: int) -> None:
    """Consistency enforcement for vvpert inputs."""
    # E0 must be a real vector
    E0_arr = np.asarray(E0)
    if not np.isrealobj(E0_arr) or E0_arr.ndim != 1:
        raise ValueError('E0 must be a real column vector.')

    # H1 must be a square, finite and numerically Hermitian matrix
    H1_arr = np.asarray(H1)
    if (
        H1_arr.ndim != 2
        or H1_arr.shape[0] != H1_arr.shape[1]
        or not np.all(np.isfinite(H1_arr))
        or np.linalg.norm(H1_arr - H1_arr.conj().T, 1) > 1e-10 * np.linalg.norm(H1_arr, 1)
    ):
        raise ValueError('H1 must be a finite Hermitian matrix.')

    # Dimensions of E0 and H1 must be consistent
    if E0_arr.size != H1_arr.shape[0] or E0_arr.size != H1_arr.shape[1]:
        raise ValueError('dimensions of E0 and H1 must be consistent.')

    # Order must be a positive real integer
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError('order must be a positive real integer.')
