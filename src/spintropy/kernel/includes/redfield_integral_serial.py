"""
Bloch-Wangsness-Redfield and Nakajima-Zwanzig integral evaluati-
on, the serial path. This include is called from within the rel-
axation.py theory blocks and follows the notation used in IK's
paper:

    http://dx.doi.org/10.1016/j.jmr.2010.12.004

with the difference that the numerical quadrature method proposed
there has been superseded by the much faster auxiliary matrix me-
thod described in:

    http://dx.doi.org/10.1063/1.4928978

The calling theory block must set rlx_onshell (true selects the
back-rotated kernel that reduces to Redfield theory at zero
shift, false the resolvent kernel of Nakajima-Zwanzig theory)
and rlx_shift (the Laplace evaluation point, Hz); Redfield the-
ory is the on-shell form at zero shift.

This include is called when the calculation is not at the top of
the parallelisation call stack. When it is, the asynchronous
include is called instead.

Translated from redfield_integral_serial.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=redfield_integral_serial.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, cheap_norm, clean_up, report


@add_citation('Kuprov2011', 'Diagonalization-free Redfield relaxation theory')
@add_citation('Goodwin2015', 'Auxiliary matrix formalism')
def redfield_integral_serial(
    spin_system: dict,
    Q: list[list[sps.spmatrix]],
    L0: sps.spmatrix,
    R: sps.spmatrix,
    corrfun: Callable[..., Any],
    expmint: Callable[..., Any],
    rlx_onshell: bool = True,
    rlx_shift: int | float | complex | np.integer | np.floating | np.complexfloating = 0.0,
) -> sps.spmatrix:
    """Evaluates the relaxation integral serially using the auxiliary
    matrix method.

    This function iterates over all spherical rank and projection
    index combinations, computes the correlation function weights
    and rates, and accumulates the Redfield relaxation superoperator.

    Parameters
    ----------
    spin_system : dict
        The Spinach data structure.
    Q : list of list of sparse matrices
        The interaction matrices indexed by spherical rank and
        projection indices. Q[n] is a 2D list (matrix of matrices)
        of size (2*n+1) x (2*n+1), 0-indexed: Q[n][k][m].
    L0 : sparse matrix
        The background Liouvillian.
    R : sparse matrix
        The relaxation superoperator (accumulated in place).
    corrfun : callable
        Correlation function that returns (weights, rates, states)
        given (spin_system, n, k, m, p, q) where indices are
        1-based spherical rank and projection quantum numbers.
    expmint : callable
        Matrix exponential integral function.
    rlx_onshell : bool, optional
        True selects the back-rotated kernel that reduces to Redfield
        theory at zero shift, False the resolvent kernel of
        Nakajima-Zwanzig theory. Defaults to True.
    rlx_shift : complex, optional
        The Laplace evaluation point in Hz. Defaults to 0.0.

    Returns
    -------
    R : sparse matrix
        The updated relaxation superoperator.
    """

    # Sum over spherical ranks
    for n in range(len(Q)):
        # Spherical rank (1-based for corrfun calls)
        rank = n + 1
        rank_dim = 2 * rank + 1

        # Sum over first projection index
        for k in range(rank_dim):
            # Sum over second projection index
            for m in range(rank_dim):
                # Only proceed if necessary
                if cheap_norm(Q[n][k][m]) > 0:
                    # Sum over third projection index
                    for p in range(rank_dim):
                        # Sum over fourth projection index
                        for q in range(rank_dim):
                            # Only proceed if necessary
                            if cheap_norm(Q[n][p][q]) > 0:
                                # Get decay weights and rates for
                                # correlation function (1-based indices)
                                # KEEP: 78b60b16012871f3abb803
                                weights, rates, states = corrfun(
                                    spin_system, rank, k + 1, m + 1, p + 1, q + 1, extract_states=True
                                )

                                # Loop over chemical species
                                for s in range(len(states)):
                                    # Loop over correlation function exponentials
                                    for j in range(len(weights[s])):
                                        # Only proceed if necessary
                                        if abs(weights[s][j]) > 0:
                                            # Set the upper integration limit
                                            # according to the accuracy goal
                                            upper_limit = (
                                                -1.5
                                                * (1.0 / rates[s][j])
                                                * np.log(1.0 / spin_system['tols']['rlx_integration'])
                                            )

                                            # Inform the user
                                            report(
                                                spin_system,
                                                f'integrating L={rank}'
                                                f', k={rank - k:+d}'
                                                f', m={rank - m:+d}'
                                                f', p={rank - p:+d}'
                                                f', q={rank - q:+d}'
                                                f', chemical species {s + 1}...',
                                            )

                                            # Kill the terms in L0 that are irrelevant
                                            # on the time scale of the integration
                                            B = clean_up(
                                                spin_system,
                                                L0,
                                                spin_system['tols']['rlx_integration'] / abs(upper_limit),
                                            )

                                            # Prepare the coupling matrices
                                            A = Q[n][k][m]
                                            C = Q[n][p][q].conj().T
                                            dim = B.shape[0]

                                            # Kernel form and evaluation point
                                            # set by the calling theory
                                            if rlx_onshell:
                                                D = B - 1j * (rates[s][j] - rlx_shift) * sps.eye(dim, format='csc')
                                            else:
                                                D = -1j * (rates[s][j] - rlx_shift) * sps.eye(dim, format='csc')

                                            # Obliterate irrelevant elements
                                            # states[s] is a boolean mask
                                            # KEEP: 7075299679e30825aa8179
                                            mask = states[s]
                                            inv_mask = ~mask
                                            if sps.issparse(A):
                                                # Copy into CSC storage with no duplicate elements
                                                A = A.tocsc(copy=True)
                                                A.sum_duplicates()

                                                # Zero the stored elements inside the masked block, and drop them
                                                in_rows = inv_mask[A.indices]
                                                in_cols = np.repeat(inv_mask, np.diff(A.indptr))
                                                A.data[in_rows & in_cols] = 0
                                                A.eliminate_zeros()
                                            else:
                                                A = A.copy()
                                                A[np.ix_(inv_mask, inv_mask)] = 0

                                            if sps.issparse(B):
                                                # Copy into CSC storage with no duplicate elements
                                                B = B.tocsc(copy=True)
                                                B.sum_duplicates()

                                                # Zero the stored elements inside the masked block, and drop them
                                                in_rows = inv_mask[B.indices]
                                                in_cols = np.repeat(inv_mask, np.diff(B.indptr))
                                                B.data[in_rows & in_cols] = 0
                                                B.eliminate_zeros()
                                            else:
                                                B = B.copy()
                                                B[np.ix_(inv_mask, inv_mask)] = 0

                                            if sps.issparse(C):
                                                # Copy into CSC storage with no duplicate elements
                                                C = C.tocsc(copy=True)
                                                C.sum_duplicates()

                                                # Zero the stored elements inside the masked block, and drop them
                                                in_rows = inv_mask[C.indices]
                                                in_cols = np.repeat(inv_mask, np.diff(C.indptr))
                                                C.data[in_rows & in_cols] = 0
                                                C.eliminate_zeros()
                                            else:
                                                C = C.copy()
                                                C[np.ix_(inv_mask, inv_mask)] = 0

                                            if sps.issparse(D):
                                                # Copy into CSC storage with no duplicate elements
                                                D = D.tocsc(copy=True)
                                                D.sum_duplicates()

                                                # Zero the stored elements inside the masked block, and drop them
                                                in_rows = inv_mask[D.indices]
                                                in_cols = np.repeat(inv_mask, np.diff(D.indptr))
                                                D.data[in_rows & in_cols] = 0
                                                D.eliminate_zeros()
                                            else:
                                                D = D.copy()
                                                D[np.ix_(inv_mask, inv_mask)] = 0

                                            # Compute the integral and clean up to the tolerance
                                            R_int = -weights[s][j] * A @ expmint(spin_system, B, C, D, upper_limit)
                                            R_int = clean_up(spin_system, R_int, 1e-2 * spin_system['tols']['rlx_zero'])

                                            # Add to the total
                                            R = R + R_int

    # Report to the user
    report(spin_system, 'relaxation integral evaluation done.')

    return R
