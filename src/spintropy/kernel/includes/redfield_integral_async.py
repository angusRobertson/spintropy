"""
Bloch-Wangsness-Redfield and Nakajima-Zwanzig integral evaluation,
the asynchronous parallel path. This include is called from within
the relaxation.py theory blocks and follows the notation used in
IK's paper:

    http://dx.doi.org/10.1016/j.jmr.2010.12.004

with the difference that the numerical quadrature method proposed
there has been superseded by the much faster auxiliary matrix me-
thod described in:

    http://dx.doi.org/10.1063/1.4928978

The calling theory block must set rlx_onshell (true selects the
back-rotated kernel that reduces to Redfield theory at zero shift,
false the resolvent kernel of Nakajima-Zwanzig theory) and
rlx_shift (the Laplace evaluation point, Hz); Redfield theory is
the on-shell form at zero shift.

This include is called when the calculation is at the top of the
parallelisation call stack. When it is called from inside a parallel
loop, the serial version of this include is used.

Translated from redfield_integral_async.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=redfield_integral_async.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, cheap_norm, clean_up, report


def _brw_compute_kernel(
    spin_system: dict,
    w: complex,
    A: sps.spmatrix,
    B: sps.spmatrix,
    C: sps.spmatrix,
    D: sps.spmatrix,
    upper_lim: int | float | np.integer | np.floating,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asynchronous BRW integral kernel.

    Computes the Redfield integral using the auxiliary matrix method
    and returns the result in COO (row, col, val) format for efficient
    sparse assembly.

    Parameters
    ----------
    spin_system : dict
        The Spinach data structure.
    w : complex
        Weight for this term.
    A : sparse matrix
        Left interaction operator.
    B : sparse matrix
        Background Liouvillian (cleaned).
    C : sparse matrix
        Right interaction operator (conjugate transpose).
    D : sparse matrix
        Auxiliary matrix. Its form is chosen by the caller, not here:
        `B - i*(rate - rlx_shift)*I` on the on-shell branch and
        `-i*(rate - rlx_shift)*I` off it.
    upper_lim : float
        Upper integration limit.

    Returns
    -------
    tuple of (row, col, val) arrays
        The non-zero entries of the Redfield integral contribution
        in COO format.
    """
    # Import expmint locally to avoid circular imports
    from spintropy import expmint

    # Compute the integral and do an intermediate clean-up
    R_frag = -w * A @ expmint(spin_system, B, C, D, upper_lim)
    R_frag = clean_up(spin_system, R_frag, 1e-2 * spin_system['tols']['rlx_zero'])

    # Convert to COO format
    if sps.issparse(R_frag):
        R_coo = R_frag.tocoo()
        return R_coo.row, R_coo.col, R_coo.data
    else:
        rows, cols = np.nonzero(R_frag)
        vals = R_frag[rows, cols]
        return np.asarray(rows), np.asarray(cols), np.asarray(vals).ravel()


@add_citation('Kuprov2011', 'Diagonalization-free Redfield relaxation theory')
@add_citation('Goodwin2015', 'Auxiliary matrix formalism')
def redfield_integral_async(
    spin_system: dict,
    Q: list[list[sps.spmatrix]],
    L0: sps.spmatrix,
    R: sps.spmatrix,
    corrfun: Callable[..., Any],
    expmint_fn: Callable[..., Any],
    max_workers: int | None = None,
    rlx_onshell: bool = True,
    rlx_shift: int | float | complex | np.integer | np.floating | np.complexfloating = 0.0,
) -> sps.spmatrix:
    """Evaluates the relaxation integral using asynchronous parallel
    computation.

    This function queues up all Redfield integral terms as independent
    tasks, executes them in parallel, then assembles the results into
    the relaxation superoperator.

    Parameters
    ----------
    spin_system : dict
        The Spinach data structure.
    Q : list of list of sparse matrices
        The interaction matrices indexed by spherical rank and
        projection indices.
    L0 : sparse matrix
        The background Liouvillian.
    R : sparse matrix
        The relaxation superoperator (accumulated in place).
    corrfun : callable
        Correlation function that returns (weights, rates, states).
    expmint_fn : callable
        Matrix exponential integral function (unused in async path,
        the kernel imports it directly).
    max_workers : int, optional
        Maximum number of parallel workers. Defaults to None
        (ProcessPoolExecutor default).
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

    # Collect all jobs
    jobs = []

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
                                # KEEP: 1f5d75b0b69ccce7e043f6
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
                                            upper_limit = (
                                                -1.5
                                                * (1.0 / rates[s][j])
                                                * np.log(1.0 / spin_system['tols']['rlx_integration'])
                                            )

                                            # Inform the user
                                            report(
                                                spin_system,
                                                f'queuing up L={rank}'
                                                f', k={rank - k:+d}'
                                                f', m={rank - m:+d}'
                                                f', p={rank - p:+d}'
                                                f', q={rank - q:+d}'
                                                f', chemical species {s + 1}...',
                                            )

                                            # Kill irrelevant terms in L0
                                            B = clean_up(
                                                spin_system,
                                                L0,
                                                spin_system['tols']['rlx_integration'] / abs(upper_limit),
                                            )

                                            # Prepare the coupling matrices
                                            A_mat = Q[n][k][m]
                                            C_mat = Q[n][p][q].conj().T
                                            dim = B.shape[0]

                                            # Kernel form and evaluation point
                                            # set by the calling theory
                                            if rlx_onshell:
                                                D_mat = B - 1j * (rates[s][j] - rlx_shift) * sps.eye(dim, format='csc')
                                            else:
                                                D_mat = -1j * (rates[s][j] - rlx_shift) * sps.eye(dim, format='csc')

                                            # Obliterate irrelevant elements
                                            # KEEP: aa27ae00948656d8da4d4b
                                            mask = states[s]
                                            inv_mask = ~mask
                                            if sps.issparse(A_mat):
                                                # Copy into CSC storage with no duplicate elements
                                                A_mat = A_mat.tocsc(copy=True)
                                                A_mat.sum_duplicates()

                                                # Zero the stored elements inside the masked block, and drop them
                                                in_rows = inv_mask[A_mat.indices]
                                                in_cols = np.repeat(inv_mask, np.diff(A_mat.indptr))
                                                A_mat.data[in_rows & in_cols] = 0
                                                A_mat.eliminate_zeros()
                                            else:
                                                A_mat = A_mat.copy()
                                                A_mat[np.ix_(inv_mask, inv_mask)] = 0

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

                                            if sps.issparse(C_mat):
                                                # Copy into CSC storage with no duplicate elements
                                                C_mat = C_mat.tocsc(copy=True)
                                                C_mat.sum_duplicates()

                                                # Zero the stored elements inside the masked block, and drop them
                                                in_rows = inv_mask[C_mat.indices]
                                                in_cols = np.repeat(inv_mask, np.diff(C_mat.indptr))
                                                C_mat.data[in_rows & in_cols] = 0
                                                C_mat.eliminate_zeros()
                                            else:
                                                C_mat = C_mat.copy()
                                                C_mat[np.ix_(inv_mask, inv_mask)] = 0

                                            if sps.issparse(D_mat):
                                                # Copy into CSC storage with no duplicate elements
                                                D_mat = D_mat.tocsc(copy=True)
                                                D_mat.sum_duplicates()

                                                # Zero the stored elements inside the masked block, and drop them
                                                in_rows = inv_mask[D_mat.indices]
                                                in_cols = np.repeat(inv_mask, np.diff(D_mat.indptr))
                                                D_mat.data[in_rows & in_cols] = 0
                                                D_mat.eliminate_zeros()
                                            else:
                                                D_mat = D_mat.copy()
                                                D_mat[np.ix_(inv_mask, inv_mask)] = 0

                                            # Store the job parameters
                                            jobs.append(
                                                {
                                                    'w': weights[s][j],
                                                    'A': A_mat,
                                                    'B': B,
                                                    'C': C_mat,
                                                    'D': D_mat,
                                                    'upper_limit': upper_limit,
                                                }
                                            )

    # Execute jobs and gather results
    if jobs:
        # Tell the user we are computing
        report(spin_system, f'computing {len(jobs)} Redfield integral terms...')

        # Collect all fragments as (row, col, val) tuples
        fragments = []

        # Execute serially for now (ProcessPoolExecutor can be enabled
        # when pickling of spin_system is resolved)
        for job in jobs:
            row, col, val = _brw_compute_kernel(
                spin_system, job['w'], job['A'], job['B'], job['C'], job['D'], job['upper_limit']
            )
            if len(row) > 0:
                fragments.append((row, col, val))

        # Assemble and add to the total
        if fragments:
            all_rows = np.concatenate([f[0] for f in fragments])
            all_cols = np.concatenate([f[1] for f in fragments])
            all_vals = np.concatenate([f[2] for f in fragments])
            dim = R.shape[0]
            R = R + sps.csc_matrix((all_vals, (all_rows, all_cols)), shape=(dim, dim))

    else:
        # A rare situation when there is nothing significant
        report(spin_system, 'WARNING - relaxation integral found no significant elements in Q.')

    return R
