"""
Sums buffered tensor trains in a single tensor train using
AMEn algorithm. Syntax:

    y = amensum(x, tol, opts=None)

Parameters:

    x   - TtClass with buffered rank-one tensors

    tol - relative tolerance parameter, e.g. 1e-10

The opts field is optional:

    opts['max_swp'] - maximum number of iterations

    opts['init_guess_rank'] - rank of the initial guess

    opts['enrichment_rank'] - rank of the enrichment

    opts['verb']            - verbosity switch

Outputs:

    y   - TtClass with a single tensor train, such
          that |x-y|<tol*|x| in Frobenius norm

Translated from @ttclass/amensum.m

MATLAB implementation author(s):

    d.savosyanov@soton.ac.uk
    sergey.v.dolgov@gmail.com

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/amensum.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def amensum(x: TtClass, tol: int | float | np.integer | np.floating, opts: dict | None = None) -> TtClass:
    """Sum buffered tensor trains using the AMEn algorithm.

    Currently only supports CP-format inputs (all bond ranks
    equal to 1). General TT-format summation is not yet
    implemented.

    Parameters
    ----------
    x : TtClass
        A tensor train with buffered rank-one tensors.
    tol : float
        Relative tolerance parameter.
    opts : dict, optional
        Algorithm options.

    Returns
    -------
    TtClass
        A single compressed tensor train.
    """
    from spintropy.kernel.overloads.ttclass.sizes import sizes
    from spintropy.kernel.overloads.ttclass.ranks import ranks
    from spintropy.kernel.overloads.ttclass.rand import rand
    from spintropy.kernel.overloads.ttclass.ttort import ttort
    from spintropy.kernel.overloads.ttclass.revert import revert
    from spintropy import frob_chop

    # Process options
    if opts is None:
        opts = {}
    max_swp = opts.get('max_swp', 100)
    init_guess_rank = opts.get('init_guess_rank', 2)
    enrichment_rank = opts.get('enrichment_rank', 4)
    verb = opts.get('verb', 0)

    # Read tensor train sizes and ranks
    d = len(x.cores)
    N = len(x.cores[0]) if d > 0 else 0
    sz = sizes(x)
    rnk = ranks(x)

    # Proceed a CP format and a sum of TT formats separately
    if np.all(rnk == 1):
        # Convert ttclass to CP format
        X = [None] * d
        for k in range(d):
            X[k] = np.zeros((sz[k, 0], sz[k, 1], N), dtype=complex)
            for i in range(N):
                X[k][:, :, i] = x.cores[k][i].reshape(sz[k, 0], sz[k, 1])

        # Generate a random initial guess
        y, _ = ttort(rand(x, init_guess_rank), -1, compute_lognrm=True)

        # Generate a random enrichment if requested
        z = None
        if enrichment_rank > 0:
            z, _ = ttort(rand(x, enrichment_rank), -1, compute_lognrm=True)

        # Precompute interfaces of projections Y'X Z'X and Z'Y
        yx = [None] * (d + 1)
        yx[0] = np.ones((1, N), dtype=complex)
        yx[d] = np.ones((N, 1), dtype=complex)
        zx = [None] * (d + 1)
        zy = [None] * (d + 1)
        if enrichment_rank > 0:
            zx[0] = np.ones((1, N), dtype=complex)
            zx[d] = np.ones((N, 1), dtype=complex)
            zy[0] = np.array([[1.0 + 0j]])
            zy[d] = np.array([[1.0 + 0j]])
        nrm = np.ones(d)

        # Accumulate the interfaces from right to left, normalising by the norm of each Y'X
        for k in range(d - 1, 0, -1):
            yx[k] = _step_tt_by_cp(yx[k + 1], y.cores[k][0], X[k], -1)
            if enrichment_rank > 0:
                zx[k] = _step_tt_by_cp(zx[k + 1], z.cores[k][0], X[k], -1)
                zy[k] = _step_tt_by_tt(zy[k + 1], z.cores[k][0], y.cores[k][0], -1)
            nrm[k] = np.linalg.norm(yx[k], 'fro')
            if nrm[k] > 0:
                yx[k] = yx[k] / nrm[k]
                if enrichment_rank > 0:
                    zx[k] = zx[k] / nrm[k]

        # Set initial conditions
        flipped = False
        satisfied = False
        iteration = 0

        # Main iteration cycle
        while not satisfied:
            # Increment the counter
            iteration += 1

            # Read current ranks of approximation
            ry = ranks(y)
            rz = ranks(z) if enrichment_rank > 0 else None
            sz_curr = sizes(x)

            # The difference between two consecutive iterations
            largest_stepsize = 0.0

            # Loop over the cores
            for k in range(d):
                # Solve local approximation problem
                ynew = _local_cp_to_tt(yx[k], yx[k + 1], X[k], x.coeff)
                # DIV: 3bd5f0e9a71c2648de0b7f
                nrm[k] = np.linalg.norm(ynew.ravel(), 2)
                if nrm[k] > 0:
                    ynew = ynew / nrm[k]
                else:
                    nrm[k] = 1.0

                # Check the convergence
                old_core = y.cores[k][0]
                relative_stepsize = (
                    np.linalg.norm(ynew.ravel() - old_core.ravel(), 2) / np.linalg.norm(old_core.ravel(), 2)
                    if np.linalg.norm(old_core.ravel(), 2) > 0
                    else 0.0
                )
                largest_stepsize = max(largest_stepsize, relative_stepsize)

                # Run the truncation
                rnew = None
                U = None
                V = None
                if k < d - 1:
                    # Truncate the updated core
                    Y = ynew.reshape(ry[k, 0] * sz_curr[k, 0] * sz_curr[k, 1], ry[k + 1, 0])
                    U_svd, S_svd, Vh_svd = np.linalg.svd(Y, full_matrices=False)
                    rnew = frob_chop(S_svd, tol * np.linalg.norm(S_svd, 2) / np.sqrt(d))
                    U = U_svd[:, :rnew]
                    V = np.diag(S_svd[:rnew]) @ Vh_svd[:rnew, :]
                    ynew = U @ V

                # Prepare error update and enrichment
                if enrichment_rank > 0:
                    # Compute new error core after truncation
                    if k < d - 1:
                        ynew_enrich = ynew.reshape(ry[k, 0] * sz_curr[k, 0] * sz_curr[k, 1], ry[k + 1, 0])
                        ynew_enrich = ynew_enrich @ zy[k + 1]

                        # Save crys
                        yznew = ynew_enrich.reshape(ry[k, 0], sz_curr[k, 0] * sz_curr[k, 1] * rz[k + 1, 0])
                        yznew = zy[k] @ yznew
                        yznew = yznew.reshape(-1, 1)

                    else:
                        ynew_enrich = ynew.reshape(-1, 1)
                        yznew = zy[k] @ ynew.reshape(ry[k, 0], -1)
                        yznew = yznew.reshape(-1, 1)

                    znew = _local_cp_to_tt(zx[k], zx[k + 1], X[k], x.coeff)
                    znew = znew.ravel() / nrm[k] - yznew.ravel()
                    znew = znew.reshape(rz[k, 0] * sz_curr[k, 0] * sz_curr[k, 1], rz[k + 1, 0])
                    Q_z, _ = np.linalg.qr(znew, mode='reduced')
                    rz_new = Q_z.shape[1]
                    rz[k + 1, 0] = rz_new
                    znew = Q_z.reshape(rz[k, 0], sz_curr[k, 0], sz_curr[k, 1], rz_new)

                    # Run the enrichment
                    if k < d - 1:
                        # Compute the enrichment core
                        enrichment = _local_cp_to_tt(yx[k], zx[k + 1], X[k], x.coeff)
                        if k < d - 1:
                            enrichment = enrichment.ravel() / nrm[k] - ynew_enrich.ravel()
                        enrichment = enrichment.reshape(ry[k, 0] * sz_curr[k, 0] * sz_curr[k, 1], rz[k + 1, 0])

                        # Enrich and orthogonalize the solution
                        U_enriched = np.hstack([U, enrichment])  # type: ignore[list-item]
                        Q_e, R_e = np.linalg.qr(U_enriched, mode='reduced')
                        U = Q_e
                        R_e = R_e[:, :rnew]
                        V = R_e @ V
                        rnew = U.shape[1]

                # Run the updates
                if k < d - 1:
                    # Save the new block U
                    y.cores[k][0] = U.reshape(ry[k, 0], sz_curr[k, 0], sz_curr[k, 1], rnew)

                    # Push the non-orthogonal factor forth the chain
                    next_core = y.cores[k + 1][0].reshape(
                        ry[k + 1, 0], sz_curr[k + 1, 0] * sz_curr[k + 1, 1] * ry[k + 2, 0]
                    )
                    next_core = V @ next_core
                    y.cores[k + 1][0] = next_core.reshape(rnew, sz_curr[k + 1, 0], sz_curr[k + 1, 1], ry[k + 2, 0])

                    # Update the rank
                    ry[k + 1, 0] = rnew

                    # Update the interfaces
                    yx[k + 1] = _step_tt_by_cp(yx[k], y.cores[k][0], X[k], +1)
                    nrm[k] = np.linalg.norm(yx[k + 1], 'fro')
                    if nrm[k] > 0:
                        yx[k + 1] = yx[k + 1] / nrm[k]

                    if enrichment_rank > 0:
                        zx[k + 1] = _step_tt_by_cp(zx[k], znew, X[k], +1)
                        zy[k + 1] = _step_tt_by_tt(zy[k], znew, y.cores[k][0], +1)
                        if nrm[k] > 0:
                            zx[k + 1] = zx[k + 1] / nrm[k]

                        # Update z cores for future use
                        z.cores[k][0] = znew

                # KEEP: 85962a14d4d3feac462f1f
                else:
                    # Save the untruncated last core
                    y.cores[k][0] = ynew.reshape(ry[k, 0], sz_curr[k, 0], sz_curr[k, 1], ry[k + 1, 0])

            # Reverse the trains
            X = X[::-1]
            y = revert(y)
            x = revert(x)
            if enrichment_rank > 0:
                z = revert(z)

            # Reverse the projections
            yx_inner = yx[1:d]
            yx_inner.reverse()
            yx[1:d] = yx_inner
            if enrichment_rank > 0:
                zx_inner = zx[1:d]
                zx_inner.reverse()
                zx[1:d] = zx_inner
                zy_inner = zy[1:d]
                zy_inner.reverse()
                zy[1:d] = zy_inner
            for kk in range(1, d):
                yx[kk] = yx[kk].T
                if enrichment_rank > 0:
                    zx[kk] = zx[kk].T
                    zy[kk] = zy[kk].T
            nrm = nrm[::-1]

            # Mark that we are currently having a flipped TT
            flipped = not flipped

            # And exit only if the direction is correct
            satisfied = (largest_stepsize < tol) or (iteration >= max_swp)

            # Report if necessary
            if verb > 0:
                print(f'iter={iteration}, max_dx={largest_stepsize:.3e}, max_r={max(ranks(y)[:, 0])}')

        # Output in the ttclass format
        if flipped:
            y = revert(y)
        nrm_dist = np.exp(np.sum(np.log(np.abs(nrm) + 1e-300)) / d)
        for k in range(d):
            y.cores[k][0] = nrm_dist * y.cores[k][0]
        # TODO: c01ac4d656eeebad3b5852
        y.tolerance = np.array([(nrm_dist**d) * tol])

        return y

    else:
        # sum of tensor trains
        raise NotImplementedError('TT summation not ready yet')


# ===== Helper functions =====


def _local_cp_to_tt(
    left_interface: np.ndarray,
    right_interface: np.ndarray,
    cp: np.ndarray,
    coeff: np.ndarray,
) -> np.ndarray:
    """CP to TT conversion at a single core.

    Computes ttcore[l,i,j,m] = sum_n coeff[n] * left[l,n] * cp[i,j,n] * right[n,m].
    """
    r1, N1 = left_interface.shape
    N2, r2 = right_interface.shape
    sz1, sz2, Ncp = cp.shape
    Ncf = len(coeff)

    if not (N1 == N2 == Ncp == Ncf):
        raise ValueError('CP ranks mismatch.')

    # Weight the right interface by coefficients, giving N x r2
    right_weighted = right_interface * coeff.reshape(-1, 1)

    # Contract via einsum: sum over n
    ttcore = np.einsum('ln,ijn,nm->lijm', left_interface, cp, right_weighted)

    return ttcore


def _step_tt_by_cp(
    interface: np.ndarray,
    tt: np.ndarray,
    cp: np.ndarray,
    direction: int,
) -> np.ndarray:
    """Compute the next interface in the TT-by-CP product.

    For direction +1 (left to right):
        next[r2, n] = sum_{r1,s1,s2} conj(tt[r1,s1,s2,r2]) * iface[r1,n] * cp[s1,s2,n]

    For direction -1 (right to left):
        next[n, r1] = sum_{s1,s2,r2} iface[n,r2] * conj(tt[r1,s1,s2,r2]) * cp[s1,s2,n]
    """
    r1, sz1, sz2, r2 = tt.shape
    nn1, nn2, N = cp.shape

    if not (sz1 == nn1 and sz2 == nn2):
        raise ValueError('sizes mismatch.')

    if direction == +1:
        # next[l2, n] = sum_{l1,i,j} conj(tt[l1,i,j,l2]) * iface[l1,n] * cp[i,j,n]
        next_iface = np.einsum('aijb,an,ijn->bn', tt.conj(), interface.reshape(r1, N), cp)

    elif direction == -1:
        # next[n, l1] = sum_{i,j,l2} iface[n,l2] * conj(tt[l1,i,j,l2]) * cp[i,j,n]
        next_iface = np.einsum('nb,aijb,ijn->na', interface.reshape(N, r2), tt.conj(), cp)

    else:
        raise ValueError('unrecognized direction.')

    return next_iface


def _step_tt_by_tt(
    interface: np.ndarray,
    ttx: np.ndarray,
    tty: np.ndarray,
    direction: int,
) -> np.ndarray:
    """Compute the next interface in the TT-by-TT product."""
    rx1, szx1, szx2, rx2 = ttx.shape
    ry1, szy1, szy2, ry2 = tty.shape

    if not (szx1 == szy1 and szx2 == szy2):
        raise ValueError('sizes mismatch.')
    sz1 = szx1
    sz2 = szx2

    if direction == +1:
        # Move one core to the right, compute next left interface
        ttx_flat = ttx.reshape(rx1, sz1 * sz2 * rx2)
        tty_flat = tty.reshape(ry1 * sz1 * sz2, ry2)
        iface = interface.reshape(rx1, ry1)

        # Contract with the conjugate of ttx (sz1*sz2*rx2 x ry1), then with tty (rx2 x ry2)
        next_iface = ttx_flat.conj().T @ iface
        next_iface = next_iface.reshape(sz1 * sz2, rx2 * ry1)
        next_iface = next_iface.T
        next_iface = next_iface.reshape(rx2, ry1 * sz1 * sz2)
        next_iface = next_iface @ tty_flat
        next_iface = next_iface.reshape(rx2, ry2)

    elif direction == -1:
        # Move one core to the left, compute next right interface
        ttx_flat = ttx.reshape(rx1, sz1 * sz2 * rx2)
        tty_flat = tty.reshape(ry1 * sz1 * sz2, ry2)
        iface = interface.reshape(ry2, rx2)

        # Contract with tty (ry1*sz1*sz2 x rx2), then with the conjugate of ttx (ry1 x rx1)
        next_iface = tty_flat @ iface
        next_iface = next_iface.reshape(ry1, sz1 * sz2 * rx2)
        next_iface = next_iface @ ttx_flat.conj().T
        next_iface = next_iface.reshape(ry1, rx1)

    else:
        raise ValueError('unrecognized direction.')

    return next_iface
