"""
Solves the linear system Ax=y using the AMEn iteration. Syntax:

    x = amensolve(A, y, tol, opts=None, x0=None)

Parameters:

    A    - TtClass representing a square matrix

    y    - TtClass representing the right hand side

    tol  - relative approximation and stopping tolerance,
           1e-6 is a good start

    x0   - TtClass representing the initial guess

Options (pass None for defaults):

    opts['nswp'] - maximum number of AMEn sweeps

    opts['init_guess_rank'] - the rank of the initial guess

    opts['enrichment_rank'] - the rank of the residual and
                              enrichment

    opts['resid_damp'] - local accuracy gap

    opts['rmax'] - maximum TT rank limit for the solution

    opts['max_full_size'] - direct vs iterative solver switch-
                            over dimension

    opts['local_iters'] - maximum number of bicgstab iterations
                          for local problems

    opts['sv_floor'] - absolute noise floor on the singular values
                       of each solution block: values below it are
                       set to zero before the relative Frobenius
                       norm rank chop, default 1e-10

    opts['verb'] - Verbosity level: silent (0), sweep (1) or full (2)

Outputs:

    x    - TtClass representing the solution such that
           |x-X| < tol |X| in Frobenius norm, where X is
           the exact solution.

Note: A, y and x0 should have ntrains==1. Call shrink()
      on all three if that is not the case.

Note: opts['sv_floor'] is an absolute threshold on the singular
      values of the orthogonalised solution blocks, whose scale
      follows norm(y)/norm(A) rather than either norm alone, so
      lower it when the solution is small. The default is applied
      unconditionally, as it always has been, and everything the
      raise removes on top of it is capped by, and charged to, the
      truncation budget of the block, so a raised floor and the
      rank chop that follows it stay inside that budget together.
      Beyond the cap a coarser solution is requested through tol,
      which is what the tolerance of the returned train reports.

Translated from @ttclass/amensolve.m

MATLAB implementation author(s):

    d.savosyanov@soton.ac.uk
    sergey.v.dolgov@gmail.com

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/amensolve.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy
from scipy.sparse.linalg import LinearOperator, bicgstab

if TYPE_CHECKING:
    from spintropy import TtClass


def amensolve(
    A: TtClass,
    y: TtClass,
    tol: int | float | np.integer | np.floating,
    opts: dict | None = None,
    x0: TtClass | None = None,
) -> TtClass:
    """Solve the linear system Ax=y using the AMEn iteration.

    Parameters
    ----------
    A : TtClass
        Square tensor train matrix.
    y : TtClass
        Right-hand side tensor train vector.
    tol : float
        Relative approximation and stopping tolerance.
    opts : dict, optional
        Algorithm options. See module docstring for keys.
    x0 : TtClass, optional
        Initial guess.

    Returns
    -------
    TtClass
        The solution tensor train.
    """
    from spintropy.kernel.overloads.ttclass.sizes import sizes
    from spintropy.kernel.overloads.ttclass.ranks import ranks
    from spintropy.kernel.overloads.ttclass.clearcoeff import clearcoeff
    from spintropy.kernel.overloads.ttclass.norm import norm as ttnorm
    from spintropy.kernel.overloads.ttclass.rand import rand
    from spintropy.kernel.overloads.ttclass.ttort import ttort
    from spintropy.kernel.overloads.ttclass.revert import revert
    from spintropy import frob_chop

    # Get the default options started
    if opts is None:
        opts = {}

    # Maximum number of AMEn sweeps
    nswp = opts.get('nswp', 20)
    # The rank of the initial guess
    init_guess_rank = opts.get('init_guess_rank', 2)
    # The rank of the residual and enrichment
    enrichment_rank = opts.get('enrichment_rank', 4)
    # Local accuracy gap
    resid_damp = opts.get('resid_damp', 2)
    # Maximum TT rank limit for the solution
    rmax = opts.get('rmax', np.inf)
    # Direct vs iterative solver switchover dimension
    max_full_size = opts.get('max_full_size', 500)
    # Maximum number of bicgstab iterations for local problems
    local_iters = opts.get('local_iters', 100)
    # Absolute floor on the singular values of each solution block
    sv_floor = opts.get('sv_floor', 1e-10)
    # Verbosity level: silent (0), sweep (1) or full (2)
    verb = opts.get('verb', 1)

    # Initial guess
    if x0 is None:
        # TODO: 53ca156965946b8b06f202
        x0, _ = ttort(rand(y, init_guess_rank), -1)
    x = copy.deepcopy(x0)

    # Check inputs for consistency
    _grumble(A, y, x, tol, sv_floor)

    # Zero right-hand side has the zero solution
    # DIV: 6b1e5d0a7c94f38e2ab541
    if ttnorm(y, 'fro') == 0:
        return copy.deepcopy(y)

    # Read the dimension of the problem and the mode sizes, the matrix being square
    d = y.ncores
    sz = sizes(A)
    sz = sz[:, 0]

    # Clear coefficients from all data
    A = clearcoeff(A)
    y = clearcoeff(y)
    x = clearcoeff(x)

    # Initialize reductions of the system to the interfaces of the solution
    reduction_XAX = [None] * (d + 1)
    reduction_XAX[0] = np.array([[[1.0 + 0j]]])
    reduction_XAX[d] = np.array([[[1.0 + 0j]]])
    reduction_XY = [None] * (d + 1)
    reduction_XY[0] = np.array([[1.0 + 0j]])
    reduction_XY[d] = np.array([[1.0 + 0j]])

    # If the residual is used, initialise its ranks and reductions
    rz = None
    reduction_ZAX = None
    reduction_ZY = None
    if enrichment_rank > 0:
        # Residual ranks
        rz = np.ones(d + 1, dtype=int)
        rz[1:d] = enrichment_rank

        # Reductions of the system to the interfaces of the residual
        reduction_ZAX = [None] * (d + 1)
        reduction_ZAX[0] = np.array([[[1.0 + 0j]]])
        reduction_ZAX[d] = np.array([[[1.0 + 0j]]])
        reduction_ZY = [None] * (d + 1)
        reduction_ZY[0] = np.array([[1.0 + 0j]])
        reduction_ZY[d] = np.array([[1.0 + 0j]])

    # The TT truncation accumulates the error from a single step with
    # the factor sqrt(d). Therefore, the tolerance should be adjusted.
    local_tolerance = tol / np.sqrt(d)

    # Initialize some variables of the main loop: the flag that the TT formats are
    # flipped, the flag that a stopping condition is hit, and the number of sweeps
    flipped = False
    satisfied = False
    iteration = 1

    # To prevent overflow, we keep the norms separately in the factored form: the
    # norms of the solution blocks, and the rescaling factors nrm(y)/nrm(A)/nrm(x)
    norm_x = np.ones(d - 1)
    norm_yAx = np.ones(d - 1)

    # AMEn iteration, loop over sweeps
    while not satisfied:
        # Read TT ranks
        ra = ranks(A)
        ry = ranks(y)
        rx = ranks(x)

        # Reset the maximal relative error and the maximal residual over the sweep
        maximal_error = 0.0
        maximal_residual = 0.0

        # Loop over cores
        for k in range(d - 1, -1, -1):
            if not flipped:
                # Iterating from d to 1, just orthogonalize the blocks
                current_block = x.cores[k][0].reshape(rx[k, 0], sz[k] * rx[k + 1, 0])
                Q, R_mat = np.linalg.qr(current_block.T, mode='reduced')
                v = Q.T
                u = R_mat.T
                new_rx = v.shape[0]

            else:
                # Assemble the local right-hand side
                current_rhs = _local_vector(reduction_XY[k], y.cores[k][0], reduction_XY[k + 1])
                current_rhs = current_rhs * np.prod(norm_yAx)

                # Read the initial guess
                old_block = x.cores[k][0].reshape(-1, 1)

                # Save the norm of the right-hand side
                norm_rhs = np.linalg.norm(current_rhs, 2)

                # Read the matrix parts
                left_XAX = reduction_XAX[k]
                current_A = A.cores[k][0]
                right_XAX = reduction_XAX[k + 1]

                # Measure the previous residual
                previous_Ax = _local_matvec(old_block, left_XAX, current_A, right_XAX)
                previous_residual = np.linalg.norm(current_rhs - previous_Ax, 2) / norm_rhs if norm_rhs > 0 else 0.0

                # Look at the size
                local_dim = rx[k, 0] * sz[k] * rx[k + 1, 0]
                if local_dim < max_full_size:
                    # Assemble the full system and solve directly
                    current_matrix = _local_matrix(left_XAX, current_A, right_XAX)
                    current_block = np.linalg.solve(current_matrix, current_rhs)

                    if verb > 1:
                        print(f'amen_solve: swp={iteration}, i={k + 1}. Backslash. ', end='')

                else:
                    # Extract the number of local iterations wisely
                    li = local_iters
                    if hasattr(li, '__len__') and len(li) > 1:
                        li = li[k]

                    # Run the bicgstab
                    def matvec(xvec):
                        return _local_matvec(xvec.reshape(-1, 1), left_XAX, current_A, right_XAX).ravel()

                    n_local = local_dim
                    A_op = LinearOperator((n_local, n_local), matvec=matvec)
                    bicg_tol = max(local_tolerance / resid_damp, np.finfo(float).eps * 2)
                    bicg_iters = [0]
                    current_block, info = _local_bicgstab(
                        A_op, current_rhs.ravel(), old_block.ravel(), bicg_tol, li, bicg_iters
                    )
                    current_block = current_block.reshape(-1, 1)

                    if verb > 1:
                        bicg_res = (
                            np.linalg.norm(current_rhs.ravel() - matvec(current_block.ravel()), 2) / norm_rhs
                            if norm_rhs > 0
                            else 0.0
                        )
                        print(
                            f'amen_solve: iter={iteration}, i={k + 1}. '
                            f'Bicgstab: {bicg_iters[0]} iters, residual {bicg_res:.3e}. ',
                            end='',
                        )

                # Measure the error
                local_error = (
                    np.linalg.norm(current_block - old_block, 2) / np.linalg.norm(current_block, 2)
                    if np.linalg.norm(current_block, 2) > 0
                    else 0.0
                )

                # Update the worst errors
                maximal_error = max(maximal_error, local_error)
                maximal_residual = max(maximal_residual, previous_residual)

                # Reshape the block for the truncation
                current_block = current_block.reshape(rx[k, 0], sz[k] * rx[k + 1, 0])

                # Truncation
                if k > 0:
                    # Compute the SVD
                    U, s, Vh = np.linalg.svd(current_block, full_matrices=False)
                    s = np.real(s)
                    s[np.abs(s) < 1e-10] = 0

                    # Flag what a raised floor removes, but never beyond the budget
                    chop_tol = local_tolerance * np.linalg.norm(s, 2)
                    noise = np.abs(s) < min(sv_floor, chop_tol / np.sqrt(s.size))

                    # Zero those modes, and charge the budget with what they cost
                    floor_loss = np.linalg.norm(s[noise], 2)
                    s[noise] = 0
                    chop_tol = np.sqrt(max(0.0, chop_tol**2 - floor_loss**2))

                    # Select the rank based on Fro-norm thresholding
                    new_rx = frob_chop(s, chop_tol)

                    # Limit the rank to rmax
                    new_rx = int(min(new_rx, rmax))

                    # Shrink SVD factors to r
                    u = U[:, :new_rx] * s[:new_rx]
                    v = Vh[:new_rx, :]

                    # Save the truncated solution
                    current_block = u @ v

                    if verb > 1:
                        print(f'Rank: {new_rx}.')

                # Copy the new block to the main storage
                x.cores[k][0] = current_block.reshape(rx[k, 0], sz[k], 1, rx[k + 1, 0])

            # Update the residual z
            if enrichment_rank > 0:
                if iteration == 1:
                    # Just initialize z by random
                    zblock = np.random.randn(rz[k], sz[k] * rz[k + 1])
                else:
                    # Project y via the reductions onto the Z interface
                    zblock_y = _local_vector(
                        reduction_ZY[k],
                        y.cores[k][0],
                        reduction_ZY[k + 1],
                    )
                    zblock_y = zblock_y * np.prod(norm_yAx)

                    # Project Ax
                    zblock_Ax = _local_matvec(
                        x.cores[k][0],
                        reduction_ZAX[k],
                        A.cores[k][0],
                        reduction_ZAX[k + 1],
                    )

                    # z=y-Ax projected to Z
                    zblock = (zblock_y - zblock_Ax).ravel()

                # Reshape zblock for the orthogonalization
                zblock = zblock.reshape(rz[k], sz[k] * rz[k + 1])
                Q_z, _ = np.linalg.qr(zblock.T, mode='reduced')
                zblock = Q_z.T

                # Save old rank of z
                old_rz = rz[k]

                # Now replace it
                rz[k] = zblock.shape[0]
                zblock = zblock.reshape(rz[k], sz[k], 1, rz[k + 1])

            # Enrichment
            if k > 0:
                # Apply enrichment to the solution
                if enrichment_rank > 0 and iteration > 1 and flipped:
                    # Project y to Z-I-X
                    zblock_y = _local_vector(
                        reduction_ZY[k],
                        y.cores[k][0],
                        reduction_XY[k + 1],
                    )
                    zblock_y = zblock_y * np.prod(norm_yAx)

                    # Project Ax to Z-I-X
                    zblock_Ax = _local_matvec(
                        x.cores[k][0],
                        reduction_ZAX[k],
                        A.cores[k][0],
                        reduction_XAX[k + 1],
                    )

                    # z=y-Ax projected to Z-I-X
                    enrichment_block = (zblock_y - zblock_Ax).reshape(old_rz, sz[k] * rx[k + 1, 0])

                    # Enrichment is made here
                    v2 = np.vstack([v, enrichment_block])
                    Q_v, rv = np.linalg.qr(v2.T, mode='reduced')
                    v = Q_v.T

                    # Pass the L-factor to the next block
                    rv = rv[:, :new_rx]
                    u = u @ rv.T

                    # Update the current solution rank
                    new_rx = v.shape[0]

                # Measure and remove the norm of u
                new_norm_x = np.linalg.norm(u, 'fro')
                if new_norm_x > 0:
                    u = u / new_norm_x
                else:
                    new_norm_x = 1.0

                # Store it in norm_x
                norm_x[k - 1] = norm_x[k - 1] * new_norm_x

                # Calculate White's prediction for the next block
                next_block = x.cores[k - 1][0]
                next_block = next_block.reshape(rx[k - 1, 0] * sz[k - 1], rx[k, 0])
                next_block = next_block @ u

                # Copy the rank
                rx[k, 0] = new_rx

                # Now it is a good initial guess
                x.cores[k - 1][0] = next_block.reshape(rx[k - 1, 0], sz[k - 1], 1, rx[k, 0])

                # Copy the orthogonal current block to the storage
                v = v.reshape(rx[k, 0], sz[k], 1, rx[k + 1, 0])
                x.cores[k][0] = v

                # Compute next interface reductions with X
                reduction_XAX[k], norm_A = _reduce_matrix(reduction_XAX[k + 1], v, A.cores[k][0], v, compute_nrm=True)
                reduction_XY[k], norm_y = _reduce_vector(reduction_XY[k + 1], v, y.cores[k][0], compute_nrm=True)

                # Compute next interface reductions with Z
                if enrichment_rank > 0:
                    reduction_ZAX[k], _ = _reduce_matrix(reduction_ZAX[k + 1], zblock, A.cores[k][0], v)
                    reduction_ZY[k], _ = _reduce_vector(reduction_ZY[k + 1], zblock, y.cores[k][0])

                    # Remove the norm of A and y
                    if norm_A > 0:
                        reduction_ZAX[k] = reduction_ZAX[k] / norm_A
                    if norm_y > 0:
                        reduction_ZY[k] = reduction_ZY[k] / norm_y

                # Compute the new rescaling factor
                if norm_A > 0 and norm_x[k - 1] > 0:
                    norm_yAx[k - 1] = norm_y / (norm_A * norm_x[k - 1])

        # Flip reductions and the ranks of Z
        reduction_XAX = _revert_interface(reduction_XAX, ra, rx, rx)
        reduction_XY = _revert_interface(reduction_XY, ry, rx)
        if enrichment_rank > 0:
            reduction_ZAX = _revert_interface(reduction_ZAX, ra, rz.reshape(-1, 1), rx)
            reduction_ZY = _revert_interface(reduction_ZY, ry, rz.reshape(-1, 1))
            rz = rz[::-1]

        # Flip tensor trains
        y = revert(y)
        A = revert(A)
        x = revert(x)

        # Flip sizes and norms
        sz = sz[::-1]
        norm_x = norm_x[::-1]
        norm_yAx = norm_yAx[::-1]
        flipped = not flipped

        # Report sweep info
        if verb > 0 and not flipped:
            print(
                f'amen_solve: iter={iteration}, err={maximal_error:.3e}, '
                f'res={maximal_residual:.3e}, rank={max(rx[:, 0])}'
            )

        # Check the stopping criteria
        satisfied = (maximal_error < tol or iteration >= nswp) and not flipped

        # Count the number of sweeps
        if not flipped:
            iteration = iteration + 1

    # Cast spatial solution to the desired form
    rx = ranks(x)
    norm_x_dist = np.exp(np.sum(np.log(np.abs(norm_x) + 1e-300)) / d)
    for k in range(d):
        x.cores[k][0] = x.cores[k][0].reshape(rx[k, 0], sz[k], 1, rx[k + 1, 0])
        x.cores[k][0] = x.cores[k][0] * norm_x_dist
    x.coeff = np.array([1.0 + 0j])
    x.tolerance = np.array([(norm_x_dist**d) * tol])

    return x


# ===== Helper functions =====


def _revert_interface(
    interface: list,
    ra: np.ndarray,
    rw: np.ndarray,
    rx: np.ndarray | None = None,
) -> list:
    """Flip right reductions to left form."""
    d = len(interface) - 1
    if rx is None:
        rx_arr = np.ones_like(rw)
    else:
        rx_arr = rx

    for i in range(d):
        iface = interface[i]
        if iface is not None and not np.isscalar(iface):
            ra_i = ra[i, 0] if ra.ndim > 1 else ra[i]
            rw_i = rw[i, 0] if rw.ndim > 1 else rw[i]
            rx_i = rx_arr[i, 0] if rx_arr.ndim > 1 else rx_arr[i]
            iface = iface.reshape(ra_i, rw_i * rx_i)
            iface = iface.T
            if rx is not None:
                iface = iface.reshape(rw_i, rx_i, ra_i)
            interface[i] = iface

    interface.reverse()
    return interface


def _reduce_matrix(
    interface: np.ndarray,
    w: np.ndarray,
    A: np.ndarray,
    x: np.ndarray,
    compute_nrm: bool = False,
) -> tuple[np.ndarray, float | None]:
    """Accumulate right interface reduction of the matrix.

    The Frobenius norm is computed, and the interface rescaled by it,
    only when compute_nrm is True; nrm is None otherwise.
    """
    ra1, n, m, ra2 = A.shape
    rx1 = x.shape[0]
    rx2 = x.shape[3]
    rw1 = w.shape[0]
    rw2 = w.shape[3]

    wc = w.reshape(rw1, n * rw2)
    wc = np.conj(wc)
    xc = x.reshape(rx1 * m, rx2)

    # Contract the interface with x, giving rx1*m x ra2*rw2
    iface = interface.reshape(ra2 * rw2, rx2)
    iface = xc @ iface.T
    iface = iface.reshape(rx1, m * ra2 * rw2)
    iface = iface.T
    iface = iface.reshape(m * ra2, rw2 * rx1)

    # Contract with A, giving ra1*n x rw2*rx1
    tmp = A.reshape(ra1 * n, m * ra2)
    iface = tmp @ iface
    iface = iface.reshape(ra1, n * rw2 * rx1)
    iface = iface.T
    iface = iface.reshape(n * rw2, rx1 * ra1)

    # Contract with the conjugate of w, giving rw1 x rx1*ra1
    iface = wc @ iface
    iface = iface.reshape(rw1 * rx1, ra1)
    iface = iface.T

    # DIV: f46428e1eeac5c60db737a
    nrm: float | None = None
    if compute_nrm:
        nrm = np.linalg.norm(iface, 'fro')
        if nrm > 0:
            iface = iface / nrm

    iface = iface.reshape(ra1, rw1, rx1)

    return iface, nrm


def _reduce_vector(
    interface: np.ndarray,
    w: np.ndarray,
    x: np.ndarray,
    compute_nrm: bool = False,
) -> tuple[np.ndarray, float | None]:
    """Accumulate right interface reduction of the vector.

    The Frobenius norm is computed, and the interface rescaled by it,
    only when compute_nrm is True; nrm is None otherwise.
    """
    rw1 = w.shape[0]
    rw2 = w.shape[3]
    rx1 = x.shape[0]
    rx2 = x.shape[3]
    n = x.shape[1]

    wc = w.reshape(rw1, n * rw2)
    tmp = x.reshape(rx1 * n, rx2)
    iface = interface.reshape(rx2, rw2) if interface.ndim <= 2 else interface

    if iface.ndim == 2:
        iface_2d = iface
    else:
        iface_2d = iface.reshape(rx2, rw2)

    # Contract the interface with x (rx1*n x rw2), then with the conjugate of w (rx1 x rw1)
    result = tmp @ iface_2d
    result = result.reshape(rx1, n * rw2)
    result = result @ wc.conj().T

    # DIV: a40c607d1bf7bcfbab075b
    nrm: float | None = None
    if compute_nrm:
        nrm = np.linalg.norm(result, 'fro')
        if nrm > 0:
            result = result / nrm

    return result, nrm


def _local_matvec(
    x: np.ndarray,
    left_WAX: np.ndarray,
    A: np.ndarray,
    right_WAX: np.ndarray,
) -> np.ndarray:
    """Matrix-vector product for the matrix in 3D TT form."""
    ra1, n, m, ra2 = A.shape
    rw1 = left_WAX.shape[0] if left_WAX.ndim >= 1 else 1
    rx1 = left_WAX.shape[1] if left_WAX.ndim >= 2 else 1
    rw2 = right_WAX.shape[1] if right_WAX.ndim >= 2 else 1
    rx2 = right_WAX.shape[2] if right_WAX.ndim >= 3 else 1

    # Handle scalar interfaces
    if np.isscalar(left_WAX) or (hasattr(left_WAX, 'size') and left_WAX.size == 1):
        rw1, rx1 = 1, 1
        left_WAX_flat = np.atleast_2d(left_WAX).reshape(1, 1)
    else:
        left_WAX_flat = left_WAX.reshape(rw1, rx1 * ra1) if left_WAX.ndim == 3 else left_WAX.reshape(rw1, -1)

    if np.isscalar(right_WAX) or (hasattr(right_WAX, 'size') and right_WAX.size == 1):
        rw2, rx2 = 1, 1
        right_WAX_flat = np.atleast_2d(right_WAX).reshape(1, 1)
    else:
        right_WAX_flat = right_WAX.reshape(ra2 * rw2, rx2)

    # Contract x with the right interface, giving rx1*m x ra2*rw2
    xc = x.reshape(rx1 * m, rx2)
    w = xc @ right_WAX_flat.T
    w = w.reshape(rx1, m * ra2 * rw2)
    w = w.T
    w = w.reshape(m * ra2, rw2 * rx1)

    # Contract with A, giving ra1*n x rw2*rx1
    tmp = A.reshape(ra1 * n, m * ra2)
    w = tmp @ w
    w = w.reshape(ra1 * n * rw2, rx1)
    w = w.T
    w = w.reshape(rx1 * ra1, n * rw2)

    # Contract with the left interface, giving rw1 x n*rw2
    w = left_WAX_flat @ w
    w = w.reshape(rw1 * n * rw2, 1)

    return w


def _local_bicgstab(
    A_op: LinearOperator,
    rhs: np.ndarray,
    x0: np.ndarray,
    tol: int | float | np.integer | np.floating,
    maxiter: int | np.integer,
    iteration_count: list[int] | None = None,
) -> tuple[np.ndarray, int]:
    """Local BiCGSTAB solve, returning the solution and scipy's convergence flag.

    When iteration_count is a one-element list, its element is set to the
    number of iterations the solver ran.

    A run that does not converge returns the first iterate with the
    smallest residual, rather than the last iterate scipy returns.

    DIV: 29b5b17b40deb2d2839a14
    """

    # The starting point is the iterate to beat
    best_x = x0.copy()
    best_residual = np.linalg.norm(rhs - A_op.matvec(x0), 2)

    # Keep the first iterate with the smallest residual
    def keep_the_best(x_iter: np.ndarray) -> None:
        nonlocal best_x, best_residual
        if iteration_count is not None:
            iteration_count[0] += 1
        residual = np.linalg.norm(rhs - A_op.matvec(x_iter), 2)
        if residual < best_residual:
            best_x = x_iter.copy()
            best_residual = residual

    # Run the solver
    x, info = bicgstab(A_op, rhs, x0=x0, rtol=tol, maxiter=maxiter, callback=keep_the_best)

    return (x if info == 0 else best_x), info


def _local_matrix(
    left_WAX: np.ndarray,
    A: np.ndarray,
    right_WAX: np.ndarray,
) -> np.ndarray:
    """Build the full local matrix from TT blocks."""
    ra1, n, m, ra2 = A.shape

    if np.isscalar(left_WAX) or (hasattr(left_WAX, 'size') and left_WAX.size == 1):
        rw1, rx1 = 1, 1
        left_flat = np.atleast_2d(left_WAX).reshape(1, 1)
    else:
        rw1 = left_WAX.shape[0]
        rx1 = left_WAX.shape[1] if left_WAX.ndim >= 2 else 1
        left_flat = left_WAX.reshape(rw1 * rx1, ra1)

    if np.isscalar(right_WAX) or (hasattr(right_WAX, 'size') and right_WAX.size == 1):
        rw2, rx2 = 1, 1
        right_flat = np.atleast_2d(right_WAX).reshape(1, 1)
    else:
        rw2 = right_WAX.shape[1] if right_WAX.ndim >= 2 else 1
        rx2 = right_WAX.shape[2] if right_WAX.ndim >= 3 else 1
        right_flat = right_WAX.reshape(ra2, rw2 * rx2)

    # Contract A with the left interface, giving rw1*rx1 x n*m*ra2
    tmp = A.reshape(ra1, n * m * ra2)
    B = left_flat @ tmp
    B = B.reshape(rw1, rx1, n, m * ra2)
    B = np.transpose(B, (0, 2, 1, 3))

    # Contract with the right interface, giving rw1*n*rx1*m x rw2*rx2
    B = B.reshape(rw1 * n * rx1 * m, ra2)
    B = B @ right_flat
    B = B.reshape(rw1 * n, rx1 * m, rw2, rx2)
    B = np.transpose(B, (0, 2, 1, 3))
    B = B.reshape(rw1 * n * rw2, rx1 * m * rx2)

    return B


def _local_vector(
    left_WX: np.ndarray,
    x: np.ndarray,
    right_WX: np.ndarray,
) -> np.ndarray:
    """Build the full local vector from TT blocks."""
    rx1, n, _, rx2 = x.shape

    if np.isscalar(left_WX) or (hasattr(left_WX, 'size') and left_WX.size == 1):
        rw1 = 1
        left_flat = np.atleast_2d(left_WX).reshape(1, rx1)
    else:
        rw1 = left_WX.shape[0]
        left_flat = left_WX.reshape(rw1, rx1)

    if np.isscalar(right_WX) or (hasattr(right_WX, 'size') and right_WX.size == 1):
        rw2 = 1
        right_flat = np.atleast_2d(right_WX).reshape(rx2, 1)
    else:
        rw2 = right_WX.shape[1] if right_WX.ndim >= 2 else 1
        right_flat = right_WX.reshape(rx2, rw2)

    # Contract x with the left interface (rw1 x n*rx2), then with the right one (rw1*n x rw2)
    w = x.reshape(rx1, n * rx2)
    w = left_flat @ w
    w = w.reshape(rw1 * n, rx2)
    w = w @ right_flat
    w = w.reshape(rw1 * n * rw2, 1)

    return w


def _grumble(
    A: TtClass,
    y: TtClass,
    x0: TtClass,
    tol: int | float | np.integer | np.floating,
    sv_floor: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement."""
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    # The tolerances must be non-negative real scalars
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float, np.integer, np.floating))
        or not np.isfinite(tol)
        or tol < 0
    ):
        raise ValueError('tol must be a non-negative real scalar.')
    if (
        isinstance(sv_floor, bool)
        or not isinstance(sv_floor, (int, float, np.integer, np.floating))
        or not np.isfinite(sv_floor)
        or sv_floor < 0
    ):
        raise ValueError('opts.sv_floor must be a non-negative real scalar.')

    # Matrix and right-hand side must be single tensor trains of the same dimension
    if not isinstance(A, TtClass) or not isinstance(y, TtClass):
        raise ValueError('Both matrix and right-hand-side should be ttclass.')
    if A.ncores != y.ncores:
        raise ValueError('Dimensions of matrix and right-hand-side do not match.')
    if A.ntrains > 1 or y.ntrains > 1:
        raise ValueError('Both matrix and right-hand-side should be shrinked before solution.')

    # The matrix must be square, and the right-hand side a vector with its mode sizes
    szA = sizes(A)
    if not np.all(szA[:, 0] == szA[:, 1]):
        raise ValueError('Matrix should be square.')

    szy = sizes(y)
    if not np.all(szy[:, 0] == szA[:, 1]):
        raise ValueError('Mode sizes of the right-hand-side do not match those of the matrix.')
    if not np.all(szy[:, 1] == 1):
        raise ValueError('The right-hand-side should be a vector.')

    # An initial guess must be a vector with the mode sizes of the matrix
    if isinstance(x0, TtClass):
        if A.ncores != x0.ncores:
            raise ValueError('Dimensions of matrix and initial guess do not match.')
        szx = sizes(x0)
        if not np.all(szx[:, 0] == szA[:, 1]):
            raise ValueError('Mode sizes of the initial guess do not match those of the matrix.')
        if not np.all(szx[:, 1] == 1):
            raise ValueError('The initial guess should be a vector.')
