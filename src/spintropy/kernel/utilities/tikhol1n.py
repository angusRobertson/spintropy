"""
L1 norm Tikhonov regularised solver for A*x=y where A is an
ill-conditioned matrix. The error functional is
norm(A*x-y,2)**2 + lambda*norm(x,1), minimised using the
FISTA algorithm. The user specifies the desired number of
non-zeroes, lambda parameter is then found by bracketing /
bisection. Syntax:

    x, err, reg = tikhol1n(A, y, nnzt)

Parameters:

    A    - a real or complex matrix (2D numpy array)

    y    - a real or complex column vector (1D numpy array)

    nnzt - the target for the number of non-zeroes
           in the solution

Outputs:

    x   - a real or complex vector (1D numpy array)

    err - squared 2-norm of the fitting error divided
          by the squared 2-norm of the solution

    reg - 1-norm of the solution

Translated from tikhol1n.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=tikhol1n.m

"""

from __future__ import annotations

import numpy as np

from spintropy import int2str, num2str
from spintropy.kernel.utilities.ngce import _normest


def tikhol1n(
    A: np.ndarray,
    y: np.ndarray,
    nnzt: int,
) -> tuple[np.ndarray, float, float]:
    """
    L1 norm Tikhonov regularised solver using FISTA with
    automatic non-zero count targeting via bisection.

    Parameters
    ----------
    A : numpy.ndarray
        Real or complex matrix, shape (m, n).

    y : numpy.ndarray
        Real or complex column vector, shape (m,) or (m, 1).

    nnzt : int
        Target number of non-zeroes in the solution.

    Returns
    -------
    x : numpy.ndarray
        Solution vector, shape (n,).

    err : float
        Squared 2-norm of the fitting error divided by
        the squared 2-norm of the solution.

    reg : float
        1-norm of the solution.
    """

    # Check consistency
    _grumble(A, y, nnzt)

    # Flatten y to 1D if needed
    y = np.asarray(y).ravel()

    # Tolerances, relative: of the 2-norm estimate, and of the step norm at convergence
    normest_tol = 1e-3
    step_norm_tol = 1e-6

    # Pre-compute conjugate transpose
    A_ct = A.conj().T

    # Lipschitz constant and initial threshold
    L = 2.0 * (1.0 + normest_tol) * np.float64(_normest(A, normest_tol)) ** 2
    thr = 1.0 / L

    # Complex soft thresholding function
    def soft_thr(x_in, thr_val):
        return np.sign(x_in) * np.maximum(np.abs(x_in) - thr_val, 0.0)

    # Zero initial guess
    n_cols = A.shape[1]
    x = np.zeros(n_cols, dtype=A.dtype)
    x_old = x.copy()

    # Threshold brackets for NNZ targeting
    thr_lower = 0.0
    thr_upper = float(np.max(np.abs(A_ct @ y)))

    # Iteration counters and momentum
    t = 1.0
    iter_count = 0
    converged = False

    # Tell the user we are starting to iterate
    print(f'FISTA called with target nnz = {int2str(nnzt)}')

    # FISTA loop
    while not converged:
        # Error vector
        err_vec = A @ x - y

        # Error gradient
        g = 2.0 * (A_ct @ err_vec)

        # Compute proximal point
        x_prox = soft_thr(x - g / L, thr)

        # Update Nesterov momentum
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t**2))

        # Take the step
        x = x_prox + ((t - 1.0) / t_new) * (x_prox - x_old)

        # Check convergence
        soln_norm = np.linalg.norm(x_prox, 2)
        step_norm = np.linalg.norm(x_prox - x_old, 2)
        if soln_norm > 0:
            converged = step_norm < step_norm_tol * soln_norm
        else:
            converged = False

        # Close the loop
        t = t_new
        x_old = x_prox.copy()
        iter_count += 1

        # Progress report and nnz targeting
        if (iter_count % 1000 == 0) or converged:
            # Current number of non-zeroes
            current_nnz = int(np.count_nonzero(x))

            # Check solution health and the nnz target within +/-1 tolerance
            if current_nnz == 0 or (converged and current_nnz not in [nnzt - 1, nnzt, nnzt + 1]):
                # Decisions
                if current_nnz > nnzt:
                    # Need fewer non-zeroes
                    thr_lower = thr
                else:
                    # Need more non-zeroes
                    thr_upper = thr

                # Recalculate midpoint
                thr = (thr_lower + thr_upper) / 2.0

                # Restart the calculation
                t = 1.0
                converged = False

                # Inform the user
                print(f'zero threshold brackets updated: lower {num2str(thr_lower)}, upper {num2str(thr_upper)}')

                # Detect stagnation
                if (thr_upper + thr_lower) > 0:
                    if (thr_upper - thr_lower) / (thr_upper + thr_lower) < 1e-6:
                        raise ValueError('nnz target unreachable')

            else:
                # Get solver state metrics
                err = np.linalg.norm(err_vec, 2) ** 2 / np.linalg.norm(x, 2) ** 2
                reg = np.linalg.norm(x, 1)

                # Print the report
                print(
                    f'FISTA iter {int2str(iter_count)}, nnz {int2str(current_nnz)}, '
                    f'rel. sq. err. {num2str(err)}, 1-norm {num2str(reg)}, '
                    f'rel. step {num2str(step_norm / soln_norm)}, zero thr. {num2str(thr)}'
                )

    return x, err, reg


def _grumble(A: np.ndarray, y: np.ndarray, nnzt: int) -> None:
    """Consistency enforcement for tikhol1n inputs."""
    if not isinstance(A, np.ndarray) or A.ndim != 2:
        raise ValueError('A must be a numeric matrix.')
    if not isinstance(y, np.ndarray):
        raise ValueError('y must be a numeric column vector.')
    if y.ndim > 2 or (y.ndim == 2 and y.shape[1] != 1):
        raise ValueError('y must be a numeric column vector.')
    y_flat = y.ravel()
    if A.shape[0] != y_flat.shape[0]:
        raise ValueError('the number of rows in A must match the number of elements in y.')
    if not isinstance(nnzt, (int, np.integer)):
        raise ValueError('nnzt must be a positive integer.')
    if nnzt < 1:
        raise ValueError('nnzt must be a positive integer.')
    if nnzt > A.shape[1]:
        raise ValueError('nnzt cannot exceed the number of columns in A.')
