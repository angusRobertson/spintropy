"""
Numerical integral route to the Redfield relaxation superoperator.
Syntax:

    R, dR = ngce(spin_system, H0, H1, dt, tau_est, reg=0, calc_err=False)

Parameters:

    H0 - static laboratory frame Hamiltonian commutation super-
         operator acting in the background, a matrix

    H1 - stochastic part (zero mean) of the laboratory frame
         Hamiltonian commutation superoperator, a list of
         matrices, one for each step of the MD trajectory.

    dt - time step of the MD trajectory, seconds

    tau_est - H1 autocorrelation time estimate for internal
              safety control, seconds

    reg - optional overall relaxation rate, this is added to
          every eigenvalue of the resulting matrix to prevent
          very small relaxation rates (e.g. singlets) from
          jumping into positive due to integration accuracy
          limits and then causing problems

    calc_err - request the error analysis, a boolean

Outputs:

    R  - laboratory frame relaxation superoperator

    dR - standard deviation of the mean of R, element by
         element, or None when calc_err is False

Note: enough trajectory points must be present to converge
      the ensemble averages and Redfield's integral.

Note: the result is returned in the LABORATORY FRAME - eli-
      minating non-secular terms is user's responsibility.

Translated from ngce.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    jpresteg@uga.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ngce.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import report, clean_up, num2str, unit_oper, unit_state, propagator, parfor


def _ngce_algorithm(H1s, P, spin_system, dt, n_tau_int_steps, liouv_zero, U, USP, calc_err, dim):
    """One trajectory stripe, the body of the parallel loop over the
    stripes. The stripe H1s is the loop item."""

    # Get the stripe started
    Ps = P
    F = sps.csc_matrix((dim, dim))

    # Trapezium rule for tau integral
    f_curr = clean_up(
        spin_system,
        -dt * H1s[0] @ Ps[0] @ H1s[0] @ Ps[0].conj().T,
        liouv_zero,
    )
    for tau in range(1, n_tau_int_steps):
        f_next = clean_up(
            spin_system,
            -dt * H1s[0] @ Ps[tau] @ H1s[tau] @ Ps[tau].conj().T,
            liouv_zero,
        )
        F = F + (f_curr + f_next) / 2
        f_curr = f_next

    # Keep real symmetric trace-preserving part
    F = np.real(F + F.conj().T) / 2
    F = F - (U.conj().T @ F @ U)[0, 0] * USP

    # Get stripe integral as a sparse array
    if sps.issparse(F):
        F_coo = F.tocoo()
        stripe_rows, stripe_cols, stripe_vals = F_coo.row, F_coo.col, F_coo.data
    else:
        # Dense accumulation: index the non-zeroes back out as flat arrays
        F_dense = np.asarray(F)
        stripe_rows, stripe_cols = np.nonzero(F_dense)
        stripe_vals = F_dense[stripe_rows, stripe_cols]

    # Get stripe integral squared element by element
    stripe_vals_sq = stripe_vals**2 if calc_err else None

    return stripe_rows, stripe_cols, stripe_vals, stripe_vals_sq


def ngce(
    spin_system: dict,
    H0: np.ndarray | sps.spmatrix,
    H1: list[np.ndarray | sps.spmatrix],
    dt: int | float | np.integer | np.floating,
    tau_est: int | float | np.integer | np.floating,
    reg: int | float | np.integer | np.floating = 0,
    *,
    calc_err: bool = False,
) -> tuple[np.ndarray | sps.spmatrix, np.ndarray | sps.spmatrix | None]:
    """Numerical integral route to the Redfield relaxation superoperator.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    H0 : ndarray or sparse matrix
        Static laboratory frame Hamiltonian commutation superoperator.
    H1 : list
        List of matrices, one for each step of the MD trajectory.
    dt : float
        Time step of the MD trajectory, seconds.
    tau_est : float
        H1 autocorrelation time estimate, seconds.
    reg : float, optional
        Overall relaxation rate regularisation. Default is 0.
    calc_err : bool, optional
        Request the error analysis. Default is False.

    Returns
    -------
    R : ndarray or sparse matrix
        Laboratory frame relaxation superoperator.
    dR : ndarray or sparse matrix or None
        Standard deviation of the mean of R, element by element,
        or None when calc_err is False.
    """

    # Check consistency
    _grumble(H0, H1, dt, tau_est)

    # Coherent dynamics timescale
    timescale = 2 * np.pi / _normest(H0)

    # Number of points in tau_c
    npts_in_tau_c = int(np.ceil(tau_est / dt))

    # Number of points under tau integral
    n_tau_int_steps = 5 * npts_in_tau_c

    # Trajectory point count
    traj_npts = len(H1)

    # Trajectory duration
    traj_dur = dt * (traj_npts - 1)

    # Print timing diagnostics
    report(spin_system, ' ')
    report(spin_system, f'Shortest period in H0:           {timescale:.5e} seconds')
    report(spin_system, f'Trajectory step length:          {dt:.5e} seconds')
    report(spin_system, f'Total trajectory length:         {traj_dur:.5e} seconds')
    report(spin_system, 'Total trajectory points:         ' + num2str(traj_npts))
    report(spin_system, f'User estimate for tau_c:         {tau_est:.5e} seconds')

    # Enforce sufficient H0 sampling
    report(spin_system, 'Trajectory points per H0 period: ' + num2str(timescale / dt))
    if timescale / dt < 50:
        raise ValueError('insufficient H0 dynamics sampling, reduce trajectory time step.')

    # Enforce sufficient tau_c sampling
    report(spin_system, 'Trajectory points per tau_est:   ' + num2str(tau_est / dt))
    if tau_est / dt < 10:
        raise ValueError('insufficient correlation function sampling, reduce trajectory time step.')

    # Enforce sufficient trajectory duration
    report(spin_system, 'Trajectory duration / tau_est:   ' + num2str(dt * (len(H1) - 1) / tau_est))
    if traj_dur / tau_est < 200:
        raise ValueError('insufficient ensemble average sampling, increase trajectory duration.')

    # Get propagators for tau integrals
    report(spin_system, 'computing H0 exponentials...')
    dim = H0.shape[0]
    P = [None] * n_tau_int_steps
    P[0] = sps.eye(dim, format='csc')
    P_dt = propagator(spin_system, H0, dt)
    for n in range(1, n_tau_int_steps):
        # Keep cleaning up insignificant non-zeroes
        P[n] = clean_up(
            spin_system,
            P_dt @ P[n - 1],
            spin_system['tols']['prop_chop'],
        )

    # Determine the number of stripes
    nstripes = traj_npts // n_tau_int_steps
    report(spin_system, f'trajectory cut into {nstripes} ensemble instances')

    # Cut the trajectory up into stripes
    H1_trimmed = H1[: nstripes * n_tau_int_steps]
    # Reshape into list of stripes: H1_stripes[s][tau]
    H1_stripes = []
    for s in range(nstripes):
        start = s * n_tau_int_steps
        H1_stripes.append(H1_trimmed[start : start + n_tau_int_steps])

    # Get the unit state projector
    U = unit_state(spin_system)
    USP = U @ U.conj().T

    # Compute trajectory stripe integrals
    report(spin_system, "computing Redfield's integral...")
    liouv_zero = spin_system['tols']['liouv_zero']

    # Each stripe is its own item, so a worker receives only its own stripes
    # KEEP: e6b7232837643bde600165
    stripes = parfor(
        _ngce_algorithm,
        H1_stripes,
        (P, spin_system, dt, n_tau_int_steps, liouv_zero, U, USP, calc_err, dim),
    )

    # Assemble the superoperator and keep real symmetric part
    if stripes:
        rows = np.concatenate([stripe[0] for stripe in stripes])
        cols = np.concatenate([stripe[1] for stripe in stripes])
        vals = np.concatenate([stripe[2] for stripe in stripes])
    else:
        rows = np.zeros(0, dtype=np.int64)
        cols = np.zeros(0, dtype=np.int64)
        vals = np.zeros(0)
    R_sum = sps.csc_matrix((vals, (rows, cols)), shape=(dim, dim))
    R = R_sum / nstripes

    # Error analysis
    dR = None
    if calc_err:
        # Assemble the matrix of variances
        vals_sq = np.concatenate([stripe[3] for stripe in stripes]) if stripes else np.zeros(0)
        R_sq_sum = sps.csc_matrix((vals_sq, (rows, cols)), shape=(dim, dim))
        dR_var = (R_sq_sum - R_sum.power(2) / nstripes) / (nstripes * (nstripes - 1))

        # Get the standard deviations of the mean
        dR_var = sps.csc_matrix(np.real(dR_var), copy=True)
        dR_var.data[dR_var.data < 0] = 0
        dR = dR_var.sqrt()

    # Apply regularisation
    if reg != 0:
        R = R - reg * unit_oper(spin_system)

    # Make sure the unit state is not damped
    R = R - (U.conj().T @ R @ U)[0, 0] * USP

    return R, dR


def _normest(matrix: np.ndarray | sps.spmatrix, tol: float = 1e-6) -> float:
    """MATLAB normest(): power-iteration estimate of the largest singular value.

    Parameters
    ----------
    matrix : ndarray or sparse matrix
        Matrix whose 2-norm is to be estimated.
    tol : float, optional
        Relative convergence tolerance. MATLAB's default is 1e-6.

    Returns
    -------
    float
        Estimate of the largest singular value.
    """

    # DIV: 943742a15fe432f5cde5aa

    # Start the iteration from the column absolute sums
    if sps.issparse(matrix):
        x = np.asarray(abs(matrix).sum(axis=0)).reshape(-1)
    else:
        x = np.abs(np.asarray(matrix)).sum(axis=0).reshape(-1)

    # A zero matrix has a zero norm
    est = float(np.linalg.norm(x))
    if est == 0.0:
        return est
    x = x / est

    # Power iteration on the normal matrix
    est_prev = 0.0
    iteration = 0
    while abs(est - est_prev) > tol * est:
        est_prev = est
        sx = np.asarray(matrix @ x).reshape(-1)

        # Restart from a random vector if the iterate is annihilated
        if not np.any(sx):
            sx = np.random.rand(sx.size)
        x = np.asarray(matrix.conj().T @ sx).reshape(-1)
        norm_x = float(np.linalg.norm(x))
        est = norm_x / float(np.linalg.norm(sx))
        x = x / norm_x

        # Give up after 100 iterations
        iteration = iteration + 1
        if iteration > 100:
            break

    return est


def _grumble(
    H0: np.ndarray | sps.spmatrix,
    H1: list[np.ndarray | sps.spmatrix],
    dt: int | float | np.integer | np.floating,
    tau_est: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for ngce inputs."""

    if not (isinstance(H0, np.ndarray) or sps.issparse(H0)):
        raise ValueError('H0 must be a matrix.')

    if not isinstance(H1, list):
        raise ValueError('H1 must be a list of matrices.')

    if not (np.isscalar(dt) and np.isreal(dt) and dt > 0):
        raise ValueError('dt must be a positive real number.')

    if not (np.isscalar(tau_est) and np.isreal(tau_est) and tau_est > 0):
        raise ValueError('tau_est must be a positive real number.')


# "To engage in hand-to-hand combat, a trooper must have lost
# somewhere on the battlefield his rifle, pistol, knife, belt,
# shovel, vest, and helmet. He must also have found a comple-
# tely clean spot with not a single stick or stone on it. And
# only then can he engage in ferocious hand-to-hand combat
# with a similar dumbass."
#
# A Russian hand-to-hand combat instructor
