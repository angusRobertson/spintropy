"""
Slow passage detection - calculates spectrum values at the user-
specified frequency positions using the Fourier transform of the
Liouville - von Neumann equation. The biggest advantage over the
fid+fft style detection is easy parallelization and the possibil-
ity of getting spectrum values at specific frequencies without
recalculating the entire free induction decay.

Syntax:

    spectrum = slowpass(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']     - list with two elements giving the
                              spectrum frequency extents in Hz

    parameters['npoints']   - number of points in the spectrum

    parameters['rho0']      - initial state

    parameters['coil']      - detection state

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Outputs:

    spectrum - the spectrum of the system with the specified
               starting state detected on the specified coil
               state within the frequency interval requested

Note: relaxation must be present in the system dynamics, or the
      matrix inversion operation would fail to converge. The re-
      laxation matrix R must *not* be thermalized.

Translated from slowpass.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=slowpass.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import mlinspace, num2str, parfor, reduce, report, sim2liouv
from spintropy.kernel.backend import get_backend, to_gpu, to_cpu


def _slowpass_gpu_algorithm(n, freq_grid, coil_gpu, L_gpu, Id_gpu, rho_gpu):
    """One frequency point, direct solve on the GPU."""

    # Resolve this process's array namespace
    # KEEP: 5487687be50aebc4364130
    bk = get_backend()

    # Run the calculation using backslash
    A = 1j * L_gpu + 1j * freq_grid[n] * Id_gpu
    spectrum_subs = bk.xp.vdot(coil_gpu, bk.xp.linalg.solve(A, rho_gpu))

    # Gather the answer back to the host
    return complex(to_cpu(spectrum_subs))


class _IluPreconditioner:
    """The incomplete LU preconditioner, made broadcastable.

    SciPy's ``spilu()`` returns an opaque ``SuperLU`` that cannot be pickled,
    so what travels to the workers is the matrix and the recipe; each worker
    performs the factorisation once, on first use, and then applies it
    through ``SuperLU.solve`` exactly as the client would have.

    The factorisation keeps the rows and columns in their natural order and
    takes every non-zero diagonal as its pivot, as a Crout incomplete LU
    does.
    """

    def __init__(self, matrix, drop_tol=1e-3):
        self.matrix = matrix
        self.drop_tol = drop_tol
        self._lu = None

    def __getstate__(self):
        # Never ship the SuperLU: it is what cannot be pickled
        return (self.matrix, self.drop_tol)

    def __setstate__(self, state):
        self.matrix, self.drop_tol = state
        self._lu = None

    @property
    def shape(self):
        return self.matrix.shape

    @property
    def dtype(self):
        return self.matrix.dtype

    def matvec(self, vector):
        # Factorise once, in the natural order and on the diagonal pivots, as a Crout incomplete LU does
        if self._lu is None:
            self._lu = spla.spilu(self.matrix, drop_tol=self.drop_tol, permc_spec='NATURAL', diag_pivot_thresh=0.0)

        # Apply the incomplete factors
        return self._lu.solve(vector)


def _slowpass_gmres_algorithm(n, freq_grid, spin_system, coil_subs, L_subs, Id_subs, rho0_subs, precond, n_subs):
    """One frequency point, preconditioned GMRES."""

    # Wrap the broadcast preconditioner for this worker's first use
    M = spla.LinearOperator(precond.shape, precond.matvec, dtype=precond.dtype) if precond is not None else None

    # Run using preconditioned GMRES
    A = 1j * L_subs + 1j * freq_grid[n] * Id_subs
    x, info = spla.gmres(A, rho0_subs, M=M, restart=10, rtol=1e-6, maxiter=n_subs)

    # Announce a non-converged iterate, then use it anyway
    if info != 0:
        report(
            spin_system,
            'gmres(10) did not converge to the requested '
            'tolerance at point ' + num2str(n + 1) + ', using the returned iterate...',
        )

    # Project onto the coil state
    return np.vdot(coil_subs, x)


def _slowpass_backslash_algorithm(n, freq_grid, coil_subs, L_subs, Id_subs, rho0_subs):
    """One frequency point, direct solve on the CPU."""

    # Run using backslash on CPU
    A = 1j * L_subs + 1j * freq_grid[n] * Id_subs
    if sps.issparse(A):
        x = spla.spsolve(A, rho0_subs)
    else:
        x = np.linalg.solve(A if isinstance(A, np.ndarray) else A.toarray(), rho0_subs)

    # Project onto the coil state
    return np.vdot(coil_subs, x)


def _proj_fwd(P: np.ndarray | sps.spmatrix | int | float, A: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Apply projector forward: P.conj().T @ A, handling a scalar unit projector."""

    if isinstance(P, (int, float, np.integer, np.floating)) and P == 1:
        return A
    return P.conj().T @ A


def _proj_both(P: np.ndarray | sps.spmatrix | int | float, A: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Apply projector on both sides: P.conj().T @ A @ P, handling a scalar unit projector."""

    if isinstance(P, (int, float, np.integer, np.floating)) and P == 1:
        return A
    return P.conj().T @ A @ P


def slowpass(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Slow passage (frequency-domain) spectrum calculation.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.
    parameters : dict
        Experiment parameters dictionary (see module docstring).
    H : ndarray or sparse matrix
        Hamiltonian matrix.
    R : ndarray or sparse matrix
        Relaxation superoperator.
    K : ndarray or sparse matrix
        Kinetics superoperator.

    Returns
    -------
    spectrum : ndarray
        Complex spectrum values at the requested frequencies.
    """
    # Check consistency
    _grumble(parameters, H, R, K)

    # Get the frequency grid
    freq_grid = 2 * np.pi * mlinspace(parameters['sweep'][0], parameters['sweep'][1], parameters['npoints'])

    # Preallocate the answer
    spectrum = np.zeros(len(freq_grid), dtype=complex)

    # Move into adjoint representation if needed
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Compose the Liouvillian
    L = H + 1j * R + 1j * K

    # Compute subspace projectors
    projectors = reduce(spin_system, L, parameters['coil'])

    # Loop over subspaces
    for k in range(len(projectors)):
        # Project into the current subspace
        # DIV: 195cea6358ea211373bf78
        P = projectors[k]
        rho0_subs = _proj_fwd(P, parameters['rho0'])
        coil_subs = _proj_fwd(P, parameters['coil'])

        # Flatten to 1D for dot products (projections may yield 2D);
        # np.asarray() is essential to handle np.matrix objects whose
        # .ravel() returns shape (1, N) instead of (N,)
        if sps.issparse(rho0_subs):
            rho0_subs = np.asarray(rho0_subs.toarray()).ravel()
        else:
            rho0_subs = np.asarray(rho0_subs).ravel()
        if sps.issparse(coil_subs):
            coil_subs = np.asarray(coil_subs.toarray()).ravel()
        else:
            coil_subs = np.asarray(coil_subs).ravel()
        L_subs = _proj_both(P, L)
        n_subs = L_subs.shape[0]
        Id_subs = sps.eye(n_subs, format='csc')

        # Run backslash on the GPU if instructed
        if 'gpu' in spin_system['sys']['enable']:
            # Inform the user
            report(spin_system, 'using GPU backslash path...')

            # Move the objects to GPU
            L_gpu = to_gpu(L_subs.toarray() if sps.issparse(L_subs) else np.asarray(L_subs))
            rho_gpu = to_gpu(np.asarray(rho0_subs, dtype=complex))
            coil_gpu = to_gpu(np.asarray(coil_subs, dtype=complex))
            Id_gpu = to_gpu(Id_subs)

            # Run the calculation using backslash
            contributions = parfor(
                _slowpass_gpu_algorithm,
                range(len(freq_grid)),
                (freq_grid, coil_gpu, L_gpu, Id_gpu, rho_gpu),
            )

        # Choose the CPU path based on problem size
        elif n_subs > 5000 and rho0_subs.ndim == 1:
            # Inform the user
            report(spin_system, 'using preconditioned CPU GMRES path...')

            # Get preconditioners
            mean_freq = np.mean(freq_grid)
            try:
                M_prec = _IluPreconditioner(sps.csc_matrix(1j * L_subs + 1j * mean_freq * Id_subs), drop_tol=1e-3)
                M_prec.matvec(np.zeros(L_subs.shape[0], dtype=complex))
            except Exception:
                M_prec = None

            # Run the calculation in parallel
            contributions = parfor(
                _slowpass_gmres_algorithm,
                range(len(freq_grid)),
                (freq_grid, spin_system, coil_subs, L_subs, Id_subs, rho0_subs, M_prec, n_subs),
            )

        else:
            # Inform the user
            report(spin_system, 'using CPU backslash path...')

            # Run the calculation in parallel
            contributions = parfor(
                _slowpass_backslash_algorithm,
                range(len(freq_grid)),
                (freq_grid, coil_subs, L_subs, Id_subs, rho0_subs),
            )

        # Add this subspace to the answer
        spectrum = spectrum + np.asarray(contributions, dtype=complex)

    # Get the sampling rate implied by the frequency grid
    sample_rate = (
        abs(parameters['sweep'][1] - parameters['sweep'][0]) * parameters['npoints'] / (parameters['npoints'] - 1)
    )

    # Match the unnormalised FFT amplitude convention
    spectrum = spectrum * sample_rate

    return spectrum


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Input validation for slowpass."""
    # Validate H, R, K
    for name, mat in [('H', H), ('R', R), ('K', K)]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
        if mat.ndim != 2:
            raise ValueError('H, R and K arguments must be matrices.')

    # Validate dimensions match
    if H.shape != R.shape or R.shape != K.shape:
        raise ValueError('H, R and K matrices must have the same dimension.')

    # Validate sweep
    if 'sweep' not in parameters:
        raise ValueError("spectral range must be specified in parameters['sweep'] variable.")
    sweep = parameters['sweep']
    if not isinstance(sweep, (list, np.ndarray)) or len(sweep) != 2:
        raise ValueError("parameters['sweep'] vector must have two real elements.")

    # Validate npoints
    if 'npoints' not in parameters:
        raise ValueError("number of points must be specified in parameters['npoints'] variable.")
    npoints = parameters['npoints']
    if not (isinstance(npoints, (int, np.integer)) and int(npoints) >= 2 and int(npoints) == npoints):
        raise ValueError("parameters['npoints'] should be an integer greater than one.")

    # Validate rho0
    if 'rho0' not in parameters:
        raise ValueError("the initial state must be specified in parameters['rho0'] variable.")
    rho0 = parameters['rho0']
    if not (isinstance(rho0, np.ndarray) or sps.issparse(rho0)) or rho0.ndim > 2:
        raise ValueError("parameters['rho0'] must be a numeric matrix.")
    if rho0.shape[0] != H.shape[1]:
        raise ValueError("parameters['rho0'] must have the same number of rows as H.")

    # Validate coil
    if 'coil' not in parameters:
        raise ValueError("the detection state must be specified in parameters['coil'] variable.")
    coil = parameters['coil']
    if not (isinstance(coil, np.ndarray) or sps.issparse(coil)) or coil.ndim > 2:
        raise ValueError("parameters['coil'] must be a numeric matrix.")
    if coil.shape[0] != H.shape[1]:
        raise ValueError("parameters['coil'] must have the same number of rows as H.")
