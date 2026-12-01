"""
A special case of Gradient Ascent Pulse Engineering (GRAPE) objective
function and gradient with respect to the vector of waveform slice
durations.

Syntax:

   fidelity, grad = tgrape(spin_system, drift, controls, waveform,
                           dt_grid, time_unit, rho_init, rho_targ)

Parameters:

  drift               - the drift Liouvillian, a matrix

  controls            - control operators, a list of matrices

  waveform            - control coefficients for each control
                        operator (rows) at each time slice
                        (columns), rad/s

  dt_grid             - time slice durations, a 1D array in the
                        units of time chosen so that the elements
                        are of the order of 1

  time_unit           - unit of time, seconds; this is needed
                        because optimisers get stuck when the
                        variables are badly scaled

  rho_init            - initial state of the system, a column
                        vector

  rho_targ            - target state of the system, a column
                        vector

Outputs:

  fidelity            - fidelity of the control sequence

  grad                - gradient of the fidelity with respect to
                        the durations of the slices

Translated from tgrape.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=tgrape.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def tgrape(
    spin_system: dict,
    drift: np.ndarray | sps.spmatrix,
    controls: list,
    waveform: np.ndarray,
    dt_grid: np.ndarray,
    time_unit: int | float | np.integer | np.floating,
    rho_init: np.ndarray,
    rho_targ: np.ndarray,
    n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM,
) -> tuple[float, np.ndarray | None]:
    """GRAPE objective and gradient w.r.t. slice durations.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    drift : matrix
        Drift Liouvillian.
    controls : list
        List of control operator matrices.
    waveform : np.ndarray
        Control coefficients, shape (nctrls, nsteps).
    dt_grid : np.ndarray
        Time slice durations, 1D array.
    time_unit : float
        Unit of time in seconds.
    rho_init : np.ndarray
        Initial state column vector.
    rho_targ : np.ndarray
        Target state column vector.
    n_outputs : DistortionOutputs
        WAVEFORM for the fidelity alone, JACOBIAN to have the
        gradient computed as well. The member names read as the
        distortion family they were minted for; here the two slots
        are fidelity and gradient.

    Returns
    -------
    fidelity : float
        Fidelity of the control sequence.
    grad : np.ndarray or None
        Gradient w.r.t. slice durations, None when n_outputs is
        WAVEFORM.
    """
    # Lazy imports
    from spintropy import step
    from spintropy.kernel.backend import to_cpu

    # Check consistency
    _grumble(spin_system, drift, controls, waveform, dt_grid, time_unit, rho_init, rho_targ)

    # Take an integer time grid as a double
    # DIV: a0170cfd9926cd6c291b8c
    if np.issubdtype(dt_grid.dtype, np.integer):
        dt_grid = dt_grid.astype(np.float64)

    # Count the time steps
    nsteps = waveform.shape[1]

    # Convert time units
    dt_grid_s = dt_grid * time_unit

    # Preallocate trajectories
    dim = rho_init.shape[0]
    fwd_traj = np.zeros((dim, nsteps + 1), dtype=complex)
    bwd_traj = np.zeros((dim, nsteps + 1), dtype=complex)

    # Hush up the output
    spin_system_quiet = dict(spin_system)
    spin_system_quiet['sys'] = dict(spin_system['sys'])
    spin_system_quiet['sys']['output'] = 'hush'

    # Initialise forward and backward trajectories
    fwd_traj[:, 0] = (
        np.asarray(rho_init.todense()).ravel() if hasattr(rho_init, 'todense') else np.asarray(rho_init).ravel()
    )
    bwd_traj[:, 0] = (
        np.asarray(rho_targ.todense()).ravel() if hasattr(rho_targ, 'todense') else np.asarray(rho_targ).ravel()
    )

    # Compute trajectories
    for n in range(nsteps):
        # Start with the drift generator
        L_forw = drift.copy()
        L_back = drift.conj().T.copy()

        # Add current controls
        for k in range(len(controls)):
            L_forw = L_forw + waveform[k, n] * controls[k]
            L_back = L_back + waveform[k, nsteps - 1 - n] * controls[k].conj().T

        # Take time steps forwards and backwards
        # GAP: ae3ef98d31eb712ac24c99
        fwd_traj[:, n + 1] = to_cpu(step(spin_system_quiet, L_forw, fwd_traj[:, n], +dt_grid_s[n]))
        bwd_traj[:, n + 1] = to_cpu(step(spin_system_quiet, L_back, bwd_traj[:, n], -dt_grid_s[nsteps - 1 - n]))

    # Flip the backward trajectory
    bwd_traj = bwd_traj[:, ::-1]

    # Compute Re(<a|b>) fidelity
    rho_targ_vec = (
        np.asarray(rho_targ.todense()).ravel() if hasattr(rho_targ, 'todense') else np.asarray(rho_targ).ravel()
    )
    fidelity = np.real(rho_targ_vec.conj() @ fwd_traj[:, -1])

    # Compute gradient
    grad: np.ndarray | None = None
    if n_outputs > 1:
        # Preallocate results
        grad = np.zeros_like(dt_grid, dtype=np.float64)

        # Loop over control sequence
        for n in range(nsteps):
            # Make evolution generator
            L = drift.copy()
            for k in range(len(controls)):
                L = L + waveform[k, n] * controls[k]

            # Compute fidelity derivative
            grad[n] = np.real(-1j * (bwd_traj[:, n].conj() @ (L @ fwd_traj[:, n])))

        # Convert time units
        grad = grad * time_unit

    return fidelity, grad


def _grumble(
    spin_system: dict,
    drift: np.ndarray | sps.spmatrix,
    controls: list,
    waveform: np.ndarray,
    dt_grid: np.ndarray,
    time_unit: int | float | np.integer | np.floating,
    rho_init: np.ndarray,
    rho_targ: np.ndarray,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('optimal control module requires Liouville space formalism.')
    if not hasattr(rho_init, 'shape') or rho_init.ndim < 1:
        raise ValueError('rho_init must be a column vector.')
    if not hasattr(rho_targ, 'shape') or rho_targ.ndim < 1:
        raise ValueError('rho_targ must be a column vector.')
    if not hasattr(drift, 'shape') or drift.shape[0] != drift.shape[1]:
        raise ValueError('drift must be a square matrix.')
    if drift.shape[0] != rho_init.shape[0] or drift.shape[0] != rho_targ.shape[0]:
        raise ValueError('dimensions of drift, rho_init, and rho_targ must be consistent.')
    if not isinstance(controls, list):
        raise ValueError('controls must be a list of square matrices.')
    for n in range(len(controls)):
        if (
            not hasattr(controls[n], 'shape')
            or controls[n].shape[0] != controls[n].shape[1]
            or controls[n].shape[0] != drift.shape[0]
        ):
            raise ValueError('control operators must have the same size as drift operators.')
    if not np.isrealobj(waveform):
        raise ValueError('waveform must be a real numeric array.')
    if waveform.shape[0] != len(controls):
        raise ValueError('number of waveform rows must be equal to the number of controls.')
    if not np.isrealobj(dt_grid) or dt_grid.ndim != 1 or np.any(~np.isfinite(dt_grid)):
        raise ValueError('dt_grid must be a finite real 1D array.')
    if dt_grid.size != waveform.shape[1]:
        raise ValueError('numel(dt_grid) must be equal to the number of waveform columns.')
    if (
        not np.issubdtype(np.asarray(time_unit).dtype, np.number)
        or not np.isrealobj(time_unit)
        or np.size(time_unit) != 1
        or not np.all(np.isfinite(time_unit))
        or np.any(np.asarray(time_unit) <= 0)
    ):
        raise ValueError('time_unit must be a finite positive real scalar.')
