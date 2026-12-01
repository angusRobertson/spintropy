"""
A transfer of coherence from longitudinal magnetization into a two-spin
singlet state with a distribution of B1 powers. An ensemble of ten spin
systems with different power levels is simultaneously driven to optimal
fidelity, which in this case is 1/sqrt(2) = 0.7071

Curvilinear GRAPE interface is used - the user specifies the definition
of the curvilinear coordinates and the Jacobian. In this case, the
coordinates are phase-amplitude.

Translated from features_curv.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.sparse.linalg import norm as spnorm

from spintropy import (
    create,
    basis,
    state,
    singlet,
    operator,
    assume,
    hamiltonian,
    optimcon,
    fmaxnewton,
    grape_curv,
    GrapeOutputs,
    shaped_pulse_xy,
    coherence,
    correlation,
    stateinfo,
)


# Curvilinear coordinates
def _u2x(u: np.ndarray) -> np.ndarray:
    return np.array([u[0] * np.cos(u[1]), u[0] * np.sin(u[1])])


# Curvilinear coordinate Jacobian
def _dx_du(u: np.ndarray) -> np.ndarray:
    return np.array([[np.cos(u[1]), np.sin(u[1])], [-u[0] * np.sin(u[1]), u[0] * np.cos(u[1])]])


# DIV: 220a58dcc8d4cdef5c87d6
def _curv_objective(
    waveform_u: np.ndarray, spin_system: dict, n_outputs: GrapeOutputs = GrapeOutputs.FIDELITY
) -> tuple[list, np.ndarray, np.ndarray | None, None]:
    """GRAPE objective handle binding the curvilinear maps to grape_curv()."""
    return grape_curv(waveform_u, _u2x, _dx_du, spin_system, n_outputs=n_outputs)


def features_curv():
    """Curvilinear GRAPE optimisation for singlet state transfer."""

    # Magnetic field
    sys = {'magnet': 14.1}

    # Isotopes
    sys['isotopes'] = ['13C', '13C']

    # Interactions
    inter = {'zeeman': {'scalar': [0.00, 0.25]}, 'coupling': {'scalar': [[None, None], [None, None]]}}
    inter['coupling']['scalar'][0][1] = 60.0

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up and normalise the initial state
    rho_init = state(spin_system, 'Lz', 'all')
    rho_init = rho_init / spnorm(rho_init)

    # Set up and normalise the target state
    rho_targ = singlet(spin_system, 0, 1)
    rho_targ = rho_targ / spnorm(rho_targ)

    # Get the control operators
    Lx = operator(spin_system, 'Lx', '13C')
    Ly = operator(spin_system, 'Ly', '13C')

    # Drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Define control parameters
    control = {}
    control['isotopes'] = ['13C']
    control['channels'] = [1, 1]
    control['drifts'] = [[H]]
    control['operators'] = [Lx, Ly]

    # Starting and destination states
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Slice durations and power levels
    control['pulse_dt'] = 1e-3 * np.ones(50)
    control['pwr_levels'] = 2 * np.pi * 100 * np.linspace(0.6, 1.4, 11)

    # Penalty, optimisation method and termination condition
    control['penalties'] = ['SNS']
    control['p_weights'] = 100
    control['method'] = 'lbfgs'
    control['max_iter'] = 100

    # Diagnostic output
    control['plotting'] = ['correlation_order', 'coherence_order', 'xy_controls', 'robustness', 'spectrogram']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Initial guess
    guess_u = np.vstack([np.ones(50), (np.pi / 2) * np.random.randn(50)])

    # Run LBFGS GRAPE pulse optimisation
    curv_profile, _ = fmaxnewton(spin_system, _curv_objective, guess_u)

    # Get Cartesian components of the pulse
    cart_profile = np.zeros_like(curv_profile)
    for n in range(curv_profile.shape[1]):
        cart_profile[:, n] = _u2x(curv_profile[:, n])
    cart_profile = np.mean(control['pwr_levels']) * cart_profile
    CLx = cart_profile[0, :]
    CLy = cart_profile[1, :]

    # Simulate the optimised pulse
    rho, _, _ = shaped_pulse_xy(spin_system, H, [Lx, Ly], [CLx, CLy], control['pulse_dt'], rho_init, 'expv-pwc')

    # Filter out the singlet state
    rho = coherence(spin_system, rho, [['13C', 0]])
    rho = correlation(spin_system, rho, 2, '13C')

    # Run state diagnostics
    stateinfo(spin_system, rho, 5)


if __name__ == '__main__':
    features_curv()
