"""
Nutation frequency selective excitation described in Glaser group
paper (https://doi.org/10.1016/j.jmr.2004.12.005). User-specified
nutation frequency intervals have magnetisation arriving into
user specified states. The pulse is phase-modulated.

Translated from pattern_pulse_1.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.sparse.linalg import norm as spnorm
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    fmaxnewton,
    grape_phase,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    operator,
    optimcon,
    parfor,
    spinach_capture,
    state,
)
from spintropy.examples.optimal_control.pattern_pulse_pwr_replay import pattern_pulse_pwr_replay


@add_citation('Kobzar2005', 'Pattern pulse optimal control design')
def pattern_pulse_1():
    """Nutation frequency selective excitation pulse optimisation."""

    # Magnetic field
    sys = {'magnet': 28.18}

    # Single carbon spin
    sys['isotopes'] = ['13C']

    # Transmitter is on resonance
    inter = {'zeeman': {'scalar': [0]}}

    # No approximations
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get pertinent spin states
    Sx = state(spin_system, 'Lx', '13C')
    Sx = Sx / spnorm(Sx)
    Sz = state(spin_system, 'Lz', '13C')
    Sz = Sz / spnorm(Sz)

    # Get pertinent control operators
    Lx = operator(spin_system, 'Lx', '13C')
    Ly = operator(spin_system, 'Ly', '13C')

    # Get the drift Hamiltonian (zero here)
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Nutation frequency range in Hz
    nutf_range = np.linspace(6e3, 14e3, 128)

    # Excitation pattern
    X = np.ones(128)
    X[0:20] = 0
    X[108:128] = 0
    X[53:73] = 0
    Z = np.zeros(128)
    Z[0:20] = 1
    Z[108:128] = 1
    Z[53:73] = 1

    # Plot the target pattern
    # DIV: 0efd6e61a25c2e79b4a270
    kfigure(2)
    plt.plot(nutf_range, X, label='X (target)')
    plt.plot(nutf_range, Z, label='Z (target)')
    kgrid()
    kxlabel('Nutation frequency, Hz')
    klegend()
    plt.xlim([nutf_range[0], nutf_range[-1]])
    plt.ylim([-0.1, 1.1])
    plt.draw()

    # Figure 1 for the optimiser's diagnostics
    kfigure(1)

    # Patterned target state array
    rho_targ = [X[n] * Sx + Z[n] * Sz for n in range(128)]

    # Define control parameters
    control = {}
    control['isotopes'] = ['13C']
    control['channels'] = [1, 1]
    control['drifts'] = [[H]]
    control['operators'] = [Lx, Ly]

    # Starting and target states
    control['rho_init'] = [Sz] * 128
    control['rho_targ'] = rho_targ

    # Pulse interval grid, power levels (B1 in rad/s) and amplitude profile
    control['pulse_dt'] = 2e-5 * np.ones(250)
    control['pwr_levels'] = 2 * np.pi * nutf_range
    control['amplitudes'] = np.ones(250)

    # Optimisation method and termination condition
    control['method'] = 'lbfgs'
    control['max_iter'] = 200

    # Own state pair for each B1
    control['ens_corrs'] = ['rho_ens']

    # Plotting options
    control['plotting'] = ['phi_controls', 'xy_controls', 'robustness', 'spectrogram']

    # Initial guess
    guess = (np.pi / 4) * np.ones(250)

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Run LBFGS GRAPE pulse optimisation
    phi_profile, _ = fmaxnewton(spin_system, grape_phase, guess)

    # Loop over the power levels
    X = np.zeros(128)
    Z = np.zeros(128)
    projections = parfor(
        pattern_pulse_pwr_replay,
        range(len(control['pwr_levels'])),
        (control, phi_profile, spin_system, H, Lx, Ly, Sx, Sz),
    )
    X[:] = [projection[0] for projection in projections]
    Z[:] = [projection[1] for projection in projections]

    # Update the plot
    kfigure(2)
    plt.plot(nutf_range, X, 'o', label='X (result)')
    plt.plot(nutf_range, Z, 'o', label='Z (result)')
    klegend(['X (target)', 'Z (target)', 'X (result)', 'Z (result)'])
    plt.show()

    spinach_capture(nutf_range=nutf_range, X=X, Z=Z)


if __name__ == '__main__':
    pattern_pulse_1()
