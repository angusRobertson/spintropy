"""
An illustration of amplitude profiling in a phase-modulated pulse
optimisation. The amplitude profile is supplied by the user and
the phase is optimised using LBFGS GRAPE algorithm with a penalty
on the second derivative norm to encourage smoothness.

In a set of 100 equspaced signals, the central 60 spins are set
up for maximum excitation; there are no constraints on the dynamics
of the 20 spins on either side of the interval.

Translated from features_ampl.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    david.goodwin@inano.au.dk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy.sparse.linalg import norm as spnorm
from numpy.fft import fft, fftshift
import matplotlib.pyplot as plt

from spintropy import (
    acquire,
    apodisation,
    assume,
    basis,
    create,
    fmaxnewton,
    grape_phase,
    hamiltonian,
    kfigure,
    liquid,
    operator,
    optimcon,
    plot_1d,
    polar2cartesian,
    shaped_pulse_xy,
    spinach_capture,
    state,
)


def features_ampl():
    """Amplitude profiling in a phase-modulated pulse optimisation."""

    # Set the magnetic field
    sys = {'magnet': 14.1}

    # 100 non-interacting spins at equal intervals
    # within the plus/minus 160 ppm range
    n_spins = 100
    sys['isotopes'] = ['13C'] * n_spins
    inter = {'zeeman': {'scalar': list(np.linspace(-160, 160, n_spins))}}

    # Select a basis set - IK-2 keeps complete basis on each
    # spin in this case, but ignores multi-spin orders
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'prox_level': 1, 'connectivity': 'scalar_couplings'}

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up the initial state vector, 60 spins in the centre
    rho_init = state(spin_system, 'Lz', list(range(20, 80)))
    rho_init = rho_init / spnorm(rho_init)

    # Set up the target state vector, 60 spins in the centre
    rho_targ = state(spin_system, 'Lx', list(range(20, 80)))
    rho_targ = rho_targ / spnorm(rho_targ)

    # Get the control operators
    Lx = operator(spin_system, 'Lx', '13C')
    Ly = operator(spin_system, 'Ly', '13C')

    # Get the drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Define control parameters
    control = {}
    control['isotopes'] = ['13C']
    control['channels'] = [1, 1]
    control['drifts'] = [[H]]
    control['operators'] = [Lx, Ly]

    # Starting and target states
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Slice durations and power levels
    control['pulse_dt'] = 2e-6 * np.ones(250)
    control['pwr_levels'] = 2 * np.pi * np.linspace(15e3, 20e3, 11)

    # Optimisation method, termination condition and amplitude profile
    control['method'] = 'lbfgs'
    control['max_iter'] = 1000
    control['amplitudes'] = np.exp(-(np.linspace(-2, 2, 250) ** 2))

    # Penalise non-smooth pulses
    control['penalties'] = ['DNS']
    control['p_weights'] = 1

    # Plotting options
    control['plotting'] = ['xy_controls', 'phi_controls', 'robustness', 'spectrogram']

    # Initial guess for phases
    guess = (np.pi / 6) * np.ones(250)

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Run LBFGS GRAPE pulse optimisation
    phi_profile, _ = fmaxnewton(spin_system, grape_phase, guess)

    # Get Cartesian components of the pulse
    amp_profile = np.mean(control['pwr_levels']) * control['amplitudes']
    CLx, CLy, _, _, _, _, _, _ = polar2cartesian(amp_profile, phi_profile)

    # Simulate the optimised pulse
    rho_init = state(spin_system, 'Lz', '13C')
    rho, _, _ = shaped_pulse_xy(spin_system, H, [Lx, Ly], [CLx, CLy], control['pulse_dt'], rho_init, 'expv-pwc')

    # Set acquisition parameters
    parameters = {}
    parameters['spins'] = ['13C']
    parameters['rho0'] = rho
    parameters['coil'] = state(spin_system, 'L+', '13C')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 55000
    parameters['npoints'] = 2048
    parameters['zerofill'] = 16384
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Simulate the free induction decay
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['gauss', 10]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.axvline(x=-96, color='r', linestyle='-')
    plt.axvline(x=96, color='r', linestyle='-')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    features_ampl()
