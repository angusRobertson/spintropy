"""
An illustration of basis set coefficient optimisation for a pulse
optimised as a linear combination of user-specified vectors. The
optimisation is done using LBFGS GRAPE algorithm.

         http://dx.doi.org/10.1016/j.jmr.2011.07.023

In a set of 100 equspaced signals, the central 60 spins are set
up for maximum excitation; there are no constraints on the dynamics
of the 20 spins on either side of the interval.

Translated from features_wave_basis.m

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
    add_citation,
    create,
    basis,
    state,
    operator,
    assume,
    hamiltonian,
    optimcon,
    fmaxnewton,
    grape_xy,
    wave_basis,
    shaped_pulse_xy,
    liquid,
    acquire,
    apodisation,
    plot_1d,
    kfigure,
)


@add_citation('DeFouquieres2011', 'Second order GRAPE optimal control')
def features_wave_basis():
    """LBFGS-GRAPE with waveform basis set coefficient optimisation."""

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
    Cx = operator(spin_system, 'Lx', '13C')
    Cy = operator(spin_system, 'Ly', '13C')

    # Get the drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Define control parameters
    control = {}
    control['isotopes'] = ['13C']
    control['channels'] = [1, 1]
    control['drifts'] = [[H]]
    control['operators'] = [Cx, Cy]

    # Starting and target states
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Slice durations, waveform basis set and power levels
    control['pulse_dt'] = 4e-6 * np.ones(125)
    control['basis'] = wave_basis('legendre', 20, 125).T
    control['pwr_levels'] = 2 * np.pi * np.linspace(15e3, 20e3, 11)

    # Optimisation method, termination condition and penalty
    control['method'] = 'lbfgs'
    control['max_iter'] = 200
    control['penalties'] = ['SNS']
    control['p_weights'] = 10

    # Plotting options
    control['plotting'] = ['xy_controls', 'amp_controls', 'robustness', 'spectrogram']

    # Initial guess
    guess = np.random.randn(2, 20) / 20

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Run LBFGS GRAPE pulse optimisation
    basis_coeffs, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Reassemble time-domain control sequence
    pulse = np.mean(control['pwr_levels']) * basis_coeffs @ control['basis']
    pulse = [pulse[0, :], pulse[1, :]]

    # Simulate the optimised pulse
    rho_init = state(spin_system, 'Lz', '13C')
    rho, _, _ = shaped_pulse_xy(spin_system, H, [Cx, Cy], pulse, control['pulse_dt'], rho_init, 'expv-pwc')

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


if __name__ == '__main__':
    features_wave_basis()
