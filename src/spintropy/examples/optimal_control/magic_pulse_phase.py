"""
A template file for the "magic pulse" optimisations. The term refers to
a family of broadband NMR pulses that are tolerant to resonance offsets
and power calibration errors:

              http://dx.doi.org/10.1016/j.jmr.2005.12.010

Consider a 13C 90-degree excitation pulse in a 28.18 Tesla magnet. The
pulse must uniformly excite a bandwidth of around 200 ppm (60 kHz) and
must be short enough for the worst-case 13C-1H J-coupling (ca. 200 Hz)
to be negligible. The latter requirement caps the duration at 1/100*J
= 50 us. The pulse must accomplish the following transfers: {Lz -> Lx,
Ly -> Ly, Lx -> -Lz}. A realistically achievable nutation frequency is
between 50 kHz and 70 kHz across the RF coil.

Translated from magic_pulse_phase.m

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
    add_citation,
    apodisation,
    assume,
    basis,
    create,
    fmaxnewton,
    grape_phase,
    hamiltonian,
    kfigure,
    kylabel,
    liquid,
    operator,
    optimcon,
    plot_1d,
    polar2cartesian,
    shaped_pulse_xy,
    sp_acquire,
    spinach_capture,
    state,
)


@add_citation('Skinner2006', 'Constant amplitude phase-modulated pulses')
def magic_pulse_phase():
    """Phase-modulated magic pulse optimisation for broadband 13C excitation."""

    # Set the magnetic field
    sys = {'magnet': 28.18}

    # Put 100 non-interacting spins at equal intervals
    # within the [-100,+100] ppm chemical shift range
    n_spins = 100
    sys['isotopes'] = ['13C'] * n_spins
    inter = {'zeeman': {'scalar': list(np.linspace(-100, 100, n_spins))}}

    # Select a basis set - IK-2 keeps complete basis on each
    # spin in this case, but ignores multi-spin orders
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'prox_level': 1, 'connectivity': 'scalar_couplings'}

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up spin states
    Sx = state(spin_system, 'Lx', '13C')
    Sy = state(spin_system, 'Ly', '13C')
    Sz = state(spin_system, 'Lz', '13C')
    Sx = Sx / spnorm(Sx)
    Sy = Sy / spnorm(Sy)
    Sz = Sz / spnorm(Sz)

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
    control['rho_init'] = [Sx, Sy, Sz]
    control['rho_targ'] = [-Sz, Sy, Sx]

    # Pulse interval grid, power levels and amplitude profile
    control['pulse_dt'] = 1e-6 * np.ones(60)
    control['pwr_levels'] = 2 * np.pi * np.linspace(50e3, 70e3, 10)
    control['amplitudes'] = np.ones(60)

    # Optimisation method and termination condition
    control['method'] = 'lbfgs'
    control['max_iter'] = 200

    # Plotting options
    control['plotting'] = ['phi_controls', 'xy_controls', 'robustness', 'spectrogram']

    # Initial guess
    # DIV: 700d81d9216fa17beb9abd
    guess = (np.pi / 5) * np.random.default_rng(0).standard_normal(60)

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
    parameters['sweep'] = 70000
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
    # DIV: e620344e0c3fc20a84acf7
    kfigure(2)
    plt.subplot(2, 1, 2)
    plot_1d(spin_system, np.real(spectrum), parameters)
    kylabel('intensity, a.u.')

    # Simulate the conventional hard pulse
    parameters['rho0'] = state(spin_system, 'Lz', '13C')
    parameters['pulse_frq'] = 0
    parameters['pulse_phi'] = np.pi / 2
    parameters['pulse_pwr'] = 2 * np.pi * 60e3
    parameters['pulse_dur'] = 4.2e-6
    parameters['pulse_rnk'] = 3
    parameters['method'] = 'expv'
    fid = liquid(spin_system, sp_acquire, parameters, 'nmr')
    fid = apodisation(spin_system, fid, [['gauss', 10]])
    spectrum = fftshift(fft(fid, parameters['zerofill']))
    plt.subplot(2, 1, 1)
    plot_1d(spin_system, np.real(spectrum), parameters)
    kylabel('intensity, a.u.')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    magic_pulse_phase()
