"""
Figure 3 from the paper by Rasulov and Kuprov:

        https://arxiv.org/abs/2502.02198

Broadband 13C excitation magic pulse optimisation with and without
RLC circuit distortion compensation (RAW-GRAPE). Compares four cases:
conventional hard pulse, GRAPE without distortions, GRAPE with RLC
distortion applied post-hoc, and RAW-GRAPE with distortion-aware
optimisation.

Translated from distortions_figure_3.m

Calculation time: minutes.

MATLAB implementation author(s):

    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from functools import partial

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
    DistortionOutputs,
    fmaxnewton,
    grape_xy,
    hamiltonian,
    kfigure,
    klegend,
    kylabel,
    liquid,
    operator,
    optimcon,
    plot_1d,
    scale_figure,
    shaped_pulse_xy,
    sp_acquire,
    spf,
    spin,
    spinach_capture,
    state,
)


@add_citation('Rasulov2025', 'Instrumental distortions in optimal control')
def distortions_figure_3():
    """Magic pulse with RLC distortion and RAW-GRAPE compensation."""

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

    # Define control parameters: isotopes, channel map, drift, controls and states
    control = {}
    control['isotopes'] = ['13C']
    control['channels'] = [1, 1]
    control['drifts'] = [[H]]
    control['operators'] = [Lx, Ly]
    control['rho_init'] = [Sx, Sy, Sz]
    control['rho_targ'] = [-Sz, Sy, Sx]

    # Pulse interval grid and power levels
    control['pulse_dt'] = 1e-6 * np.ones(45)
    control['pwr_levels'] = 2 * np.pi * np.linspace(50e3, 70e3, 10)

    # Optimisation method, penalty types and weights, termination condition
    control['method'] = 'lbfgs'
    control['penalties'] = ['NS', 'SNS']
    control['p_weights'] = [0.01, 10.0]
    control['max_iter'] = 200

    # Last five slices are dead time
    control['freeze'] = np.zeros((2, 45), dtype=bool)
    control['freeze'][:, 40:45] = True

    # Plotting options
    control['plotting'] = ['xy_controls', 'robustness', 'spectrogram']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Initial guess
    guess = (1 / 4) * np.ones((2, 45))
    guess[:, 40:45] = 0

    # GRAPE optimisation
    xy_profile, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Extract the waveform
    xy_profile = np.mean(control['pwr_levels']) * xy_profile
    CLx = xy_profile[0, :]
    CLy = xy_profile[1, :]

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

    # Plotting - GRAPE (no distortions)
    # DIV: a2c358bda9c3e6e6ee7b2b
    kfigure(2)
    scale_figure(np.array([2.00, 1.25]))
    plt.subplot(2, 2, 3)
    plot_1d(spin_system, np.real(spectrum), parameters)
    kylabel('intensity, a.u.')
    plt.ylim([-50, 210])
    klegend(['GRAPE (no distortions)'])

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

    # Plotting - best square pulse
    kfigure(2)
    plt.subplot(2, 2, 1)
    plot_1d(spin_system, np.real(spectrum), parameters)
    kylabel('intensity, a.u.')
    plt.ylim([-50, 210])
    klegend(['best square pulse'])

    # Apply RLC distortion to GRAPE pulse
    _, gamma_C, _ = spin('13C')
    omega = -sys['magnet'] * gamma_C
    Q = 1000
    p1 = np.exp(-abs(omega) * control['pulse_dt'][0] / (2 * Q))
    p2 = np.exp(-abs(omega) * control['pulse_dt'][0] / (2 * Q))
    xy_distorted, _ = spf(xy_profile, p1, n_outputs=DistortionOutputs.JACOBIAN)
    xy_distorted, _ = spf(xy_distorted, p2, n_outputs=DistortionOutputs.JACOBIAN)
    CLx = xy_distorted[0, :]
    CLy = xy_distorted[1, :]

    # Simulate the distorted pulse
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

    # Plotting - GRAPE (RLC distorted)
    kfigure(2)
    plt.subplot(2, 2, 2)
    plot_1d(spin_system, np.real(spectrum), parameters)
    kylabel('intensity, a.u.')
    plt.ylim([-50, 210])
    klegend(['GRAPE (RLC distorted)'])

    # Add RLC distortion to the GRAPE process
    control['distortion'] = [partial(spf, p=p1), partial(spf, p=p2)]

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Initial guess
    guess = (1 / 4) * np.ones((2, 45))
    guess[:, 40:45] = 0

    # GRAPE optimisation
    xy_profile, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Extract the waveform
    xy_profile = np.mean(control['pwr_levels']) * xy_profile

    # Apply RLC distortion to GRAPE pulse
    xy_distorted, _ = spf(xy_profile, p1, n_outputs=DistortionOutputs.JACOBIAN)
    xy_distorted, _ = spf(xy_distorted, p2, n_outputs=DistortionOutputs.JACOBIAN)
    CLx = xy_distorted[0, :]
    CLy = xy_distorted[1, :]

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

    # Plotting - RAW-GRAPE (RLC distorted)
    kfigure(2)
    plt.subplot(2, 2, 4)
    plot_1d(spin_system, np.real(spectrum), parameters)
    kylabel('intensity, a.u.')
    plt.ylim([-50, 210])
    klegend(['RAW-GRAPE (RLC distorted)'])
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    distortions_figure_3()
