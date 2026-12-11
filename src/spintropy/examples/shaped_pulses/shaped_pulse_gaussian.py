"""
Gaussian 90-degree pulse on a chain of 31 strongly coupled protons.

Translated from shaped_pulse_gaussian.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, fftshift

from spintropy import (
    acquire,
    apodisation,
    assume,
    basis,
    create,
    hamiltonian,
    kfigure,
    liquid,
    operator,
    plot_1d,
    polar2cartesian,
    read_wave,
    shaped_pulse_xy,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


def shaped_pulse_gaussian():
    """Gaussian 90-degree pulse on 31 strongly coupled protons."""

    # Magnetic field
    sys = {'magnet': 14.1}

    # Isotopes (31 protons)
    sys['isotopes'] = ['1H'] * 31

    # Zeeman interactions (chemical shifts linearly spaced from -4 to 4 ppm)
    inter = {'zeeman': {'scalar': list(np.linspace(-4, 4, 31))}}

    # Scalar couplings (nearest-neighbour chain, 10 Hz)
    inter['coupling'] = {'scalar': [[None] * 31 for _ in range(31)]}
    for n in range(30):
        inter['coupling']['scalar'][n][n + 1] = 10

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'connectivity': 'scalar_couplings', 'prox_level': 1}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Assumptions
    spin_system = assume(spin_system, 'nmr')

    # Hamiltonian superoperator
    H, _ = hamiltonian(spin_system)

    # Control and offset operators
    Lx = operator(spin_system, 'Lx', '1H')
    Ly = operator(spin_system, 'Ly', '1H')
    Lz = operator(spin_system, 'Lz', '1H')

    # Initial state
    rho = state(spin_system, 'Lz', '1H')

    # Gaussian pulse setup
    npoints = 80
    duration = 0.015
    time_grid = (duration / npoints) * np.ones(npoints)
    amplitudes, phases, _, _, _ = read_wave('gaussian_1000.pk', npoints, compute_cartesian=False)

    # Pulse calibration
    integral = np.sum(amplitudes)
    calibration_factor = (np.pi / 2) * npoints / (integral * duration)
    amplitudes = calibration_factor * amplitudes

    # Pulse transformation from (A, phi) to (X, Y)
    Cx, Cy, _, _, _, _, _, _ = polar2cartesian(amplitudes, phases)

    # Pulse execution with a 480 Hz frequency offset
    rho, _, _ = shaped_pulse_xy(spin_system, H + 2 * np.pi * 480 * Lz, [Lx, Ly], [Cx, Cy], time_grid, rho, 'expv-pwc')

    # Set up acquisition parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = rho
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 5000
    parameters['npoints'] = 2048
    parameters['zerofill'] = 16384
    parameters['axis_units'] = 'Hz'

    # Run acquisition
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.imag(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    shaped_pulse_gaussian()
