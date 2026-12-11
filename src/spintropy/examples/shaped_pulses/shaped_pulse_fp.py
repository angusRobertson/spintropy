"""
An off-resonance rectangular soft pulse simulated using the
Fokker-Planck formalism. Note that the pulse frequency offset
accumulates as additional phase during the pulse in the same
way as it would during a chirp.

Translated from shaped_pulse_fp.m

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
    shaped_pulse_af,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


def shaped_pulse_fp():
    """Off-resonance rectangular soft pulse using Fokker-Planck formalism."""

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

    # Background Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Control operators
    Lx = operator(spin_system, 'Lx', '1H')
    Ly = operator(spin_system, 'Ly', '1H')

    # Initial condition
    rho = state(spin_system, 'Lz', '1H')

    # Fokker-Planck soft pulse at 1922.4 Hz frequency offset
    rho, _, _ = shaped_pulse_af(spin_system, H, Lx, Ly, rho, 1922.4, 50.0, 5e-3, -np.pi / 2, 2)

    # Set up acquisition parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = rho
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 7000
    parameters['npoints'] = 2048
    parameters['zerofill'] = 8192
    parameters['axis_units'] = 'Hz'

    # Run acquisition
    fid = liquid(spin_system, acquire, parameters, 'nmr')

    # Phasing
    fid = fid * np.exp(-1j * 0.67)

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    shaped_pulse_fp()
