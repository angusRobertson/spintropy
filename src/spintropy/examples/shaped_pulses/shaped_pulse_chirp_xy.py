"""
Chirped inversion pulse.

Translated from shaped_pulse_chirp_xy.m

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
    chirp_pulse,
    create,
    hamiltonian,
    homospoil,
    kfigure,
    kgrid,
    kinetics,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    plot_1d,
    relaxation,
    scale_figure,
    shaped_pulse_xy,
    spinach_capture,
    state,
    step,
)

import matplotlib.pyplot as plt


def shaped_pulse_chirp_xy():
    """Chirped inversion pulse simulation."""

    # Magnetic field
    sys = {'magnet': 14.1}

    # Isotopes (31 protons)
    sys['isotopes'] = ['1H'] * 31

    # Zeeman interactions (chemical shifts linearly spaced from -4 to 4 ppm)
    inter = {'zeeman': {'scalar': list(np.linspace(-4, 4, 31))}}

    # Scalar couplings (nearest-neighbour chain, 20 Hz)
    inter['coupling'] = {'scalar': [[None] * 31 for _ in range(31)]}
    for n in range(30):
        inter['coupling']['scalar'][n][n + 1] = 20

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'connectivity': 'scalar_couplings', 'prox_level': 1}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up acquisition parameters
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'Lz', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 5100
    parameters['npoints'] = 2048
    parameters['zerofill'] = 8192
    parameters['axis_units'] = 'Hz'

    # Pulse infrastructure
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    R = relaxation(spin_system)
    K = kinetics(spin_system)
    Lx = operator(spin_system, 'Lx', '1H')
    Ly = operator(spin_system, 'Ly', '1H')

    # Chirp waveform in amplitude-frequency coordinates
    Cx, Cy, durs, _, _, _, _ = chirp_pulse(500, 0.1, 2000, 20, 'wurst-adaptive')

    # Soft pulse using Cartesian coordinates
    parameters['rho0'], _, _ = shaped_pulse_xy(spin_system, H, [Lx, Ly], [Cx, Cy], durs, parameters['rho0'], 'expv-pwc')

    # Homospoil
    parameters['rho0'] = homospoil(spin_system, parameters['rho0'], 'destroy')

    # Global hard pulse
    parameters['rho0'] = step(spin_system, Ly, parameters['rho0'], np.pi / 2)

    # Acquisition
    fid = acquire(spin_system, parameters, H, R, K)

    # Apodisation
    fid = apodisation(spin_system, fid, [['exp', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))
    spectrum = np.real(spectrum)

    # Plotting
    kfigure()
    scale_figure(np.array([2.0, 1.0]))

    # Left panel: chirp pulse waveform
    ax1 = plt.subplot(1, 2, 1)
    time_axis = np.cumsum(durs)
    ax1.plot(time_axis, Cx)
    ax1.plot(time_axis, Cy)
    kxlabel('time, seconds', ax=ax1)
    ktitle('chirp pulse', ax=ax1)
    kylabel('amplitude, rad/s', ax=ax1)
    kgrid(ax=ax1)
    ax1.set_xlim([time_axis[0], time_axis[-1]])

    # Right panel: band-selective inversion spectrum
    ax2 = plt.subplot(1, 2, 2)
    plot_1d(spin_system, spectrum, parameters)
    ktitle('band-selective inversion', ax=ax2)

    plt.show()

    spinach_capture(Cx=Cx, Cy=Cy, spectrum=spectrum)


if __name__ == '__main__':
    shaped_pulse_chirp_xy()
