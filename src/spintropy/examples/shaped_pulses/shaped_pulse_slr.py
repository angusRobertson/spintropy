"""
Shinnar-Le Roux band-selective 90-degree pulse on a chain of
31 strongly coupled protons.

Translated from shaped_pulse_slr.m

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
    kgrid,
    ktitle,
    kxlabel,
    kylabel,
    liquid,
    operator,
    plot_1d,
    scale_figure,
    shaped_pulse_xy,
    slr_pulse,
    spinach_capture,
    state,
)

import matplotlib.pyplot as plt


def shaped_pulse_slr():
    """Shinnar-Le Roux band-selective 90-degree pulse on 31 coupled protons."""

    # Magnetic field
    sys = {'magnet': 14.1}

    # Isotopes (31 protons)
    sys['isotopes'] = ['1H'] * 31

    # Zeeman interactions (chemical shifts linearly spaced from -4 to 4 ppm)
    inter = {'zeeman': {'scalar': list(np.linspace(-4, 4, 31))}}

    # Couplings (nearest-neighbour chain, 10 Hz)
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
    spin_system = assume(spin_system, 'nmr')

    # Hamiltonian and control operators
    H, _ = hamiltonian(spin_system)
    Lx = operator(spin_system, 'Lx', '1H')
    Ly = operator(spin_system, 'Ly', '1H')

    # Initial state
    rho = state(spin_system, 'Lz', '1H')

    # Inversion SLR pulse waveform
    Cx, Cy, durs, _, _ = slr_pulse(256, 15e-3, 32, np.pi / 2, 0.01, 0.01)

    # Run the SLR pulse
    rho, _, _ = shaped_pulse_xy(spin_system, H, [Lx, Ly], [Cx, Cy], durs, rho, 'expv-pwc')

    # Set up acquisition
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
    scale_figure(np.array([2.0, 1.0]))

    # Left panel: the two control waveforms against elapsed time
    ax = plt.subplot(1, 2, 1)
    time_axis = np.cumsum(durs)
    plt.plot(time_axis, Cx)
    plt.plot(time_axis, Cy)
    kxlabel('time, seconds')
    ktitle('SLR pulse')
    kylabel('amplitude, rad/s')
    kgrid()
    ax.set_xmargin(0.0)

    # Right panel: the band-selective excitation spectrum
    plt.subplot(1, 2, 2)
    plot_1d(spin_system, np.abs(spectrum), parameters)
    ktitle('band-selective excitation')

    plt.show()

    spinach_capture(Cx=Cx, Cy=Cy, spectrum=spectrum)


if __name__ == '__main__':
    shaped_pulse_slr()
