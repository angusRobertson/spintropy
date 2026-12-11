"""
Chirp inversion pulse using the Fokker-Planck formalism. Fewer
points are required by the amplitude-frequency method than the
"two points per period of the largest frequency" Nyquist-Shannon
condition would need for the {Cx,Cy} parameterised simulation
of a chirped pulse.

Translated from shaped_pulse_chirp_af.m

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
    kinetics,
    operator,
    plot_1d,
    relaxation,
    shaped_pulse_af,
    spinach_capture,
    state,
    step,
)

import matplotlib.pyplot as plt


def shaped_pulse_chirp_af():
    """Chirp inversion pulse using the Fokker-Planck formalism."""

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
    # DIV: cfa5f258449676f370444e
    _, _, durs, _, amps, _, frqs = chirp_pulse(100, 0.1, 2000, 16, 'wurst', cartesian_only=False)

    # Chirp frequency shift
    frqs = frqs + 1000

    # Soft pulse using Fokker-Planck formalism
    parameters['rho0'], _, _ = shaped_pulse_af(
        spin_system, H, Lx, Ly, parameters['rho0'], frqs, amps, durs, np.pi / 2, 2
    )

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

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    shaped_pulse_chirp_af()
