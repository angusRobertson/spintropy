"""
Two-pulse X-band ESEEM spectrum of a nitroxide radical at a specific
orientation relative to the lab frame. Magnetic parameters taken from
a DFT calculation. Ideal pulses are assumed.

Translated from eseem_nitroxide_crystal.m

Calculation time: seconds

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import (
    apodisation,
    basis,
    create,
    crystal,
    eseem,
    fft_freq_axis,
    kfigure,
    kgrid,
    kxlabel,
    operator,
    spinach_capture,
    state,
)


def eseem_nitroxide_crystal():
    """Two-pulse X-band ESEEM spectrum of a nitroxide radical at a specific orientation."""

    # Isotopes
    sys = {}
    sys['isotopes'] = ['E', '14N']

    # Interactions
    inter = {}
    inter['zeeman'] = {'matrix': [None, None]}
    inter['zeeman']['matrix'][0] = np.array(
        [[2.01045, 0.00000, 0.00000], [0.00000, 2.00641, 0.00000], [0.00000, 0.00000, 2.00211]]
    )
    inter['coupling'] = {'matrix': [[None, None], [None, None]]}
    inter['coupling']['matrix'][0][1] = (
        np.array([[1.2356, 0.0000, 0.6322], [0.0000, 1.1266, 0.0000], [0.6322, 0.0000, 8.2230]]) * 1e7
    )

    # Magnet field
    sys['magnet'] = 0.33

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['rho0'] = state(spin_system, 'Lz', 'E')
    parameters['coil'] = state(spin_system, 'L+', 'E')
    parameters['screen'] = state(spin_system, 'L-', 'E')
    parameters['pulse_op'] = operator(spin_system, 'Ly', 'E')
    parameters['npoints'] = 1024
    parameters['timestep'] = 1.25e-8
    parameters['orientation'] = [np.pi / 5, np.pi / 4, np.pi / 3]
    parameters['zerofill'] = 4096

    # Simulation
    fid = crystal(spin_system, eseem, parameters, 'esr')

    # Plot the time domain signal
    kfigure()
    plt.subplot(2, 1, 1)
    time_axis = np.arange(parameters['npoints']) * parameters['timestep'] * 1e6
    plt.plot(time_axis, np.real(fid))
    kxlabel(r'time, $\mu$s')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()

    # Crude apodization
    fid = apodisation(spin_system, fid - np.mean(fid), [['kaiser', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Frequency axis, interpulse delay increment is timestep/2
    # DIV: 502fe45ad5fd183b60bbc3
    freq_axis, _, _ = fft_freq_axis(
        parameters['npoints'], parameters['timestep'] / 2, parameters['zerofill'] - parameters['npoints']
    )
    freq_axis = freq_axis * 1e-6

    # Plot the spectrum
    plt.subplot(2, 1, 2)
    plt.plot(freq_axis, np.abs(spectrum))
    kxlabel('frequency, MHz')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()

    plt.show()

    spinach_capture(fid=fid, freq_axis=freq_axis, spectrum=spectrum)


if __name__ == '__main__':
    eseem_nitroxide_crystal()
