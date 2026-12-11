"""
Two-pulse X-band ESEEM spectrum of a methyl radical at a specific orien-
tation relative to the lab frame. Magnetic parameters taken from a DFT
calculation. Ideal pulses are assumed.

Translated from eseem_methyl_crystal.m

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
    g2spinach,
    gparse,
    kfigure,
    kgrid,
    kxlabel,
    operator,
    spinach_capture,
    state,
)
from spintropy.demodata import demodata_path


def eseem_methyl_crystal():
    """Two-pulse X-band ESEEM spectrum of a methyl radical at a specific orientation."""

    # System properties (vacuum DFT calculation)
    options = {'no_xyz': 1}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'methyl.log')), [['E', 'E'], ['H', '1H']], [0, 0], options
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
    parameters['npoints'] = 512
    parameters['timestep'] = 1e-8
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

    # Plot the spectrum
    plt.subplot(2, 1, 2)
    freq_axis = np.linspace(-1 / parameters['timestep'], 1 / parameters['timestep'], parameters['zerofill']) * 1e-6
    plt.plot(freq_axis, np.abs(spectrum))
    kxlabel('frequency, MHz')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()

    plt.show()

    spinach_capture(fid=fid, spectrum=spectrum)


if __name__ == '__main__':
    eseem_methyl_crystal()
