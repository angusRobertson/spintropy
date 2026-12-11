"""
W-band pulse-acquire FFT ESR spectrum of a nitroxide radical,
using explicit time domain simulation with Redfield relaxati-
on superoperator.

Translated from relaxation_nitroxide.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from numpy.fft import fft, fftshift

import matplotlib.pyplot as plt

from spintropy import (
    acquire,
    apodisation,
    basis,
    create,
    g2spinach,
    gparse,
    kfigure,
    liquid,
    plot_1d,
    spinach_capture,
    state,
)
from spintropy.demodata import demodata_path


def relaxation_nitroxide():
    """W-band ESR of nitroxide with Redfield relaxation."""

    # Ignore coordinate information (HFCs provided)
    options = {'no_xyz': 1}

    # Spin system properties (imported from a DFT calculation)
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'nitroxide.log')),
        [['E', 'E'], ['N', '14N']],
        [0, 0],
        options,
    )

    # Magnet induction
    sys['magnet'] = 3.5

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [5e-11]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    parameters = {
        'spins': ['E'],
        'rho0': state(spin_system, 'L+', 'E'),
        'coil': state(spin_system, 'L+', 'E'),
        'decouple': [],
        'offset': -2e8,
        'sweep': 2e8,
        'npoints': 512,
        'zerofill': 1024,
        'axis_units': 'GHz-labframe',
        'derivative': 1,
        'invert_axis': 1,
    }

    # Simulation
    fid = liquid(spin_system, acquire, parameters, 'esr')

    # Apodisation
    fid = apodisation(spin_system, fid, [['none']])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    relaxation_nitroxide()
