"""
W-band pulse-acquire FFT ESR spectrum of phenyl radical. Simple
fixed line width is used as a relaxation model.

Translated from pulse_acquire_phenyl.m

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


def pulse_acquire_phenyl():
    """W-band pulse-acquire FFT ESR of phenyl radical."""

    # Ignore coordinate information (HFCs provided)
    options = {'no_xyz': 1}

    # Read the spin system properties (vacuum DFT calculation)
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'phenyl.log')), [['E', 'E'], ['H', '1H']], [0, 0], options
    )

    # Magnet induction
    sys['magnet'] = 3.5

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'longitudinal': [['1H']], 'projections': [+1]}

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 1e7

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set the sequence parameters
    parameters = {
        'spins': ['E'],
        'rho0': state(spin_system, 'L+', 'E'),
        'coil': state(spin_system, 'L+', 'E'),
        'decouple': [],
        'offset': 0,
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

    # Perform Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plot the spectrum
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    pulse_acquire_phenyl()
