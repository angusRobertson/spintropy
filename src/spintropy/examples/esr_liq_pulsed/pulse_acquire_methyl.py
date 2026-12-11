"""
X-band pulse-acquire FFT ESR spectrum of methyl radical. Simple
common line width is used as a relaxation model. Set to reprodu-
ce Figure 4 from the paper by Zhitnikov and Dmitriev:

       http://dx.doi.org/10.1051/0004-6361:20020268

Translated from pulse_acquire_methyl.m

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
    add_citation,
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


@add_citation('Zhitnikov2002', 'Methyl radical EPR spectrum')
def pulse_acquire_methyl():
    """X-band pulse-acquire FFT ESR of methyl radical."""

    # Ignore coordinate information (HFCs provided)
    options = {'no_xyz': 1}

    # Read the spin system (vacuum DFT calculation)
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'methyl.log')), [['E', 'E'], ['H', '1H']], [0, 0], options
    )

    # Magnet induction
    sys['magnet'] = 0.33

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [+1], 'longitudinal': [['1H']]}

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 2.5e7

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
        'sweep': 5e8,
        'npoints': 256,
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
    pulse_acquire_methyl()
