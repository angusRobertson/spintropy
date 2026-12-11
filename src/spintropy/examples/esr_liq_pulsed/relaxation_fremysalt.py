"""
Pulse-acquire FFT ESR version of the EasySpin Fremy salt test
file, with acknowledgements to Stefan Stoll.

The Spinach simulation is run using explicit time propagation
in Liouville space with Redfield relaxation superoperator.

Set to reproduce Figure 3a from

          http://dx.doi.org/10.1209/epl/i2004-10459-y

Translated from relaxation_fremysalt.m

Calculation time: seconds

MATLAB implementation author(s):

    matthew.krzystyniak@oerc.ox.ac.uk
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
    kfigure,
    liquid,
    plot_1d,
    spinach_capture,
    state,
)


@add_citation('Hinderberger2005', 'Nitroxide EPR relaxation in counterion solutions')
def relaxation_fremysalt():
    """ESR spectrum of Fremy salt with Redfield relaxation."""

    # General layout
    sys = {'magnet': 0.33, 'isotopes': ['E', '14N']}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Interactions
    inter = {'zeeman': {'eigs': [None, None], 'euler': [None, None]}}
    inter['zeeman']['eigs'][0] = [2.00785, 2.00590, 2.00265]
    inter['zeeman']['euler'][0] = [0, 0, 0]
    inter['coupling'] = {'eigs': [[None, None], [None, None]], 'euler': [[None, None], [None, None]]}
    inter['coupling']['eigs'][0][1] = np.array([15.4137, 14.0125, 80.4316]) * 1e6
    inter['coupling']['euler'][0][1] = [0, 0, 0]

    # Relaxation superoperator
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [8e-10]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {
        'spins': ['E'],
        'rho0': state(spin_system, 'L+', 'E'),
        'coil': state(spin_system, 'L+', 'E'),
        'decouple': [],
        'offset': -2e7,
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
    relaxation_fremysalt()
