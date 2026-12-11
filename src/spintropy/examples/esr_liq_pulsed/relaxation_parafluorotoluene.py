"""
X-band pulse-acquire FFT ESR spectrum of parafluorotoluene
radical, simulated using explicit time-domain propagation
including Redfield relaxation superoperator. This example
requires at least 16 GB of RAM per CPU core.

Translated from relaxation_parafluorotoluene.m

Calculation time: hours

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


def relaxation_parafluorotoluene():
    """ESR of parafluorotoluene with Redfield relaxation."""

    # Drop coordinates (HFCs provided)
    options = {'no_xyz': 1}

    # Read the spin system (vacuum DFT calculation)
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'parafluorotoluene.log')),
        [['E', 'E'], ['H', '1H'], ['F', '19F']],
        [0, 0, 0],
        options,
    )

    # Magnet field
    sys['magnet'] = 0.33

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [1e-10]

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
        'sweep': 3e8,
        'npoints': 1024,
        'zerofill': 4096,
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
    relaxation_parafluorotoluene()
