"""
Methyl radical simulation, Gaussian import. The uncommon signal
intensity pattern comes from g-HFC cross-correlation.

Translated from gaussian_import_example.m

MATLAB implementation author(s):

    luca.sementa@pi.ipcf.cnr.it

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


def gaussian_import_example():
    """Methyl radical ESR from Gaussian import."""

    # System properties (vacuum DFT calculation)
    options = {'no_xyz': 1}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'gaussian_methyl_radical.out')), [['E', 'E'], ['H', '1H']], [0, 0], options
    )

    # Magnet induction
    sys['magnet'] = 0.339

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['tau_c'] = [5e-10]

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
        'sweep': 5e8,
        'npoints': 512,
        'zerofill': 1024,
        'axis_units': 'mT',
        'derivative': 1,
        'invert_axis': 0,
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
    gaussian_import_example()
