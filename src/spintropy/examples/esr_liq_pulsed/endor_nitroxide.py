"""
Mims ENDOR on a 15N-labelled nitroxide radical in liquid
state. Magnetic parameters taken from a DFT calculation.

Translated from endor_nitroxide.m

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
    endor_mims,
    g2spinach,
    gparse,
    kfigure,
    kxlabel,
    liquid,
    plot_1d,
    spinach_capture,
)
from spintropy.demodata import demodata_path


def endor_nitroxide():
    """Mims ENDOR spectrum of 15N-labelled nitroxide radical."""

    # Ignore coordinate information (HFCs provided)
    options = {'no_xyz': 1}

    # Read the spin system properties (vacuum DFT calculation)
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'nitroxide.log')),
        [['E', 'E'], ['N', '15N']],
        [0, 0],
        options,
    )

    # Magnet field
    sys['magnet'] = 0.33

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Disable path tracing (small system)
    sys['disable'] = ['pt']

    # Sequence parameters
    parameters = {
        'offset': 0,
        'npoints': 512,
        'sweep': 1e8,
        'tau': 100e-9,
        'zerofill': 4096,
        'spins': ['E'],
        'axis_units': 'MHz',
    }

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    fid = liquid(spin_system, endor_mims, parameters, 'esr')

    # Crude apodisation
    fid = apodisation(spin_system, fid - np.mean(fid), [['kaiser', 6]])

    # Fourier transform
    spectrum = fftshift(fft(fid, parameters['zerofill']))

    # Plotting
    kfigure()
    plot_1d(spin_system, np.abs(spectrum), parameters)
    kxlabel('Nuclear frequency, MHz')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    endor_nitroxide()
