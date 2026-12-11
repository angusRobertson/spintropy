"""
Mims ENDOR spectrum of a methyl radical in liquid state.
Magnetic parameters taken from a DFT calculation.

Translated from endor_methyl.m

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
    apodisation,
    basis,
    create,
    endor_mims,
    kfigure,
    kxlabel,
    liquid,
    plot_1d,
    spinach_capture,
)


def endor_methyl():
    """Mims ENDOR spectrum of a methyl radical."""

    # Magnet field
    sys = {'magnet': 0.346}

    # Spin system and interactions
    sys['isotopes'] = ['1H', '1H', '1H', 'E']
    inter = {'zeeman': {'scalar': [0, 0, 0, 2.0026]}}
    inter['coupling'] = {'scalar': [[None] * 4 for _ in range(4)]}
    inter['coupling']['scalar'][0][3] = -64.4e6
    inter['coupling']['scalar'][1][3] = -64.4e6
    inter['coupling']['scalar'][2][3] = -64.4e6

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'sym_group': ['S3'], 'sym_spins': [[0, 1, 2]]}

    # Sequence parameters
    parameters = {
        'offset': 0,
        'npoints': 512,
        'sweep': 1.2e8,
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
    endor_methyl()
