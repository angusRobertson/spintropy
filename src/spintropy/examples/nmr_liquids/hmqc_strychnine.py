"""
HMQC spectrum of strychnine with natural content of 13C isotope.

Translated from hmqc_strychnine.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, dilute, hmqc, kfigure, parfor, plot_2d, scale_figure, spinach_capture, strychnine
from spintropy.examples.nmr_liquids.isotopomer_fid import isotopomer_fid

import matplotlib.pyplot as plt


def hmqc_strychnine():
    """HMQC spectrum of strychnine with natural content of 13C isotope."""

    # Read the spin system properties
    sys, inter = strychnine(['13C', '1H'])

    # Magnet field
    sys['magnet'] = 5.9

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1

    # Sequence parameters
    parameters = {}
    parameters['J'] = 140
    parameters['sweep'] = [10000, 3000]
    parameters['offset'] = [4000, 1000]
    parameters['npoints'] = [256, 256]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['13C', '1H']
    parameters['decouple_f2'] = ['13C']
    parameters['decouple_f1'] = ['1H']
    parameters['axis_units'] = 'ppm'

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C')

    # Preallocate the answer
    spectrum = np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]), dtype=complex)

    # Loop over isotopomers
    # KEEP: 6ee9da7acda67d7e9e05dc
    spectrum = parfor(
        isotopomer_fid,
        subsystems,
        (bas, parameters, spin_system, hmqc, [['cos'], ['cos']]),
        reduction=operator.add,
        initial=spectrum,
    )

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.05, 0.5, 0.05, 0.5], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hmqc_strychnine()
