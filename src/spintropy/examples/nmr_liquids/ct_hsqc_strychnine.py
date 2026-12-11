"""
CT HSQC spectrum of strychnine with natural content of 13C isotope.

Translated from ct_hsqc_strychnine.m

Calculation time: hours.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    matthew.wright@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, ct_hsqc, dilute, kfigure, parfor, plot_2d, scale_figure, spinach_capture, strychnine
from spintropy.examples.nmr_liquids.isotopomer_states_pos_conj_neg import isotopomer_states_pos_conj_neg

import matplotlib.pyplot as plt


def ct_hsqc_strychnine():
    """CT HSQC spectrum of strychnine with natural content of 13C isotope."""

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
    parameters['axis_units'] = 'ppm'

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C')

    # Preallocate the answer
    spectrum = np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]), dtype=complex)

    # Loop over isotopomers
    # KEEP: 969c1d46d13bf10ce2597e
    spectrum = parfor(
        isotopomer_states_pos_conj_neg,
        subsystems,
        (bas, parameters, spin_system, ct_hsqc, [['sqcos'], ['sqcos']]),
        reduction=operator.add,
        initial=spectrum,
    )

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.05, 1.0, 0.05, 1.0], 2, 256, 6, 'negative')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    ct_hsqc_strychnine()
