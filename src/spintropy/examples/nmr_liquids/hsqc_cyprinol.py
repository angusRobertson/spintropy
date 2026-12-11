"""
HSQC spectrum of cyprinol with natural abundance of 13C isotope.

Translated from hsqc_cyprinol.m

Calculation time: seconds

MATLAB implementation author(s):

    bud.macaulay@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, cyprinol, dilute, hsqc, kfigure, parfor, plot_2d, scale_figure, spinach_capture
from spintropy.examples.nmr_liquids.isotopomer_states_pos_conj_neg import isotopomer_states_pos_conj_neg

import matplotlib.pyplot as plt


def hsqc_cyprinol():
    """HSQC spectrum of cyprinol with natural abundance of 13C isotope."""

    # Spin system
    sys, inter, bas = cyprinol()

    # Magnet field
    sys['magnet'] = 11.7

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0, 'inter_cutoff': 5.0}

    # Basis set
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-1'
    bas['inter_level'] = 3
    bas['prox_level'] = 1
    bas['connectivity'] = 'scalar_couplings'

    # Sequence parameters
    parameters = {}
    parameters['J'] = 150
    parameters['sweep'] = [12000, 2500]
    parameters['offset'] = [5000, 1250]
    parameters['npoints'] = [128, 128]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['13C', '1H']
    parameters['decouple_f1'] = ['1H']
    parameters['decouple_f2'] = ['13C']
    parameters['axis_units'] = 'ppm'

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C')

    # Preallocate the answer
    spectrum = np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]), dtype=complex)

    # Loop over isotopomers
    # KEEP: b37e97f6eaafce8688b92a
    spectrum = parfor(
        isotopomer_states_pos_conj_neg,
        subsystems,
        (bas, parameters, spin_system, hsqc, [['sqcos'], ['sqcos']]),
        reduction=operator.add,
        initial=spectrum,
    )

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.05, 1.0, 0.05, 1.0], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hsqc_cyprinol()
