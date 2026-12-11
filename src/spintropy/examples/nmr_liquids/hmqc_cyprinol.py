"""
HMQC spectrum of cyprinol with natural abundance of 13C isotope.

Translated from hmqc_cyprinol.m

Calculation time: seconds

MATLAB implementation author(s):

    bud.macaulay@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, cyprinol, dilute, hmqc, kfigure, parfor, plot_2d, scale_figure, spinach_capture
from spintropy.examples.nmr_liquids.isotopomer_fid import isotopomer_fid

import matplotlib.pyplot as plt


def hmqc_cyprinol():
    """HMQC spectrum of cyprinol with natural abundance of 13C isotope."""

    # Read the spin system properties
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
    # KEEP: 5c6eb830fbde2d63700844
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
    hmqc_cyprinol()
