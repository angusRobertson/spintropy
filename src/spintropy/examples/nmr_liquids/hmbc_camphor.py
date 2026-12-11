"""
HMBC spectrum of camphor with natural content of 13C isotope.
Coordinates, shielding anisotropies and J-couplings computed
with DFT.

Translated from hmbc_camphor.m

Calculation time: seconds

MATLAB implementation author(s):

    bud.macaulay@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, dilute, g2spinach, gparse, parfor, plot_2d, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, hmbc, kfigure
from spintropy.examples.nmr_liquids.isotopomer_fid import isotopomer_fid

import matplotlib.pyplot as plt


def hmbc_camphor():
    """HMBC spectrum of camphor with natural content of 13C isotope."""

    # Spin system properties (vacuum DFT calculation)
    options = {'min_j': 3.0, 'no_xyz': 0}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'camphor.log')),
        [['H', '1H'], ['C', '13C']],
        [31.8 - 0.35, 182.1 + 7.14],
        options,
    )

    # Magnet field
    sys['magnet'] = 14.1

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
    parameters['delta_b'] = 60e-3
    parameters['sweep'] = [40000, 1500]
    parameters['offset'] = [18000, 900]
    parameters['npoints'] = [128, 128]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['13C', '1H']
    parameters['axis_units'] = 'Hz'

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C')

    # Preallocate the answer
    spectrum = np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]), dtype=complex)

    # Loop over isotopomers
    # KEEP: 3d35723dbc5cb7b8e455dc
    spectrum = parfor(
        isotopomer_fid,
        subsystems,
        (bas, parameters, spin_system, hmbc, [['cos'], ['cos']]),
        reduction=operator.add,
        initial=spectrum,
    )

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.05, 0.25, 0.05, 0.25], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hmbc_camphor()
