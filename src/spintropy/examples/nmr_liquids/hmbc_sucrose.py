"""
HMBC spectrum of sucrose with natural content of 13C isotope
(magnetic parameters computed with DFT).

Translated from hmbc_sucrose.m

Calculation time: seconds

MATLAB implementation author(s):

    bud.macaulay@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, dilute, g2spinach, gparse, parfor, plot_2d, shift_iso, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, hmbc, kfigure
from spintropy.examples.nmr_liquids.isotopomer_fid import isotopomer_fid

import matplotlib.pyplot as plt


def hmbc_sucrose():
    """HMBC spectrum of sucrose with natural content of 13C isotope."""

    # Spin system properties (vacuum DFT calculation)
    options = {'min_j': 3.0, 'no_xyz': 1}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'sucrose.log')),
        [['H', '1H'], ['C', '13C']],
        [31.8, 182.1],
        options,
    )

    # Set the isotropic parts of shielding tensors to experimental values
    spin_numbers = list(range(0, 19)) + list(range(23, 30))
    # fmt: off
    new_shifts = [94.5, 73.4, 74.9, 71.5, 74.7, 62.4, 63.6,
                  106.0, 78.7, 76.3, 83.7, 64.7, 5.49, 3.63,
                  3.83, 3.54, 3.90, 3.90, 3.90, 3.75, 3.75,
                  4.29, 4.12, 3.96, 3.90, 3.90]
    # fmt: on
    inter['zeeman']['matrix'] = shift_iso(inter['zeeman']['matrix'], spin_numbers, new_shifts)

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
    parameters['delta_b'] = 60e-3
    parameters['sweep'] = [6000, 2500]
    parameters['offset'] = [5000, 900]
    parameters['npoints'] = [128, 128]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['13C', '1H']
    parameters['axis_units'] = 'ppm'

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C')

    # Preallocate the answer
    spectrum = np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]), dtype=complex)

    # Loop over isotopomers
    # KEEP: 7f177d9423c34c89b97f57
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
    plot_2d(spin_system, np.abs(spectrum), parameters, 20, [0.05, 1.0, 0.05, 1.0], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hmbc_sucrose()
