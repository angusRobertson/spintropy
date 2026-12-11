"""
PANSY-COSY spectra of camphor with natural content of 13C isotope.
Coordinates, shieldings, and J-couplings computed with DFT.

Translated from pansy_dual_ch.m

Calculation time: seconds

MATLAB implementation author(s):

    andrew.porter@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

from spintropy import create, dilute, g2spinach, gparse, parfor, plot_2d, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, pansy_cosy, kfigure
from spintropy.examples.nmr_liquids.isotopomer_dual_fid import isotopomer_dual_fid

import matplotlib.pyplot as plt


def pansy_dual_ch():
    """PANSY-COSY spectra of camphor with natural content of 13C isotope."""

    # Spin system properties (vacuum DFT calculation)
    options = {'min_j': 3.0, 'no_xyz': 1}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'camphor.log')),
        [['H', '1H'], ['C', '13C']],
        [31.5, 189.2],
        options,
    )

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)

    # Sequence parameters
    parameters = {}
    parameters['sweep'] = [1800, 9000]
    parameters['offset'] = [900, 4500]
    parameters['npoints'] = [128, 128]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['1H', '13C']
    parameters['axis_units'] = 'ppm'

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C')

    # Preallocate the answer
    spec_a = np.zeros((parameters['zerofill'][0], parameters['zerofill'][0]), dtype=complex)
    spec_b = np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]), dtype=complex)

    # Loop over isotopomers
    # KEEP: ce92c15c17b79f8f63770d
    spec_a, spec_b = parfor(
        isotopomer_dual_fid,
        subsystems,
        (bas, parameters, spin_system, pansy_cosy, [['sqcos'], ['sqcos']]),
        # KEEP: 1484089ef243aaf2cb1547
        reduction=lambda acc, item: (acc[0] + item[0], acc[1] + item[1]),
        initial=(spec_a, spec_b),
    )

    # Plotting - heteronuclear side
    kfigure()
    scale_figure(np.array([2.0, 1.5]))
    plt.subplot(1, 2, 2)
    plot_2d(spin_system, np.abs(spec_b), parameters, 20, [0.05, 0.25, 0.05, 0.25], 2, 256, 6, 'positive')

    # Plotting - homonuclear side
    plt.subplot(1, 2, 1)
    parameters['sweep'] = parameters['sweep'][0]
    parameters['offset'] = parameters['offset'][0]
    parameters['zerofill'] = parameters['zerofill'][0]
    parameters['spins'] = [parameters['spins'][0]]
    plot_2d(spin_system, np.abs(spec_a), parameters, 20, [0.05, 0.25, 0.05, 0.25], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spec_b=spec_b, spec_a=spec_a)


if __name__ == '__main__':
    pansy_dual_ch()
