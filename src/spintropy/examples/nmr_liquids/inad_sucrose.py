"""
INADEQUATE spectrum of sucrose. The sequence selects double-
quantum coherence from coupled 13C pairs and converts it back
for detection.

Translated from inad_sucrose.m

Calculation time: minutes

MATLAB implementation author(s):

    bud.macaulay@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, dilute, g2spinach, gparse, parfor, plot_1d, shift_iso, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import inadequate, kfigure
from spintropy.examples.nmr_liquids.isotopomer_fid_1d_jgate import isotopomer_fid_1d_jgate

import matplotlib.pyplot as plt


def inad_sucrose():
    """INADEQUATE spectrum of sucrose."""

    # Spin system properties (vacuum DFT calculation)
    options = {'min_j': 5.0, 'no_xyz': 1}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'sucrose.log')),
        [['H', '1H'], ['C', '13C']],
        [31.8, 189.7],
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
    sys['magnet'] = 11.7

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0}

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-1'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1
    bas['inter_level'] = 4

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['13C']
    parameters['J'] = 50
    parameters['decouple'] = ['1H']
    parameters['offset'] = 10000
    parameters['sweep'] = 8000
    parameters['npoints'] = 4096
    parameters['zerofill'] = 8192
    parameters['axis_units'] = 'ppm'
    parameters['invert_axis'] = 1

    # Spinach housekeeping
    spin_system = create(sys, inter)

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C', tuples=2)

    # Preallocate the answer
    spectrum = np.zeros(parameters['zerofill'], dtype=complex)

    # Loop over isotopomers
    # KEEP: c14af0b07899de753d2619
    spectrum = parfor(
        isotopomer_fid_1d_jgate,
        subsystems,
        (bas, parameters, spin_system, inadequate, [['exp', 6]]),
        reduction=operator.add,
        initial=spectrum,
    )

    # Plotting
    kfigure()
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    inad_sucrose()
