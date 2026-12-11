"""
INADEQUATE spectrum of cyprinol. The sequence selects double-
quantum coherence from coupled 13C pairs and converts it back
for detection. A parallel sum over isotopomers that have adjacent
13C spins is used.

Translated from inad_cyprinol.m

Calculation time: minutes

MATLAB implementation author(s):

    bud.macaulay@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, cyprinol, dilute, inadequate, kfigure, parfor, plot_1d, spinach_capture
from spintropy.examples.nmr_liquids.isotopomer_fid_1d_jgate import isotopomer_fid_1d_jgate

import matplotlib.pyplot as plt


def inad_cyprinol():
    """INADEQUATE spectrum of cyprinol."""

    # Spin system - cyprinol
    sys, inter, _ = cyprinol()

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
    parameters['offset'] = 5000
    parameters['sweep'] = 10000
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
    # KEEP: 8d21e1a06bba2d2d9360ef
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
    inad_cyprinol()
