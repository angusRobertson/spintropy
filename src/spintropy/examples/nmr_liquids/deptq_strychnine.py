"""
DEPTQ135 experiment on strychnine.

Translated from deptq_strychnine.m

Calculation time: minutes

MATLAB implementation author(s):

    andrew.porter@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, deptq, dilute, kfigure, parfor, plot_1d, spinach_capture, strychnine
from spintropy.examples.nmr_liquids.isotopomer_fid_1d import isotopomer_fid_1d

import matplotlib.pyplot as plt


def deptq_strychnine():
    """DEPTQ135 experiment on strychnine."""

    # Read the spin system properties
    sys, inter = strychnine(['1H', '13C'])

    # Magnet field
    sys['magnet'] = 5.9

    # Temperature
    inter['temperature'] = 298

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1

    # Sequence parameters
    parameters = {}
    parameters['sweep'] = 10000
    parameters['offset'] = [5000, 0]
    parameters['npoints'] = 2048
    parameters['zerofill'] = 8196
    parameters['spins'] = ['13C', '1H']
    parameters['J'] = 150
    parameters['beta'] = 3 * np.pi / 4

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C')

    # Preallocate the answer
    spectrum = np.zeros(parameters['zerofill'], dtype=complex)

    # Loop over isotopomers
    # KEEP: d680a95f50e6e234a4949a
    spectrum = parfor(
        isotopomer_fid_1d,
        subsystems,
        (bas, parameters, spin_system, deptq, [['exp', 6]]),
        reduction=operator.add,
        initial=spectrum,
    )

    # Plotting
    kfigure()
    parameters['spins'] = ['13C']
    parameters['offset'] = parameters['offset'][0]
    parameters['axis_units'] = 'ppm'
    plot_1d(spin_system, np.real(spectrum), parameters)
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    deptq_strychnine()
