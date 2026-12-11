"""
Example of a 2D-INADEQUATE spectrum of a
generic three-spin system.

Translated from inad_three_spin_2d.m

Calculation time: seconds.

MATLAB implementation author(s):

    Theresa Hune
    Christian Griesinger

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import (
    basis,
    create,
    dilute,
    inadequate_2d,
    kfigure,
    kylabel,
    parfor,
    plot_2d,
    scale_figure,
    spinach_capture,
)
from spintropy.examples.nmr_liquids.isotopomer_states_cos_plus_sin import isotopomer_states_cos_plus_sin

import matplotlib.pyplot as plt


def inad_three_spin_2d():
    """2D-INADEQUATE spectrum of a generic three-spin system."""

    # Magnetic field (700 MHz)
    sys = {}
    sys['magnet'] = 16.44

    # Generic three-spin system
    sys['isotopes'] = ['13C', '13C', '13C']
    inter = {}
    inter['zeeman'] = {'scalar': [10, 30, 70]}
    n = 3
    inter['coupling'] = {'scalar': [[None] * n for _ in range(n)]}
    inter['coupling']['scalar'][0][1] = 20
    inter['coupling']['scalar'][0][2] = 60
    inter['coupling']['scalar'][1][2] = 0
    inter['coupling']['scalar'][2][2] = 0

    # Formalism and basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C', tuples=2)

    # Sequence parameters, offset at 100 ppm and sweep width of 200 ppm
    parameters = {}
    parameters['offset'] = 17604.78
    parameters['J'] = 50
    parameters['decouple'] = []
    parameters['spins'] = ['13C']
    parameters['sweep'] = [35213.086, 34722.223]
    parameters['npoints'] = [128, 2048]
    parameters['zerofill'] = [512, 8192]
    parameters['axis_units'] = 'ppm'

    # Preallocate the answer
    spectrum = np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]))

    # Loop over isotopomers
    # KEEP: e6b9dcdd786b2ed196bb54
    spectrum = parfor(
        isotopomer_states_cos_plus_sin,
        subsystems,
        (bas, parameters, spin_system, inadequate_2d, [['cos'], ['cos']]),
        reduction=operator.add,
        initial=spectrum,
    )

    # Do the plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_parameters = dict(parameters)
    plot_parameters['offset'] = [2 * parameters['offset'], parameters['offset']]
    plot_2d(spin_system, np.real(spectrum), plot_parameters, 20, [0.01, 0.5, 0.01, 0.5], 2, 256, 6, 'both')
    kylabel('F1: DQ dimension / ppm')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    inad_three_spin_2d()
