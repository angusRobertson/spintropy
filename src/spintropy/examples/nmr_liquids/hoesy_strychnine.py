"""
13C{1H} HOESY spectrum of strychnine with natural content
of 13C isotope.

Translated from hoesy_strychnine.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    zak.elmachachi@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, dilute, hoesy, kfigure, parfor, plot_2d, scale_figure, spinach_capture, strychnine
from spintropy.examples.nmr_liquids.isotopomer_states_cos_minus_sin import isotopomer_states_cos_minus_sin

import matplotlib.pyplot as plt


def hoesy_strychnine():
    """13C{1H} HOESY spectrum of strychnine with natural content of 13C isotope."""

    # Strychnine spin system
    sys, inter = strychnine(['1H', '13C'])

    # Magnet field
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-1'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 3
    bas['inter_level'] = 4

    # Relaxation theory parameters
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'IME'
    inter['rlx_keep'] = 'kite'
    inter['tau_c'] = [50e-12]
    inter['temperature'] = 298

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 5.0, 'inter_cutoff': 2.0}

    # Spinach housekeeping
    spin_system = create(sys, inter)

    # Sequence parameters
    parameters = {}
    parameters['tmix'] = 0.5
    parameters['sweep'] = [6000, 18000]
    parameters['offset'] = [3000, 12000]
    parameters['npoints'] = [128, 128]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['1H', '13C']
    parameters['decouple_f1'] = ['13C']
    parameters['axis_units'] = 'ppm'
    parameters['needs'] = ['rho_eq']

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C')

    # Preallocate the answer
    spectrum = np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]), dtype=complex)

    # Loop over isotopomers
    # KEEP: f9b31429a506d8ea353505
    spectrum = parfor(
        isotopomer_states_cos_minus_sin,
        subsystems,
        (bas, parameters, spin_system, hoesy, [['sqcos'], ['sqcos']]),
        reduction=operator.add,
        initial=spectrum,
    )

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.05, 0.25, 0.05, 0.25], 2, 256, 6, 'positive')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    hoesy_strychnine()
