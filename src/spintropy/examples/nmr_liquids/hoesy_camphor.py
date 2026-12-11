"""
13C{1H} HOESY spectrum of camphor with natural content of 13C isotope.
Coordinates, shielding anisotropies and J-couplings computed with DFT.

Translated from hoesy_camphor.m

Calculation time: minutes

MATLAB implementation author(s):

    zak.elmachachi@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, dilute, g2spinach, gparse, parfor, plot_2d, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, hoesy, kfigure
from spintropy.examples.nmr_liquids.isotopomer_states_cos_minus_sin import isotopomer_states_cos_minus_sin

import matplotlib.pyplot as plt


def hoesy_camphor():
    """13C{1H} HOESY spectrum of camphor with natural content of 13C isotope."""

    # Spin system properties (vacuum DFT calculation)
    options = {'min_j': 3.0, 'no_xyz': 0}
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
    bas['prox_level'] = 3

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
    parameters['sweep'] = [1800, 9000]
    parameters['offset'] = [900, 4500]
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
    # KEEP: 4c75a2a49804fd3291ce16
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
    hoesy_camphor()
