"""
CLIP-HSQC spectrum of camphor with natural content of 13C isotope.
Coordinates, shielding anisotropies and J-couplings computed with
DFT, isotropic chemical shifts taken from experimental data.

Translated from clip_hsqc_camphor.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import create, dilute, g2spinach, gparse, parfor, plot_2d, shift_iso, spinach_capture
from spintropy.demodata import demodata_path
from spintropy import scale_figure, clip_hsqc, kfigure
from spintropy.examples.nmr_liquids.isotopomer_states_pos_conj_neg import isotopomer_states_pos_conj_neg

import matplotlib.pyplot as plt


def clip_hsqc_camphor():
    """CLIP-HSQC spectrum of camphor with natural content of 13C isotope."""

    # Spin system properties (vacuum DFT calculation)
    options = {'min_j': 3.0, 'no_xyz': 0}
    sys, inter = g2spinach(
        gparse(demodata_path('gaussian', 'standard_systems', 'camphor.log')),
        [['H', '1H'], ['C', '13C']],
        [31.8, 182.1],
        options,
    )

    # Magnet field
    sys['magnet'] = 14.1

    # Isotropic shift components come from the experiment
    # fmt: off
    inter['zeeman']['matrix'] = shift_iso(
        inter['zeeman']['matrix'], list(range(0, 26)),
        [29.70, 26.80, 44.20, 59.70, 42.80,
         218.1, 49.70, 17.80, 17.30, 7.80,
         1.35, 1.67, 1.97, 1.31, 1.96,
         0.85, 0.85, 0.85, 0.99, 0.99,
         0.99, 0.90, 0.90, 0.90, 2.33, 1.76])
    # fmt: on

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'IK-2'
    bas['connectivity'] = 'scalar_couplings'
    bas['prox_level'] = 1

    # Algorithmic options
    sys['enable'] = ['zte', 'greedy']
    sys['tols'] = {'prox_cutoff': 4.0}

    # Sequence parameters
    parameters = {}
    parameters['J'] = 140
    parameters['sweep'] = [8000, 1500]
    parameters['offset'] = [4000, 1000]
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
    # KEEP: 1c98904ad467de0357490a
    spectrum = parfor(
        isotopomer_states_pos_conj_neg,
        subsystems,
        (bas, parameters, spin_system, clip_hsqc, [['sqcos'], ['sqcos']]),
        reduction=operator.add,
        initial=spectrum,
    )

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 2.0]))
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.05, 0.5, 0.05, 0.5], 2, 256, 6, 'negative')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    clip_hsqc_camphor()
