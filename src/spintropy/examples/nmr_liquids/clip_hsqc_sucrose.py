"""
CLIP-HSQC spectrum of sucrose with natural content of 13C isotope.
Coordinates, shielding anisotropies and J-couplings computed with
DFT, isotropic chemical shifts taken from experimental data.

Translated from clip_hsqc_sucrose.m

Calculation time: minutes

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import operator

import numpy as np

from spintropy import (
    create,
    dilute,
    g2spinach,
    gparse,
    kill_spin,
    parfor,
    plot_2d,
    shift_iso,
    spinach_capture,
)
from spintropy.demodata import demodata_path
from spintropy import scale_figure, clip_hsqc, kfigure
from spintropy.examples.nmr_liquids.isotopomer_states_pos_conj_neg import isotopomer_states_pos_conj_neg

import matplotlib.pyplot as plt


def clip_hsqc_sucrose():
    """CLIP-HSQC spectrum of sucrose with natural content of 13C isotope."""

    # Read the spin system properties (vacuum DFT calculation)
    options = {'min_j': 3.0, 'no_xyz': 0}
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

    # Set the field strength
    sys['magnet'] = 14.1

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
    parameters['sweep'] = [8000, 2000]
    parameters['offset'] = [12000, 2700]
    parameters['npoints'] = [256, 256]
    parameters['zerofill'] = [512, 512]
    parameters['spins'] = ['13C', '1H']
    parameters['J'] = 140
    parameters['axis_units'] = 'ppm'

    # Create the spin system structure
    spin_system = create(sys, inter)

    # Remove fast exchanging and uncoupled spins from the simulation
    # fmt: off
    spin_system = kill_spin(spin_system,
                            [19, 20, 21, 22, 30, 31, 32, 33])
    # fmt: on

    # Generate isotopomers
    subsystems = dilute(spin_system, '13C')

    # Preallocate the result
    spectrum = np.zeros((parameters['zerofill'][1], parameters['zerofill'][0]), dtype=complex)

    # Run the CLIP-HSQC simulation
    # KEEP: e5872dfd112229b2df726e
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
    plot_2d(spin_system, np.real(spectrum), parameters, 20, [0.02, 0.2, 0.02, 0.2], 2, 256, 6, 'negative')
    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    clip_hsqc_sucrose()
