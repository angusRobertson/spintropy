"""
Extracting the susceptibility tensor from DFT hyperfine tensors and
experimental paramagnetic shifts. A combinatorial procedure is used
that cycles through ambiguous assignments.

Translated from combi_fit_1.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    s.g.worswick@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import gparse, kfigure, kgrid, pcs_combi_fit, spinach_capture


def combi_fit_1():
    """Combinatorial PCS fit for Tm complex."""

    # Read DFT HFCs in Gauss
    props = gparse(demodata_path('gaussian', 'l2_parker_funk_tm.log'))
    parameters = {}
    parameters['hfcs'] = props['hfc']['full']['matrix']

    # Isotope list
    parameters['isotopes'] = ['1H'] * 27

    # Spin groups with identical PCS
    parameters['spin_groups'] = [
        [27, 21, 29],
        [24, 32, 80],
        [79, 31, 23],
        [26, 81, 20],
        [35, 57, 84],
        [34, 56, 83],
        [1, 87, 38],
        [3, 89, 40],
        [60, 91, 42],
    ]

    # Diamagnetic shifts
    parameters['d_shifts'] = np.array([3.62, 2.65, 2.65, 2.86, 4.95, 4.10, 7.40, 8.00, 7.80])

    # Diamagnetic shift ambiguities
    parameters['d_ambig'] = [[0, 1, 2, 3], [4, 5], [6, 7, 8]]

    # Paramagnetic shifts
    parameters['p_shifts'] = np.array([6.5, -56.9, -21.7, -23.0, 11.4, 54.6, 18.6, 16.4, 17.8])

    # Paramagnetic shift ambiguities
    parameters['p_ambig'] = [[2, 3], [6, 7, 8]]

    # Run the combinatorial fitting
    _, _, pcs_theo, pcs_expt, _, _ = pcs_combi_fit(parameters)

    # Plot theory against experiment
    kfigure()
    plt.plot(pcs_theo, pcs_expt, 'ro')
    plt.plot([-60, 60], [-60, 60], 'b-')
    plt.xlabel('Theoretical PCS / ppm')
    plt.ylabel('Experimental PCS / ppm')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    plt.show()

    spinach_capture(pcs_theo=pcs_theo, pcs_expt=pcs_expt)


if __name__ == '__main__':
    combi_fit_1()
