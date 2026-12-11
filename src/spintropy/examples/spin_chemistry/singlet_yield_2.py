"""
Liquid state magnetic field effect simulation on a radical
pair with six equivalent nuclei using exponential recombi-
nation kinetics model. Full S6 symmetry is used.

Translated from singlet_yield_2.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    h.j.hogben@chem.ox.ac.uk
    peter.hore@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import basis, create, kfigure, kgrid, kxlabel, kylabel, liquid, mt2hz, rydmr_exp, spinach_capture


def singlet_yield_2():
    """Magnetic field effect on a radical pair with six equivalent nuclei."""

    # Unit magnet (field sweep)
    sys = {'magnet': 1}

    # System specification
    sys['isotopes'] = ['E', 'E', '1H', '1H', '1H', '1H', '1H', '1H']
    inter = {'zeeman': {'scalar': [2.002, 2.002, 0, 0, 0, 0, 0, 0]}}

    # Coupling matrix in mT, divided by 2, converted to Hz
    coupling_mt = (
        np.array(
            [
                [0, 0, 0.295, 0.295, 0.295, 0.295, 0.295, 0.295],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0.295, 0, 0, 0, 0, 0, 0, 0],
                [0.295, 0, 0, 0, 0, 0, 0, 0],
                [0.295, 0, 0, 0, 0, 0, 0, 0],
                [0.295, 0, 0, 0, 0, 0, 0, 0],
                [0.295, 0, 0, 0, 0, 0, 0, 0],
                [0.295, 0, 0, 0, 0, 0, 0, 0],
            ]
        )
        / 2
    )
    coupling_hz = mt2hz(coupling_mt)
    inter['coupling'] = {'scalar': coupling_hz.tolist()}

    # Basis set
    bas = {
        'formalism': 'sphten-liouv',
        'approximation': 'none',
        'projections': [0],
        'sym_spins': [[2, 3, 4, 5, 6, 7]],
        'sym_group': ['S6'],
    }

    # Fields and kinetics parameters
    parameters = {}
    parameters['rates'] = np.array([0.176, 0.880, 1.76, 3.52, 8.8, 17.6, 35.2, 52.8]) * 1e6
    parameters['fields'] = 1e-3 * np.arange(0, 5.001, 0.01)
    parameters['electrons'] = [0, 1]
    parameters['spins'] = ['E']
    parameters['needs'] = ['zeeman_op']

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Simulation
    M = liquid(spin_system, rydmr_exp, parameters, 'labframe')

    # Plot the answer
    kfigure()
    plt.plot(parameters['fields'], M.T, 'r-')
    kxlabel('magnetic field, Tesla')
    kgrid()
    kylabel('singlet recombination yield')
    plt.show()

    spinach_capture(M=M)


if __name__ == '__main__':
    singlet_yield_2()
