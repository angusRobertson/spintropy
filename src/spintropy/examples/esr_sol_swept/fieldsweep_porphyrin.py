"""
Field swept EPR spectrum of copper porphyrin complex, computed
by finding resonance fields and transition moments.

Translated from fieldsweep_porphyrin.m

Calculation time: minutes.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import basis, create, fieldsweep, kfigure, kgrid, kxlabel, kylabel, spinach_capture, state


def fieldsweep_porphyrin():
    """Field swept EPR spectrum of copper porphyrin complex."""

    # Magnet field
    sys = {}
    sys['magnet'] = 1

    # Isotopes
    sys['isotopes'] = ['14N', '14N', '14N', '14N', 'E', '63Cu']

    # Array preallocation
    inter = {}
    inter['zeeman'] = {'eigs': [None] * 6, 'euler': [None] * 6}
    inter['coupling'] = {
        'eigs': [[None] * 6 for _ in range(6)],
        'euler': [[None] * 6 for _ in range(6)],
        'scalar': [[None] * 6 for _ in range(6)],
    }

    # Zeeman interactions
    inter['zeeman']['eigs'][4] = [2.0509, 2.0509, 2.1801]
    inter['zeeman']['euler'][4] = [0, 0, 0]

    # Hyperfine interactions
    inter['coupling']['eigs'][4][5] = np.array([-70.9257, -70.9257, -575.0219]) * 1e6
    inter['coupling']['euler'][4][5] = [0, 0, 0]
    inter['coupling']['scalar'][0][4] = 46.0345 * 1e6
    inter['coupling']['scalar'][1][4] = 46.0345 * 1e6
    inter['coupling']['scalar'][2][4] = 46.0345 * 1e6
    inter['coupling']['scalar'][3][4] = 46.0345 * 1e6

    # Basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Symmetry
    bas['sym_group'] = ['S4']
    bas['sym_spins'] = [[0, 1, 2, 3]]

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['grid'] = 'rep_2ang_100pts_sph'
    parameters['mw_freq'] = 9.39e9
    parameters['fwhm'] = 5e-4
    parameters['int_tol'] = 1e3
    parameters['tm_tol'] = 0.1
    parameters['window'] = [0.27, 0.35]
    parameters['npoints'] = 512
    parameters['rspt_order'] = np.inf

    # Run the simulation in the high-T approximation
    parameters['rho0'] = -state(spin_system, 'Lz', 'E')
    spec = fieldsweep(spin_system, parameters)

    # Plotting
    kfigure()
    plt.plot(parameters['b_axis'], np.real(spec))
    kxlabel('magnetic field, tesla')
    kylabel('intensity, a.u.')
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.07)
    kgrid()
    plt.show()

    spinach_capture(b_axis=parameters['b_axis'], spec=spec)


if __name__ == '__main__':
    fieldsweep_porphyrin()
