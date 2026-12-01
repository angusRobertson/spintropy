"""
A MAS DNP simulation performed as described in Fred Mentink-
Vigier's paper (Spinach rotation conventions are different):

        http://dx.doi.org/10.1016/j.jmr.2015.07.001

Energy level diagram as a function of the rotor phase.

Translated from cross_effect_mas_enlev.m

Calculation time: milliseconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
    rotor_stack,
    scale_figure,
    spinach_capture,
)


@add_citation('MentinkVigier2015', 'MAS-DNP cross effect theory')
def cross_effect_mas_enlev():
    """Cross effect MAS DNP energy level diagram vs rotor phase."""

    # Magnet field
    sys = {'magnet': 9.394, 'isotopes': ['E', 'E', '1H']}

    # Interactions
    inter = {
        'zeeman': {
            'eigs': [
                np.array([2.0094, 2.0060, 2.0017]),
                np.array([2.0094, 2.0060, 2.0017]),
                np.array([0.00, 0.00, 0.00]),
            ],
            'euler': [
                np.array([0.00, 0.00, 0.00]),
                np.pi * np.array([107, 108, 124]) / 180,
                np.array([0.00, 0.00, 0.00]),
            ],
        },
        'coupling': {},
    }

    # Coupling tensors (3x3 nested lists for 3 spins)
    n = 3
    coupling_eigs = [[None] * n for _ in range(n)]
    coupling_eigs[0][1] = np.array([23.0e6, -11.5e6, -11.5e6])
    coupling_eigs[0][2] = np.array([1.5e6, -0.75e6, -0.75e6])
    inter['coupling']['eigs'] = coupling_eigs

    coupling_euler = [[None] * n for _ in range(n)]
    coupling_euler[0][1] = np.pi * np.array([0.00, 135, 0.00]) / 180
    coupling_euler[0][2] = np.array([0.00, 0.00, 0.00])
    inter['coupling']['euler'] = coupling_euler

    # Basis set
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Stack generation parameters
    parameters = {
        'axis': np.array([np.sqrt(2 / 3), 0, np.sqrt(1 / 3)]),
        'rate': 12.5e3,
        'rframes': [],
        'orientation': np.pi * np.array([320, 141, 80]) / 180,
        'masframe': 'magnet',
        'spins': ['E', '1H'],
        'offset': [0, 0],
        'max_rank': 200,
    }

    # Stack generation
    H, _ = rotor_stack(spin_system, parameters, 'labframe')

    # Stack diagonalization
    n_levels = H[0].shape[0]
    n_points = len(H)
    energies = np.zeros((n_levels, n_points))
    for n in range(n_points):
        energies[:, n] = np.sort(np.real(np.linalg.eigvals(H[n]))) / (2 * np.pi * 1e9)

    # Plotting
    kfigure()
    scale_figure(np.array([0.75, 2.0]))
    time_axis = 1e6 * np.linspace(0, 1, 2 * parameters['max_rank'] + 1) / parameters['rate']

    # Lowest two energy levels, bottom panel
    ax = plt.subplot(3, 1, 3)
    ax.plot(time_axis, energies[0:2, :].T, 'b-')
    ax.set_xmargin(0.0)
    ax.set_ymargin(0.0)
    kxlabel(r'time, $\mu$s', ax=ax)
    kylabel('energy, GHz', ax=ax)
    kgrid(ax)

    # Middle four energy levels, middle panel
    ax = plt.subplot(3, 1, 2)
    ax.plot(time_axis, energies[2:6, :].T, 'b-')
    ax.set_xmargin(0.0)
    ax.set_ymargin(0.0)
    kxlabel(r'time, $\mu$s', ax=ax)
    kylabel('energy, GHz', ax=ax)
    kgrid(ax)

    # Highest two energy levels, top panel
    ax = plt.subplot(3, 1, 1)
    ax.plot(time_axis, energies[6:8, :].T, 'b-')
    ax.set_xmargin(0.0)
    ax.set_ymargin(0.0)
    kxlabel(r'time, $\mu$s', ax=ax)
    kylabel('energy, GHz', ax=ax)
    kgrid(ax)

    plt.show()

    spinach_capture(time_axis=time_axis, energies=energies)


if __name__ == '__main__':
    cross_effect_mas_enlev()
