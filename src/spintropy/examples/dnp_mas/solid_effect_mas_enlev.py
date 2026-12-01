"""
A MAS DNP simulation performed as described in Fred Mentink-
Vigier's paper (Spinach rotation conventions are different):

        http://dx.doi.org/10.1016/j.jmr.2015.07.001

Energy level diagram as a function of the rotor phase.

Translated from solid_effect_mas_enlev.m

Calculation time: milliseconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import add_citation, basis, create, kfigure, kgrid, kxlabel, kylabel, rotor_stack, spinach_capture


@add_citation('MentinkVigier2015', 'MAS-DNP cross effect theory')
def solid_effect_mas_enlev():
    """Solid effect MAS DNP energy level diagram vs rotor phase."""

    # Magnet field
    sys = {'magnet': 9.403, 'isotopes': ['E', '1H']}

    # Interactions
    inter = {
        'zeeman': {
            'eigs': [np.array([2.00614, 2.00194, 2.00988]), np.array([0.00, 0.00, 0.00])],
            'euler': [np.pi * np.array([253.6, 105.1, 123.8]) / 180, np.array([0.00, 0.00, 0.00])],
        },
        'coordinates': [np.array([0.00, 0.00, 0.00]), np.array([0.00, 0.00, 3.00])],
    }

    # Basis set
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Stack generation parameters
    parameters = {
        'axis': np.array([np.sqrt(2 / 3), 0, np.sqrt(1 / 3)]),
        'rframes': [],
        'orientation': np.array([0, 0, 0]),
        'spins': ['E', '1H'],
        'masframe': 'magnet',
        'offset': [0, 0],
        'max_rank': 200,
    }

    # Stack generation
    H, _ = rotor_stack(spin_system, parameters, 'esr')

    # Stack diagonalization
    n_levels = H[0].shape[0]
    n_points = len(H)
    energies = np.zeros((n_levels, n_points))
    for n in range(n_points):
        energies[:, n] = np.sort(np.real(np.linalg.eigvals(H[n])))

    # Plotting
    phi_axis = np.linspace(0, 2 * np.pi, n_points + 1)
    phi_axis = phi_axis[:-1]
    kfigure()
    plt.plot(phi_axis, energies.T, 'b-')
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kxlabel('rotor phase, rad')
    kylabel('level energy, rad/s')
    plt.show()

    spinach_capture(phi_axis=phi_axis, energies=energies)


if __name__ == '__main__':
    solid_effect_mas_enlev()
