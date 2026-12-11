"""
Cross-polarization experiment between protons and 14N overtone
transition in N-acetylvaline under MAS, computed using Fokker-
Planck formalism. Valine quadrupolar tensor data comes from:

           http://dx.doi.org/10.1039/c4cp03994g

Hartmann-Hahn condition profile with a rough powder grid, as a
function of 1H RF power.

Translated from cpmas_valine_match_1.m

Calculation time: hours.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    m.carravetta@soton.ac.uk
    m.concistre@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    eeqq2nqi,
    kfigure,
    ktitle,
    kxlabel,
    num2str,
    operator,
    overtone_cp,
    plot_1d,
    scale_figure,
    singlerot,
    spinach_capture,
    state,
)


@add_citation('Haies2015a', '14N overtone NMR quadrupolar parameters')
def cpmas_valine_match_1():
    """CP-MAS 14N overtone valine HH matching vs 1H RF power."""

    # System specification
    sys = {'magnet': 14.10220742, 'isotopes': ['14N', '1H']}
    inter = {'coupling': {'matrix': [[None, None], [None, None]]}}
    inter['coupling']['matrix'][0][0] = eeqq2nqi(3.21e6, 0.27, 1, np.array([0, 0, 0]))
    inter['zeeman'] = {
        'eigs': [[57.5, 81.0, 227.0], [0, 0, 0]],
        'euler': [(np.array([-90, -90, -17]) * (np.pi / 180)).tolist(), [0, 0, 0]],
    }
    inter['coordinates'] = [np.array([0.00, 0.00, 0.00]), np.array([1.00, 0.00, 0.00])]

    # Relaxation theory
    inter['relaxation'] = ['damp']
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'zero'
    inter['damp_rate'] = 2000

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Magic angle
    theta = np.arctan(np.sqrt(2))

    # Spectrum setup
    parameters = {
        'max_rank': 9,
        'axis': [np.sqrt(2 / 3), 0, np.sqrt(1 / 3)],
        'rate': -19840,
        'grid': 'rep_2ang_800pts_sph',
        'sweep': [70.0e3, 105.0e3],
        'npoints': 256,
        'zerofill': 256,
        'rho0': (np.cos(theta) * state(spin_system, 'Lz', '1H') + np.sin(theta) * state(spin_system, 'Lx', '1H')),
        'coil': (np.cos(theta) * state(spin_system, 'Lz', '14N') + np.sin(theta) * state(spin_system, 'Lx', '14N')),
        'Nx': (np.cos(theta) * operator(spin_system, 'Lz', '14N') + np.sin(theta) * operator(spin_system, 'Lx', '14N')),
        'Hx': (np.cos(theta) * operator(spin_system, 'Lz', '1H') + np.sin(theta) * operator(spin_system, 'Lx', '1H')),
        'spins': ['14N'],
        'method': 'average',
        'axis_units': 'kHz',
        'rf_frq': 86.30e3,
        'rf_dur': 7e-5,
    }

    # Proton RF power array
    rf_powers = np.linspace(26e3, 40e3, 15)

    # Start a new figure
    kfigure()
    scale_figure(np.array([2.5, 1.0]))

    # Proton RF power scan
    for n in range(15):
        # Subplot selection
        plt.subplot(1, 15, n + 1)

        # Power setting
        parameters['rf_pwr'] = 2 * np.pi * np.array([55e3, rf_powers[n]]) / np.sin(theta)

        # Simulation
        spectrum = singlerot(spin_system, overtone_cp, parameters, 'qnmr')

        # Plotting
        plot_1d(spin_system, np.real(spectrum), parameters)
        # KEEP: a205caa3592c8f2e08e7c9
        plt.axis([70, 105, -8.7843e-4, 8.7843e-4])
        # The ascending limits above undo the reversed frequency axis, so reverse it again
        plt.gca().xaxis.set_inverted(True)
        plt.gca().set_yticks([])
        ktitle(num2str(rf_powers[n] / 1e3) + ' kHz')
        kxlabel('')
        plt.gca().set_xticks([])
        plt.draw()

    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    cpmas_valine_match_1()
