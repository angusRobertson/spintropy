"""
Cross-polarization experiment between protons and 14N overtone
transition in N-acetylvaline under MAS, computed using Fokker-
Planck formalism. Valine quadrupolar tensor data comes from:

           http://dx.doi.org/10.1039/c4cp03994g

Magnetisation accumulation profile with a rough powder grid.

Translated from cpmas_valine_accum.m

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
def cpmas_valine_accum():
    """CP-MAS 14N overtone valine magnetisation accumulation."""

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

    # Algorithmic options
    sys['disable'] = ['krylov', 'trajlevel']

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
        'rf_pwr': 2 * np.pi * np.array([55.0e3, 35.1e3]) / np.sin(theta),
        'rf_frq': 86.30e3,
        'verbose': 0,
    }

    # Start a new figure
    kfigure()
    scale_figure(np.array([1.5, 1.0]))

    # Loop over contact times
    for n in range(1, 11):
        # Subplot selection
        plt.subplot(1, 10, n)

        # Contact time
        parameters['rf_dur'] = 1e-5 * n

        # Simulation
        spectrum = singlerot(spin_system, overtone_cp, parameters, 'qnmr')

        # Plotting
        plot_1d(spin_system, np.real(spectrum), parameters)
        # KEEP: 6d7d4b500e8db90b4df44d
        plt.axis([70, 105, -1.7569e-3, 1.7569e-3])
        # The ascending limits above undo the reversed frequency axis, so reverse it again
        plt.gca().xaxis.set_inverted(True)
        plt.gca().set_yticks([])
        ktitle(num2str(1e6 * parameters['rf_dur']) + ' $\\mu$s')
        kxlabel('')
        plt.gca().set_xticks([])
        plt.draw()

    plt.show()

    spinach_capture(spectrum=spectrum)


if __name__ == '__main__':
    cpmas_valine_accum()
