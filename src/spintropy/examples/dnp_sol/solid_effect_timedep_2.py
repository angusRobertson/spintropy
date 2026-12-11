"""
A simulation of solid effect DNP for a tilted linear chain of protons
positioned at distances of 4+n^2 Angstrom with n=2:6 and the electron
located at the origin. Weizmann DNP relaxation model is used with se-
cond order Krylov-Bogolyubov average Hamiltonian theory and state
space restriction to five-spin orders.

Translated from solid_effect_timedep_2.m

Calculation time: minutes with a Tesla A100 GPU

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de
    alexander.karabanov@nottingham.ac.uk
    walter.kockenberger@nottingham.ac.uk
    yonatan.hovav@weizmann.ac.il
    shimon.vega@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    euler2dcm,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    scale_figure,
    solid_effect,
    spinach_capture,
)


def solid_effect_timedep_2():
    """Solid effect DNP for a tilted six-proton chain with IK-0 basis."""

    # Magnetic field
    sys = {'magnet': 3.4}

    # Electron
    sys['isotopes'] = ['E']
    inter = {'coordinates': [np.array([0, 0, 0])]}

    # Nuclei
    R = euler2dcm(np.pi / 6, np.pi / 7, np.pi / 8)
    for n in range(2, 8):
        sys['isotopes'].append('1H')
        inter['coordinates'].append(np.array([0, 0, 4 + n**2]) @ R)

    # Relaxation theory
    inter['relaxation'] = ['weizmann']
    inter['weiz_r1e'] = 1e2
    inter['weiz_r1n'] = 0.1
    inter['weiz_r2e'] = 1e5
    inter['weiz_r2n'] = 1e3
    inter['weiz_r1d'] = np.zeros((7, 7))
    inter['weiz_r2d'] = np.zeros((7, 7))
    # Weizmann R1d and R2d rates between neighbouring protons
    for n in range(1, 6):
        inter['weiz_r1d'][n, n + 1] = 0.1
        inter['weiz_r1d'][n + 1, n] = 0.1
        inter['weiz_r2d'][n, n + 1] = 0.1
        inter['weiz_r2d'][n + 1, n] = 0.1
    inter['temperature'] = 4.2
    inter['equilibrium'] = 'IME'
    inter['rlx_keep'] = 'secular'

    # Microwave power and offset
    parameters = {'mw_pwr': 2 * np.pi * 250e3, 'nuclear_frq': 2 * np.pi * 144.76e6}

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-0', 'inter_level': 5, 'projections': [[+2, +1, 0, -1, -2]]}

    # Algorithmic options
    sys['disable'] = ['krylov']
    sys['enable'] = ['zte']

    # sys['enable'] = ['zte', 'gpu']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Experiment parameters
    parameters['theory'] = 'kb_second_order'
    parameters['time_step'] = 0.01
    parameters['n_steps'] = 1000

    # Time domain simulation
    parameters['calc_type'] = 'time_dependence'
    answer = solid_effect(spin_system, parameters)

    # Time domain plotting
    time_axis = np.linspace(0, parameters['time_step'] * parameters['n_steps'], parameters['n_steps'] + 1)
    kfigure()
    scale_figure(np.array([1.75, 0.75]))

    # Samples the logarithmic time axis can draw
    drawable = time_axis > 0

    # Electron magnetisation
    ax = plt.subplot(1, 2, 1)
    ax.plot(time_axis, np.real(answer[0, :]))
    kylabel(r'$S_{\rm{z}}$ expectation value', ax=ax)
    kxlabel('time, seconds', ax=ax)
    kgrid(ax)
    klegend(['electron'], ax=ax, loc='best')
    ax.set_xscale('log')
    ax.set_xmargin(0.0)
    ax.set_ylim(np.real(answer[0, drawable]).min(), np.real(answer[0, drawable]).max())

    # Proton magnetisations
    ax = plt.subplot(1, 2, 2)
    ax.plot(time_axis, np.real(answer[1:, :]).T)
    kylabel(r'$S_{\rm{z}}$ expectation value', ax=ax)
    kxlabel('time, seconds', ax=ax)
    kgrid(ax)
    ax.set_xscale('log')
    ax.set_xmargin(0.0)
    ax.set_ylim(np.real(answer[1:, drawable]).min(), np.real(answer[1:, drawable]).max())
    klegend(['Proton 1', 'Proton 2', 'Proton 3', 'Proton 4', 'Proton 5', 'Proton 6'], ax=ax, loc='best')

    plt.show()

    # Steady state simulation
    parameters['calc_type'] = 'steady_state'
    answer = solid_effect(spin_system, parameters)
    print('Steady-state Tr(Sz*rho) on all spins:')
    print(np.real(answer))

    spinach_capture(time_axis=time_axis, answer=answer)


if __name__ == '__main__':
    solid_effect_timedep_2()
