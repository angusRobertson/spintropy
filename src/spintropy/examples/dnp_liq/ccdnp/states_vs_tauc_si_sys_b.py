"""
Steady state populations of various spin states as a function of rotational
correlation time in a DNP experiment with two electrons connected by ex-
change coupling, both coupled to a nucleus by dipolar couplings. Further
particulars in:

              https://doi.org/10.1016/j.jmr.2021.106940

Translated from states_vs_tauc_si_sys_b.m

Calculation time: seconds

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import add_citation, kfigure, kgrid, kxlabel, kylabel, parfor, scale_figure, spinach_capture
from spintropy.examples.dnp_liq.ccdnp.tauc_state_amplitudes import tauc_state_amplitudes


@add_citation('Concilio2021', 'Cross-correlation solution state DNP')
def states_vs_tauc_si_sys_b():
    """Steady state spin state populations vs correlation time,
    SI system B parameters."""

    # Magnetic field, Tesla
    sys = {}
    sys['magnet'] = 14.1

    # Spin system
    sys['isotopes'] = ['1H', 'E', 'E']

    # Zeeman interactions
    inter = {}
    inter['zeeman'] = {
        'eigs': [[0, 10, 20], [1.9778, 1.9776, 1.9776], [2.0068, 2.0038, 2.0038]],
        'euler': [[0, 0, 0], [-0.180, 0.017, 0.194], [0.632, 0.783, 1.086]],
    }

    # Exchange coupling
    inter['coupling'] = {'scalar': [[None, None, None], [None, None, 5e6], [None, None, None]]}

    # Coordinates
    inter['coordinates'] = [
        np.array([0.000, 0.000, 0.000]),
        np.array([6.000, 0.030, 0.317]),
        np.array([-6.000, -0.038, 0.535]),
    ]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['temperature'] = 298

    # Integration tolerance needs to be this tight
    sys['tols'] = {'rlx_integration': 1e-10}

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['mw_pwr'] = 2 * np.pi * 1e6
    parameters['method'] = 'lvn-backs'
    parameters['needs'] = ['rho_eq']
    parameters['mw_frq'] = 2 * np.pi * 3.2e6
    parameters['g_ref'] = np.mean(inter['zeeman']['eigs'][1])

    # Correlation time grid
    tau_c = np.linspace(50e-12, 500e-12, 64)

    # Preallocate results
    answer = np.zeros((12, len(tau_c)), dtype=complex)

    # Disable excessive printing and checking
    sys['disable'] = ['hygiene']
    sys['output'] = 'hush'

    # Loop over correlation time
    columns = parfor(
        tauc_state_amplitudes,
        range(len(tau_c)),
        (inter, parameters, tau_c, sys, bas),
    )

    # Collect the correlation time columns into the answer
    for n in range(len(tau_c)):
        answer[:, n] = columns[n]

    # Plotting
    tau_c_ps = tau_c / 1e-12
    kfigure()

    # Panel 1: electron coherence terms
    ax1 = plt.subplot(1, 3, 1)
    scale_figure(np.array([2.0, 0.8]))
    ax1.plot(
        tau_c_ps,
        np.abs(answer[0, :]),
        tau_c_ps,
        np.abs(answer[1, :]),
        tau_c_ps,
        np.abs(answer[2, :]),
        tau_c_ps,
        np.abs(answer[3, :]),
    )
    kxlabel('Correlation time, ps', ax=ax1)
    kgrid(ax1)
    kylabel('Steady state amplitude, a.u.', ax=ax1)
    ax1.legend(
        [
            r'$\hat{E}_{1+} + 2\hat{E}_{1+}\hat{E}_{2z}$',
            r'$\hat{E}_{1+} - 2\hat{E}_{1+}\hat{E}_{2z}$',
            r'$\hat{E}_{2+} + 2\hat{E}_{1z}\hat{E}_{2+}$',
            r'$\hat{E}_{2+} - 2\hat{E}_{1z}\hat{E}_{2+}$',
        ],
        loc='best',
    )
    ax1.set_xlim([tau_c_ps[0], tau_c_ps[-1]])

    # Panel 2: nuclear-electron cross terms
    ax2 = plt.subplot(1, 3, 2)
    ax2.plot(
        tau_c_ps,
        np.abs(answer[4, :]),
        tau_c_ps,
        np.abs(answer[5, :]),
        tau_c_ps,
        np.abs(answer[6, :]),
        tau_c_ps,
        np.abs(answer[7, :]),
    )
    kxlabel('Correlation time, ps', ax=ax2)
    kgrid(ax2)
    kylabel('Steady state amplitude, a.u.', ax=ax2)
    ax2.legend(
        [
            r'$2\hat{N}_{z}\hat{E}_{1+}$',
            r'$2\hat{N}_{z}\hat{E}_{2+}$',
            r'$4\hat{N}_{z}\hat{E}_{1+}\hat{E}_{2z}$',
            r'$4\hat{N}_{z}\hat{E}_{1z}\hat{E}_{2+}$',
        ],
        loc='best',
    )
    ax2.set_xlim([tau_c_ps[0], tau_c_ps[-1]])

    # Panel 3: longitudinal multi-spin orders
    ax3 = plt.subplot(1, 3, 3)
    ax3.plot(
        tau_c_ps,
        np.abs(answer[8, :]),
        tau_c_ps,
        np.abs(answer[9, :]),
        tau_c_ps,
        np.abs(answer[10, :]),
        tau_c_ps,
        np.abs(answer[11, :]),
    )
    kxlabel('Correlation time, ps', ax=ax3)
    kgrid(ax3)
    kylabel('Steady state amplitude, a.u.', ax=ax3)
    ax3.legend(
        [
            r'$2\hat{N}_{z}\hat{E}_{1z}$',
            r'$2\hat{N}_{z}\hat{E}_{2z}$',
            r'$4\hat{N}_{z}\hat{E}_{1z}\hat{E}_{2z}$',
            r'$\hat{N}_{z}$',
        ],
        loc='best',
    )
    ax3.set_xlim([tau_c_ps[0], tau_c_ps[-1]])

    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    states_vs_tauc_si_sys_b()
