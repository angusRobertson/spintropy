"""
Steady state nuclear magnetisation as a function of microwave frequency
offset and the rotational correlation time in a DNP experiment with two
electrons connected by exchange coupling, both coupled to a nucleus by
dipolar couplings. Further particulars in:

              https://doi.org/10.1016/j.jmr.2021.106940

Translated from tau_scan_si_sys_a.m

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

from spintropy import add_citation, kcolourbar, kfigure, kxlabel, kylabel, parfor, scale_figure, spinach_capture
from spintropy.examples.dnp_liq.ccdnp.tauc_dnp_trace import tauc_dnp_trace


@add_citation('Concilio2021', 'Cross-correlation solution state DNP')
def tau_scan_si_sys_a():
    """Cross-correlated DNP: steady state 1H DNP vs MW offset and
    correlation time, SI system A parameters."""

    # Magnetic field, Tesla
    sys = {}
    sys['magnet'] = 14.1

    # Spin system
    sys['isotopes'] = ['1H', 'E', 'E']

    # Zeeman interactions
    inter = {}
    inter['zeeman'] = {
        'eigs': [[0, 10, 20], [1.977873, 1.977798, 1.977792], [1.977919, 1.978000, 1.978000]],
        'euler': [[0, 0, 0], [0, 0, 0], [-0.59, -0.10, 0.49]],
    }

    # Exchange coupling
    inter['coupling'] = {'scalar': [[None, None, None], [None, None, 6.2e6], [None, None, None]]}

    # Coordinates for anisotropic HF
    inter['coordinates'] = [
        np.array([0.00, 0.0000, 0.0000]),
        np.array([7.03, 0.0187, 0.9820]),
        np.array([-7.03, 0.2051, -1.0001]),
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
    parameters['g_ref'] = np.mean(inter['zeeman']['eigs'][1])

    # Disable excessive printing and checking
    sys['disable'] = ['hygiene']
    sys['output'] = 'hush'

    # Microwave frequency offset grid
    parameters['mw_frq'] = 2 * np.pi * np.linspace(-10, 30, 512) * 1e6

    # Correlation time grid
    tau_c = np.linspace(50e-12, 500e-12, 128)

    # Preallocate results
    answer = np.zeros((len(parameters['mw_frq']), len(tau_c)), dtype=complex)

    # Loop over correlation time
    columns = parfor(
        tauc_dnp_trace,
        range(len(tau_c)),
        (parameters, inter, tau_c, sys, bas),
    )

    # Collect the correlation time columns into the answer
    for n in range(len(tau_c)):
        answer[:, n] = columns[n]

    # Plotting
    fig = kfigure()
    scale_figure(np.array([0.6, 1.0]))
    ax = fig.add_subplot()
    ax.imshow(
        np.real(answer),
        aspect='auto',
        extent=[
            tau_c[0] / 1e-12,
            tau_c[-1] / 1e-12,
            parameters['mw_frq'][-1] / (2 * np.pi * 1e6),
            parameters['mw_frq'][0] / (2 * np.pi * 1e6),
        ],
        origin='upper',
    )
    kxlabel(r'$\tau_c$ / ps', ax=ax)
    kcolourbar(r'Steady state $^{1}$H DNP', ax=ax)
    kylabel(r'MW freq offset from $g_{iso}^{(1)}$, MHz', ax=ax)
    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    tau_scan_si_sys_a()
