"""
Steady state nuclear magnetisation as a function of microwave frequency
offset and the magnet field in a DNP experiment with two electrons con-
nected by exchange coupling, both coupled to a nucleus by dipolar coup-
lings. Further particulars in:

              https://doi.org/10.1016/j.jmr.2021.106940

Translated from freq_scan_si_sys_a.m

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

from spintropy import add_citation, kcolourbar, kfigure, kxlabel, kylabel, parfor, spinach_capture
from spintropy.examples.dnp_liq.ccdnp.field_dnp_trace import field_dnp_trace


@add_citation('Concilio2021', 'Cross-correlation solution state DNP')
def freq_scan_si_sys_a():
    """Cross-correlated DNP: steady state 1H DNP vs MW offset and B0,
    SI system A parameters."""

    # Spin system
    sys = {}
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

    # Correlation time, TEMPOL in water
    inter['tau_c'] = [100e-12]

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

    # Magnetic field grid, Tesla
    field_grid = np.linspace(1, 20, 128)

    # Preallocate result
    answer = np.zeros((len(parameters['mw_frq']), len(field_grid)), dtype=complex)

    # Loop over magnet fields
    columns = parfor(
        field_dnp_trace,
        range(len(field_grid)),
        (parameters, sys, field_grid, inter, bas),
    )

    # Collect the field columns into the answer
    for n in range(len(field_grid)):
        answer[:, n] = columns[n]

    # Plotting
    kfigure()
    ax = plt.gca()
    ax.imshow(
        np.real(answer),
        aspect='auto',
        extent=[
            field_grid[0],
            field_grid[-1],
            parameters['mw_frq'][-1] / (2 * np.pi * 1e6),
            parameters['mw_frq'][0] / (2 * np.pi * 1e6),
        ],
        origin='upper',
    )
    ax.set_xlim([field_grid[0], field_grid[-1]])
    kxlabel(r'$B_0$, Tesla', ax=ax)
    kylabel(r'MW freq offset from $g_{iso}^{(1)}$, MHz', ax=ax)
    # DIV: ffe1d789881732512e2245
    kcolourbar(r'Steady state $^{1}$H DNP', ax=ax)
    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    freq_scan_si_sys_a()
