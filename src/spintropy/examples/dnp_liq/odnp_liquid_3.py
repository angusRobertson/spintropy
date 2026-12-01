"""
Steady state nuclear magnetisation as a function of microwave frequency
offset and the magnet field in a DNP experiment with an electron and a
nucleus connected by a hyperfine coupling. A g-hyperfine cross-correla-
tion effect is visible at high field.

The steady state is computed by setting the time derivative to zero in
the inhomogeneous master equation, and solving the resulting algebraic
equation for the steady state density matrix.

Translated from odnp_liquid_3.m

Calculation time: minutes.

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import copy

import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    dnp_freq_scan,
    kcolourbar,
    kfigure,
    kxlabel,
    kylabel,
    liquid,
    operator,
    spinach_capture,
    state,
)


def odnp_liquid_3():
    """DNP steady state as a function of MW offset and magnetic field."""

    # Spin system
    sys = {}
    sys['isotopes'] = ['1H', 'E']

    # Anisotropic Zeeman interactions
    inter = {}
    inter['zeeman'] = {
        'eigs': [
            [15, 5, -20],  # ppm
            [2.00210, 2.00250, 2.00290],  # Bohr magneton units
        ],
        'euler': [[0.00, 0.00, 0.00], [np.pi / 3, np.pi / 4, np.pi / 5]],
    }

    # Isotropic hyperfine coupling
    inter['coupling'] = {
        'scalar': [
            [None, 20e6],  # Hz
            [None, 0],
        ]
    }

    # Coordinates for dipolar coupling, Angstrom
    inter['coordinates'] = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 3.0])]

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # Relaxation theory, zero equilibrium required for steady state
    inter['relaxation'] = ['redfield']
    inter['equilibrium'] = 'zero'
    inter['rlx_keep'] = 'secular'
    inter['temperature'] = 298

    # Correlation time, TEMPOL in water
    inter['tau_c'] = [10e-12]

    # Integration tolerance needs to be this tight
    sys['tols'] = {'rlx_integration': 1e-10}

    # Sequence parameters
    parameters = {}
    parameters['spins'] = ['E']
    parameters['mw_pwr'] = 2 * np.pi * 500e3
    parameters['method'] = 'lvn-backs'
    parameters['needs'] = ['rho_eq']
    parameters['g_ref'] = np.mean(inter['zeeman']['eigs'][1])

    # Turn off excessive output
    sys['disable'] = ['hygiene']
    sys['output'] = 'hush'

    # Microwave frequency offset grid
    parameters['mw_frq'] = 2 * np.pi * np.linspace(-15, 15, 512) * 1e6

    # Magnetic field grid, Tesla
    field_grid = np.linspace(1, 10, 64)

    # Preallocate result
    answer = np.zeros((len(parameters['mw_frq']), len(field_grid)), dtype=complex)

    # Loop over magnet fields
    for n in range(len(field_grid)):
        # Localise parameter arrays
        localsys = copy.deepcopy(sys)
        locpar = copy.deepcopy(parameters)

        # Set the magnet field
        localsys['magnet'] = field_grid[n]

        # Spinach housekeeping
        spin_system = create(localsys, inter)
        spin_system = basis(spin_system, bas)

        # Relevant operators and states
        locpar['coil'] = state(spin_system, 'Lz', '1H')
        locpar['mw_oper'] = operator(spin_system, 'Lx', 'E')
        locpar['ez_oper'] = operator(spin_system, 'Lz', 'E')

        # Steady state simulation
        answer[:, n] = liquid(spin_system, dnp_freq_scan, locpar, 'esr')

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
    kylabel(r'MW freq offset from $g_{iso}$, MHz', ax=ax)
    kcolourbar(r'$\langle H_{\rm{Z}} \rangle$ at the steady state', ax=ax)
    plt.show()

    spinach_capture(answer=answer)


if __name__ == '__main__':
    odnp_liquid_3()
