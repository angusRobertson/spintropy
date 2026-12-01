"""
Simulation of T1e dependent XiX DNP optimization of
repetition time in the steady state with electron-
proton distance ensemble.

Translated from xix_q_rep_time_ensemble_r_T1e.m

Calculation time: minutes

MATLAB implementation author(s):

    shebha-anandhi.jegadeesan@uni-konstanz.de
    guinevere.mathies@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from functools import partial

import numpy as np
import matplotlib.pyplot as plt

from spintropy import (
    basis,
    create,
    gaussleg,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    powder,
    spinach_capture,
    state,
    xixdnp_steady,
)
from spintropy.examples.dnp_sol.steady_state.r1n_dnp_rate import r1n_dnp_rate


def xix_rep_time_ensemble_r(T1e):
    """Simulation for a specific T1e value."""

    # Q-band magnet
    sys = {'magnet': 1.2142, 'isotopes': ['E', '1H']}

    # Zeeman interactions (g-tensor for trityl, ppm guess for 1H)
    inter = {
        'zeeman': {
            'eigs': [np.array([2.00319, 2.00319, 2.00258]), np.array([0, 0, 5])],
            'euler': [(np.pi / 180) * np.array([0, 10, 0]), (np.pi / 180) * np.array([0, 0, 10])],
        },
        'temperature': 80,
    }

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Propagator accuracy
    sys['tols'] = {'prop_chop': 1e-12}

    # Algorithmic options
    sys['disable'] = ['hygiene']

    # Distance ensemble (Angstrom)
    r, wr = gaussleg(3.5, 20, 3)

    # Log spacing for rep. time
    rep_time = np.logspace(-5, -3, 30)

    # Preallocate equilibrium DNP value array
    dnp = np.zeros((len(rep_time), len(r)), dtype=complex)

    # Over distances
    for n in range(len(r)):
        # Cartesian coordinates
        inter['coordinates'] = [np.array([0.000, 0.000, 0.000]), np.array([0.000, 0.000, r[n]])]

        # Relaxation rates, distance and orientation
        # dependence provided using a function handle
        inter['relaxation'] = ['t1_t2']
        r1n_rate = partial(r1n_dnp_rate, sys['magnet'], inter['temperature'], 2.00230, T1e, 52, r[n])
        inter['r1_rates'] = [1 / T1e, r1n_rate]
        inter['r2_rates'] = [200e3, 50e3]
        inter['rlx_keep'] = 'diagonal'
        inter['equilibrium'] = 'dibari'

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Detect the proton
        parameters = {}
        parameters['coil'] = state(spin_system, 'Lz', '1H')

        # Experiment parameters: electron nutation frequency (Hz), pulse
        # duration (s), number of XiX DNP blocks, second pulse in inverted phase
        parameters['spins'] = ['E', '1H']
        parameters['irr_powers'] = 18e6
        parameters['grid'] = 'rep_2ang_800pts_sph'
        parameters['pulse_dur'] = 48e-9
        parameters['nloops'] = 36
        parameters['phase'] = np.pi
        parameters['addshift'] = -13e6
        parameters['el_offs'] = -39e6

        # Over repetition times
        for m in range(len(rep_time)):
            # Localise parameters
            localpar = parameters.copy()

            # Set the shot spacing
            pulses_time = 2 * localpar['nloops'] * localpar['pulse_dur']
            localpar['shot_spacing'] = rep_time[m] - pulses_time

            # Run the steady state simulation
            dnp[m, n] = powder(spin_system, xixdnp_steady, localpar, 'esr')

    # Integrate over the distance distribution, r^2 is the Jacobian
    r2 = r**2
    dnp = np.sum(dnp * r2[np.newaxis, :] * wr[np.newaxis, :], axis=1) / np.sum(r2 * wr)

    # Update the figure
    plt.plot(1e3 * rep_time, -np.real(dnp))

    return rep_time, dnp


def xix_q_rep_time_ensemble_r_T1e():
    """XiX DNP repetition time scan, steady state, distance ensemble, T1e series."""

    # Electron relaxation times to use, seconds
    T1e_values = [10e-3, 3.0e-3, 1.0e-3, 0.3e-3, 0.1e-3]

    # Get figure started
    kfigure()

    # Plot the curves
    for T1e in T1e_values:
        rep_time, dnp = xix_rep_time_ensemble_r(T1e)

    # Add the legend and labels
    klegend(
        [r'$T_{1e}$ = 10 ms', r'$T_{1e}$ = 3.0 ms', r'$T_{1e}$ = 1.0 ms', r'$T_{1e}$ = 0.3 ms', r'$T_{1e}$ = 0.1 ms'],
        loc='best',
    )
    kxlabel('XiX repetition time (ms)')
    kylabel(r'$\langle I_Z \rangle _{\infty}$')
    plt.xlim([0, 1])
    plt.ylim([0, 1.6e-3])
    kgrid()
    plt.show()

    # Record the last curve's outputs for parity comparison
    spinach_capture(rep_time=rep_time, dnp=dnp)


if __name__ == '__main__':
    xix_q_rep_time_ensemble_r_T1e()
