"""
Simulation of T2n dependent XiX DNP contact curves in the steady state
with electron-proton distance ensemble.

Translated from xix_q_con_time_ensemble_r_T2n.m

Calculation time: hours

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


def _xix_contact_curve_ensemble_r(T2n):
    """Simulation for a specific T2n."""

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

    # XiX loop count
    loop_counts = np.arange(1, 65)

    # Distance ensemble (Angstrom)
    r, wr = gaussleg(3.5, 20, 3)

    # Preallocate equilibrium DNP value array
    dnp = np.zeros((len(loop_counts), len(r)), dtype=complex)

    # Over distances
    for n in range(len(r)):
        # Cartesian coordinates
        inter['coordinates'] = [np.array([0.000, 0.000, 0.000]), np.array([0.000, 0.000, r[n]])]

        # Relaxation rates, distance and orientation
        # dependence provided using a function handle
        inter['relaxation'] = ['t1_t2']
        r1n_rate = partial(r1n_dnp_rate, sys['magnet'], inter['temperature'], 2.00230, 1e-3, 52, r[n])
        inter['r1_rates'] = [1e3, r1n_rate]
        inter['r2_rates'] = [200e3, 1 / T2n]
        inter['rlx_keep'] = 'diagonal'
        inter['equilibrium'] = 'dibari'

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Detect the proton
        parameters = {}
        parameters['coil'] = state(spin_system, 'Lz', '1H')

        # Experiment parameters: electron nutation frequency (Hz),
        # pulse duration (s), second pulse in inverted phase
        parameters['spins'] = ['E', '1H']
        parameters['irr_powers'] = 18e6
        parameters['grid'] = 'rep_2ang_800pts_sph'
        parameters['pulse_dur'] = 48e-9
        parameters['phase'] = np.pi
        parameters['addshift'] = -13e6
        parameters['el_offs'] = 61e6

        # Over loop counts
        for m in range(len(loop_counts)):
            # Localise parameters
            localpar = parameters.copy()

            # Set the number of loops
            localpar['nloops'] = int(loop_counts[m])

            # Update the shot spacing
            pulses_dur = 2 * localpar['nloops'] * localpar['pulse_dur']
            localpar['shot_spacing'] = 153e-6 - pulses_dur

            # Run the steady state simulation
            dnp[m, n] = powder(spin_system, xixdnp_steady, localpar, 'esr')

    # Integrate over the distance distribution, r^2 is the Jacobian
    r2 = r**2
    dnp = np.sum(dnp * r2[np.newaxis, :] * wr[np.newaxis, :], axis=1) / np.sum(r2 * wr)

    # Plotting
    contact_times = 48e-9 * 2 * loop_counts
    plt.plot(contact_times * 1e6, np.real(dnp))

    # Record the outputs for parity comparison
    spinach_capture(contact_times=contact_times, dnp=dnp)


def xix_q_con_time_ensemble_r_T2n():
    """T2n dependent XiX DNP contact curves, distance ensemble."""

    # Get the figure started
    kfigure()
    kgrid()
    kxlabel(r'XiX contact time ($\mu$s)')
    kylabel(r'$\langle I_Z \rangle _{\infty}$')
    plt.gca().set_xmargin(0.0)
    plt.ylim([0, 14e-4])

    # Scan over T2n values
    T2n_values = [2000e-6, 200e-6, 20e-6, 2e-6, 0.2e-6]

    # Plot the curves
    for j in range(len(T2n_values)):
        _xix_contact_curve_ensemble_r(T2n_values[j])

    # Add the legend
    klegend(
        [
            r'$T_{2n}$ = 2000 $\mu$s',
            r'$T_{2n}$ = 200 $\mu$s',
            r'$T_{2n}$ = 20 $\mu$s',
            r'$T_{2n}$ = 2 $\mu$s',
            r'$T_{2n}$ = 0.2 $\mu$s',
        ],
        loc='best',
    )
    plt.show()


if __name__ == '__main__':
    xix_q_con_time_ensemble_r_T2n()
