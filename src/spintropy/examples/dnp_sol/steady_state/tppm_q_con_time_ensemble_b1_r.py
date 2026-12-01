"""
Simulation of TPPM DNP contact time dependence in the
steady state with electron-proton distance and elec-
tron Rabi frequency ensembles.

Translated from tppm_q_con_time_ensemble_b1_r.m

Calculation time: minutes.

MATLAB implementation author(s):

    shebha-anandhi.jegadeesan@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il
    guinevere.mathies@uni-konstanz.de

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
    kxlabel,
    kylabel,
    powder,
    spinach_capture,
    state,
    xixdnp_steady,
)
from spintropy.examples.dnp_sol.steady_state.r1n_dnp_rate import r1n_dnp_rate


def tppm_q_con_time_ensemble_b1_r():
    """TPPM DNP contact time scan, steady state, B1 and distance ensembles."""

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

    # Distance (Angstrom) and B1 (Hz) ensemble
    r, wr = gaussleg(3.5, 20, 3)
    b1, wb1 = gaussleg(25e6, 35e6, 5)

    # TPPM loop count
    loop_counts = np.arange(1, 257)

    # Preallocate equilibrium DNP value array
    dnp = np.zeros((len(loop_counts), len(r), len(b1)), dtype=complex)

    # Over distances
    for n in range(len(r)):
        # Cartesian coordinates
        inter['coordinates'] = [np.array([0.000, 0.000, 0.000]), np.array([0.000, 0.000, r[n]])]

        # Relaxation rates, distance and orientation
        # dependence provided using a function handle
        inter['relaxation'] = ['t1_t2']
        r1n_rate = partial(r1n_dnp_rate, sys['magnet'], inter['temperature'], 2.00230, 1e-3, 52, r[n])
        inter['r1_rates'] = [1000, r1n_rate]
        inter['r2_rates'] = [200000, 50e3]
        inter['rlx_keep'] = 'diagonal'
        inter['equilibrium'] = 'dibari'

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Detect the proton
        parameters = {}
        parameters['coil'] = state(spin_system, 'Lz', '1H')

        # Experiment parameters: electron nutation frequency [Hz], pulse
        # duration in seconds, second pulse phase
        parameters['spins'] = ['E', '1H']
        parameters['irr_powers'] = 33e6
        parameters['pulse_dur'] = 16e-9
        parameters['grid'] = 'rep_2ang_800pts_sph'
        parameters['phase'] = 120 * np.pi / 180
        parameters['addshift'] = -13e6
        parameters['el_offs'] = 2e6

        # Over B1 fields
        for k in range(len(b1)):
            # Set electron nutation frequency
            parameters['irr_powers'] = b1[k]

            # Over loop counts
            for m in range(len(loop_counts)):
                # Localise parameters
                localpar = parameters.copy()

                # Set the number of loops
                localpar['nloops'] = int(loop_counts[m])

                # Update the shot spacing
                pulses_dur = 2 * localpar['nloops'] * localpar['pulse_dur']
                localpar['shot_spacing'] = 816e-6 - pulses_dur

                # Run the steady state simulation
                dnp[m, n, k] = powder(spin_system, xixdnp_steady, localpar, 'esr')

    # Integrate over the B1 field distribution
    dnp = np.sum(dnp * wb1[np.newaxis, np.newaxis, :], axis=2) / np.sum(wb1)

    # Integrate over the distance distribution, r^2 is the radial part of the Jacobian
    r2 = r**2
    dnp = np.sum(dnp * r2[np.newaxis, :] * wr[np.newaxis, :], axis=1) / np.sum(r2 * wr)

    # Plotting
    contact_times = parameters['pulse_dur'] * 2 * loop_counts
    kfigure()
    plt.plot(contact_times * 1e6, np.real(dnp))
    kylabel(r'$I_{\rm{z}}$ expectation value on $^{1}$H')
    kxlabel(r'Total contact time, $\mu$s')
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.07)
    plt.show()

    spinach_capture(contact_times=contact_times, dnp=dnp)


if __name__ == '__main__':
    tppm_q_con_time_ensemble_b1_r()
