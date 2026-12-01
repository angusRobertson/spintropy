"""
Simulation of TPPM DNP contact time dependence in the
steady state.

Translated from tppm_q_con_time_single.m

Calculation time: seconds.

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

from spintropy import basis, create, kfigure, kgrid, kxlabel, kylabel, powder, spinach_capture, state, xixdnp_steady
from spintropy.examples.dnp_sol.steady_state.r1n_dnp_rate import r1n_dnp_rate


def tppm_q_con_time_single():
    """TPPM DNP contact time scan, steady state, single pair."""

    # Q-band magnet
    sys = {'magnet': 1.2142, 'isotopes': ['E', '1H']}

    # Zeeman interactions (g-tensor for trityl, ppm guess for 1H)
    inter = {
        'zeeman': {
            'eigs': [np.array([2.00319, 2.00319, 2.00258]), np.array([0, 0, 5])],
            'euler': [(np.pi / 180) * np.array([0, 10, 0]), (np.pi / 180) * np.array([0, 0, 10])],
        },
        'temperature': 80,
        'coordinates': [np.array([0.000, 0.000, 0.000]), np.array([0.000, 0.000, 3.500])],
    }

    # Get electron-nuclear distance
    r_en = 3.500

    # Relaxation rates, distance and ori. dep. R1n
    inter['relaxation'] = ['t1_t2']
    r1n_rate = partial(r1n_dnp_rate, sys['magnet'], inter['temperature'], 2.00230, 1e-3, 52, r_en)
    inter['r1_rates'] = [1e3, r1n_rate]
    inter['r2_rates'] = [200e3, 50e3]
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'dibari'

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Propagator accuracy
    sys['tols'] = {'prop_chop': 1e-12}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Detect the proton
    parameters = {}
    parameters['coil'] = state(spin_system, 'Lz', '1H')

    # TPPM loop count
    loop_counts = np.arange(1, 257)

    # Experiment parameters: electron nutation frequency [Hz], pulse
    # duration in seconds, second pulse phase
    parameters['spins'] = ['E', '1H']
    parameters['irr_powers'] = 33e6
    parameters['pulse_dur'] = 16e-9
    parameters['grid'] = 'rep_2ang_800pts_sph'
    parameters['phase'] = 120 * np.pi / 180
    parameters['addshift'] = -13e6
    parameters['el_offs'] = 2e6

    # Over loop counts
    dnp = np.zeros(len(loop_counts), dtype=complex)
    for m in range(len(loop_counts)):
        # Localise parameters
        localpar = parameters.copy()

        # Set the number of loops
        localpar['nloops'] = int(loop_counts[m])

        # Update the shot spacing
        pulses_dur = 2 * localpar['nloops'] * localpar['pulse_dur']
        localpar['shot_spacing'] = 816e-6 - pulses_dur

        # Run the steady state simulation
        dnp[m] = powder(spin_system, xixdnp_steady, localpar, 'esr')

    # Plotting
    contact_times = 2 * parameters['pulse_dur'] * loop_counts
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
    tppm_q_con_time_single()
