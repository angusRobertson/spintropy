"""
Simulation of TOP DNP contact time dependence in the
steady state with electron Rabi frequency ensemble.

Translated from top_q_con_time_ensemble_b1.m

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
    klegend,
    kxlabel,
    kylabel,
    powder,
    spinach_capture,
    state,
    topdnp_steady,
)
from spintropy.examples.dnp_sol.steady_state.r1n_dnp_rate import r1n_dnp_rate


def top_q_con_time_ensemble_b1():
    """TOP DNP contact time scan, steady state, B1 ensemble."""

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

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Propagator accuracy
    sys['tols'] = {'prop_chop': 1e-12}

    # Algorithmic options
    sys['disable'] = ['hygiene']

    # TOP loop count
    loop_counts = np.arange(1, 257)

    # Relaxation rates, distance and orientation
    # dependence provided using a function handle
    inter['relaxation'] = ['t1_t2']
    r1n_rate = partial(r1n_dnp_rate, sys['magnet'], inter['temperature'], 2.00230, 1e-3, 52, r_en)
    inter['r1_rates'] = [1e3, r1n_rate]
    inter['r2_rates'] = [200e3, 50e3]
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'dibari'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Detect the proton
    parameters = {}
    parameters['coil'] = state(spin_system, 'Lz', '1H')

    # Experiment parameters, pulse duration in seconds
    parameters['spins'] = ['E', '1H']
    parameters['grid'] = 'rep_2ang_800pts_sph'
    parameters['pulse_dur'] = 10e-9
    parameters['delay_dur'] = 14e-9
    parameters['addshift'] = -13e6

    # B1 ensemble A, Hz
    b1, wb1 = gaussleg(10e6, 20e6, 5)

    # Preallocate equilibrium DNP value array
    dnp_a = np.zeros((len(loop_counts), len(b1)), dtype=complex)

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

            # Parameter set A
            localpar['el_offs'] = 95e6
            pulses_dur = localpar['nloops'] * (localpar['pulse_dur'] + localpar['delay_dur'])
            localpar['shot_spacing'] = 102e-6 - pulses_dur

            # Run the steady state simulation A
            dnp_a[m, k] = powder(spin_system, topdnp_steady, localpar, 'esr')

    # Integrate over the B1 field distribution
    dnp_a = np.sum(dnp_a * wb1[np.newaxis, :], axis=1) / np.sum(wb1)

    # B1 ensemble B, Hz
    b1, wb1 = gaussleg(25e6, 35e6, 5)

    # Preallocate equilibrium DNP value array
    dnp_b = np.zeros((len(loop_counts), len(b1)), dtype=complex)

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

            # Parameter set B
            localpar['el_offs'] = 92e6
            pulses_dur = localpar['nloops'] * (localpar['pulse_dur'] + localpar['delay_dur'])
            localpar['shot_spacing'] = 153e-6 - pulses_dur

            # Run the steady state simulation B
            dnp_b[m, k] = powder(spin_system, topdnp_steady, localpar, 'esr')

    # Integrate over the B1 field distribution
    dnp_b = np.sum(dnp_b * wb1[np.newaxis, :], axis=1) / np.sum(wb1)

    # Plotting
    contact_times = (parameters['pulse_dur'] + parameters['delay_dur']) * loop_counts
    kfigure()
    plt.plot(contact_times * 1e6, np.real(dnp_a), label='TOP, 15 MHz')
    plt.plot(contact_times * 1e6, np.real(dnp_b), label='TOP, 30 MHz')
    kylabel(r'$I_{\rm{z}}$ expectation value on $^{1}$H')
    kxlabel(r'Total contact time, $\mu$s')
    klegend()
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.07)
    plt.show()

    spinach_capture(contact_times=contact_times, dnp_a=dnp_a, dnp_b=dnp_b)


if __name__ == '__main__':
    top_q_con_time_ensemble_b1()
