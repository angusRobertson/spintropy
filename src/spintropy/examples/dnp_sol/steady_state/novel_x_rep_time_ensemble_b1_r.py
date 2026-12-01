"""
Simulation of NOVEL DNP repetition time scan in the steady
state with distributions in electron-proton distance and
microwave B1 field.

Translated from novel_x_rep_time_ensemble_b1_r.m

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
    noveldnp_steady,
    powder,
    spinach_capture,
    state,
)
from spintropy.examples.dnp_sol.steady_state.r1n_dnp_rate import r1n_dnp_rate


def novel_x_rep_time_ensemble_b1_r():
    """NOVEL DNP repetition time scan, steady state, B1 and distance ensembles."""

    # X-band magnet
    sys = {'magnet': 0.34, 'isotopes': ['E', '1H']}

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
    b1, wb1 = gaussleg(14e6, 16e6, 5)

    # Log spacing for rep. time
    rep_time = np.logspace(-4, -2, 30)

    # Preallocate equilibrium DNP value arrays
    dnp_noflip = np.zeros((len(rep_time), len(r), len(b1)), dtype=complex)
    dnp_flip = np.zeros((len(rep_time), len(r), len(b1)), dtype=complex)

    # Over distances
    for n in range(len(r)):
        # Cartesian coordinates
        inter['coordinates'] = [np.array([0.000, 0.000, 0.000]), np.array([0.000, 0.000, r[n]])]

        # Relaxation rates, distance and orientation
        # dependence provided using a function handle
        inter['relaxation'] = ['t1_t2']
        r1n_rate = partial(r1n_dnp_rate, sys['magnet'], inter['temperature'], 2.00230, 1e-3, 26, r[n])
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

        # Experiment parameters: contact pulse duration in seconds,
        # flippulse 1 for NOVEL, 0 for Solid Effect
        parameters['spins'] = ['E', '1H']
        parameters['grid'] = 'rep_2ang_800pts_sph'
        parameters['contact_dur'] = 500e-9
        parameters['flippulse'] = 1
        parameters['addshift'] = -3.3e6
        parameters['el_offs'] = 0e6

        # Over B1 fields
        for k in range(len(b1)):
            # Set electron nutation frequency
            parameters['irr_powers'] = b1[k]

            # Recalculate 90-degree pulse duration
            parameters['pulse_dur'] = 1 / (4 * parameters['irr_powers'])

            # Over repetition times
            for m in range(len(rep_time)):
                # Localise parameters
                localpar = parameters.copy()

                # Set the shot spacing, no flipback pulse
                localpar['flipback'] = 0
                pulses_time = localpar['pulse_dur'] + localpar['contact_dur']
                localpar['shot_spacing'] = rep_time[m] - pulses_time

                # Run the steady state simulation
                dnp_noflip[m, n, k] = powder(spin_system, noveldnp_steady, localpar, 'esr')

                # Set the shot spacing, flipback pulse
                localpar['flipback'] = 1
                pulses_time = 2 * localpar['pulse_dur'] + localpar['contact_dur']
                localpar['shot_spacing'] = rep_time[m] - pulses_time

                # Run the steady state simulation
                dnp_flip[m, n, k] = powder(spin_system, noveldnp_steady, localpar, 'esr')

    # Integrate over the B1 field distribution
    dnp_noflip = np.sum(dnp_noflip * wb1[np.newaxis, np.newaxis, :], axis=2) / np.sum(wb1)
    dnp_flip = np.sum(dnp_flip * wb1[np.newaxis, np.newaxis, :], axis=2) / np.sum(wb1)

    # Integrate over the distance distribution, r^2 is the Jacobian
    r2 = r**2
    dnp_noflip = np.sum(dnp_noflip * r2[np.newaxis, :] * wr[np.newaxis, :], axis=1) / np.sum(r2 * wr)
    dnp_flip = np.sum(dnp_flip * r2[np.newaxis, :] * wr[np.newaxis, :], axis=1) / np.sum(r2 * wr)

    # Plotting
    kfigure()
    plt.plot(rep_time * 1e3, np.real(dnp_noflip), label='without flipback')
    plt.plot(rep_time * 1e3, np.real(dnp_flip), label='with flipback')
    kylabel(r'$I_{\rm{z}}$ expectation value on $^{1}$H')
    kxlabel('Repetition time, ms')
    klegend()
    kgrid()
    plt.xlim([-1, 11])
    plt.gca().set_ymargin(0.07)
    plt.show()

    spinach_capture(rep_time=rep_time, dnp_noflip=dnp_noflip, dnp_flip=dnp_flip)


if __name__ == '__main__':
    novel_x_rep_time_ensemble_b1_r()
