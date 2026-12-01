"""
2D parameter scan of XiX DNP in the steady state with
electron Rabi frequency ensemble.

Translated from xix_w_pulse_dur_ensemble_b1.m

Calculation time: hours.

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
    kcolourbar,
    kfigure,
    kxlabel,
    kylabel,
    powder,
    spinach_capture,
    state,
    xixdnp_steady,
)
from spintropy.examples.dnp_sol.steady_state.r1n_dnp_rate import r1n_dnp_rate


def xix_w_pulse_dur_ensemble_b1():
    """XiX DNP 2D parameter scan, steady state, B1 ensemble, W-band."""

    # W-band magnet
    sys = {'magnet': 3.4, 'isotopes': ['E', '1H']}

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

    # B1 ensemble (Hz)
    b1, wb1 = gaussleg(10e6, 20e6, 5)

    # Electron pulse duration grid, s
    pulse_durs = np.linspace(2e-9, 21e-9, 200)

    # Relaxation rates, distance and ori. dep. R1n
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

    # Experiment parameters, second pulse in inverted phase
    parameters['spins'] = ['E', '1H']
    parameters['grid'] = 'rep_2ang_800pts_sph'
    parameters['phase'] = np.pi
    parameters['addshift'] = -33e6
    parameters['el_offs'] = np.linspace(-230e6, 205e6, 101)

    # Preallocate steady state DNP array
    dnp = np.zeros((len(parameters['el_offs']), len(pulse_durs), len(b1)), dtype=complex)

    # Over B1 fields
    for k in range(len(b1)):
        # Set electron nutation frequency
        parameters['irr_powers'] = b1[k]

        # Over pulse durations
        for m in range(len(pulse_durs)):
            # Localise parameters
            localpar = parameters.copy()

            # Set pulse duration
            localpar['pulse_dur'] = pulse_durs[m]

            # Loop count: contact time / pulse duration per block
            localpar['nloops'] = round(360e-9 / (2 * pulse_durs[m]))

            # Shot spacing: repetition time - contact time
            localpar['shot_spacing'] = 167e-6 - 360e-9

            # Run the steady state simulation
            dnp[:, m, k] = powder(spin_system, xixdnp_steady, localpar, 'esr')

    # Integrate over the B1 field distribution
    dnp = np.sum(dnp * wb1[np.newaxis, np.newaxis, :], axis=2) / np.sum(wb1)

    # Do the plotting
    kfigure()
    plt.imshow(
        np.real(dnp.T),
        aspect='auto',
        origin='lower',
        extent=[
            parameters['el_offs'][0] / 1e6,
            parameters['el_offs'][-1] / 1e6,
            pulse_durs[0] * 1e9,
            pulse_durs[-1] * 1e9,
        ],
        cmap='turbo',
    )
    kylabel('Pulse duration, ns')
    kxlabel('Microwave resonance offset, MHz')
    kcolourbar(r'$I_{\rm{z}}$ expectation value on $^{1}$H')
    plt.show()

    spinach_capture(dnp=dnp)


if __name__ == '__main__':
    xix_w_pulse_dur_ensemble_b1()
