"""
Simulation of XiX DNP field profile in the steady state,
a single spin system without ensemble averaging.

Translated from xix_w_field_profile_single.m

Calculation time: seconds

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


def xix_w_field_profile_single():
    """XiX DNP field profile, steady state, single pair, W-band."""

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

    # Relaxation rates, distance and ori. dep. R1n
    inter['relaxation'] = ['t1_t2']
    r1n_rate = partial(r1n_dnp_rate, sys['magnet'], inter['temperature'], 2.00230, 1e-3, 52, r_en)
    inter['r1_rates'] = [1e3, r1n_rate]
    inter['r2_rates'] = [200e3, 50e3]
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'dibari'

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Algorithmic options
    sys['disable'] = ['hygiene']

    # Propagator accuracy
    sys['tols'] = {'prop_chop': 1e-12}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Detect the proton
    parameters = {}
    parameters['coil'] = state(spin_system, 'Lz', '1H')

    # Experiment parameters: electron nutation frequency (Hz), pulse
    # duration (s), number of XiX DNP blocks, second pulse in inverted phase
    parameters['spins'] = ['E', '1H']
    parameters['irr_powers'] = 20e6
    parameters['pulse_dur'] = 18e-9
    parameters['grid'] = 'rep_2ang_800pts_sph'
    parameters['nloops'] = 10
    parameters['phase'] = np.pi
    parameters['shot_spacing'] = 167e-6
    parameters['addshift'] = -33e6
    parameters['el_offs'] = np.linspace(-300e6, 300e6, 201)

    # Run the steady state simulation
    dnp = powder(spin_system, xixdnp_steady, parameters, 'esr')

    # Plotting
    kfigure()
    plt.plot(parameters['el_offs'] / 1e6, np.real(dnp))
    kylabel(r'$I_{\rm{z}}$ expectation value on $^{1}$H')
    kxlabel('Microwave resonance offset, MHz')
    kgrid()
    plt.xlim([parameters['el_offs'][0] / 1e6, parameters['el_offs'][-1] / 1e6])
    plt.gca().set_ymargin(0.07)
    plt.show()

    spinach_capture(dnp=dnp)


if __name__ == '__main__':
    xix_w_field_profile_single()
