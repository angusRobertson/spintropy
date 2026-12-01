"""
Simulation of nutation frequency dependence of XiX DNP
field profiles in the steady state with electron-proton
distance and electron Rabi frequency ensembles.

Translated from xix_q_nutation_ensemble_b1_r.m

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
    kxlabel,
    kylabel,
    kzlabel,
    powder,
    spinach_capture,
    state,
    xixdnp_steady,
)
from spintropy.examples.dnp_sol.steady_state.r1n_dnp_rate import r1n_dnp_rate


def _xix_field_profile_b1_r(nu, srt):
    """XiX field profile for one nutation frequency (Hz) and shot repetition time (s)."""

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

    # Distance (Angstrom) and B1 (Hz) ensemble, Gauss-Legendre points
    r, wr = gaussleg(3.5, 20, 3)
    b1, wb1 = gaussleg(0.2 * nu, 1.2 * nu, 5)

    # Microwave resonance offsets, Hz
    offsets = np.linspace(-64e6, -52e6, 13)

    # Preallocate equilibrium DNP value array
    dnp = np.zeros((len(offsets), len(r), len(b1)), dtype=complex)

    # Over distances
    for n in range(len(r)):
        # Cartesian coordinates
        inter['coordinates'] = [np.array([0.000, 0.000, 0.000]), np.array([0.000, 0.000, r[n]])]

        # Relaxation rates, distance and orientation
        # dependence provided using a function handle
        inter['relaxation'] = ['t1_t2']
        r1n_rate = partial(r1n_dnp_rate, sys['magnet'], inter['temperature'], 2.00230, 1e-3, 52, r[n])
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

        # Experiment parameters: pulse duration (s), number of
        # XiX DNP blocks, second pulse in inverted phase
        parameters['spins'] = ['E', '1H']
        parameters['grid'] = 'rep_2ang_800pts_sph'
        parameters['pulse_dur'] = 48e-9
        parameters['nloops'] = 36
        parameters['phase'] = np.pi
        parameters['addshift'] = -13e6
        parameters['el_offs'] = offsets

        # Calculate shot spacing
        parameters['shot_spacing'] = srt - 2 * parameters['nloops'] * parameters['pulse_dur']

        # Over B1 fields
        for k in range(len(b1)):
            # Set electron nutation frequency
            parameters['irr_powers'] = b1[k]

            # Run the steady state simulation
            dnp[:, n, k] = powder(spin_system, xixdnp_steady, parameters, 'esr')

    # Integrate over the B1 field distribution
    dnp = np.sum(dnp * wb1[np.newaxis, np.newaxis, :], axis=2) / np.sum(wb1)

    # Integrate over the distance distribution, r^2 is the radial part of the Jacobian
    r2 = r**2
    dnp = np.sum(dnp * r2[np.newaxis, :] * wr[np.newaxis, :], axis=1) / np.sum(r2 * wr)

    # Plotting
    plt.gca().plot(nu * np.ones(len(offsets)) / 1e6, parameters['el_offs'] / 1e6, -np.real(dnp), 'o-')

    # Record the outputs for parity comparison
    spinach_capture(nu=nu, offsets=offsets, dnp=dnp)


def xix_q_nutation_ensemble_b1_r():
    """Nutation frequency dependence of XiX DNP field profiles, B1 and distance ensembles."""

    # Nutation frequencies, Hz
    nu = 1e6 * np.array([6.8, 9.6, 13.5, 17.5, 25, 36])

    # Shot repetition times, seconds
    srt = 1e-3 * np.array([0.051, 0.051, 0.102, 0.153, 0.153, 0.306])

    # Get the figure started
    fig = kfigure()
    ax = fig.add_subplot(projection='3d')
    kgrid(ax)
    kxlabel(r'$\nu$ (MHz)', ax=ax)
    kylabel(r'$\Omega/2\pi$ (MHz)', ax=ax)
    kzlabel(r'$\langle I_Z \rangle _{\infty}$', ax=ax)
    # DIV: 35c11e1b2517e70fad3f58
    ax.view_init(elev=11, azim=-157)
    ax.set_xlim([0, 40])
    ax.set_ylim([-65, -50])
    ax.set_zlim([0, 1.2e-3])
    ax.set_proj_type('persp')

    # Plot the curves
    for n in range(len(nu)):
        _xix_field_profile_b1_r(nu[n], srt[n])

    plt.show()


if __name__ == '__main__':
    xix_q_nutation_ensemble_b1_r()
