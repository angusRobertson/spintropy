"""
Simulation of T1n dependence of XiX DNP field profiles in the steady
state with electron-proton distance ensemble.

Translated from xix_q_field_profile_ensemble_r_T1n.m

Calculation time: minutes

MATLAB implementation author(s):

    shebha-anandhi.jegadeesan@uni-konstanz.de
    guinevere.mathies@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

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


# DIV: 772c1698b0a77caf69c0a4
def _xix_field_profile_ensemble_r(T1n):
    """Simulation for a specific T1n."""

    # Q-band magnet
    sys = {'magnet': 1.2142}

    # Electron and proton
    sys['isotopes'] = ['E', '1H']

    # Zeeman interactions (g-tensor for trityl, ppm guess for 1H)
    inter = {
        'zeeman': {
            'eigs': [np.array([2.00319, 2.00319, 2.00258]), np.array([0, 0, 5])],
            'euler': [(np.pi / 180) * np.array([0, 10, 0]), (np.pi / 180) * np.array([0, 0, 10])],
        }
    }

    # Spin temperature
    inter['temperature'] = 80

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Propagator accuracy
    sys['tols'] = {'prop_chop': 1e-12}

    # Algorithmic options
    sys['disable'] = ['hygiene']

    # Distance ensemble, Gauss-Legendre points
    r, w = gaussleg(3.5, 20, 3)

    # Microwave resonance offsets, Hz
    offsets = np.linspace(-100e6, 100e6, 201)

    # Compute DNP at each distance
    # DIV: 67cf62549bc40edbf6834b
    dnp = np.zeros((len(offsets), len(r)), dtype=complex)
    for n in range(len(r)):
        # Cartesian coordinates
        inter['coordinates'] = [np.array([0.000, 0.000, 0.000]), np.array([0.000, 0.000, r[n]])]

        # Relaxation rates
        inter['relaxation'] = ['t1_t2']
        inter['r1_rates'] = [1e3, 1 / T1n]
        inter['r2_rates'] = [200e3, 50e3]
        inter['rlx_keep'] = 'diagonal'
        inter['equilibrium'] = 'dibari'

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Detect the proton
        parameters = {}
        parameters['coil'] = state(spin_system, 'Lz', '1H')

        # Experiment parameters
        parameters['spins'] = ['E', '1H']

        # Electron nutation frequency [Hz]
        parameters['irr_powers'] = 18e6

        # Spherical powder grid
        parameters['grid'] = 'rep_2ang_800pts_sph'

        # Pulse duration, seconds
        parameters['pulse_dur'] = 48e-9

        # Number of XiX DNP blocks
        parameters['nloops'] = 36

        # Second pulse inverted phase
        parameters['phase'] = np.pi

        # Centre of the field profile, Hz
        parameters['addshift'] = -13e6

        # Microwave resonance offsets, Hz
        parameters['el_offs'] = offsets

        # Calculate shot spacing
        parameters['shot_spacing'] = 204e-6 - 2 * parameters['nloops'] * parameters['pulse_dur']

        # Run the steady state simulation
        dnp[:, n] = powder(spin_system, xixdnp_steady, parameters, 'esr')

    # Integrate over the distance distribution, r^2 is the Jacobian
    r2 = r**2
    dnp = np.sum(dnp * r2[np.newaxis, :] * w[np.newaxis, :], axis=1) / np.sum(r2 * w)

    # Plotting
    plt.plot(offsets / 1e6, np.real(dnp))

    # Record the outputs for parity comparison
    spinach_capture(offsets=offsets, dnp=dnp)


def xix_q_field_profile_ensemble_r_T1n():
    """T1n dependence of XiX DNP field profiles, distance ensemble."""

    # Nuclear relaxation times, seconds
    T1n = [50.0, 5.0, 0.500, 0.050, 0.005]

    # Get the figure started
    kfigure()
    kgrid()
    kxlabel('Microwave resonance offset, MHz')
    kylabel(r'$\langle I_Z \rangle _{\infty}$')
    plt.gca().set_xmargin(0.0)
    plt.ylim([-1.3e-3, 1.3e-3])

    # Plot the curves
    for n in range(len(T1n)):
        _xix_field_profile_ensemble_r(T1n[n])

    # Add the legend
    klegend(
        [
            r'$T_{1n}$ = 50 s',
            r'$T_{1n}$ = 5 s',
            r'$T_{1n}$ = 0.5 s',
            r'$T_{1n}$ = 0.05 s',
            r'$T_{1n}$ = 0.005 s',
        ],
        loc='best',
    )
    plt.show()


if __name__ == '__main__':
    xix_q_field_profile_ensemble_r_T1n()
