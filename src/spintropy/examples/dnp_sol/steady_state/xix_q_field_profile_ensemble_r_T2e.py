"""
Simulation of T2e dependent XiX DNP field profiles in the steady state
with electron-proton distance ensemble.

Translated from xix_q_field_profile_ensemble_r_T2e.m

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


def _xix_field_profile_ensemble_r(T2e, col):
    """Simulation for a specific T2e."""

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

    # Distance ensemble, Gauss-Legendre points
    r, w = gaussleg(3.5, 20, 3)

    # Microwave resonance offsets, Hz
    offsets = np.linspace(-100e6, 100e6, 201)

    # Compute DNP at each distance
    dnp = np.zeros((len(offsets), len(r)), dtype=complex)
    for n in range(len(r)):
        # Cartesian coordinates
        inter['coordinates'] = [np.array([0.000, 0.000, 0.000]), np.array([0.000, 0.000, r[n]])]

        # Relaxation rates, distance and ori. dep. R1n
        inter['relaxation'] = ['t1_t2']
        r1n_rate = partial(r1n_dnp_rate, sys['magnet'], inter['temperature'], 2.00230, 1e-3, 52, r[n])
        inter['r1_rates'] = [1e3, r1n_rate]
        inter['r2_rates'] = [1 / T2e, 50e3]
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
        parameters['el_offs'] = offsets

        # Calculate shot spacing
        parameters['shot_spacing'] = 204e-6 - 2 * parameters['nloops'] * parameters['pulse_dur']

        # Run the steady state simulation
        dnp[:, n] = powder(spin_system, xixdnp_steady, parameters, 'esr')

    # Integrate over the distance distribution, r^2 is the Jacobian
    r2 = r**2
    dnp = np.sum(dnp * r2[np.newaxis, :] * w[np.newaxis, :], axis=1) / np.sum(r2 * w)

    # Plotting
    plt.plot(offsets / 1e6, np.real(dnp), color=col, linewidth=1.5)

    # Record the outputs for parity comparison
    spinach_capture(offsets=offsets, dnp=dnp)


def xix_q_field_profile_ensemble_r_T2e():
    """T2e dependent XiX DNP field profiles, distance ensemble."""

    kfigure()

    # Scan over T2e values
    T2e_values = [50e-6, 15e-6, 5e-6, 1.5e-6, 0.5e-6]
    colors = ['#D95319', '#EDB120', '#000000', '#77AC30', '#0072BD']

    # Plot the curves
    for j in range(len(T2e_values)):
        _xix_field_profile_ensemble_r(T2e_values[j], colors[j])

    # Add the legend, labels and limits
    klegend(
        [
            r'$T_{2e}$ = 50 $\mu$s',
            r'$T_{2e}$ = 15 $\mu$s',
            r'$T_{2e}$ = 5 $\mu$s',
            r'$T_{2e}$ = 1.5 $\mu$s',
            r'$T_{2e}$ = 0.5 $\mu$s',
        ],
        loc='best',
    )
    kxlabel('Microwave resonance offset, MHz')
    kylabel(r'$\langle I_Z \rangle _{\infty}$')
    kgrid()
    plt.gca().set_xmargin(0.0)
    plt.ylim([-3e-3, 3e-3])
    plt.show()


if __name__ == '__main__':
    xix_q_field_profile_ensemble_r_T2e()
