"""
Simulation of T1n dependence of XiX DNP contact
curves in the steady state with electron-proton
distance ensemble.

Translated from xix_q_con_time_ensemble_r_T1n.m

Calculation time: hours

MATLAB implementation author(s):

    shebha-anandhi.jegadeesan@uni-konstanz.de
    guinevere.mathies@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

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


def _xix_contact_curve_ensemble_r(T1n):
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

    # XiX loop count
    loop_counts = np.arange(1, 65)

    # Distance ensemble, Angstrom
    r, wr = gaussleg(3.5, 20, 3)

    # Preallocate equilibrium DNP value array
    dnp = np.zeros((len(loop_counts), len(r)), dtype=complex)

    # Over distances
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

        # Experiment parameters: irr_powers is the electron nutation
        # frequency in Hz, pulse_dur is the pulse duration in seconds,
        # and phase is the inverted phase of every second pulse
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

    # Integrate over the distance distribution, r^2 is the radial part of the Jacobian
    r2 = r**2
    dnp = np.sum(dnp * r2[np.newaxis, :] * wr[np.newaxis, :], axis=1) / np.sum(r2 * wr)

    # Plotting
    contact_times = 2 * parameters['pulse_dur'] * loop_counts
    plt.plot(1e6 * contact_times, np.real(dnp))

    # Record the outputs for parity comparison
    spinach_capture(contact_times=contact_times, dnp=dnp)


def xix_q_con_time_ensemble_r_T1n():
    """T1n dependence of XiX DNP contact curves, steady state, distance ensemble."""

    # Nuclear T1 times, seconds
    T1n = [50.0, 5.0, 0.5, 0.05, 0.005]

    # Get the figure started
    kfigure()
    kgrid()
    kxlabel(r'XiX contact time ($\mu$s)')
    kylabel(r'$\langle I_Z \rangle _{\infty}$')
    plt.gca().set_xmargin(0.0)
    plt.ylim([0, 14e-4])

    # Plot the curves
    for n in range(len(T1n)):
        _xix_contact_curve_ensemble_r(T1n[n])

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
    xix_q_con_time_ensemble_r_T1n()
