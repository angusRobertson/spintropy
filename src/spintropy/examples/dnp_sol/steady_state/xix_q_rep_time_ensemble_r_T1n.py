"""
Simulation of T1n dependent XiX DNP optimisation of
repetition time in the steady state with electron-
proton distance ensemble.

Translated from xix_q_rep_time_ensemble_r_T1n.m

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


# DIV: 4cdb0b9a5e0879e13f0176
def _xix_rep_time_ensemble_r(T1n):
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

    # Distance ensemble (Angstrom)
    r, wr = gaussleg(3.5, 20, 3)

    # Log spacing for rep. time
    rep_time = np.logspace(-5, -3, 30)

    # Preallocate equilibrium DNP value array
    dnp = np.zeros((len(rep_time), len(r)), dtype=complex)

    # Over distances
    for n in range(len(r)):
        # Cartesian coordinates
        inter['coordinates'] = [np.array([0.000, 0.000, 0.000]), np.array([0.000, 0.000, r[n]])]

        # Relaxation rates, distance and orientation
        # dependence provided using a function handle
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

        # Experiment parameters: electron nutation frequency (Hz), pulse
        # duration (s), number of XiX DNP blocks, second pulse in inverted phase
        parameters['spins'] = ['E', '1H']
        parameters['irr_powers'] = 18e6
        parameters['grid'] = 'rep_2ang_800pts_sph'
        parameters['pulse_dur'] = 48e-9
        parameters['nloops'] = 36
        parameters['phase'] = np.pi
        parameters['addshift'] = -13e6
        parameters['el_offs'] = -39e6

        # Over repetition times
        for m in range(len(rep_time)):
            # Localise parameters
            # KEEP: ee2c8d04bed9f6b43f4aa1
            localpar = parameters.copy()

            # Set the shot spacing
            pulses_time = 2 * localpar['nloops'] * localpar['pulse_dur']
            localpar['shot_spacing'] = rep_time[m] - pulses_time

            # Run the steady state simulation
            dnp[m, n] = powder(spin_system, xixdnp_steady, localpar, 'esr')

    # Integrate over the distance distribution, r^2 is the Jacobian
    r2 = r**2
    dnp = np.sum(dnp * r2[np.newaxis, :] * wr[np.newaxis, :], axis=1) / np.sum(r2 * wr)

    # Update the figure
    plt.plot(1e3 * rep_time, -np.real(dnp))

    # Record the outputs for parity comparison
    spinach_capture(rep_time=rep_time, dnp=dnp)


def xix_q_rep_time_ensemble_r_T1n():
    """T1n dependent XiX DNP repetition time optimisation, distance ensemble."""

    # Nuclear relaxation times, seconds
    T1n = [50.0, 5.0, 0.500, 0.050, 0.005]

    # Get the figure started
    kfigure()
    kgrid()
    kxlabel('XiX repetition time (ms)')
    kylabel(r'$\langle I_Z \rangle _{\infty}$')
    plt.xlim([0, 1])
    plt.ylim([-0.01e-3, 0.7e-3])

    # Plot the curves
    for n in range(len(T1n)):
        _xix_rep_time_ensemble_r(T1n[n])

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
    xix_q_rep_time_ensemble_r_T1n()
