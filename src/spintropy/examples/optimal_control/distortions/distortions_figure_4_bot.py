"""
Figure 4 (bottom) from the paper by Rasulov and Kuprov:

           https://arxiv.org/abs/2502.02198

Broadband 13C magic pulse benchmarked against amplifier saturation
distortion: optimises a pulse with tanh amplifier compression over
an ensemble of saturation factors, then maps infidelity as a function
of nutation frequency and saturation factor.

Translated from distortions_figure_4_bot.m

Calculation time: hours.

MATLAB implementation author(s):

    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from functools import partial

import numpy as np
import scipy.io
import scipy.sparse as sps
from scipy.sparse.linalg import norm as spnorm
import matplotlib.pyplot as plt

from spintropy.demodata import demodata_path
from spintropy import (
    add_citation,
    amp_tanh,
    assume,
    basis,
    create,
    fmaxnewton,
    grape_xy,
    hamiltonian,
    kcolourbar,
    kfigure,
    kxlabel,
    kylabel,
    operator,
    optimcon,
    parfor,
    spinach_capture,
    state,
)
from spintropy.examples.optimal_control.distortions.sat_scan_infidelity import sat_scan_infidelity


@add_citation('Rasulov2025', 'Instrumental distortions in optimal control')
def distortions_figure_4_bot():
    """Amplifier saturation benchmark for broadband 13C magic pulse."""

    # Set the magnetic field
    sys = {'magnet': 28.18}

    # Put 100 non-interacting spins at equal intervals
    # within the [-100,+100] ppm chemical shift range
    n_spins = 100
    sys['isotopes'] = ['13C'] * n_spins
    inter = {'zeeman': {'scalar': list(np.linspace(-100, 100, n_spins))}}

    # Select a basis set - IK-2 keeps complete basis on each
    # spin in this case, but ignores multi-spin orders
    bas = {'formalism': 'sphten-liouv', 'approximation': 'IK-2', 'prox_level': 1, 'connectivity': 'scalar_couplings'}

    # Run Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Set up spin states
    Sx = state(spin_system, 'Lx', '13C')
    Sy = state(spin_system, 'Ly', '13C')
    Sz = state(spin_system, 'Lz', '13C')
    Sx = Sx / spnorm(Sx)
    Sy = Sy / spnorm(Sy)
    Sz = Sz / spnorm(Sz)

    # Get the control operators
    Lx = operator(spin_system, 'Lx', '13C')
    Ly = operator(spin_system, 'Ly', '13C')

    # Get the drift Hamiltonian
    H, _ = hamiltonian(assume(spin_system, 'nmr'))

    # Define control parameters: isotopes, channel map, drift, controls and states
    control = {}
    control['isotopes'] = ['13C']
    control['channels'] = [1, 1]
    control['drifts'] = [[H]]
    control['operators'] = [Lx, Ly]
    control['rho_init'] = [Sx, Sy, Sz]
    control['rho_targ'] = [-Sz, Sy, Sx]

    # Pulse interval grid and power levels
    control['pulse_dt'] = 1e-6 * np.ones(125)
    control['pwr_levels'] = 2 * np.pi * np.linspace(50e3, 70e3, 5)

    # Optimisation method, penalty types and weights, termination condition
    control['method'] = 'lbfgs'
    control['penalties'] = ['NS', 'SNS']
    control['p_weights'] = [0.01, 0.10]
    control['max_iter'] = 50

    # Last 5 slices are dead time
    control['freeze'] = np.zeros((2, 125), dtype=bool)
    control['freeze'][:, 120:125] = True

    # Educated guess from .mat file
    mat_data = scipy.io.loadmat(demodata_path('mat', 'guess.mat'))
    guess = mat_data['xy_profile'].copy()
    guess[:, 120:125] = 1e-3

    # Amplifier saturation factor ensemble
    sat_factor = np.linspace(0.9, 1.1, 5)
    sat_factor = sat_factor * np.mean(control['pwr_levels'])
    control['distortion'] = []
    for n in range(len(sat_factor)):
        control['distortion'].append([partial(amp_tanh, sat_lvls=sat_factor[n])])

    # Plotting options
    control['plotting'] = ['xy_controls', 'robustness', 'spectrogram']

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Run the LBFGS-GRAPE algorithm
    xy_profile, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Benchmark arrays
    sat_factor_bench = np.linspace(0.5, 1.5, 41)
    sat_factor_bench = sat_factor_bench * np.mean(control['pwr_levels'])
    pwr_levels = 2 * np.pi * np.linspace(40e3, 80e3, 41)
    infidelity = np.zeros((len(sat_factor_bench), len(pwr_levels)))

    # Build multi-column initial and target states
    rho_init_multi = sps.hstack(control['rho_init'])
    rho_targ_multi = sps.hstack(control['rho_targ'])

    # Saturation factor loop
    for n in range(len(sat_factor_bench)):
        # Nutation frequency loop
        infidelity[n, :] = parfor(
            sat_scan_infidelity,
            range(len(pwr_levels)),
            (
                pwr_levels,
                xy_profile,
                sat_factor_bench,
                n,
                spin_system,
                H,
                Lx,
                Ly,
                control,
                rho_init_multi,
                rho_targ_multi,
            ),
        )

    # Plotting
    # DIV: 14ed4cfc4f41445447a091
    kfigure(2)
    ax = plt.gca()
    ax.imshow(
        np.log10(infidelity),
        extent=[
            pwr_levels[0] / (2 * np.pi * 1e3),
            pwr_levels[-1] / (2 * np.pi * 1e3),
            sat_factor_bench[0] / np.mean(control['pwr_levels']),
            sat_factor_bench[-1] / np.mean(control['pwr_levels']),
        ],
        aspect='auto',
        origin='lower',
    )
    kylabel('amplifier saturation factor', ax=ax)
    kxlabel('RF nutation frequency, kHz', ax=ax)
    kcolourbar('log(infidelity)', ax=ax)
    ax.axvline(50, color='w', linestyle='--', linewidth=1)
    ax.axvline(70, color='w', linestyle='--', linewidth=1)
    ax.axhline(1.1, color='w', linestyle='--', linewidth=1)
    ax.axhline(0.9, color='w', linestyle='--', linewidth=1)
    plt.show()

    spinach_capture(infidelity=infidelity)


if __name__ == '__main__':
    distortions_figure_4_bot()
