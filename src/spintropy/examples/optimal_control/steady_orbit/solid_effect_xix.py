"""
Panoramic optimisation for stroboscopic steady state DNP
with the timing and power settings matching the XiX ex-
periment, but complete liberty is the choice of phase.

Translated from solid_effect_xix.m

Calculation time: days on a large parallel cluster

MATLAB implementation author(s):

    guinevere.mathies@uni-konstanz.de
    shebha-anandhi.jegadeesan@uni-konstanz.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from functools import partial

import numpy as np
from scipy.io import loadmat

from spintropy import (
    assume,
    basis,
    create,
    drifts,
    equilibrium,
    firf,
    fmaxnewton,
    grape_phase,
    hamiltonian,
    operator,
    optimcon,
    powder,
    spin,
    state,
)
from spintropy.demodata import demodata_path
from spintropy.examples.dnp_sol.steady_state.r1n_dnp_rate import r1n_dnp_rate


def solid_effect_xix():
    """Panoramic phase-only optimisation of an XiX waveform for stroboscopic steady state DNP."""

    # W-band magnet, HIPER at St Andrews
    sys = {'magnet': 3.35316}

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

    # Cartesian coordinates
    inter['coordinates'] = [np.array([0.000, 0.000, 0.000]), np.array([0.000, 0.000, 3.500])]

    # Get electron-nuclear distance
    r_en = np.linalg.norm(inter['coordinates'][1] - inter['coordinates'][0])

    # Relaxation rates, distance and ori. dep. R1n
    inter['relaxation'] = ['t1_t2']
    r1n_rate = partial(r1n_dnp_rate, sys['magnet'], inter['temperature'], 2.00230, 1.0e-3, 52.0, r_en)
    inter['r1_rates'] = [1e3, r1n_rate]
    inter['r2_rates'] = [200e3, 50e3]
    inter['rlx_keep'] = 'diagonal'
    inter['equilibrium'] = 'dibari'

    # Basis set
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Parallelisation settings
    sys['parallel'] = ['processes', 240]

    # Very tight numerics
    sys['tols'] = {'prop_chop': 1e-14, 'stst_tol': 1e-10}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Get electron control operators
    Ex = operator(spin_system, 'Lx', 'E')
    Ey = operator(spin_system, 'Ly', 'E')

    # Get electron offset operator
    Ez = operator(spin_system, 'Lz', 'E')

    # Initial state (ignored by the steady state module)
    H, _ = hamiltonian(assume(spin_system, 'labframe'), 'left')
    rho_init = equilibrium(spin_system, H)

    # Target state is nuclear magnetisation
    rho_targ = state(spin_system, 'Lz', '1H')

    # Relative to the thermal equilibrium
    thermal = np.real((rho_targ.conj().T @ rho_init)[0, 0])
    rho_targ = rho_targ / thermal

    # Powder context parameters
    parameters = {}
    parameters['spins'] = ['E', '1H']
    parameters['grid'] = 'rep_2ang_800pts_sph'

    # Transmitter is at 94.0 GHz precisely
    parameters['offset'] = [-spin('E')[1] * sys['magnet'] / (2 * np.pi) - 94.0e9, 0]

    # Get drift Liouvillians at all orientations
    control = {}
    control['drifts'], _ = drifts(spin_system, powder, parameters, 'esr')

    # Define control parameters
    control['isotopes'] = ['E']
    control['channels'] = [1, 1]
    control['operators'] = [Ex, Ey]

    # Starting and destination states
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Microwave power (rad/s), offset operator and offsets (Hz)
    control['pwr_levels'] = 2 * np.pi * np.linspace(5, 25, 20) * 1e6
    control['off_ops'] = [Ez]
    control['offsets'] = [1e6 * np.array([-2, -1, 0, +1, +2])]

    # Pulse itself, then ringdown delay, then sequence delay
    # DIV: f4d36e59b9568071729e6a
    control['pulse_dt'] = np.concatenate([0.5e-9 * np.ones(720), 0.5e-9 * np.ones(20), [167e-6]]).reshape(1, -1)

    # Pulse itself unfrozen, ringdown delay and sequence delay frozen
    control['freeze'] = np.concatenate(
        [np.zeros(720, dtype=bool), np.ones(20, dtype=bool), np.ones(1, dtype=bool)]
    ).reshape(1, -1)

    # Full amplitude during the pulse, zero during both delays
    control['amplitudes'] = np.concatenate([np.ones(720), np.zeros(20), np.zeros(1)]).reshape(1, -1)

    # Optimiser settings, steady state; increase the ensemble budget
    # GAP: 7680e63a244eb9ad07d5fc
    control['method'] = 'rbfgs'
    control['max_iter'] = 10000
    control['steady'] = True
    control['budget'] = 500

    # Plotting options
    control['plotting'] = ['robustness', 'spectrogram']

    # Load HiPER filter function
    # DIV: 8463539fa04a08cd818ce4
    h = loadmat(demodata_path('mat', 'kernel_estimation', 'hiper_kernel_trans.mat'))['h'].ravel(order='F')

    # Unit abs DC gain
    h = h[:16]
    h = h / np.abs(np.sum(h))

    # Filter function for the optimisation and for the plots
    control['distortion'] = [partial(firf, ker=h)]
    control['distplot'] = [partial(firf, ker=h)]

    # Optimal control housekeeping
    spin_system = optimcon(spin_system, control)

    # XiX waveform, shifted up by 140 MHz
    # DIV: bdcabba5dc46988109d682
    altern = 72 * np.arange(1, 11)
    guess = np.zeros(720)
    for n in range(altern.size):
        j = altern[n]
        guess[j - 38 : j] = np.pi
    guess = guess - _wrap_to_2pi(2 * np.pi * 140e6 * np.linspace(0, 360e-9, 720))
    guess = np.concatenate([guess, np.zeros(20), [0.0]]).reshape(1, -1)

    # Run the optimisation and save the entire workspace
    # KEEP: 3fdff02c1615e2e28d9405
    pulse_profile, _ = fmaxnewton(spin_system, grape_phase, guess)


def _wrap_to_2pi(angles: np.ndarray) -> np.ndarray:
    """MATLAB's wrapTo2Pi, which has no NumPy counterpart.

    Wraps into [0, 2*pi], sending a strictly positive input that lands on
    zero to 2*pi rather than to zero.

    DIV: d0c35a9058d4a235b2d7d8
    """

    # Remember which inputs were strictly positive before the modulo
    positive_input = angles > 0

    # np.mod takes the sign of the divisor, so every angle lands in [0, 2*pi)
    wrapped = np.mod(angles, 2 * np.pi)

    # A positive input that wrapped onto zero belongs at the far end
    wrapped[(wrapped == 0) & positive_input] = 2 * np.pi

    return wrapped


if __name__ == '__main__':
    solid_effect_xix()
