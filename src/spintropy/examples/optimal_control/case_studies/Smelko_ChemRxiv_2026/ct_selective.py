"""
Optimal control design of the central transition selective pulse
of the z-filtered 27Al MQMAS experiment. Reproduces, using Spi-
nach, the soft pulse optimisation from

          https://doi.org/10.26434/chemrxiv.15008427

A single 27Al nucleus with the quadrupolar coupling and the shi-
elding anisotropy assumed in the paper (CQ=3.0 MHz, eta=1.0, 10
ppm axial shielding anisotropy) is spun at 12.5 kHz in a 400 MHz
magnet. The quadrupolar interaction is taken to second order in
the rotating frame, and the powder average runs over 200 crystal-
lite orientations at 80 initial rotor phases each. The pulse is
50 us long in 0.5 us slices, the controls are Cartesian, and the
10 kHz amplitude ceiling is enforced by a spillout penalty follo-
wed by clipping. The initial state is the population difference
across the central transition, and the target is the single-qu-
antum coherence of the central transition, as in the paper. The
resulting waveform is saved for the MQMAS efficiency calculation;
the waveform supplied in this folder reached a fidelity of 0.69
after 500 iterations, against the maximum of 1/sqrt(2) for this
initial and target state pair.

Translated from ct_selective.m

Calculation time: about an hour on 128 cores.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.io import savemat

from spintropy import (
    add_citation,
    assume,
    basis,
    cartesian2polar,
    create,
    eeqq2nqi,
    fmaxnewton,
    grape_xy,
    mas_drifts,
    num2str,
    operator,
    optimcon,
    polar2cartesian,
    spin,
)


@add_citation('Smelko2026', 'Optimal control pulses for MQMAS')
def ct_selective():
    """Central transition selective pulse of the z-filtered 27Al MQMAS experiment."""

    # 400 MHz magnet
    # DIV: 51da3de7f0c879ed8af300
    _, gamma_1H, _ = spin('1H')
    sys = {'magnet': 2 * np.pi * 400e6 / gamma_1H}
    sys['isotopes'] = ['27Al']

    # Quadrupolar coupling and shielding anisotropy
    inter = {'coupling': {'matrix': [[eeqq2nqi(3.0e6, 1.0, 5 / 2, [0, 0, 0])]]}}
    inter['zeeman'] = {'eigs': [[-5, -5, 10]], 'euler': [[0, 0, 0]]}

    # Hilbert space formalism
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    spin_system = assume(spin_system, 'labframe')

    # Rotor phase resolved drift Hamiltonians
    parameters = {'spins': ['27Al']}
    parameters['axis'] = [np.sqrt(2 / 3), 0.0, np.sqrt(1 / 3)]
    parameters['grid'] = 'rep_2ang_200pts_sph'
    parameters['n_ticks'] = 160
    parameters['n_phases'] = 80
    parameters['n_slices'] = 100
    control = {'drifts': mas_drifts(spin_system, parameters)}

    # Initial state, population difference across the central transition
    rho_init = np.diag([0, 0, 1, -1, 0, 0]).astype(complex)
    rho_init = rho_init / np.linalg.norm(rho_init, 'fro')

    # Target state, single-quantum coherence of the central transition
    # KEEP: 212e1c562a15e0d50b2f82
    rho_targ = np.zeros((6, 6), dtype=complex)
    rho_targ[2, 3] = 1

    # Control operators
    Lx = operator(spin_system, 'Lx', '27Al')
    Ly = operator(spin_system, 'Ly', '27Al')

    # Control parameters: isotopes, channel map, control operators and states
    control['isotopes'] = ['27Al']
    control['channels'] = [1, 1]
    control['operators'] = [Lx, Ly]
    control['rho_init'] = [rho_init]
    control['rho_targ'] = [rho_targ]

    # Slice durations, amplitude ceiling, amplitude spillout penalty and its weight
    control['pulse_dt'] = 0.5e-6 * np.ones(100)
    control['pwr_levels'] = 2 * np.pi * 10e3
    control['penalties'] = ['SNSA']
    control['p_weights'] = 100

    # Optimisation method and termination condition
    control['method'] = 'lbfgs'
    control['max_iter'] = 500

    # Plotting options
    control['plotting'] = ['amp_controls', 'phi_controls', 'spectrogram']

    # Random initial guess, amplitudes up to 10% of the ceiling with one slice at the ceiling
    amp = 0.1 * np.random.rand(100)
    phi = 2 * np.pi * np.random.rand(100)
    amp[np.random.randint(100)] = 1
    guess = np.vstack([amp * np.cos(phi), amp * np.sin(phi)])

    # Spinach housekeeping
    spin_system = optimcon(spin_system, control)

    # Run the optimisation
    pulse, _ = fmaxnewton(spin_system, grape_xy, guess)

    # Clip the amplitude to the ceiling
    amp, phi, _, _, _, _, _, _ = cartesian2polar(pulse[0, :], pulse[1, :])
    amp = np.minimum(amp, 1)
    pulse[0, :], pulse[1, :], _, _, _, _, _, _ = polar2cartesian(amp, phi)

    # Report the fidelity of the clipped pulse
    _, fidelity, _, _ = grape_xy(pulse, spin_system)
    print('Fidelity after amplitude clipping: ' + num2str(np.atleast_1d(fidelity)[0]))

    # Save the waveform in rad/s
    pulse = control['pwr_levels'] * pulse
    pulse_dt = control['pulse_dt']
    # DIV: 5b821254e95f57b7cda902
    savemat('ct_pulse.mat', {'pulse': pulse, 'pulse_dt': pulse_dt.reshape(1, -1)})


if __name__ == '__main__':
    ct_selective()
