"""
Optimal control design of the multiple-quantum excitation pulse
of the z-filtered 27Al MQMAS experiment. Reproduces, using Spi-
nach, the excitation pulse optimisation from

          https://doi.org/10.26434/chemrxiv.15008427

A single 27Al nucleus with the quadrupolar coupling and the shi-
elding anisotropy assumed in the paper (CQ=3.0 MHz, eta=1.0, 10
ppm axial shielding anisotropy) is spun at 12.5 kHz in a 400 MHz
magnet. The quadrupolar interaction is taken to second order in
the rotating frame, and the powder average runs over 200 crystal-
lite orientations at 80 initial rotor phases each. The pulse is
three rotor periods (240 us) long in 0.5 us slices, the controls
are Cartesian, and the 100 kHz amplitude ceiling is enforced by
a spillout penalty followed by clipping. The initial state is Iz
and the target is the Hermitian combination of the +MQ and -MQ
coherences between the m=+3/2 and m=-3/2 levels (3Q) or between
the m=+5/2 and m=-5/2 levels (5Q), as in the paper. The resulting
waveform is saved for the MQMAS efficiency calculation; the wave-
forms supplied in this folder reached fidelities of 0.72 (3Q) and
0.65 (5Q) after 500 iterations.

Translated from mq_excitation.m

Calculation time: hours on 128 cores.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.io import savemat
from scipy.sparse.linalg import norm as spnorm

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
    state,
)


@add_citation('Smelko2026', 'Optimal control pulses for MQMAS')
def mq_excitation():
    """Multiple-quantum excitation pulse of the z-filtered 27Al MQMAS experiment."""

    # Coherence order to excite, 3 or 5
    mq_order = 5

    # 400 MHz magnet
    # DIV: 5b61d6c5af2c6e1fcb9d41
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
    parameters['n_slices'] = 480
    control = {'drifts': mas_drifts(spin_system, parameters)}

    # Initial state, Iz
    rho_init = state(spin_system, 'Lz', '27Al')
    # DIV: 698598240f08837354177b
    rho_init = rho_init / spnorm(rho_init, 'fro')

    # Target state, symmetric MQ coherence between m=+mq_order/2 and m=-mq_order/2
    # DIV: 78bd4fd8b0261d8e20a38d
    rho_targ = np.zeros((6, 6), dtype=complex)
    rho_targ[int(3.5 - mq_order / 2) - 1, int(3.5 + mq_order / 2) - 1] = 1
    rho_targ = rho_targ + rho_targ.conj().T
    rho_targ = rho_targ / np.linalg.norm(rho_targ, 'fro')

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
    control['pulse_dt'] = 0.5e-6 * np.ones(480)
    control['pwr_levels'] = 2 * np.pi * 100e3
    control['penalties'] = ['SNSA']
    control['p_weights'] = 100

    # Optimisation method and termination condition
    control['method'] = 'lbfgs'
    control['max_iter'] = 500

    # Plotting options
    control['plotting'] = ['amp_controls', 'phi_controls', 'spectrogram']

    # Random initial guess, amplitudes up to 10% of the ceiling with one slice at the ceiling
    amp = 0.1 * np.random.rand(480)
    phi = 2 * np.pi * np.random.rand(480)
    amp[np.random.randint(480)] = 1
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
    # DIV: a7d42fa161e33e04cd3e37
    savemat('mq_exc_' + num2str(mq_order) + 'q.mat', {'pulse': pulse, 'pulse_dt': pulse_dt.reshape(1, -1)})


if __name__ == '__main__':
    mq_excitation()
