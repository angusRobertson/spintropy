"""
Efficiency of the z-filtered 27Al MQMAS pulse sequence with hard
pulses and with the optimal control pulses produced by the other
examples in this folder. Reproduces, using Spinach, the sequence
efficiency calculation from

          https://doi.org/10.26434/chemrxiv.15008427

The nucleus has the quadrupolar coupling of aluminium acetylace-
tonate (CQ=3.2 MHz, eta=0.16) and is spun at 12.5 kHz in a 400
MHz magnet; the quadrupolar interaction is taken to second order
in the rotating frame. The sequence is: excitation pulse, +MQ/-MQ
coherence filter, conversion pulse, population filter, central
transition selective pulse, and detection of the central transi-
tion single-quantum coherence. The efficiency is the modulus of
the detected element of the density matrix, normalised to the
initial state as in the paper. The powder average runs over 400
crystallite orientations at 32 initial rotor phases each. Hard
pulses have the durations optimised in the paper. Optimal control
waveforms are read from the files written by the mq_excitation,
mq_conversion, and ct_selective examples for both coherence
orders; the files supplied in this folder were produced by those
examples on 128 cores and only need rerunning if the optimisati-
ons are changed. With these waveforms, the 3QMAS efficiency is
0.071 with hard pulses and 0.419 with optimal control pulses, and
the 5QMAS efficiency is 0.0109 and 0.258, respectively: signal
enhancement factors of 5.9 and 23.8, against 5.7 and 25 simulated
in the paper.

Translated from mqmas_efficiency.m

Calculation time: minutes on 128 cores.

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy.io import loadmat
from scipy.sparse.linalg import norm as spnorm

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    eeqq2nqi,
    mas_drifts,
    num2str,
    operator,
    parfor,
    spin,
    spinach_capture,
    state,
)
from spintropy.demodata import demodata_path
from spintropy.examples.optimal_control.case_studies.Smelko_ChemRxiv_2026.mqmas_ct_signal import mqmas_ct_signal


@add_citation('Smelko2026', 'Optimal control pulses for MQMAS')
def mqmas_efficiency():
    """Efficiency of the z-filtered 27Al MQMAS sequence, hard pulses against optimal control."""

    # Coherence order, 3 or 5
    mq_order = 5

    # 400 MHz magnet
    # DIV: 20c65dc30219f4d3daba69
    _, gamma_1H, _ = spin('1H')
    sys = {'magnet': 2 * np.pi * 400e6 / gamma_1H}
    sys['isotopes'] = ['27Al']

    # Quadrupolar coupling and shielding anisotropy
    inter = {'coupling': {'matrix': [[eeqq2nqi(3.2e6, 0.16, 5 / 2, [0, 0, 0])]]}}
    inter['zeeman'] = {'eigs': [[-5, -5, 10]], 'euler': [[0, 0, 0]]}

    # Hilbert space formalism
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)
    spin_system = assume(spin_system, 'labframe')

    # Rotor phase resolved drift Hamiltonians for the whole sequence
    parameters = {'spins': ['27Al']}
    parameters['axis'] = [np.sqrt(2 / 3), 0.0, np.sqrt(1 / 3)]
    parameters['grid'] = 'rep_2ang_400pts_sph'
    parameters['n_ticks'] = 160
    parameters['n_phases'] = 32
    parameters['n_slices'] = 1060
    drifts = mas_drifts(spin_system, parameters)
    tick_dt = 0.5e-6

    # Initial state, Iz
    rho_init = state(spin_system, 'Lz', '27Al')
    # DIV: e0eae52304381555c4f388
    rho_init = rho_init / spnorm(rho_init, 'fro')

    # Control operators
    Lx = operator(spin_system, 'Lx', '27Al')
    Ly = operator(spin_system, 'Ly', '27Al')

    # Hard pulse durations and amplitudes from the paper
    if mq_order == 3:
        hard_durs = np.array([4.2e-6, 1.4e-6, 9e-6])
    else:
        hard_durs = np.array([4.4e-6, 2.4e-6, 9e-6])
    hard_amps = 2 * np.pi * np.array([100e3, 100e3, 9.3e3])

    # Hard pulses sliced at the absolute drift tick boundaries
    hard_pulses = [None] * 3
    pulse_edges = np.concatenate([[0.0], np.cumsum(hard_durs)])
    for k in range(3):
        tick_edges = tick_dt * np.arange(np.ceil(pulse_edges[k] / tick_dt), np.floor(pulse_edges[k + 1] / tick_dt) + 1)
        slice_durs = np.diff(np.concatenate([[pulse_edges[k]], tick_edges, [pulse_edges[k + 1]]]))
        slice_durs = slice_durs[slice_durs > 1e-12]
        hard_pulses[k] = (
            hard_amps[k] * np.vstack([np.ones(slice_durs.size), np.zeros(slice_durs.size)]),
            slice_durs,
        )

    # Optimal control pulse sequence
    # DIV: aba016403ab6ba05f27c78
    exc = loadmat(demodata_path('mat', 'Smelko_ChemRxiv_2026', 'mq_exc_' + num2str(mq_order) + 'q.mat'))
    conv = loadmat(demodata_path('mat', 'Smelko_ChemRxiv_2026', 'mq_conv_' + num2str(mq_order) + 'q.mat'))
    ct = loadmat(demodata_path('mat', 'Smelko_ChemRxiv_2026', 'ct_pulse.mat'))
    oc_pulses = [
        (exc['pulse'], exc['pulse_dt'].ravel()),
        (conv['pulse'], conv['pulse_dt'].ravel()),
        (ct['pulse'], ct['pulse_dt'].ravel()),
    ]

    # Loop over the two sequences
    sequences = [hard_pulses, oc_pulses]
    efficiency = np.zeros(2)
    for s in range(2):
        # Parallel loop over the ensemble
        pulses = sequences[s]
        # KEEP: b17e403dc5c17bfebec3c7
        signals = parfor(
            mqmas_ct_signal,
            drifts,
            (pulses, rho_init, Lx, Ly, spin_system, tick_dt, mq_order),
        )

        # Powder average
        efficiency[s] = abs(np.mean(signals))

    # Report the outcome
    print('Hard pulse ' + num2str(mq_order) + 'QMAS efficiency:       ' + num2str(efficiency[0]))
    print('Optimal control ' + num2str(mq_order) + 'QMAS efficiency: ' + num2str(efficiency[1]))
    print('Signal enhancement factor:            ' + num2str(efficiency[1] / efficiency[0]))

    # Record the outputs for parity comparison
    spinach_capture(efficiency=efficiency, mq_order=mq_order)


if __name__ == '__main__':
    mqmas_efficiency()
