"""
Flux-noise dephasing rates of two dual-rail qubits whose flux-tuna-
ble transmon-coupled rails share one transmon ancilla, and their
suppression by a Stark-assisted flux-noise evasion (SAFE) drive on
the transmon, Sec. 4.4.2 and Fig. 4.4(c) of Yunwei Lu's PhD thesis
(Northwestern University, 2026). The logical dephasing rate of each
dual-rail qubit is set by the flux sensitivity of the dressed sin-
gle-photon transition frequency of its transmon-coupled rail, Eqs.
(4.93) and (4.95); the rates are computed from the eigenvalues of
the rotating frame Hamiltonian of Eq. (4.16) at a fixed drive amp-
litude as functions of the transmon-drive detuning. Both rates go
through a minimum in the same detuning window, so that one drive
protects both qubits.

Translated from cavity_dual_rail_safe.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    eig,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    operator,
    spinach_capture,
    state,
)


@add_citation('Lu2026', 'Superconducting qubit control and coherence engineering')
def cavity_dual_rail_safe():
    """Flux-noise dephasing rates of two dual-rail qubits under a SAFE drive."""

    # Transmon anharmonicity, Hz
    anharm = -200e6

    # Exchange couplings and detunings of the two transmon-coupled rails, Hz
    g_bc = np.array([50e6, 60e6])
    delta_bc = np.array([1.414e9, 2.0e9])

    # Dispersive shifts and the sensitivities of the rail terms to the transmon frequency
    chi = 2 * (g_bc / delta_bc) ** 2 * anharm
    sens_c = (g_bc / delta_bc) ** 2
    sens_x = -4 * anharm * g_bc**2 / delta_bc**3

    # Transmon frequency sensitivity to flux, rad/s per flux quantum, and the noise amplitude, flux quanta
    dwb_dphi = 2 * np.pi * 6e9
    noise_amp = 1e-5

    # Drive amplitude, rad/s, and the transmon-drive detunings to scan, Hz
    # DIV: b3136d62493f196d242ba3
    omega0 = 2 * np.pi * 10e6
    detunings = -np.arange(20, 50 + 0.5, 0.5) * 1e6

    # Three-level transmon and the two transmon-coupled rails, all in their own frames
    # DIV: 8f1775f51dc5c295f552c0
    sys = {'magnet': 0}
    sys['isotopes'] = ['T3', 'C3', 'C3']
    inter = {'modes': {}}
    inter['modes']['frqs'] = [0, 0, 0]
    inter['modes']['anharms'] = [anharm, None, None]
    inter['modes']['kerr'] = [[None, None, None], [None, None, None], [None, None, None]]
    inter['modes']['kerr'][0][1] = chi[0]
    inter['modes']['kerr'][0][2] = chi[1]
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Hamiltonian without the detuning term, detuning, drive, and flux noise operators
    # DIV: b388986795a91ba938772a
    H_hilb, _ = hamiltonian(assume(spin_system, 'labframe'))
    num_b = operator(spin_system, 'N', 0)
    drive_op = operator(spin_system, 'C', 0) + operator(spin_system, 'A', 0)
    noise_op = (
        num_b
        + sens_c[0] * operator(spin_system, 'N', 1)
        + sens_c[1] * operator(spin_system, 'N', 2)
        + sens_x[0] * operator(spin_system, ['N', 'N'], [0, 1])
        + sens_x[1] * operator(spin_system, ['N', 'N'], [0, 2])
    )

    # Positions of the bare |g,0,0>, |g,1,0>, and |g,0,1> states
    # DIV: 930120cda0cf8af3e760fe
    idx = np.concatenate(
        [
            np.flatnonzero(np.real(state(spin_system, ['BL1', 'BL1', 'BL1'], [0, 1, 2]).diagonal()) > 0.5),
            np.flatnonzero(np.real(state(spin_system, ['BL1', 'BL2', 'BL1'], [0, 1, 2]).diagonal()) > 0.5),
            np.flatnonzero(np.real(state(spin_system, ['BL1', 'BL1', 'BL2'], [0, 1, 2]).diagonal()) > 0.5),
        ]
    )

    # Flux noise dephasing rates of the two rails under the drive, Eq. (4.93) with |ln(omega_ir*t)|=4
    # DIV: afa4ffc37f4b1627c8c6dc
    rates = np.zeros((2, detunings.size))
    dw = 2 * np.pi * 1e3
    shifts = np.array([-dw, dw])
    for n in range(detunings.size):
        energies = np.zeros((2, 3), dtype=complex)
        for m in range(2):
            vals, vecs = eig(
                (H_hilb + 2 * np.pi * detunings[n] * num_b + omega0 * drive_op + shifts[m] * noise_op).toarray()
            )
            for j in range(3):
                col = np.argmax(np.abs(vecs[idx[j], :]))
                energies[m, j] = vals[col]
        suscept = (energies[1, 1:3] - energies[1, 0] - energies[0, 1:3] + energies[0, 0]) / (2 * dw)
        rates[:, n] = noise_amp * dwb_dphi * np.sqrt(2 * 4) * np.abs(suscept)

    # Undriven rates from the bare dispersive sensitivities, Eq. (4.95)
    rates_off = noise_amp * dwb_dphi * np.sqrt(2 * 4) * sens_c

    # Locate the minima and the common operating point
    # DIV: 3d8e06fd65915db74ac7d6
    min_idx = np.argmin(rates, axis=1)
    common = int(np.floor(np.mean(min_idx) + 0.5))
    print(
        'rail 1 minimum at '
        + f'{-detunings[min_idx[0]] / 1e6:.1f}'
        + ' MHz, rail 2 minimum at '
        + f'{-detunings[min_idx[1]] / 1e6:.1f}'
        + ' MHz, common point '
        + f'{-detunings[common] / 1e6:.1f}'
        + ' MHz'
    )
    print(
        'suppression factors at the common point: '
        + f'{rates_off[0] / rates[0, common]:.1f}'
        + ' and '
        + f'{rates_off[1] / rates[1, common]:.1f}'
    )

    # Validate the sweet spots
    if np.any(min_idx == 0) or np.any(min_idx == detunings.size - 1):
        raise RuntimeError('dephasing rate minima are outside the detuning window.')
    if abs(detunings[min_idx[0]] - detunings[min_idx[1]]) > 5e6:
        raise RuntimeError('the two rails do not share a sweet spot window.')
    if np.any(rates_off / rates[:, common] < 5):
        raise RuntimeError('SAFE drive does not suppress both dephasing rates fivefold.')

    # Plot the dephasing rates, Fig. 4.4(c)
    # DIV: 680cfd793574dce8a4eeca
    kfigure()
    plt.semilogy(
        -detunings / 1e6,
        1e-9 * rates.T,
        -detunings[[0, -1]] / 1e6,
        1e-9 * np.array([[1.0], [1.0]]) * rates_off,
        '--',
    )
    kgrid()
    kxlabel(r'$-\Delta_{bd}/2\pi$, MHz')
    kylabel('dephasing rate, 1/ns')
    klegend(['rail 1, driven', 'rail 2, driven', 'rail 1, undriven', 'rail 2, undriven'], loc='upper right')
    ktitle('dual-rail qubits under SAFE')

    plt.show()

    spinach_capture(detunings=detunings, rates=rates, rates_off=rates_off)


if __name__ == '__main__':
    cavity_dual_rail_safe()
