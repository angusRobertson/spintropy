"""
Geometric phase gate between two trapped-ion qubits driven by a
state-dependent optical dipole force, as demonstrated by Leibfried
et al. (Nature 422, 412 (2003)) with two 9Be+ ions. Here a three-
ion chain in the same trap is simulated: a global force beam pair
detuned by delta from the stretch mode pushes the outer ions in op-
posite directions, while the middle ion has zero amplitude in the
stretch mode eigenvector and so does not couple to that mode; the
outer ions acquire a state-dependent geometric phase and the middle
ion is a spectator. All three ions also couple to the centre-of-mass
and Egyptian modes of the chain (frequencies from James, Appl. Phys.
B 66, 181 (1998)), which are far off resonance with the drive but are
kept in the simulation with their proper force constants. The ion qubits are
treated as spin-1/2 particles, the motional modes as bosonic modes,
and the Hamiltonian is written in the frame rotating with the force
drive, where the spin-dependent force is a static longitudinal cou-
pling and the mode frequencies are their detunings from the drive,
supplied as parameters.mode_offset of the device context.

The basis set is IK-SBS: correlations are traced separately on the
boson-boson, spin-boson, and spin-spin coupling graphs. Pure spin-
spin correlations up to order two are kept inside the spin-boson
subgraphs, which is what the entangling phase requires.

Translated from geometric_phase_gate.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    basis,
    create,
    device,
    evolution,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    operator,
    scale_figure,
    spinach_capture,
    state,
    step,
)
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


@add_citation('Leibfried2003', 'Trap parameters of geometric phase gate')
@add_citation('James1998', 'Normal mode frequencies of three-ion chain')
def geometric_phase_gate():
    """Geometric phase gate between two trapped-ion qubits in a three-ion chain."""

    # Trap parameters, Leibfried et al. (2003)
    stretch_frq = 6.1e6
    delta = 26e3

    # Other normal modes of a three-ion chain, James (1998)
    com_frq = stretch_frq / np.sqrt(3)
    egypt_frq = np.sqrt(29 / 5) * com_frq

    # Force drive frequency
    drive_frq = stretch_frq + delta

    # Stretch mode force constant giving a pi/2 geometric phase at T=1/delta
    kappa = delta / 4

    # Lamb-Dicke scaling of the force constants of the other modes
    kappa_com = kappa * np.sqrt(2 / 3) * np.sqrt(stretch_frq / com_frq)
    kappa_egypt = kappa * np.sqrt(2 / 6) * np.sqrt(stretch_frq / egypt_frq)

    # Ion qubits and the three axial modes of the chain
    sys = {'magnet': 0}
    sys['isotopes'] = ['E', 'E', 'E', 'V6', 'V3', 'V3']

    # Laboratory frame mode frequencies
    # DIV: c0c142a560eb0d6842d9d9
    inter = {'modes': {}}
    inter['modes']['frqs'] = [None, None, None, stretch_frq, com_frq, egypt_frq]

    # Spin-dependent forces, Spinach convention Lz(a+a')/sqrt(2)
    # DIV: c242c5032a4a62900e8609
    inter['modes']['longitudinal'] = [[None] * 6 for _ in range(6)]
    inter['modes']['longitudinal'][0][3] = +2 * np.sqrt(2) * kappa
    inter['modes']['longitudinal'][2][3] = -2 * np.sqrt(2) * kappa
    inter['modes']['longitudinal'][0][4] = +2 * np.sqrt(2) * kappa_com
    inter['modes']['longitudinal'][1][4] = +2 * np.sqrt(2) * kappa_com
    inter['modes']['longitudinal'][2][4] = +2 * np.sqrt(2) * kappa_com
    inter['modes']['longitudinal'][0][5] = +2 * np.sqrt(2) * kappa_egypt
    inter['modes']['longitudinal'][1][5] = -4 * np.sqrt(2) * kappa_egypt
    inter['modes']['longitudinal'][2][5] = +2 * np.sqrt(2) * kappa_egypt

    # Basis set
    # DIV: 6887fe67a2e389d7fe3dcf
    bas = {'formalism': 'sphten-liouv'}
    bas['approximation'] = 'IK-SBS'
    bas['connectivity'] = 'full_tensors'
    bas['inter_level'] = [2, 3, 2]

    # Enable zero track elimination
    sys['enable'] = ['zte']

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Sequence parameters
    # DIV: de3395c0def787c58773a6
    parameters = {'rho0': state(spin_system, ['ZL1', 'ZL1', 'ZL1', 'BL1', 'BL1', 'BL1'], [0, 1, 2, 3, 4, 5])}
    parameters['mode_offset'] = np.array([drive_frq, drive_frq, drive_frq])
    parameters['npoints'] = 1561
    parameters['gate_time'] = 1 / delta

    # Run the gate through the device context in the frame of the force drive
    answer = device(spin_system, _gate_sequence, parameters, 'spin-phonon')

    # Validate the spectator ion and the closure of the motional loop
    # DIV: 0a723c2fd7ea5c24c7d427
    if abs(answer['sigma_x'][1, -1] - answer['sigma_x'][1, 0]) > 1e-2:
        raise RuntimeError('spectator ion coherence is not preserved.')
    if abs(answer['stretch_pop'][-1]) > 1e-2:
        raise RuntimeError('stretch mode did not return to its ground state.')

    # Validate the entangling phase: parity contrast of the outer ions
    if abs((np.max(answer['parity']) - np.min(answer['parity'])) / 2 - 1) > 2e-2:
        raise RuntimeError('parity contrast is not consistent with a pi/2 geometric phase.')

    # Plot the results
    # DIV: 863be8e3d60663c1e3fe05
    time_axis = 1e6 * np.linspace(0, parameters['gate_time'], parameters['npoints'])
    kfigure()
    scale_figure(np.array([2.0, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(time_axis, answer['sigma_x'].T, linewidth=1.5)
    plt.plot(time_axis, answer['stretch_pop'], linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel(r'time, $\mu$s')
    klegend(
        [
            r'$\sigma_x$, ion 1',
            r'$\sigma_x$, ion 2',
            r'$\sigma_x$, ion 3',
            r'$\langle a^{+}a\rangle$, stretch',
        ],
        loc='best',
    )
    plt.subplot(1, 2, 2)
    plt.plot(answer['phases'] / np.pi, answer['parity'], linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    kgrid()
    kxlabel(r'analysis pulse phase, $\pi$ rad')
    kylabel('parity of ions 1 and 3')

    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        time_axis=time_axis,
        answer_sigma_x=answer['sigma_x'],
        answer_stretch_pop=answer['stretch_pop'],
        answer_phases=answer['phases'],
        answer_parity=answer['parity'],
    )


# State-dependent displacement between two global pi/2 pulses, then a parity scan
def _gate_sequence(spin_system, parameters, H, R, K):
    """State-dependent displacement between two global pi/2 pulses, then a parity scan."""

    # Compose the Liouvillian
    L = H + 1j * R + 1j * K

    # Global rotation generators, observables, and the unit state for normalisation
    # DIV: 78d7afd45723e73653f33f
    Lx = operator(spin_system, 'Lx', 'E')
    Ly = operator(spin_system, 'Ly', 'E')
    coil_x = sps.hstack(
        [state(spin_system, ['Lx'], [0]), state(spin_system, ['Lx'], [1]), state(spin_system, ['Lx'], [2])],
        format='csc',
    )
    coil_n = state(spin_system, ['N'], [3])
    coil_p = state(spin_system, ['Lz', 'Lz'], [0, 2])
    unit = state(spin_system, ['E'], [0])

    # First pi/2 pulse puts every ion along +x
    rho = step(spin_system, Ly, parameters['rho0'], np.pi / 2)

    # State-dependent displacement over one closed loop of the stretch mode
    # DIV: 18ea00377cebe9189e0d2e
    dt = parameters['gate_time'] / (parameters['npoints'] - 1)
    traj = evolution(spin_system, L, None, rho, dt, parameters['npoints'] - 1, 'trajectory')
    proj_x = coil_x.conj().T @ traj
    proj_n = coil_n.conj().T @ traj
    proj_e = unit.conj().T @ traj
    proj_x, proj_n, proj_e = [p.toarray() if sps.issparse(p) else p for p in (proj_x, proj_n, proj_e)]
    answer = {}
    answer['sigma_x'] = np.real(2 * proj_x / (np.ones((3, 1)) * proj_e))
    answer['stretch_pop'] = np.real(proj_n[0, :] / proj_e[0, :])

    # Second pi/2 pulse turns the phase-gated state into a GHZ-type state of the outer ions
    # DIV: 4d42d3450044ec54356c61
    rho = step(spin_system, Ly, traj[:, [-1]], np.pi / 2)

    # Parity of the outer ions after an analysis pi/2 pulse of variable phase
    # DIV: be08b414a862998336b51f
    answer['phases'] = np.linspace(0, 2 * np.pi, 101)
    answer['parity'] = np.zeros(answer['phases'].shape)

    # The two observables go to the device once when the state is there, and each parity is gathered
    # DIV: 2a2ff8f01cdb522101ba9d
    if is_gpu(rho):
        coil_p = to_gpu(coil_p)
        unit = to_gpu(unit)
    for n in range(answer['phases'].size):
        rho_an = step(spin_system, np.cos(answer['phases'][n]) * Lx + np.sin(answer['phases'][n]) * Ly, rho, np.pi / 2)
        answer['parity'][n] = to_cpu(np.real(4 * (coil_p.conj().T @ rho_an)[0, 0] / (unit.conj().T @ rho_an)[0, 0]))

    return answer


if __name__ == '__main__':
    geometric_phase_gate()
