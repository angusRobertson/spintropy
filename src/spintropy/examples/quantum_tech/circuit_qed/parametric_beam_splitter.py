"""
Parametrically activated beam-splitter interaction between two
cavities coupled through a flux-modulated transmon, Sec. 2.3.1
of Yunwei Lu, PhD thesis, Northwestern University (2026). The
linear part of the Hamiltonian is diagonalised into dressed
normal modes; in that basis the transmon frequency modulation
delta_omega_b*cos(omega_d*t+phi_d)*b'b acquires an off-diagonal
term that swaps a photon between the two cavity-like modes when
omega_d matches their dressed frequency difference. The swap
rate G_ac=delta_omega_b*abs(eta_ac)/2 of Eq. (2.69) is checked
against the population dynamics of a single photon placed into
the dressed cavity mode a. The simulation runs in the frame
rotating at the bare transmon frequency; the propagator over one
drive period is assembled from piecewise-constant steps and then
applied stroboscopically. Without the modulation, the photon
stays in the dressed mode it was placed into.

Translated from parametric_beam_splitter.m

Calculation time: seconds

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.interpolate import interp1d

import matplotlib.pyplot as plt

from spintropy import (
    add_citation,
    assume,
    basis,
    create,
    hamiltonian,
    kfigure,
    kgrid,
    klegend,
    ktitle,
    kxlabel,
    kylabel,
    num2str,
    operator,
    propagator,
    scale_figure,
    spinach_capture,
    state,
)


@add_citation('Lu2026', 'Superconducting qubit control and coherence engineering')
def parametric_beam_splitter():
    """Parametrically activated beam-splitter interaction between two cavities through a flux-modulated transmon."""

    # Magnet field
    sys = {'magnet': 0}

    # Cavity a, transmon b, and cavity c
    sys['isotopes'] = ['C3', 'T3', 'C3']

    # Mode frequencies as detunings from the transmon frequency
    # DIV: ead1690814a1d4f9e0b99d
    inter = {'modes': {}}
    inter['modes']['carriers'] = [5.5e9, 5.5e9, 5.5e9]
    inter['modes']['frqs'] = [0.5e9, 0, 1.5e9]
    inter['modes']['anharms'] = [None, -200e6, None]

    # Static exchange couplings of the transmon to the cavities
    # DIV: ffcf0332d45a258b402484
    inter['modes']['exchange'] = [[None] * 3 for _ in range(3)]
    inter['modes']['exchange'][0][1] = 50e6
    inter['modes']['exchange'][1][2] = 50e6

    # Formalism and basis
    bas = {'formalism': 'zeeman-hilb', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Static Hamiltonian and transmon number operator, Eqs. (2.62) and (2.63)
    # DIV: 24e46b7f28d819b2811c1c
    H0, _ = hamiltonian(assume(spin_system, 'cavity'))
    Nb = operator(spin_system, 'N', 1)

    # Indices of the bare single-excitation states
    # DIV: 35a4cca036f6b83acef632
    idx = np.zeros(3, dtype=int)
    for k in range(3):
        levels = ['BL1', 'BL1', 'BL1']
        levels[k] = 'BL2'
        idx[k] = np.flatnonzero(state(spin_system, levels, [0, 1, 2]).diagonal() > 0.5).item()

    # Dressed normal modes from the single-excitation block, Eq. (2.65)
    # DIV: a91ffc47fde50626533df3
    frq_dressed, vecs = np.linalg.eigh(H0[np.ix_(idx, idx)].toarray())

    # Label the dressed modes by their dominant bare mode
    # KEEP: 3c781d6628d5397e147325
    dominant = np.argmax(np.abs(vecs), axis=0)
    order = np.argsort(dominant, kind='stable')
    vecs = vecs[:, order]
    frq_dressed = frq_dressed[order]

    # Transmon weights in the dressed modes, Eq. (2.66)
    u_b = vecs[1, :]

    # Modulation amplitude, phase, and drive frequency, Eq. (2.64)
    mod_amp = 2 * np.pi * 100e6
    phi_d = np.pi / 3
    frq_drive = frq_dressed[2] - frq_dressed[0]

    # Beam-splitter rate from Eq. (2.69)
    eta_ac = np.conj(u_b[0]) * u_b[2]
    rate_theory = mod_amp * np.abs(eta_ac) / 2

    # Free evolution propagator over one drive period
    period = 2 * np.pi / frq_drive
    P0 = propagator(spin_system, H0, period)

    # Piecewise-constant driven propagator over one drive period
    nsteps = 50
    dt = period / nsteps
    P1 = sps.eye(H0.shape[0], format='csc')
    for k in range(1, nsteps + 1):
        t_mid = (k - 0.5) * dt
        H = H0 + mod_amp * np.cos(frq_drive * t_mid + phi_d) * Nb
        P1 = propagator(spin_system, H, dt) @ P1

    # Stroboscopic trajectories covering a full swap, free and driven
    # DIV: 92c538881e69081a608ff7
    nper = int(np.ceil(1.1 * np.pi / (rate_theory * period)))
    pops = np.zeros((3, nper + 1, 2))
    props = [P0, P1]
    for m in range(2):
        psi = np.zeros(H0.shape[0], dtype=complex)
        psi[idx] = vecs[:, 0]
        pops[:, 0, m] = np.abs(vecs.conj().T @ psi[idx]) ** 2
        for n in range(nper):
            psi = props[m] @ psi
            pops[:, n + 1, m] = np.abs(vecs.conj().T @ psi[idx]) ** 2

    # Time axis and driven population of dressed mode c
    time_axis = period * np.arange(nper + 1)
    pop_c = pops[2, :, 1]

    # Validate the completeness of the driven photon transfer
    if np.max(pop_c) < 0.9:
        raise RuntimeError('driven photon transfer between the cavities is incomplete.')

    # Interval during which the mode c population exceeds one half
    # DIV: 1ad274ea651b8088def9d1
    n_up = np.flatnonzero(pop_c > 0.5)[0]
    n_dn_offsets = np.flatnonzero(pop_c[n_up:] < 0.5)
    if n_dn_offsets.size == 0:
        raise RuntimeError('mode c population does not return below one half within the simulated window.')
    n_dn = n_up + n_dn_offsets[0]
    t_up = float(interp1d(pop_c[n_up - 1 : n_up + 1], time_axis[n_up - 1 : n_up + 1])(0.5))
    t_dn = float(interp1d(pop_c[n_dn - 1 : n_dn + 1], time_axis[n_dn - 1 : n_dn + 1])(0.5))

    # Population sin(G*t)^2 stays above one half for pi/(2G)
    rate_numer = np.pi / (2 * (t_dn - t_up))
    print('swap rate, numerical:  ' + num2str(rate_numer / (2 * np.pi * 1e3)) + ' kHz')
    print('swap rate, Eq. (2.69): ' + num2str(rate_theory / (2 * np.pi * 1e3)) + ' kHz')

    # Validate the swap rate against Eq. (2.69)
    if abs(rate_numer / rate_theory - 1) > 0.1:
        raise RuntimeError('numerical swap rate deviates from Eq. (2.69).')

    # Validate that the photon stays put without the drive
    if np.min(pops[0, :, 0]) < 0.999:
        raise RuntimeError('photon leaves the dressed cavity mode without the drive.')

    # Validate confinement to the single-excitation manifold
    if np.max(np.abs(np.sum(pops, axis=0) - 1)) > 1e-6:
        raise RuntimeError('dressed single-excitation populations are not conserved.')

    # Plot dressed mode populations with and without the drive
    kfigure()
    scale_figure(np.array([2.0, 0.75]))
    plt.subplot(1, 2, 1)
    plt.plot(1e6 * time_axis, pops[:, :, 0].T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    plt.ylim([0, 1])
    kgrid()
    kxlabel(r'time, $\mu$s')
    kylabel('dressed mode population')
    ktitle('no modulation')
    klegend(['mode a', 'mode b', 'mode c'], loc='best')
    plt.subplot(1, 2, 2)
    plt.plot(1e6 * time_axis, pops[:, :, 1].T, linewidth=1.5)
    plt.gca().set_xmargin(0.0)
    plt.gca().set_ymargin(0.0)
    plt.ylim([0, 1])
    kgrid()
    kxlabel(r'time, $\mu$s')
    kylabel('dressed mode population')
    ktitle(r'parametric modulation at $\tilde{\omega}_c-\tilde{\omega}_a$')
    klegend(['mode a', 'mode b', 'mode c'], loc='best')

    plt.show()

    spinach_capture(time_axis=time_axis, pops=pops, rate_numer=rate_numer, rate_theory=rate_theory)


if __name__ == '__main__':
    parametric_beam_splitter()
