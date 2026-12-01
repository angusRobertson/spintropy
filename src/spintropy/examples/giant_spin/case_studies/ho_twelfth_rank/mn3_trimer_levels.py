"""
Zeeman energy level diagram of the (CH6N3)2MnCl4 molecular crystal, a
linear trimer of three S=5/2 manganese ions with isotropic exchange
between neighbours and an axial plus rhombic zero-field splitting on
every ion, from zero to 10 Tesla in the full 216-state Hilbert space.
The lowest levels are the ones that the 16-state and 26-state effec-
tive bases of the paper are built to reproduce. Reproduces Fig 5 of

                 https://arxiv.org/abs/2609.16352

with the axis limits, colours, and the slight vertical offsets that
the paper applies to show the overlapping lines; the 16-state and
26-state effective bases of the paper (common eigenstates of the
isotropic exchange and the total S_z) come from mn3_trimer_basis.py.

Translated from mn3_trimer_levels.m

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
    assume,
    basis,
    create,
    hamiltonian,
    hz2icm,
    icm2hz,
    kfigure,
    kgrid,
    klegend,
    kxlabel,
    kylabel,
    marange,
    orientation,
    spinach_capture,
    zfs2mat,
)
from spintropy.examples.giant_spin.case_studies.ho_twelfth_rank.mn3_trimer_basis import mn3_trimer_basis


@add_citation('Liu2026', 'Quantum master equation magnetization simulation')
def mn3_trimer_levels():
    """Zeeman energy level diagram of the (CH6N3)2MnCl4 trimer."""

    # Magnet must be 1 Tesla, the field is set below
    sys = {}
    sys['magnet'] = 1.0

    # Parallel pool size
    sys['parallel'] = ['processes', 4]

    # Three S=5/2 spins with g=2
    sys['isotopes'] = ['E6', 'E6', 'E6']
    inter = {}
    inter['zeeman'] = {'scalar': [2.0, 2.0, 2.0]}

    # Isotropic exchange, J=-2.42 cm^-1 in
    # the H=-2*J*S1*S2 convention of the paper
    inter['coupling'] = {'matrix': [[None] * 3 for _ in range(3)]}
    inter['coupling']['matrix'][0][1] = -2 * icm2hz(-2.42) * np.eye(3)
    inter['coupling']['matrix'][1][2] = -2 * icm2hz(-2.42) * np.eye(3)

    # Zero-field splitting, D=0.167 cm^-1
    # and E=0.040 cm^-1 on every ion
    for n in range(3):
        inter['coupling']['matrix'][n][n] = zfs2mat(icm2hz(0.167), icm2hz(0.040), 0, 0, 0)

    # Formalism and basis set
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Field-free Hamiltonian and the Zeeman operator per Tesla
    I, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
    Z, _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))
    H0 = I + orientation(Q, [0, 0, 0])
    H0 = H0 - Z

    # Full space and the two effective bases of the paper
    bases = [
        sps.eye(216, dtype=complex),
        mn3_trimer_basis(spin_system, 16)[0],
        mn3_trimer_basis(spin_system, 26)[0],
    ]

    # Energy levels on a field grid, cm^-1, in each basis
    fields = np.linspace(0, 10, 201)
    levels = [None] * 3
    for b in range(3):
        levels[b] = np.zeros((bases[b].shape[1], fields.size))
        for k in range(fields.size):
            H = bases[b].conj().T @ (H0 + fields[k] * Z) @ bases[b]
            H = H.toarray() if sps.issparse(H) else np.asarray(H)
            # DIV: d6ca32f9c062fd3ec2e255
            levels[b][:, k] = hz2icm(np.sort(np.linalg.eigvalsh((H + H.conj().T) / 2)) / (2 * np.pi))

    # Levels relative to the field-free ground state, offset
    # by 0.15 cm^-1 per basis to show the overlapping lines
    kfigure()
    handles = [None] * 3
    colours = [[0.8, 0.8, 0.8], [0, 0, 0], [1, 0, 0]]
    for b in range(3):
        # DIV: 8274bcd8062261e1054462
        h = plt.plot(fields, (levels[b] - levels[0][0, 0] + 0.15 * b).T, '-', color=colours[b])
        handles[b] = h[0]
    kgrid()
    plt.xlim([0, 10])
    plt.xticks(marange(0, 2, 10))
    plt.ylim([-10, 10])
    plt.yticks(marange(-10, 5, 10))
    kxlabel('$B$ (T)')
    kylabel('$E$ (cm$^{-1}$)')
    klegend(handles, ['All states', '16 states', '26 states'], loc='lower left')
    plt.show()

    spinach_capture(fields=fields, levels_1=levels[0], levels_2=levels[1], levels_3=levels[2])


if __name__ == '__main__':
    mn3_trimer_levels()
