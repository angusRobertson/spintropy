"""
Effective basis of the (CH6N3)2MnCl4 trimer case studies, built as in
Section 3.2 of https://arxiv.org/abs/2609.16352: the common eigenstates
of the isotropic exchange Hamiltonian and the total S_z, obtained by
diagonalising the exchange Hamiltonian with a perturbative 1 mT Zeeman
term, are selected either as the lowest state of every total S_z pro-
jection (16 states, Table 1 of the paper) or as every state within
25 cm^-1 of the ground state (26 states, Table 2 of the paper). Syntax:

               P, msz = mn3_trimer_basis(spin_system, nstates)

Parameters:

    spin_system - Spinach spin system of the trimer, three E6 spins
                  in zeeman-hilb formalism

    nstates     - 16 or 26, the basis set of the paper to return

Outputs:

    P           - matrix with the basis states in columns, 216 x nstates

    msz         - column of total S_z projections of the basis states

Translated from mn3_trimer_basis.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, assume, hamiltonian, hz2icm, marange, operator


@add_citation('Liu2026', 'Quantum master equation magnetization simulation')
def mn3_trimer_basis(
    spin_system: dict, nstates: int | float | complex | np.number | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Effective basis of the (CH6N3)2MnCl4 trimer case studies."""

    # Check consistency
    _grumble(spin_system, nstates)

    # Isotropic exchange Hamiltonian and
    # the Zeeman operator per Tesla
    I, _ = hamiltonian(assume(spin_system, 'labframe'))
    Z, _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))
    H_exch = I - Z

    # Common eigenstates of the exchange Hamiltonian
    # and the total S_z from a 1 mT Zeeman term
    H = H_exch + 1e-3 * Z
    H = H.toarray() if sps.issparse(H) else np.asarray(H)
    # DIV: 86c1a62bbe5815e4c95c7c
    E, V = np.linalg.eigh((H + H.conj().T) / 2)
    Sz = operator(spin_system, 'Lz', 'E6')
    Sz = Sz.toarray() if sps.issparse(Sz) else np.asarray(Sz)
    # DIV: a1a2bd094d472bb7b4e197
    msz = np.round(2 * np.real(np.diag(V.conj().T @ Sz @ V))) / 2

    # Energies relative to the ground state, cm^-1
    E = hz2icm((E - np.min(E)) / (2 * np.pi))

    # Lowest state of every projection, or every
    # state within 25 cm^-1 of the ground state
    if nstates == 16:
        sel = np.zeros(16, dtype=int)
        proj = marange(-7.5, 1, 7.5)
        for n in range(16):
            idx = np.flatnonzero(msz == proj[n])
            k = np.argmin(E[idx])
            sel[n] = idx[k]
    else:
        sel = np.flatnonzero(E < 25)
    P = V[:, sel]
    msz = msz[sel]

    return P, msz


def _grumble(spin_system: dict, nstates: int | float | complex | np.number | np.ndarray) -> None:
    """Input validation for mn3_trimer_basis."""

    # The basis must be the full Zeeman Hilbert space
    if spin_system['bas']['formalism'] != 'zeeman-hilb':
        raise ValueError('this function is only available in zeeman-hilb formalism.')

    # The system must be the three manganese ions
    if list(spin_system['comp']['isotopes']) != ['E6', 'E6', 'E6']:
        raise ValueError('spin_system must contain three E6 spins.')

    # The basis set must be one of the two in the paper
    # DIV: 4fb7cef7033b5f8d8d870b
    if (
        (not isinstance(nstates, (int, float, complex, np.number, np.ndarray)))
        or (not np.issubdtype(np.asarray(nstates).dtype, np.number))
        or (np.size(nstates) != 1)
        or (np.asarray(nstates).item() not in (16, 26))
    ):
        raise ValueError('nstates must be 16 or 26.')
