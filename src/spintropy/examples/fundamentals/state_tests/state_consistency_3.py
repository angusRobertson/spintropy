"""
Deuterium pair singlet, triplet, and quintet state
internal consistency test.

Translated from state_consistency_3.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from spintropy import add_citation, basis, create, deut_pair, spinach_capture, state


@add_citation('Natterer1998', 'Orthodeuterium induced polarization')
def state_consistency_3():
    """Deuterium pair singlet-triplet-quintet state consistency test."""

    # A pair of deuteria
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['2H', '2H']

    inter = {}
    inter['zeeman'] = {'scalar': [0, 0]}

    # Hilbert space
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Ortho-deuterium states from Spinach
    S, T, Q, _, _ = deut_pair(spin_system, 0, 1)

    # Component vectors in Hilbert space as per Eq 1
    # in https://doi.org/10.1016/S0009-2614(98)00784-2
    alp = np.array([1, 0, 0])
    bet = np.array([0, 1, 0])
    gam = np.array([0, 0, 1])
    S0 = (1 / np.sqrt(3)) * (np.kron(alp, gam) - np.kron(bet, bet) + np.kron(gam, alp))
    Tp = (1 / np.sqrt(2)) * (np.kron(alp, bet) - np.kron(bet, alp))
    T0 = (1 / np.sqrt(2)) * (np.kron(alp, gam) - np.kron(gam, alp))
    Tm = (1 / np.sqrt(2)) * (np.kron(bet, gam) - np.kron(gam, bet))
    Qpp = np.kron(alp, alp)
    Qp = (1 / np.sqrt(2)) * (np.kron(alp, bet) + np.kron(bet, alp))
    Q0 = (1 / np.sqrt(6)) * (np.kron(alp, gam) + 2 * np.kron(bet, bet) + np.kron(gam, alp))
    Qm = (1 / np.sqrt(2)) * (np.kron(bet, gam) + np.kron(gam, bet))
    Qmm = np.kron(gam, gam)

    # Convert Spinach states to dense arrays for comparison
    S_d = S.toarray() if sparse.issparse(S) else np.asarray(S)
    T_d = [t.toarray() if sparse.issparse(t) else np.asarray(t) for t in T]
    Q_d = [q.toarray() if sparse.issparse(q) else np.asarray(q) for q in Q]

    # Test singlet state
    if np.linalg.norm(S_d - np.outer(S0, S0.conj()), 1) > 1e-6:
        raise RuntimeError('State construction test FAILED.')

    # Test triplet states
    if (
        np.linalg.norm(T_d[0] - np.outer(Tp, Tp.conj()), 1) > 1e-6
        or np.linalg.norm(T_d[1] - np.outer(T0, T0.conj()), 1) > 1e-6
        or np.linalg.norm(T_d[2] - np.outer(Tm, Tm.conj()), 1) > 1e-6
    ):
        raise RuntimeError('State construction test FAILED.')

    # Test quintet states
    if (
        np.linalg.norm(Q_d[0] - np.outer(Qpp, Qpp.conj()), 1) > 1e-6
        or np.linalg.norm(Q_d[1] - np.outer(Qp, Qp.conj()), 1) > 1e-6
        or np.linalg.norm(Q_d[2] - np.outer(Q0, Q0.conj()), 1) > 1e-6
        or np.linalg.norm(Q_d[3] - np.outer(Qm, Qm.conj()), 1) > 1e-6
        or np.linalg.norm(Q_d[4] - np.outer(Qmm, Qmm.conj()), 1) > 1e-6
    ):
        raise RuntimeError('State construction test FAILED.')

    # Move to Liouville space
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Ortho-deuterium states from Spinach
    S, T, Q, _, _ = deut_pair(spin_system, 0, 1)

    # Unit state from Spinach
    U = state(spin_system, ['E', 'E'], [0, 1])

    # Summation into the unit state test
    total = S + T[0] + T[1] + T[2] + Q[0] + Q[1] + Q[2] + Q[3] + Q[4]
    diff = total - U
    nrm = np.linalg.norm(diff.toarray() if sparse.issparse(diff) else diff, 1)
    if nrm > 1e-6:
        raise RuntimeError('State construction test FAILED.')

    # Report success
    print('State construction test PASSED.')

    spinach_capture(S=S, T_1=T[0], T_2=T[1], T_3=T[2], Q_1=Q[0], Q_2=Q[1], Q_3=Q[2], Q_4=Q[3], Q_5=Q[4], U=U)


if __name__ == '__main__':
    state_consistency_3()
