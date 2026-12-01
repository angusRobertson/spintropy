"""
All possible states of a spin-1 pair, classified by the
total spin into singlet, triplet, and quintet.

Syntax:

    S, T, Q, Tc, Qc = deut_pair(spin_system, spin_a, spin_b, options,
                                n_outputs)

Arguments:

    spin_a  - the number of the first spin (0-based index)

    spin_b  - the number of the second spin (0-based index)

    options - a dict with the following field:
              'dephasing' - set to 1 to eliminate the states that are
                            not stationary under the Zeeman Hamilton-
                            ian of two inequivalent spins, i.e. to
                            keep only zero-projection products; the
                            default is to keep everything

    n_outputs - how far up the ladder of outputs to go, a member of
              DeutPairOutputs. The default, QUINTET_POPULATIONS, fills
              S, T and Q and leaves Tc and Qc as None; QUINTET_COHER-
              ENCES fills all five. Each level switches on the match-
              ing accumulation block, and a block that is switched
              off is not evaluated.

Outputs:

    S       - singlet state density matrix (Hilbert space)
              or state vector (Liouville space)

    T       - triplet state density matrices (Hilbert space)
              or state vectors (Liouville space), ordered in
              a list as [T+, T0, T-], or None when n_outputs
              is below TRIPLET_POPULATIONS

    Q       - quintet state density matrices (Hilbert space)
              or state vectors (Liouville space), ordered in
              a list as [Q++, Q+, Q0, Q-, Q--], or None when
              n_outputs is below QUINTET_POPULATIONS

    Tc      - coherences between triplet states:
              [T0 -> T-, T+ -> T0, T- -> T0, T0 -> T+],
              or None when n_outputs is below TRIPLET_COHERENCES

    Qc      - coherences between quintet states:
              [Q- -> Q--, Q0 -> Q-, Q+ -> Q0, Q++ -> Q+,
               Q-- -> Q-, Q- -> Q0, Q0 -> Q+, Q+ -> Q++],
              or None when n_outputs is below QUINTET_COHERENCES

WARNING: the states above are NOT irreducible spherical tensors -
         Bargon just kroneckered up some Zeeman states and gave
         them what looked to him like appropriate labels.

Translated from deut_pair.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    anakin.aden@mpinat.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=deut_pair.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, irr_sph_ten, lin2lm, num2str
from spintropy.kernel.states.deut_pair_levels import DeutPairOutputs


@add_citation('Natterer1998', 'Orthodeuterium induced polarization')
def deut_pair(
    spin_system: dict,
    spin_a: int,
    spin_b: int,
    options: dict | None = None,
    n_outputs: DeutPairOutputs = DeutPairOutputs.QUINTET_POPULATIONS,
) -> tuple[np.ndarray | sps.spmatrix, list | None, list | None, list | None, list | None]:
    """Returns all possible states of a spin-1 pair, classified
    by total spin into singlet, triplet, and quintet.

    Parameters
    ----------
    spin_system : dict
        The output of create(), with basis() already applied.

    spin_a, spin_b : int
        Zero-based indices of the two spin-1 particles.

    options : dict, optional
        Carries 'dephasing': 1 keeps only the zero-projection products,
        i.e. the states stationary under the Zeeman Hamiltonian of two
        inequivalent spins; 0 keeps everything. Defaults to
        {'dephasing': 0}.

    n_outputs : DeutPairOutputs, optional
        How far up the ladder of outputs to go. Defaults to
        QUINTET_POPULATIONS, which is what seven of the nine call sites
        in the tree ask for; the other two pass QUINTET_COHERENCES. A
        value outside the five levels is refused.

    Returns
    -------
    S : numpy.ndarray or scipy.sparse matrix
        The singlet state, always computed.

    T : list or None
        The three triplet populations, or None below
        TRIPLET_POPULATIONS.

    Q : list or None
        The five quintet populations, or None below
        QUINTET_POPULATIONS.

    Tc : list or None
        The four triplet coherences, or None below TRIPLET_COHERENCES.

    Qc : list or None
        The eight quintet coherences, or None below QUINTET_COHERENCES.
    """

    # Set defaults
    if options is None:
        options = {'dephasing': 0}

    # Check consistency
    _grumble(spin_system, spin_a, spin_b, options, n_outputs)

    # Build component vectors in Hilbert space as per Eq 1
    # in https://doi.org/10.1016/S0009-2614(98)00784-2
    alp = np.array([1.0, 0.0, 0.0])
    bet = np.array([0.0, 1.0, 0.0])
    gam = np.array([0.0, 0.0, 1.0])
    S0 = (1.0 / np.sqrt(3)) * (np.kron(alp, gam) - np.kron(bet, bet) + np.kron(gam, alp))
    Tp = (1.0 / np.sqrt(2)) * (np.kron(alp, bet) - np.kron(bet, alp))
    T0 = (1.0 / np.sqrt(2)) * (np.kron(alp, gam) - np.kron(gam, alp))
    Tm = (1.0 / np.sqrt(2)) * (np.kron(bet, gam) - np.kron(gam, bet))
    Qpp = np.kron(alp, alp)
    Qp = (1.0 / np.sqrt(2)) * (np.kron(alp, bet) + np.kron(bet, alp))
    Q0 = (1.0 / np.sqrt(6)) * (np.kron(alp, gam) + 2 * np.kron(bet, bet) + np.kron(gam, alp))
    Qm = (1.0 / np.sqrt(2)) * (np.kron(bet, gam) + np.kron(gam, bet))
    Qmm = np.kron(gam, gam)

    # Obtain spherical tensor expansions
    S_out = 0
    T_out = [0, 0, 0]
    Q_out = [0, 0, 0, 0, 0]
    Tc_out = [0, 0, 0, 0]
    Qc_out = [0, 0, 0, 0, 0, 0, 0, 0]

    # Get IST for spin-1 (multiplicity 3)
    IST = irr_sph_ten(3)
    n_ist = len(IST)

    for n in range(n_ist):
        for k in range(n_ist):
            # Get spherical tensor indices
            L1, M1 = lin2lm(n)
            L2, M2 = lin2lm(k)

            # Skip non-stationary states on user request
            if (M1 != 0 or M2 != 0) and options['dephasing'] == 1:
                continue

            # Build Spinach state descriptor
            descr_a = 'T' + num2str(int(L1)) + ',' + num2str(int(M1))
            descr_b = 'T' + num2str(int(L2)) + ',' + num2str(int(M2))

            # Get the Spinach state
            rho = state(spin_system, [descr_a, descr_b], [spin_a, spin_b])

            # Get and normalise the two-spin state
            ist_n = IST[n].toarray() if sps.issparse(IST[n]) else np.asarray(IST[n])
            ist_k = IST[k].toarray() if sps.issparse(IST[k]) else np.asarray(IST[k])
            tss = np.kron(ist_n, ist_k)
            tss = tss / np.linalg.norm(tss, 'fro')

            # Normalise the Spinach state
            formalism = spin_system['bas']['formalism']

            if formalism == 'zeeman-hilb':
                # Hilbert space
                if sps.issparse(rho):
                    rho = rho / sps.linalg.norm(rho, 'fro')
                else:
                    rho = rho / np.linalg.norm(rho, 'fro')

            elif formalism in ('zeeman-liouv', 'sphten-liouv'):
                # Liouville space
                if sps.issparse(rho):
                    rho_dense = np.asarray(rho.toarray()).flatten()
                else:
                    rho_dense = np.asarray(rho).flatten()
                rho = rho / np.linalg.norm(rho_dense, 2)

            else:
                # Complain and bomb out
                raise ValueError('unsupported formalism.')

            # Conjugate transpose of the two-spin state, shared by every projection below
            # DIV: a6a5c2b0b66659a4d1490b
            tss_H = tss.conj().T

            # Singlet state population
            S_out = S_out + np.dot(S0.conj(), tss_H @ S0) * rho

            # Triplet state populations
            # DIV: 7ee60555262a2915c889fd
            if n_outputs >= DeutPairOutputs.TRIPLET_POPULATIONS:
                T_out[0] = T_out[0] + np.dot(Tp.conj(), tss_H @ Tp) * rho
                T_out[1] = T_out[1] + np.dot(T0.conj(), tss_H @ T0) * rho
                T_out[2] = T_out[2] + np.dot(Tm.conj(), tss_H @ Tm) * rho

            # Quintet state populations
            if n_outputs >= DeutPairOutputs.QUINTET_POPULATIONS:
                Q_out[0] = Q_out[0] + np.dot(Qpp.conj(), tss_H @ Qpp) * rho
                Q_out[1] = Q_out[1] + np.dot(Qp.conj(), tss_H @ Qp) * rho
                Q_out[2] = Q_out[2] + np.dot(Q0.conj(), tss_H @ Q0) * rho
                Q_out[3] = Q_out[3] + np.dot(Qm.conj(), tss_H @ Qm) * rho
                Q_out[4] = Q_out[4] + np.dot(Qmm.conj(), tss_H @ Qmm) * rho

            # Triplet state coherences
            if n_outputs >= DeutPairOutputs.TRIPLET_COHERENCES:
                Tc_out[0] = Tc_out[0] + np.dot(T0.conj(), tss_H @ Tm) * rho
                Tc_out[1] = Tc_out[1] + np.dot(Tp.conj(), tss_H @ T0) * rho
                Tc_out[2] = Tc_out[2] + np.dot(Tm.conj(), tss_H @ T0) * rho
                Tc_out[3] = Tc_out[3] + np.dot(T0.conj(), tss_H @ Tp) * rho

            # Quintet state coherences
            if n_outputs >= DeutPairOutputs.QUINTET_COHERENCES:
                Qc_out[0] = Qc_out[0] + np.dot(Qm.conj(), tss_H @ Qmm) * rho
                Qc_out[1] = Qc_out[1] + np.dot(Q0.conj(), tss_H @ Qm) * rho
                Qc_out[2] = Qc_out[2] + np.dot(Qp.conj(), tss_H @ Q0) * rho
                Qc_out[3] = Qc_out[3] + np.dot(Qpp.conj(), tss_H @ Qp) * rho
                Qc_out[4] = Qc_out[4] + np.dot(Qmm.conj(), tss_H @ Qm) * rho
                Qc_out[5] = Qc_out[5] + np.dot(Qm.conj(), tss_H @ Q0) * rho
                Qc_out[6] = Qc_out[6] + np.dot(Q0.conj(), tss_H @ Qp) * rho
                Qc_out[7] = Qc_out[7] + np.dot(Qp.conj(), tss_H @ Qpp) * rho

    # DIV: a1ded87074698b0ca7f494
    return (
        S_out,
        T_out if n_outputs >= DeutPairOutputs.TRIPLET_POPULATIONS else None,
        Q_out if n_outputs >= DeutPairOutputs.QUINTET_POPULATIONS else None,
        Tc_out if n_outputs >= DeutPairOutputs.TRIPLET_COHERENCES else None,
        Qc_out if n_outputs >= DeutPairOutputs.QUINTET_COHERENCES else None,
    )


def _grumble(
    spin_system: dict,
    spin_a: int,
    spin_b: int,
    options: dict,
    n_outputs: DeutPairOutputs,
) -> None:
    """Input validation for deut_pair."""
    if (
        not isinstance(spin_a, (int, np.integer))
        or not isinstance(spin_b, (int, np.integer))
        or spin_a < 0
        or spin_b < 0
        or spin_a == spin_b
    ):
        raise ValueError('spin indices must be different non-negative integers.')
    if spin_a >= spin_system['comp']['nspins'] or spin_b >= spin_system['comp']['nspins']:
        raise ValueError('spin index exceeds the number of spins.')
    if spin_system['comp']['mults'][spin_a] != 3 or spin_system['comp']['mults'][spin_b] != 3:
        raise ValueError('both particles must have spin 1.')
    if 'dephasing' not in options:
        raise ValueError("options['dephasing'] must be set.")
    if not isinstance(options['dephasing'], (int, float)) or options['dephasing'] not in (0, 1):
        raise ValueError("options['dephasing'] must be 1 or 0.")

    # DIV: e86114bdbd425cae91bd41
    if n_outputs not in tuple(DeutPairOutputs):
        raise ValueError(
            'n_outputs must be a DeutPairOutputs level: SINGLET_POPULATION (1), '
            'TRIPLET_POPULATIONS (2), QUINTET_POPULATIONS (3), '
            'TRIPLET_COHERENCES (4) or QUINTET_COHERENCES (5).'
        )


# My suggestion was quite simple: put that needed code number in a
# little capsule, and then implant that capsule right next to the
# heart of a volunteer. The volunteer would carry with him a big,
# heavy butcher knife as he accompanies the President. If ever the
# President wanted to fire nuclear weapons, the only way he could
# do so would be for him first, with his own hands, to kill one hu-
# man being. The President says, "George, I'm sorry but tens of mil-
# lions must die." He has to look at someone and realize what death
# is - what an innocent death is. Blood on the White House carpet.
# Its reality brought home.
#
# When I suggested this to friends in the Pentagon they said, "My
# God, that's terrible. Having to kill someone would distort the
# President's judgment. He might never push the button."
#
# Roger Fisher
