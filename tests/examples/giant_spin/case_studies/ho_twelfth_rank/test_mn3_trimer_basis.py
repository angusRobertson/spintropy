"""Contract tests for examples/giant_spin/case_studies/ho_twelfth_rank/mn3_trimer_basis.py.

`mn3_trimer_basis` is not an example: it builds the 16-state and 26-state
effective bases that `mn3_trimer_levels` compares against the full 216-state
space and that `mn3_trimer_magn` runs its pulsed-field dynamics in. It keeps
common eigenstates of the isotropic exchange Hamiltonian and the total S_z,
found by diagonalising the exchange with a 1 mT Zeeman term. The 16-state
basis keeps the lowest state of every total S_z projection, and the 26-state
basis keeps every state within 25 cm^-1 of the ground state.

The spin system is built exactly as `mn3_trimer_levels` builds it: three
S=5/2 ions, g=2, J=-2.42 cm^-1 between neighbours in the paper's H=-2J*S1*S2
convention, and D=0.167, E=0.040 cm^-1 on every ion.

The main oracle is a closed form, not `mn3_trimer_basis` itself. The exchange
Hamiltonian of a linear trimer with equal neighbour couplings and no 1-3
coupling is

    H = -2J*(S1*S2 + S2*S3) = -J*(S^2 - S2^2 - S13^2),   S13 = S1 + S3

so its energies relative to the (S13=5, S=5/2) ground multiplet are
2.42*[S(S+1) - S13(S13+1) + 21.25] cm^-1. The two bases then follow from the
level scheme alone:

- **16 states.** For |M| <= 5/2 the lowest state is in the ground multiplet,
  at 0. For |M| >= 7/2 it is (S13=5, S=|M|), at 16.94, 38.72, 65.34, 96.8 and
  133.1 cm^-1.
- **26 states.** The states within 25 cm^-1 are (5, 5/2) at 0 (6 states),
  (4, 3/2) at 12.1 (4), (5, 7/2) at 16.94 (8), and the two multiplets at
  24.2: (4, 5/2) (6) and (3, 1/2) (2). That makes 6+4+8+6+2 = 26, the count
  the `.m` header quotes from Table 2 of the paper. The next level is
  (3, 3/2) at 31.46 cm^-1.

On that system no level lies between 24.2 and 31.46 cm^-1, so every cut in
that window, and "the 26 lowest states", select the same 26 columns. A
second trimer with J = -2.8 cm^-1 separates them. Its levels scale with |J|,
to (5,5/2) x6 at 0, (4,3/2) x4 at 14.0 and (5,7/2) x8 at 19.6, followed by
(4,5/2) and (3,1/2) at 28.0. So `nstates=26` must return **18** columns there.
The `.m`'s "26" names a basis set of the paper, and the rule is the 25 cm^-1
cut. Without this case, `sel = np.arange(26)` and
`sel = np.flatnonzero(E < 30)` would both pass.

The (4, 5/2) and (3, 1/2) multiplets are exactly degenerate, and at a common
M the 1 mT Zeeman term cannot split them. So in the M = +-1/2 sectors the
eigenvectors are an arbitrary rotation of the pair, and phases are arbitrary
everywhere. These tests therefore assert only what is invariant under both:
energies, projections, the subspace the columns span, and orthonormality.

A second, independent check of the 16-state selection block-diagonalises the
Hamiltonian by total S_z in the Zeeman product basis, where S_z is diagonal.
It needs no eigenvector of the full matrix. `_grumble` is checked against all
three of its messages, and the checks are made before any Spinach work.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import assume, basis, create, hamiltonian, hz2icm, icm2hz, operator, zfs2mat
from spintropy.examples.giant_spin.case_studies.ho_twelfth_rank import mn3_trimer_basis as module
from spintropy.examples.giant_spin.case_studies.ho_twelfth_rank.mn3_trimer_basis import mn3_trimer_basis


def densify(matrix):
    """Whatever `operator`/`hamiltonian` handed back, as a dense array."""
    return np.asarray(matrix.toarray() if hasattr(matrix, 'toarray') else matrix)


def exchange_energy(s13, s, j_abs=2.42):
    """Closed-form exchange energy of the (S13, S) multiplet above the ground multiplet, cm^-1.

    For antiferromagnetic J = -j_abs in the H = -2J*(S1*S2 + S2*S3) convention.
    """
    return j_abs * (s * (s + 1) - s13 * (s13 + 1) + 21.25)


def trimer_spin_system(isotopes=('E6', 'E6', 'E6'), exchange_icm=-2.42):
    """The spin system of mn3_trimer_levels, statement for statement; J is a parameter for the second trimer."""
    nspins = len(isotopes)
    sys: dict = {}
    sys['magnet'] = 1.0
    sys['parallel'] = ['processes', 4]
    sys['isotopes'] = list(isotopes)
    inter: dict = {}
    inter['zeeman'] = {'scalar': [2.0] * nspins}
    inter['coupling'] = {'matrix': [[None] * nspins for _ in range(nspins)]}
    for n in range(nspins - 1):
        inter['coupling']['matrix'][n][n + 1] = -2 * icm2hz(exchange_icm) * np.eye(3)
    for n in range(nspins):
        inter['coupling']['matrix'][n][n] = zfs2mat(icm2hz(0.167), icm2hz(0.040), 0, 0, 0)
    bas: dict = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = create(sys, inter)
    return basis(spin_system, bas)


@pytest.fixture(scope='module')
def trimer():
    """The spin system, the Hamiltonian the basis is built from, and both bases."""
    spin_system = trimer_spin_system()
    I, _ = hamiltonian(assume(spin_system, 'labframe'))
    Z, _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))
    H_exch = densify(I) - densify(Z)
    H = H_exch + 1e-3 * densify(Z)
    Sz = densify(operator(spin_system, 'Lz', 'E6'))
    P16, msz16 = mn3_trimer_basis(spin_system, 16)
    P26, msz26 = mn3_trimer_basis(spin_system, 26)
    return {
        'spin_system': spin_system,
        'H_exch': H_exch,
        'H': H,
        'Sz': Sz,
        16: (P16, msz16),
        26: (P26, msz26),
    }


def relative_icm(values, ground):
    """Energies in rad/s as cm^-1 above a ground energy in rad/s."""
    return hz2icm((np.asarray(values) - ground) / (2 * np.pi))


class TestGrumble:
    def test_other_formalisms_are_refused(self, trimer):
        spin_system = dict(trimer['spin_system'])
        spin_system['bas'] = dict(spin_system['bas'], formalism='sphten-liouv')
        with pytest.raises(ValueError, match=r'^this function is only available in zeeman-hilb formalism\.$'):
            mn3_trimer_basis(spin_system, 16)

    def test_a_two_spin_system_is_refused(self):
        dimer = trimer_spin_system(isotopes=('E6', 'E6'))
        with pytest.raises(ValueError, match=r'^spin_system must contain three E6 spins\.$'):
            mn3_trimer_basis(dimer, 16)

    def test_a_trimer_of_other_spins_is_refused(self, trimer):
        spin_system = dict(trimer['spin_system'])
        spin_system['comp'] = dict(spin_system['comp'], isotopes=['E6', 'E6', 'E5'])
        with pytest.raises(ValueError, match=r'^spin_system must contain three E6 spins\.$'):
            mn3_trimer_basis(spin_system, 16)

    def test_the_formalism_is_checked_before_the_isotopes(self, trimer):
        spin_system = dict(trimer['spin_system'])
        spin_system['bas'] = dict(spin_system['bas'], formalism='zeeman-liouv')
        spin_system['comp'] = dict(spin_system['comp'], isotopes=['E'])
        with pytest.raises(ValueError, match='zeeman-hilb formalism'):
            mn3_trimer_basis(spin_system, 16)

    @pytest.mark.parametrize(
        'nstates',
        [
            15,
            17,
            25,
            27,
            0,
            -16,
            16.5,
            np.nan,
            16 + 1j,
            '16',
            True,
            np.True_,
            None,
            [16],
            (16,),
            np.array([16, 26]),
            np.array([True]),
            np.array(16, dtype=object),
        ],
        ids=repr,
    )
    def test_anything_but_sixteen_or_twenty_six_is_refused(self, trimer, nstates):
        with pytest.raises(ValueError, match=r'^nstates must be 16 or 26\.$'):
            mn3_trimer_basis(trimer['spin_system'], nstates)

    @pytest.mark.parametrize(
        'nstates',
        [16, 26, 16.0, 26.0, np.int64(16), np.float64(26), 16 + 0j, np.array(16), np.array([26])],
        ids=repr,
    )
    def test_the_two_basis_sizes_pass_as_any_numeric_scalar(self, trimer, nstates):
        """MATLAB's isnumeric/isscalar/ismember: any one-element numeric value equal to 16 or 26."""
        module._grumble(trimer['spin_system'], nstates)

    def test_the_caller_spin_system_is_not_modified(self, trimer):
        spin_system = trimer['spin_system']
        assumptions_before = spin_system['inter'].get('assumptions')
        mn3_trimer_basis(spin_system, 16)
        assert spin_system['inter'].get('assumptions') == assumptions_before


class TestShapes:
    @pytest.mark.parametrize('nstates', [16, 26])
    def test_two_outputs_of_the_documented_shape(self, trimer, nstates):
        P, msz = trimer[nstates]
        assert P.shape == (216, nstates)
        assert msz.shape == (nstates,)

    @pytest.mark.parametrize('nstates', [16, 26])
    def test_columns_are_orthonormal(self, trimer, nstates):
        P, _ = trimer[nstates]
        np.testing.assert_allclose(P.conj().T @ P, np.eye(nstates), rtol=0, atol=1e-12)

    @pytest.mark.parametrize('nstates', [16, 26])
    def test_columns_are_eigenvectors_of_the_exchange_plus_1_mT_hamiltonian(self, trimer, nstates):
        P, _ = trimer[nstates]
        H = trimer['H']
        energies = np.real(np.diag(P.conj().T @ H @ P))
        residual = H @ P - P * energies
        assert np.max(np.abs(residual)) < 1e-9 * np.max(np.abs(H))

    @pytest.mark.parametrize('nstates', [16, 26])
    def test_projections_are_exact_half_integers_that_match_the_columns(self, trimer, nstates):
        P, msz = trimer[nstates]
        np.testing.assert_array_equal(2 * msz, np.round(2 * msz))
        np.testing.assert_allclose(np.real(np.diag(P.conj().T @ trimer['Sz'] @ P)), msz, rtol=0, atol=1e-10)


class TestTheSixteenStateBasis:
    def test_one_state_per_projection_from_minus_to_plus_seven_and_a_half(self, trimer):
        _, msz = trimer[16]
        np.testing.assert_array_equal(msz, np.arange(-7.5, 7.5 + 1, 1.0))

    def test_exchange_energies_match_the_closed_form(self, trimer):
        P, msz = trimer[16]
        ground = np.min(np.linalg.eigvalsh(trimer['H_exch']))
        got = relative_icm(np.real(np.diag(P.conj().T @ trimer['H_exch'] @ P)), ground)
        expected = np.array([exchange_energy(5, max(2.5, abs(m))) for m in msz])
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-9)

    def test_each_column_is_the_lowest_state_of_its_projection_sector(self, trimer):
        """Block-diagonalise by S_z in the product basis, no full eigensolve."""
        P, msz = trimer[16]
        H = trimer['H']
        sz_diag = np.real(np.diag(trimer['Sz']))
        assert np.max(np.abs(trimer['Sz'] - np.diag(sz_diag))) == 0.0
        # operator() leaves ~1e-15 noise on the product-basis projections, which is
        # why the .m rounds them; the sector labels are rounded the same way here
        sz_diag = np.round(2 * sz_diag) / 2
        assert np.max(np.abs(np.real(np.diag(trimer['Sz'])) - sz_diag)) < 1e-12
        column_energies = np.real(np.diag(P.conj().T @ H @ P))
        for n, m in enumerate(msz):
            block = np.flatnonzero(sz_diag == m)
            outside = np.flatnonzero(sz_diag != m)
            assert np.max(np.abs(H[np.ix_(block, outside)]), initial=0.0) == 0.0
            lowest = np.min(np.linalg.eigvalsh(H[np.ix_(block, block)]))
            assert column_energies[n] == pytest.approx(lowest, rel=1e-12, abs=0.0)


class TestTheTwentySixStateBasis:
    def test_it_keeps_exactly_the_states_below_25_icm(self, trimer):
        P, _ = trimer[26]
        E = np.linalg.eigvalsh(trimer['H'])
        E_icm = relative_icm(E, E[0])
        assert np.count_nonzero(E_icm < 25) == 26
        got = np.sort(relative_icm(np.real(np.diag(P.conj().T @ trimer['H'] @ P)), E[0]))
        np.testing.assert_allclose(got, E_icm[:26], rtol=0, atol=1e-9)
        assert np.all(got < 25)
        assert E_icm[26] >= 25

    def test_exchange_energies_match_the_closed_form_multiset(self, trimer):
        P, _ = trimer[26]
        ground = np.min(np.linalg.eigvalsh(trimer['H_exch']))
        got = np.sort(relative_icm(np.real(np.diag(P.conj().T @ trimer['H_exch'] @ P)), ground))
        expected = np.sort(
            [exchange_energy(5, 2.5)] * 6
            + [exchange_energy(4, 1.5)] * 4
            + [exchange_energy(5, 3.5)] * 8
            + [exchange_energy(4, 2.5)] * 6
            + [exchange_energy(3, 0.5)] * 2
        )
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-9)

    def test_the_next_level_above_the_cut_is_the_closed_form_one(self, trimer):
        ground = np.min(np.linalg.eigvalsh(trimer['H_exch']))
        E_icm = np.sort(relative_icm(np.linalg.eigvalsh(trimer['H_exch']), ground))
        assert E_icm[26] == pytest.approx(exchange_energy(3, 1.5), rel=0, abs=1e-9)

    def test_projection_multiset_is_that_of_the_five_multiplets(self, trimer):
        _, msz = trimer[26]
        expected = np.sort(
            np.concatenate(
                [np.arange(-s, s + 1) for s in (2.5, 1.5, 3.5, 2.5, 0.5)],
            )
        )
        np.testing.assert_array_equal(np.sort(msz), expected)

    def test_the_basis_spans_the_same_subspace_as_the_lowest_26_eigenvectors(self, trimer):
        """Invariant under the arbitrary rotation inside the degenerate 24.2 cm^-1 pairs."""
        P, _ = trimer[26]
        _, V = np.linalg.eigh(trimer['H'])
        projector_basis = P @ P.conj().T
        projector_eig = V[:, :26] @ V[:, :26].conj().T
        np.testing.assert_allclose(projector_basis, projector_eig, rtol=0, atol=1e-10)


@pytest.fixture(scope='module')
def trimer_j28():
    """A second trimer, J = -2.8 cm^-1, where the 25 cm^-1 cut and "26 states" part company."""
    spin_system = trimer_spin_system(exchange_icm=-2.8)
    I, _ = hamiltonian(assume(spin_system, 'labframe'))
    Z, _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))
    H_exch = densify(I) - densify(Z)
    P, msz = mn3_trimer_basis(spin_system, 26)
    return {'H_exch': H_exch, 'H': H_exch + 1e-3 * densify(Z), 'P': P, 'msz': msz}


class TestTheTwentySixStateRuleIsTheCutNotTheCount:
    def test_eighteen_columns_come_back(self, trimer_j28):
        assert trimer_j28['P'].shape == (216, 18)
        assert trimer_j28['msz'].shape == (18,)

    def test_exchange_energies_match_the_closed_form_multiset(self, trimer_j28):
        P = trimer_j28['P']
        ground = np.min(np.linalg.eigvalsh(trimer_j28['H_exch']))
        got = np.sort(relative_icm(np.real(np.diag(P.conj().T @ trimer_j28['H_exch'] @ P)), ground))
        expected = np.sort(
            [exchange_energy(5, 2.5, 2.8)] * 6 + [exchange_energy(4, 1.5, 2.8)] * 4 + [exchange_energy(5, 3.5, 2.8)] * 8
        )
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-9)

    def test_the_first_excluded_level_is_the_closed_form_one_above_the_cut(self, trimer_j28):
        E = np.linalg.eigvalsh(trimer_j28['H'])
        E_icm = relative_icm(E, E[0])
        assert np.count_nonzero(E_icm < 25) == 18
        assert E_icm[18] == pytest.approx(exchange_energy(4, 2.5, 2.8), rel=0, abs=1e-2)
        assert E_icm[18] >= 25

    def test_projection_multiset_is_that_of_the_three_multiplets(self, trimer_j28):
        expected = np.sort(np.concatenate([np.arange(-s, s + 1) for s in (2.5, 1.5, 3.5)]))
        np.testing.assert_array_equal(np.sort(trimer_j28['msz']), expected)
