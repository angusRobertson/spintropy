"""Contract tests for examples/fundamentals/derivative_tests/dirdiff_test_system.py.

`dirdiff_test_system` is not an example: it is the shared spin-system fixture
of the ten `dirdiff_*` examples in this directory -- `dirdiff_1`, `2`,
`3_rect`, `3_trap`, `4_rect`, `4_trap`, `5_rect`, `6_rect`, `7_rect` and
`8_rect`. Eight of the ten take all seven outputs; `dirdiff_1` and `dirdiff_2`
call it for the spin system alone. A defect in the system therefore breaks ten
GRAPE gradient tests at once and a defect in the states, controls or drift
breaks eight, and either would surface as a gradient mismatch attributed to
`grape_xy` rather than to the fixture.

What is asserted, and why each check fails if `dirdiff_test_system` is wrong:

- **The branch that picks the system size.** `sphten-liouv` gets 100 spins,
  the two Zeeman formalisms get 2, and `comp.nspins` is asserted for each.
  Measured: swapping the two arms puts 100 spins into `zeeman-hilb`, a 2^100
  Hilbert space, and the module then does not finish inside two minutes -- so
  this particular defect is caught by the suite hanging rather than by an
  assertion, which is a detection but not a graceful one.

- **The chemical shifts land on the spins in `linspace` order.** The offsets
  stored by `create()` are recovered back to ppm and compared, element by
  element, with `np.linspace(-100, 100, n_spins)`. A reversed, rolled or
  one-off-shifted assignment leaves every norm, shape and nonzero count in
  this file untouched and fails only here.

- **The sphten-liouv basis positions.** With `IK-2`, `prox_level=1` and no
  couplings the basis is `[T(0,0)]` followed by three single-spin terms per
  spin, so spin `k` owns rows `3k+1`, `3k+2`, `3k+3`. `Sz` must be nonzero on
  `3k+2` alone and **zero on row 0**, the unit state. Those row indices were
  read out of MATLAB R2025b and are identical there (`Sz` rows
  `[2, 5, 8, ..., 299]`, `absdiff 0.000e+00` against `dirdiff_test_system`),
  so a one-based/zero-based slip anywhere between `human2opspec` and the basis
  table moves them and fails here.

- **The basis position is bound to the spin index through the drift.** The
  diagonal of the commutator superoperator at row `3k+1` is `-(offset_k -
  mean)` and at `3k+3` is `+(offset_k - mean)`. That single assertion ties
  basis row -> spin number -> chemical shift together, so a permutation that
  survived the two checks above still fails here.

- **The normalisation is the SPECTRAL 2-norm, not Frobenius.** `norm(full(Sx),2)`
  in the `.m` is the largest singular value. In the Liouville formalisms the
  states are column vectors and the two norms coincide, so the distinction is
  invisible; in `zeeman-hilb` the states are 4x4 matrices whose Frobenius norm
  is sqrt(2) while the spectral norm is 1. The test asserts both numbers, so
  `np.linalg.norm(dense)` in place of `np.linalg.norm(dense, 2)` fails.

- **`hamiltonian()` is unpacked.** The Python signature returns `(H, Q)` by
  default where the `.m` takes one output; a missing unpack would hand the
  caller a tuple, and every `H` assertion here is a shape or dtype assertion
  that a tuple fails.

- **`_grumble` refuses before any Spinach work happens.** The three accepted
  strings and four rejected inputs are checked, including `'zeeman-wavef'`,
  which is a formalism `basis()` knows about and this fixture does not.

Differential check: all six outputs of all three formalisms were compared
element-for-element against MATLAB R2025b running the same `.m`. Worst
relative difference 2.2e-16 (`Lx`/`Ly`, `zeeman-liouv` and `zeeman-hilb`);
`H`, `Sz`, `Lx`, `Ly` in `sphten-liouv` agreed to `absdiff 0.000e+00`. The
numeric literals below come from that run, except the half offset gap, which
was read out of MATLAB R2025b again after the isotope table moved the 13C
magnetogyric ratio by -6.0e-5; the port's drift matched it to absdiff 0.

Coverage: the branch selection, the shift ordering, the basis positions, the
normalisation and the argument validation. No GRAPE gradient is computed
here -- that is what the ten `dirdiff_*` examples are for.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.examples.fundamentals.derivative_tests.dirdiff_test_system import dirdiff_test_system

# Read out of MATLAB R2025b for the two-spin Zeeman systems: half the gap
# between the -100 ppm and +100 ppm 13C offsets at 28.18 T, in rad/s.
HALF_OFFSET_GAP = 189591.6491158008


def densify(matrix):
    """Whatever `state`/`operator`/`hamiltonian` handed back, as a dense array."""
    return np.asarray(matrix.toarray() if hasattr(matrix, 'toarray') else matrix)


def recovered_ppm(spin_system):
    """The chemical shifts `create()` stored, converted back to ppm.

    `inter.zeeman.matrix{k}` is `-gamma*B*(1+delta_k)` on the diagonal, so the
    base Larmor frequency divides out of the first entry once the first shift
    is known -- and the first shift is the thing under test, so it is taken
    from the `.m` text (`linspace(-100,100,n)` starts at -100) rather than from
    `dirdiff_test_system`.
    """
    offsets = np.array([densify(matrix)[0, 0] for matrix in spin_system['inter']['zeeman']['matrix']])
    base = -offsets[0] / (1 - 100e-6)
    return (-offsets / base - 1) * 1e6


@pytest.fixture(scope='module')
def sphten():
    """The 100-spin Liouville-space system, built once for the module."""
    return dirdiff_test_system('sphten-liouv')


@pytest.fixture(scope='module')
def zeeman_liouv():
    return dirdiff_test_system('zeeman-liouv')


@pytest.fixture(scope='module')
def zeeman_hilb():
    return dirdiff_test_system('zeeman-hilb')


class TestTheCallReturnsWhatTheCallersUnpack:
    """Eight of the ten examples unpack seven values; `dirdiff_1` and `2` unpack one."""

    def test_seven_values_come_back(self, zeeman_hilb):
        assert len(zeeman_hilb) == 7

    def test_the_first_one_is_the_spin_system(self, zeeman_hilb):
        spin_system = zeeman_hilb[0]
        assert isinstance(spin_system, dict)
        assert {'sys', 'comp', 'bas', 'inter'} <= set(spin_system)

    def test_the_hamiltonian_is_a_matrix_and_not_the_h_q_tuple(self, zeeman_hilb):
        """`hamiltonian()` returns `(H, Q)` here where the `.m` takes one
        output. A missing unpack leaves `H` a 2-tuple, which has no `.shape`."""
        H = zeeman_hilb[6]
        assert not isinstance(H, tuple)
        assert densify(H).shape == (4, 4)

    def test_the_system_is_hushed(self, zeeman_hilb):
        """`sys.output='hush'`: each of the ten examples loops over all three
        formalisms, so the corpus builds this system thirty times and it would
        otherwise bury the callers' own output."""
        assert zeeman_hilb[0]['sys']['output'] == 'hush'


class TestTheFormalismPicksTheSystemSize:
    """The `switch` the split introduced, and the reason the file exists."""

    def test_sphten_liouv_keeps_the_original_hundred_spins(self, sphten):
        assert sphten[0]['comp']['nspins'] == 100

    def test_both_zeeman_formalisms_get_two_spins(self, zeeman_liouv, zeeman_hilb):
        assert zeeman_liouv[0]['comp']['nspins'] == 2
        assert zeeman_hilb[0]['comp']['nspins'] == 2

    def test_every_spin_is_carbon_13(self, sphten, zeeman_hilb):
        assert set(sphten[0]['comp']['isotopes']) == {'13C'}
        assert set(zeeman_hilb[0]['comp']['isotopes']) == {'13C'}

    def test_the_sphten_basis_is_one_unit_state_plus_three_per_spin(self, sphten):
        """`IK-2` with `prox_level=1` and no scalar couplings keeps complete
        single-spin terms and nothing else: 1 + 3*100. MATLAB R2025b reports
        the same 301."""
        assert sphten[0]['bas']['basis'].shape[0] == 301

    def test_the_zeeman_formalisms_use_the_full_basis(self, zeeman_liouv, zeeman_hilb):
        assert zeeman_liouv[0]['bas']['approximation'] == 'none'
        assert zeeman_hilb[0]['bas']['approximation'] == 'none'

    def test_the_sphten_approximation_is_not_none(self, sphten):
        """`bas.approximation='none'` on 100 spins is a 4^100 state space.
        The IK-2 arm is what keeps this fixture runnable."""
        assert sphten[0]['bas']['approximation'] == 'IK-2'
        assert sphten[0]['bas']['prox_level'] == 1
        assert sphten[0]['bas']['connectivity'] == 'scalar_couplings'


class TestTheShiftsLandOnTheSpinsInOrder:
    """`inter.zeeman.scalar=num2cell(linspace(-100,100,n_spins))`."""

    def test_the_hundred_shifts_are_the_linspace_element_for_element(self, sphten):
        """A reversed or rolled shift list changes no shape, no norm and no
        nonzero count anywhere else in this file."""
        assert recovered_ppm(sphten[0]) == pytest.approx(np.linspace(-100, 100, 100), abs=1e-6)

    def test_the_two_spin_systems_run_minus_hundred_then_plus_hundred(self, zeeman_liouv, zeeman_hilb):
        for built in (zeeman_liouv, zeeman_hilb):
            assert recovered_ppm(built[0]) == pytest.approx([-100.0, 100.0], abs=1e-6)

    def test_the_first_spin_is_the_least_shielded_end(self, sphten):
        """gamma(13C) is positive, so a more positive ppm is a MORE negative
        offset: the stored offset must DECREASE with spin number."""
        offsets = np.array([densify(m)[0, 0] for m in sphten[0]['inter']['zeeman']['matrix']])
        assert np.all(np.diff(offsets) < 0)


class TestTheStatesAreNormalisedWithTheSpectralNorm:
    """`Sx=Sx/norm(full(Sx),2)` -- the largest singular value, not Frobenius."""

    @pytest.mark.parametrize('index', [1, 2, 3])
    def test_every_state_has_unit_two_norm(self, sphten, zeeman_liouv, zeeman_hilb, index):
        for built in (sphten, zeeman_liouv, zeeman_hilb):
            assert np.linalg.norm(densify(built[index]), 2) == pytest.approx(1.0, rel=1e-12)

    @pytest.mark.parametrize('index', [1, 2, 3])
    def test_in_hilbert_space_the_frobenius_norm_is_root_two(self, zeeman_hilb, index):
        """This is the check that separates the two norms. `zeeman-hilb` states
        are 4x4 density matrices; `np.linalg.norm(dense)` -- the default, and
        the easy mistake -- would have divided by sqrt(2) instead of by 1, and
        every 2-norm assertion above would still have passed if written the
        same wrong way. Asserting the OTHER norm's value pins which one ran."""
        dense = densify(zeeman_hilb[index])
        assert dense.shape == (4, 4)
        assert np.linalg.norm(dense) == pytest.approx(np.sqrt(2.0), rel=1e-12)

    def test_the_liouville_states_are_columns_where_the_two_norms_agree(self, sphten, zeeman_liouv):
        """The premise behind the test above: in Liouville space the states are
        column vectors, so nothing there could have distinguished the norms."""
        for built in (sphten, zeeman_liouv):
            dense = densify(built[1])
            assert dense.shape[1] == 1
            assert np.linalg.norm(dense, 2) == pytest.approx(np.linalg.norm(dense), rel=1e-12)


class TestTheSphtenBasisPositionsAreZeroBased:
    """Row `3k+2` is spin `k`'s T(1,0). Read out of MATLAB, identical there."""

    def test_the_lz_state_sits_on_row_three_k_plus_two(self, sphten):
        rows = np.nonzero(densify(sphten[3]).ravel())[0]
        assert rows.tolist() == (3 * np.arange(100) + 2).tolist()

    def test_the_unit_state_carries_no_amplitude(self, sphten):
        """Row 0 is T(0,0). A one-based read of the basis table would put the
        first spin's term there and shift all hundred of them by one."""
        assert densify(sphten[3]).ravel()[0] == 0

    def test_the_transverse_states_sit_on_the_other_two_rows_per_spin(self, sphten):
        expected = np.sort(np.concatenate([3 * np.arange(100) + 1, 3 * np.arange(100) + 3]))
        for index in (1, 2):
            rows = np.nonzero(densify(sphten[index]).ravel())[0]
            assert rows.tolist() == expected.tolist()

    def test_the_drift_binds_each_basis_row_to_its_own_spins_offset(self, sphten):
        """The strongest index check available here: the commutator drift's
        diagonal at row `3k+1` is `-(offset_k - mean)` and at `3k+3` is
        `+(offset_k - mean)`. Permute the shifts, permute the basis, or shift
        either by one, and this fails while every count above still passes."""
        spin_system = sphten[0]
        offsets = np.array([densify(m)[0, 0] for m in spin_system['inter']['zeeman']['matrix']])
        detuning = offsets - offsets.mean()
        diagonal = np.asarray(sphten[6].diagonal()).ravel()
        assert diagonal[3 * np.arange(100) + 1].real == pytest.approx(-detuning, abs=1e-6)
        assert diagonal[3 * np.arange(100) + 3].real == pytest.approx(+detuning, abs=1e-6)

    def test_the_longitudinal_rows_are_drift_eigenstates_at_zero(self, sphten):
        diagonal = np.asarray(sphten[6].diagonal()).ravel()
        assert diagonal[3 * np.arange(100) + 2] == pytest.approx(0.0, abs=1e-9)


class TestTheZeemanHilbertDrift:
    """Four states, two spins, no couplings: a diagonal of [0, +D, -D, 0]."""

    def test_the_drift_is_diagonal_because_the_spins_do_not_interact(self, zeeman_hilb):
        H = densify(zeeman_hilb[6])
        assert np.abs(H - np.diag(np.diag(H))).max() == 0.0

    def test_the_sign_of_the_second_diagonal_entry_encodes_the_shift_order(self, zeeman_hilb):
        """`|+->` sits at index 1 and carries `(offset_0 - offset_1)/2`. Give
        spin 0 the +100 ppm shift instead of the -100 ppm one and this entry
        changes sign while its magnitude, the trace and every norm stay put.
        MATLAB R2025b: +189591.6491158008, matched here to absdiff 0."""
        diagonal = np.diag(densify(zeeman_hilb[6]))
        assert diagonal[1].real == pytest.approx(+HALF_OFFSET_GAP, rel=1e-12)
        assert diagonal[2].real == pytest.approx(-HALF_OFFSET_GAP, rel=1e-12)
        assert diagonal[0].real == pytest.approx(0.0, abs=1e-9)
        assert diagonal[3].real == pytest.approx(0.0, abs=1e-9)

    def test_that_gap_is_half_the_stored_offset_difference(self, zeeman_hilb):
        """The literal above, re-derived from what `create()` stored, so the
        test does not rest on a transcribed constant alone."""
        offsets = np.array([densify(m)[0, 0] for m in zeeman_hilb[0]['inter']['zeeman']['matrix']])
        assert (offsets[0] - offsets[1]) / 2 == pytest.approx(HALF_OFFSET_GAP, rel=1e-12)


class TestTheControlOperators:
    """`Lx` and `Ly` on 13C, in whatever space the formalism uses."""

    def test_they_are_square_and_match_the_state_dimension(self, sphten, zeeman_liouv, zeeman_hilb):
        for built, dim in ((sphten, 301), (zeeman_liouv, 16), (zeeman_hilb, 4)):
            for index in (4, 5):
                assert densify(built[index]).shape == (dim, dim)

    def test_lx_and_ly_are_different_operators(self, sphten, zeeman_liouv, zeeman_hilb):
        """Both come from the same call with one letter changed; a copy-paste
        slip would make the two GRAPE controls identical and the optimisation
        rank-deficient rather than wrong."""
        for built in (sphten, zeeman_liouv, zeeman_hilb):
            assert not np.array_equal(densify(built[4]), densify(built[5]))

    def test_in_hilbert_space_both_are_hermitian(self, zeeman_hilb):
        for index in (4, 5):
            dense = densify(zeeman_hilb[index])
            assert np.abs(dense - dense.conj().T).max() < 1e-14


class TestTheFixtureIsDeterministic:
    """Nothing here is random; the callers add their own `randn`."""

    def test_two_calls_give_the_same_drift(self):
        first = dirdiff_test_system('zeeman-hilb')
        second = dirdiff_test_system('zeeman-hilb')
        assert np.array_equal(densify(first[6]), densify(second[6]))
        assert np.array_equal(densify(first[1]), densify(second[1]))


class TestGrumble:
    """`_grumble(formalism)`, and it runs before `create()` is reached."""

    @pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv', 'zeeman-hilb'])
    def test_the_three_accepted_strings_pass(self, formalism):
        """`_grumble` raises or says nothing; the three known strings are the
        set it must stay quiet about."""
        from spintropy.examples.fundamentals.derivative_tests.dirdiff_test_system import _grumble

        _grumble(formalism)

    @pytest.mark.parametrize(
        'formalism',
        ['zeeman-wavef', 'sphten-hilb', 'SPHTEN-LIOUV', '', 7, None, ['sphten-liouv']],
    )
    def test_everything_else_is_refused(self, formalism):
        """`'zeeman-wavef'` is the sharp one: `basis()` accepts it, so a
        formalism this fixture cannot build would otherwise reach `create()`
        and fail somewhere else entirely."""
        with pytest.raises(ValueError, match='formalism must be'):
            dirdiff_test_system(formalism)

    def test_the_refusal_names_all_three_options(self):
        with pytest.raises(ValueError) as caught:
            dirdiff_test_system('nonsense')
        message = str(caught.value)
        for option in ('sphten-liouv', 'zeeman-liouv', 'zeeman-hilb'):
            assert option in message
