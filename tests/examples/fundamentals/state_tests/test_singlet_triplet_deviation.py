"""Contract tests for examples/fundamentals/state_tests/singlet_triplet_deviation.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is that the body and
everything the call site broadcasts to it survive the transport parfor needs.

The second property is unusual for this family of bodies and is why this file
runs the real kernel where its siblings do not. state_consistency_1 is a
CONSISTENCY CHECK: the number this body returns is compared against 1e-6 and a
larger value aborts the example. A body that perturbed the deviation -- even
in the last bit -- could turn a failing check into a passing one, and nothing
downstream would notice. The twelve real pairs are therefore computed twice,
once by the example's former inline loop quoted verbatim and once by the body,
and compared for exact equality.

The third property is the split from `four_spin_state_deviation`, which was
deliberately not merged with this one: the two bodies take the SAME four
arguments in the same order, return the same kind of number, share the same
1e-6 threshold and share the same error message. state_consistency_1.m's
first `parfor` calls singlet+triplet on a spin PAIR from a 12-element list;
its second calls four_spin_states sixteen times on a permutation of all four
spins from a 24-element list. No signature check can catch a swap, so this
file asserts which kernel functions the body reaches and which it must not.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too;
- a lambda written in the body's place is still refused -- the guard on the
  premise;
- the item is an INDEX into `combos`, and `combo[0], combo[1]` are the
  zero-based spins the .m writes as `combos{k}(1), combos{k}(2)`;
- singlet and triplet receive the same pair, in the same order;
- the deviation is `S + TU + T0 + TD - U` in that association, which is not a
  cosmetic choice: the sum is compared against a threshold;
- `norm(...,1)` is the maximum absolute COLUMN sum, which on a matrix is not the
  total absolute sum. Measured, all three formalisms hand this body a scipy
  sparse matrix -- they agree on sparsity completely -- but they do NOT agree on
  shape: `zeeman-hilb` makes `diff` a 16x16 operator where the two candidate
  norms differ, and the two Liouville formalisms make it a 256x1 column where
  they coincide. So the switch is exercised on a genuine 2-D matrix and not only
  on a column, and each arm is pinned against a literal;
- the body NEVER raises on a large deviation -- the threshold is the caller's;
- on real inputs the body reproduces the example's former inline loop exactly,
  and the serial and parallel paths agree exactly;
- the call site returns a plain list in item order, and `initial=` without
  `reduction=` is refused, which is why it carries neither.

Coverage: the transport contract, the arithmetic order and the
real-input equality.
"""

from __future__ import annotations

import ast
import inspect
import operator
import pickle
import textwrap

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import norm as spnorm

from conftest import needs_a_pool
from spintropy import basis, create, four_spin_states, parfor, singlet, state, triplet
from spintropy.examples.fundamentals.state_tests import singlet_triplet_deviation as module
from spintropy.examples.fundamentals.state_tests.singlet_triplet_deviation import singlet_triplet_deviation
from spintropy.kernel.utilities import parallel

# The twelve ordered pairs the example builds, as state_consistency_1.py has them: the .m's `combos`, zero-based
COMBOS = [[0, 1], [0, 2], [0, 3], [1, 0], [1, 2], [1, 3], [2, 0], [2, 1], [2, 3], [3, 0], [3, 1], [3, 2]]

# Values chosen so that re-associating the sum is visible: S absorbs each triplet component, so the .m's
# `S+TU+T0+TD-U` is exactly zero while `S-U+TU+T0+TD` is 3e-16, and only an exact assertion sees that
ABSORBED = {'S': 1.0, 'T': 1e-16, 'U': 1.0}

# The system state_consistency_1 builds, at every one of its three passes.
SYS_SPEC = {'magnet': 14.1, 'isotopes': ['1H', '1H', '1H', '1H'], 'output': 'hush', 'disable': ['hygiene']}
INTER = {'zeeman': {'scalar': [0, 0, 0, 0]}}

# The three formalisms, in the order the example loops over them, with the shape
# each one gives `diff`. Measured on SYS_SPEC/INTER with approximation='none'.
FORMALISM_SHAPES = [('zeeman-hilb', (16, 16)), ('zeeman-liouv', (256, 1)), ('sphten-liouv', (256, 1))]

# A genuinely two-dimensional deviation for the norm-switch tests, as zeeman-hilb makes `diff`. Its maximum
# absolute column sum, 5.0, is what MATLAB's, numpy's and scipy's norm(...,1) return; the total absolute
# sum (10.0), maximum row sum (4.0), largest entry (4.0) and spectral norm (4.159...) all differ from it
MATRIX = np.array([[1.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0], [4.0, 0.0, 0.0, 0.0]])
MATRIX_ONE_NORM = 5.0

# A 16x16 deviation, the shape zeeman-hilb produces, on either side of the 1e-6 gate by norm: every
# column sums to 1e-7, which passes, while the total over all 256 entries is 1.6e-6, which would fail
THRESHOLD_MATRIX = np.full((16, 16), 1e-7 / 16)


def _deviation_algorithm(k, combos):
    """Stand-in body for the call-site collection tests: no kernel, no cost."""
    return float(10 * combos[k][0] + combos[k][1])


def _statement_source(func) -> str:
    """A function's executable statements, without its docstring or comments.

    `func.__doc__` cannot be subtracted from `inspect.getsource` text: since
    CPython 3.13 the compiler strips the common leading whitespace from a
    docstring, so the attribute no longer occurs verbatim in the file.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    body = tree.body[0].body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return '\n'.join(ast.unparse(node) for node in body)


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `singlet` and `triplet` replaced by stand-ins.

    Records the arguments each stand-in was handed and returns one-element
    arrays whose magnitudes make the summation order observable.
    """

    seen = {}

    def fake_singlet(spin_system, spin_a, spin_b):
        seen['singlet'] = (spin_system, spin_a, spin_b)
        return np.array([ABSORBED['S']])

    def fake_triplet(spin_system, spin_a, spin_b):
        seen['triplet'] = (spin_system, spin_a, spin_b)
        return np.array([ABSORBED['T']]), np.array([ABSORBED['T']]), np.array([ABSORBED['T']])

    monkeypatch.setattr(module, 'singlet', fake_singlet)
    monkeypatch.setattr(module, 'triplet', fake_triplet)
    return seen


@pytest.fixture(scope='module')
def hilb():
    """A real four-spin 1H system in the zeeman-hilb formalism, and its unit state.

    The same system state_consistency_1 builds on its first pass, and the
    cheapest of the three formalisms it loops over. Module-scoped because
    `create` and `basis` are not free and every real-input claim here is a
    statement about this one system.
    """
    spin_system = basis(create(SYS_SPEC, INTER), {'formalism': 'zeeman-hilb', 'approximation': 'none'})
    return spin_system, state(spin_system, ['E', 'E', 'E', 'E'], [0, 1, 2, 3])


@pytest.fixture(scope='module')
def real_run(hilb):
    """The example's former inline loop and the body, over the real twelve pairs.

    Computed once. The first list is the inline loop state_consistency_1.py
    ran before its body moved into singlet_triplet_deviation, transcribed line
    for line; the second is what the example computes now.
    """
    spin_system, U = hilb

    replica = []
    for combo in COMBOS:
        S = singlet(spin_system, combo[0], combo[1])
        TU, T0, TD = triplet(spin_system, combo[0], combo[1])
        diff = S + TU + T0 + TD - U
        replica.append(spnorm(diff, 1) if sparse.issparse(diff) else np.linalg.norm(diff, 1))

    migrated = parfor(singlet_triplet_deviation, range(len(COMBOS)), (spin_system, COMBOS, U), serial=True)
    return replica, migrated


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(singlet_triplet_deviation)) is singlet_triplet_deviation

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert singlet_triplet_deviation.__qualname__ == 'singlet_triplet_deviation'
        assert singlet_triplet_deviation.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple state_consistency_1.py hands parfor, minus the heavy parts."""
        broadcast = ({'comp': {'nspins': 4}}, COMBOS, np.zeros((16, 16)))
        assert parallel._refuse_unpicklable(singlet_triplet_deviation, broadcast)

    def test_a_sparse_unit_state_is_still_picklable(self):
        """Not a hypothetical shape: measured, `state()` returns a scipy sparse
        matrix under all three of the example's formalisms, so this is what the
        broadcast really carries -- 16x16 here, 256x1 in Liouville space."""
        broadcast = ({'comp': {'nspins': 4}}, COMBOS, sparse.csr_matrix(np.eye(16)))
        assert parallel._refuse_unpicklable(singlet_triplet_deviation, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ({}, COMBOS, lambda spin_system: None)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(singlet_triplet_deviation, broadcast)
        assert 'must be picklable' in str(caught.value)


class TestTheSpinPairIsIndexedAsTheMatlabIndexesIt:
    """`combos{k}(1), combos{k}(2)` shifted to zero-based, and nothing else."""

    def test_the_item_is_an_index_into_the_broadcast_list(self, recorded):
        singlet_triplet_deviation(7, {'parent': True}, COMBOS, np.array([ABSORBED['U']]))
        assert recorded['singlet'][1:] == (COMBOS[7][0], COMBOS[7][1])

    @pytest.mark.parametrize('k', range(12))
    def test_every_item_reaches_its_own_pair(self, recorded, k):
        """An off-by-one would still pass on a symmetric pair list; this one is
        not symmetric -- [0, 1] and [1, 0] are both present and distinct."""
        singlet_triplet_deviation(k, {'parent': True}, COMBOS, np.array([ABSORBED['U']]))
        assert list(recorded['singlet'][1:]) == COMBOS[k]

    def test_singlet_and_triplet_get_the_same_pair_in_the_same_order(self, recorded):
        singlet_triplet_deviation(3, {'parent': True}, COMBOS, np.array([ABSORBED['U']]))
        assert recorded['singlet'] == recorded['triplet']

    def test_both_receive_the_broadcast_spin_system_itself(self, recorded):
        spin_system = {'parent': True}
        singlet_triplet_deviation(0, spin_system, COMBOS, np.array([ABSORBED['U']]))
        assert recorded['singlet'][0] is spin_system
        assert recorded['triplet'][0] is spin_system

    def test_the_pair_is_not_read_one_place_further_along(self, recorded):
        """`combo[1], combo[2]` is the transliteration slip this guards: MATLAB's
        1-based `combos{k}(1)` is Python's `combo[0]`, and combos rows have
        exactly two entries so a slip would IndexError -- but only on the last
        column. Asserted positively instead."""
        singlet_triplet_deviation(11, {'parent': True}, COMBOS, np.array([ABSORBED['U']]))
        assert recorded['singlet'][1] == 3
        assert recorded['singlet'][2] == 2


class TestTheDeviationIsTheMatlabExpression:
    """`norm(S+TU+T0+TD-U,1)`, in that association."""

    def test_the_sum_is_the_left_to_right_matlab_order(self, recorded):
        got = singlet_triplet_deviation(0, {}, COMBOS, np.array([ABSORBED['U']]))
        S = np.array([ABSORBED['S']])
        T = np.array([ABSORBED['T']])
        U = np.array([ABSORBED['U']])
        assert got == np.linalg.norm(S + T + T + T - U, 1)

    def test_a_re_associated_sum_would_give_a_different_number(self, recorded):
        """Guard on the assertion above: without this, the equality could hold
        for every association and prove nothing."""
        got = singlet_triplet_deviation(0, {}, COMBOS, np.array([ABSORBED['U']]))
        S = np.array([ABSORBED['S']])
        T = np.array([ABSORBED['T']])
        U = np.array([ABSORBED['U']])
        assert got != np.linalg.norm(S - U + T + T + T, 1)

    def test_the_unit_state_is_subtracted_not_added(self, recorded):
        got = singlet_triplet_deviation(0, {}, COMBOS, np.array([ABSORBED['U']]))
        S = np.array([ABSORBED['S']])
        T = np.array([ABSORBED['T']])
        U = np.array([ABSORBED['U']])
        assert got != np.linalg.norm(S + T + T + T + U, 1)

    def test_all_three_triplet_components_are_used(self, monkeypatch):
        """TU, T0 and TD are distinct states; dropping one is a silent change of
        the deviation, not an error."""

        def fake_singlet(spin_system, spin_a, spin_b):
            return np.array([0.0])

        def fake_triplet(spin_system, spin_a, spin_b):
            return np.array([1.0]), np.array([2.0]), np.array([4.0])

        monkeypatch.setattr(module, 'singlet', fake_singlet)
        monkeypatch.setattr(module, 'triplet', fake_triplet)
        assert singlet_triplet_deviation(0, {}, COMBOS, np.array([0.0])) == 7.0


class TestTheNormSwitchServesAllThreeFormalisms:
    """MATLAB's `norm(...,1)` is polymorphic; numpy and scipy are not.

    `norm(A,1)` is the maximum absolute COLUMN sum of `A`, and only for a matrix
    with a single column is that the same as the total absolute sum of its
    entries. Every assertion here is written as a literal rather than by
    re-invoking `np.linalg.norm` or `spnorm`, because comparing the body against
    the function it calls proves only that it was called.
    """

    def test_neither_norm_function_accepts_the_others_argument(self):
        """Guard on the premise: the switch is transport, not tidiness. Measured
        both ways, so a later edit cannot collapse the two arms into one."""
        with pytest.raises(ValueError, match='Improper number of dimensions'):
            np.linalg.norm(sparse.csc_matrix(MATRIX), 1)
        with pytest.raises(TypeError, match='input is not sparse'):
            spnorm(MATRIX, 1)

    def test_the_dense_branch_is_the_numpy_one_norm(self, monkeypatch):
        column = np.array([[3.0], [-4.0]])

        monkeypatch.setattr(module, 'singlet', lambda *a: column)
        monkeypatch.setattr(module, 'triplet', lambda *a: (np.zeros((2, 1)),) * 3)
        got = singlet_triplet_deviation(0, {}, COMBOS, np.zeros((2, 1)))
        assert got == 7.0

    def test_the_sparse_branch_is_the_scipy_one_norm(self, monkeypatch):
        column = sparse.csr_matrix(np.array([[3.0], [-4.0]]))

        monkeypatch.setattr(module, 'singlet', lambda *a: column)
        monkeypatch.setattr(module, 'triplet', lambda *a: (sparse.csr_matrix((2, 1)),) * 3)
        got = singlet_triplet_deviation(0, {}, COMBOS, sparse.csr_matrix((2, 1)))
        assert got == 7.0

    def test_the_dense_branch_takes_the_column_sum_and_not_the_total(self, monkeypatch):
        """The two tests above feed a (2, 1) column, where max-column-sum,
        total-absolute-sum and max-row-sum are all 7.0 and so nothing is pinned.
        This one feeds a 3x4 matrix, the shape zeeman-hilb really produces: 5.0
        is the column sum, 10.0 the total, 4.0 the row sum and the largest
        entry, 4.159... the spectral norm."""
        zero = np.zeros_like(MATRIX)

        monkeypatch.setattr(module, 'singlet', lambda *a: MATRIX)
        monkeypatch.setattr(module, 'triplet', lambda *a: (zero,) * 3)
        got = singlet_triplet_deviation(0, {}, COMBOS, zero)
        assert got == MATRIX_ONE_NORM

    def test_the_sparse_branch_takes_the_column_sum_and_not_the_total(self, monkeypatch):
        """The arm the example actually reaches, on a genuine matrix. csc, which
        is what `state()`, `singlet()` and `triplet()` in fact return."""
        matrix = sparse.csc_matrix(MATRIX)
        zero = sparse.csc_matrix(MATRIX.shape)

        monkeypatch.setattr(module, 'singlet', lambda *a: matrix)
        monkeypatch.setattr(module, 'triplet', lambda *a: (zero,) * 3)
        got = singlet_triplet_deviation(0, {}, COMBOS, zero)
        assert got == MATRIX_ONE_NORM

    def test_the_matrix_norm_is_what_decides_the_callers_threshold(self, monkeypatch):
        """Why the distinction is not academic. On a 16x16 deviation whose every
        column sums to 1e-7, the .m's `norm(...,1)>1e-6` is FALSE and the example
        prints PASSED; the total absolute sum of the same matrix is 1.6e-6 and
        would print `zeeman-hilb: state construction test FAILED.` on a system
        MATLAB passes. The last assertion is the guard on the first two."""
        matrix = sparse.csc_matrix(THRESHOLD_MATRIX)
        zero = sparse.csc_matrix(THRESHOLD_MATRIX.shape)

        monkeypatch.setattr(module, 'singlet', lambda *a: matrix)
        monkeypatch.setattr(module, 'triplet', lambda *a: (zero,) * 3)
        got = singlet_triplet_deviation(0, {}, COMBOS, zero)
        assert got == pytest.approx(1e-7, rel=1e-9)
        assert got <= 1e-6
        assert abs(THRESHOLD_MATRIX).sum() > 1e-6

    def test_the_sparse_branch_returns_a_plain_number(self, monkeypatch):
        """The caller compares the result against 1e-6 and pickles it back from
        a worker, so a 1x1 matrix here would silently change the comparison."""
        column = sparse.csr_matrix(np.array([[3.0], [-4.0]]))

        monkeypatch.setattr(module, 'singlet', lambda *a: column)
        monkeypatch.setattr(module, 'triplet', lambda *a: (sparse.csr_matrix((2, 1)),) * 3)
        got = singlet_triplet_deviation(0, {}, COMBOS, sparse.csr_matrix((2, 1)))
        assert np.isscalar(got) or np.ndim(got) == 0
        assert pickle.loads(pickle.dumps(got)) == got


class TestTheThresholdBelongsToTheCaller:
    """The .m raises inside the parfor; here the body returns and the client checks."""

    def test_a_huge_deviation_is_returned_and_not_raised(self, monkeypatch):
        monkeypatch.setattr(module, 'singlet', lambda *a: np.array([1e9]))
        monkeypatch.setattr(module, 'triplet', lambda *a: (np.zeros(1),) * 3)
        assert singlet_triplet_deviation(0, {}, COMBOS, np.zeros(1)) == 1e9

    def test_the_body_never_mentions_the_threshold_or_the_message(self):
        """`1e-6` and the FAILED string live at the call site, so that the
        formalism name stays out of the broadcast. The docstring is stripped
        first: documenting the caller's threshold is the point, restating it in
        code would be the defect."""
        code = _statement_source(singlet_triplet_deviation)
        assert '1e-6' not in code
        assert 'FAILED' not in code


class TestTheBodyReachesOnlyItsOwnKernels:
    """The sibling body has an identical signature; only the names differ."""

    def test_the_module_holds_the_one_body_it_is_named_for(self):
        public = [name for name in vars(module) if not name.startswith('_') and callable(vars(module)[name])]
        assert 'singlet_triplet_deviation' in public

    def test_the_four_spin_kernel_is_not_reachable_from_here(self):
        """The two bodies are kept apart; this is what keeping them apart means."""
        assert 'four_spin_states' not in vars(module)
        assert 'four_spin_state_deviation' not in vars(module)

    def test_the_signature_matches_the_call_site(self):
        names = list(inspect.signature(singlet_triplet_deviation).parameters)
        assert names == ['k', 'spin_system', 'combos', 'U']

    def test_the_sibling_signature_is_identical_and_that_is_deliberate(self):
        """Recorded as a test so that nobody 'fixes' one of the two in isolation
        and leaves the call sites silently interchangeable in one direction."""
        from spintropy.examples.fundamentals.state_tests.four_spin_state_deviation import four_spin_state_deviation

        assert list(inspect.signature(four_spin_state_deviation).parameters) == list(
            inspect.signature(singlet_triplet_deviation).parameters
        )


class TestTheCallSiteCollectsAPlainList:
    """No accumulator in the .m, so no reduction and no initial."""

    def test_the_results_arrive_in_item_order(self):
        got = parfor(_deviation_algorithm, range(len(COMBOS)), (COMBOS,), serial=True)
        assert got == [float(10 * a + b) for a, b in COMBOS]

    def test_there_are_exactly_as_many_results_as_items(self):
        got = parfor(_deviation_algorithm, range(len(COMBOS)), (COMBOS,), serial=True)
        assert len(got) == len(COMBOS)

    def test_an_initial_without_a_reduction_is_refused(self):
        """Why this call site carries neither kwarg: parfor's own contract."""
        with pytest.raises(ValueError, match='meaningless without a reduction'):
            parfor(_deviation_algorithm, range(len(COMBOS)), (COMBOS,), serial=True, initial=0.0)

    def test_a_reduction_would_collapse_the_twelve_checks_into_one(self):
        """Stated as a test because the wrong kwarg here is not an error: it
        returns a single number and the caller's loop then checks one value."""
        folded = parfor(_deviation_algorithm, range(len(COMBOS)), (COMBOS,), serial=True, reduction=operator.add)
        assert np.ndim(folded) == 0

    @needs_a_pool
    def test_the_two_paths_collect_the_same_list(self):
        serial = parfor(_deviation_algorithm, range(len(COMBOS)), (COMBOS,), serial=True)
        concurrent = parfor(_deviation_algorithm, range(len(COMBOS)), (COMBOS,), serial=False)
        assert serial == concurrent


class TestTheRealTwelvePairs:
    """The arithmetic-neutrality claim, on the inputs the example really uses."""

    def test_the_body_reproduces_the_pre_migration_loop_exactly(self, real_run):
        """Not approximately. The deviation is compared against 1e-6, so a
        change in the last bit could flip a failing check to a passing one."""
        replica, migrated = real_run
        assert len(migrated) == len(COMBOS)
        assert all(got == want for got, want in zip(migrated, replica))

    def test_every_real_pair_passes_the_example_check(self, real_run):
        """The physics the example asserts: singlet plus the three triplet
        components is the unit state, for every ordered pair."""
        _, migrated = real_run
        assert max(migrated) <= 1e-6

    def test_the_deviations_pickle_back_unchanged(self, real_run):
        """What a worker actually returns to the client."""
        _, migrated = real_run
        assert pickle.loads(pickle.dumps(migrated)) == migrated

    @needs_a_pool
    def test_the_parallel_path_gives_the_same_twelve_numbers(self, hilb, real_run):
        spin_system, U = hilb
        _, migrated = real_run
        concurrent = parfor(singlet_triplet_deviation, range(len(COMBOS)), (spin_system, COMBOS, U), serial=False)
        assert all(got == want for got, want in zip(concurrent, migrated))


class TestWhichNormArmTheRealFormalismsTake:
    """Which arm of the switch the example reaches, measured rather than assumed.

    The three formalisms agree completely on sparsity: all three return scipy
    sparse. It is the SHAPE they disagree on, and the shape is what selects
    between the two candidate 1-norms, so this is the claim worth a test.
    """

    @pytest.mark.parametrize(('formalism', 'shape'), FORMALISM_SHAPES)
    def test_the_deviation_is_sparse_and_this_is_its_shape(self, formalism, shape):
        """Three real `create`/`basis`/`state`/`singlet`/`triplet` passes. This is
        the cheap body of the two -- `four_spin_states` is not called here at all."""
        spin_system = basis(create(SYS_SPEC, INTER), {'formalism': formalism, 'approximation': 'none'})
        U = state(spin_system, ['E', 'E', 'E', 'E'], [0, 1, 2, 3])
        S = singlet(spin_system, 0, 1)
        TU, T0, TD = triplet(spin_system, 0, 1)
        diff = S + TU + T0 + TD - U

        assert sparse.issparse(diff)
        assert diff.shape == shape


class TestWhyTheSiblingConvertsAndThisOneDoesNot:
    """A cross-check that belongs here because the two bodies look alike."""

    def test_four_spin_states_refuses_the_tuple_permutations_yields(self):
        """The sibling body's `list(combos[k])` is load-bearing, and this is the
        error it exists to avoid. Nothing in THIS body converts, because its
        combos literal is already a list of lists."""
        with pytest.raises(ValueError, match='list of four different integers'):
            four_spin_states({'comp': {'nspins': 4, 'mults': [2, 2, 2, 2]}}, (0, 1, 2, 3), 'S(x)S')

    def test_this_body_indexes_its_pair_without_converting_it(self, recorded):
        """`combos{k}(1)` is an index, not a copy: singlet takes two integers."""
        singlet_triplet_deviation(0, {}, COMBOS, np.array([ABSORBED['U']]))
        assert isinstance(recorded['singlet'][1], int)
        assert isinstance(recorded['singlet'][2], int)
