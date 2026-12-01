"""Contract tests for examples/fundamentals/state_tests/four_spin_state_deviation.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is that the body and
everything the call site broadcasts to it survive the transport parfor needs.

The second property is the sixteen-term sum. state_consistency_1 is a
CONSISTENCY CHECK: the number this body returns is compared against 1e-6 and a
larger value aborts the example. A term dropped, duplicated, mistyped or
reordered changes that number silently, and floating point addition does not
associate, so the order is arithmetic and not cosmetic. The sixteen labels are
therefore compared, in order, against what the body actually calls.

**No real kernel runs here, and that is deliberate.** One item of this body is
sixteen `four_spin_states` calls, each about thirty-seven `state()` calls; a
single item was measured at 10.8 s for zeeman-hilb and 119 s for sphten-liouv.
The sibling file `test_singlet_triplet_deviation.py` does run its twelve real
pairs, at ~62 ms an item, and carries the real-input arithmetic-neutrality
claim for the pair of them. Here the arithmetic is pinned with stand-ins whose
magnitudes make the summation order observable.

The third property is the split from `singlet_triplet_deviation`, which was
deliberately not merged with this one: the two bodies take the SAME
four arguments in the same order, return the same kind of number, share the
same 1e-6 threshold and share the same error message. No signature check can
catch a swap at the call site, so this file asserts which kernel function the
body reaches and which it must not.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too, tuples of spin indices and all;
- a lambda written in the body's place is still refused;
- the item is an INDEX into `combos`, as the .m's `combos{k}` is;
- the permutation is converted to a LIST, because `itertools.permutations`
  yields tuples and `four_spin_states` validates the type;
- one converted list serves all sixteen calls, as the .m's `combos{k}` does;
- the sixteen labels are exactly those of the `four_spin_states` sum in
  state_consistency_1.m's second `parfor`, in order;
- the sum is a left-to-right `+` chain and re-associating it is visible;
- the unit state is SUBTRACTED from the sum, once;
- `norm(...,1)` is the maximum absolute COLUMN sum, which on a matrix is not the
  total absolute sum. Measured, all three formalisms hand this body a scipy
  sparse matrix -- they agree on sparsity completely -- but they do NOT agree on
  shape: `zeeman-hilb` makes `diff` a 16x16 operator where the two candidate
  norms differ, and the two Liouville formalisms make it a 256x1 column where
  they coincide. So the switch is exercised on a genuine 2-D matrix and not only
  on a column, and each arm is pinned against a literal. The sibling test file
  carries the real-kernel measurement of those three shapes;
- the body NEVER raises on a large deviation -- the threshold is the caller's;
- the call site returns a plain list of twenty-four in item order, and
  `initial=` without `reduction=` is refused, which is why it carries neither.

Coverage: the transport contract and the sixteen-term arithmetic.
"""

from __future__ import annotations

import ast
import inspect
import pickle
import textwrap
from itertools import permutations

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import norm as spnorm

from conftest import needs_a_pool
from spintropy import parfor
from spintropy.examples.fundamentals.state_tests import four_spin_state_deviation as module
from spintropy.examples.fundamentals.state_tests.four_spin_state_deviation import four_spin_state_deviation
from spintropy.kernel.utilities import parallel

# The twenty-four permutations the example builds, from state_consistency_1.py. MATLAB's perms([1 2 3 4])
# enumerates the same set in a different order, which is harmless because the check is over the whole set
COMBOS = list(permutations([0, 1, 2, 3]))

# Sixteen distinct state labels, so that a reordering is a reordering of
# distinguishable things and can be asserted on directly.
EXPECTED_LABELS = (
    'S(x)S',
    'S(x)TU',
    'S(x)T0',
    'S(x)TD',
    'TU(x)S',
    'T0(x)S',
    'TD(x)S',
    'TU(x)TU',
    'T0(x)TU',
    'TD(x)TU',
    'TU(x)T0',
    'T0(x)T0',
    'TD(x)T0',
    'TU(x)TD',
    'T0(x)TD',
    'TD(x)TD',
)

# The first term absorbs the other fifteen, so the .m's left-to-right sum is exactly 1.0 while any order
# that moves the large term later is not; both are far inside the 1e-6 threshold, so only an exact test sees it
BIG = 1.0
SMALL = 1e-16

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
    return float(sum(10**n * spin for n, spin in enumerate(combos[k])))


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


def _one_term_carries_it(term, zero):
    """A `four_spin_states` stand-in that puts the whole sum in the FIRST term.

    Adding fifteen exact zeros to it is exact in both dense and sparse
    arithmetic, so the body's `diff` is `term` itself and the expected norm can
    be written as a literal instead of by re-invoking the norm under test. The
    fifteen zeros are still fifteen real additions of the same kind, so the sum
    stays sparse when `term` is sparse.
    """

    def fake(spin_system, spins, spin_state):
        return term if spin_state == EXPECTED_LABELS[0] else zero

    return fake


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `four_spin_states` replaced by a stand-in.

    Records every call in order and returns one-element arrays whose
    magnitudes make the summation order observable: the first label gets a
    value that absorbs the other fifteen.
    """

    seen: dict = {'calls': []}

    def fake_four_spin_states(spin_system, spins, spin_state):
        seen['calls'].append((spin_system, spins, spin_state))
        return np.array([BIG if spin_state == EXPECTED_LABELS[0] else SMALL])

    monkeypatch.setattr(module, 'four_spin_states', fake_four_spin_states)
    return seen


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(four_spin_state_deviation)) is four_spin_state_deviation

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert four_spin_state_deviation.__qualname__ == 'four_spin_state_deviation'
        assert four_spin_state_deviation.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple state_consistency_1.py hands parfor, minus the heavy parts."""
        broadcast = ({'comp': {'nspins': 4}}, COMBOS, np.zeros((16, 16)))
        assert parallel._refuse_unpicklable(four_spin_state_deviation, broadcast)

    def test_the_tuple_permutations_yields_pickles(self):
        """`combos` here is a list of tuples, not of lists, unlike the sibling."""
        assert all(isinstance(combo, tuple) for combo in COMBOS)
        assert pickle.loads(pickle.dumps(COMBOS)) == COMBOS

    def test_a_sparse_unit_state_is_still_picklable(self):
        """Not a hypothetical shape: measured, `state()` returns a scipy sparse
        matrix under all three of the example's formalisms, so this is what the
        broadcast really carries -- 16x16 here, 256x1 in Liouville space."""
        broadcast = ({'comp': {'nspins': 4}}, COMBOS, sparse.csr_matrix(np.eye(16)))
        assert parallel._refuse_unpicklable(four_spin_state_deviation, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast: tuple = ({}, COMBOS, lambda spin_system: None)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(four_spin_state_deviation, broadcast)
        assert 'must be picklable' in str(caught.value)

    def test_the_blob_a_worker_receives_round_trips_to_the_same_body(self):
        """`_refuse_unpicklable` is the transport, not a check bolted onto it:
        the bytes it returns are the ones the workers are handed. The
        end-to-end real-kernel crossing is proved in the sibling file, whose
        items cost milliseconds rather than seconds."""
        broadcast = ({'comp': {'nspins': 4}}, COMBOS, np.zeros((16, 16)))
        body, sent = pickle.loads(parallel._refuse_unpicklable(four_spin_state_deviation, broadcast))
        assert body is four_spin_state_deviation
        assert sent[1] == COMBOS
        assert np.array_equal(sent[2], broadcast[2])


class TestThePermutationIsConvertedToAList:
    """`list(combos[k])` is load-bearing, not tidying."""

    def test_four_spin_states_receives_a_list(self, recorded):
        four_spin_state_deviation(0, {}, COMBOS, np.array([BIG]))
        assert all(isinstance(call[1], list) for call in recorded['calls'])

    def test_the_list_holds_the_permutation_unchanged(self, recorded):
        four_spin_state_deviation(17, {}, COMBOS, np.array([BIG]))
        assert recorded['calls'][0][1] == list(COMBOS[17])

    def test_the_real_kernel_refuses_the_tuple_without_that_conversion(self):
        """The error the conversion exists to avoid. `four_spin_states._grumble`
        tests `isinstance(spins, (list, np.ndarray))`, so the tuple fails before
        any state is built."""
        from spintropy import four_spin_states

        with pytest.raises(ValueError, match='list of four different integers'):
            four_spin_states({'comp': {'nspins': 4, 'mults': [2, 2, 2, 2]}}, (0, 1, 2, 3), 'S(x)S')

    def test_one_converted_list_serves_all_sixteen_calls(self, recorded):
        """The .m passes the same `combos{k}` sixteen times; sixteen separate
        conversions would be sixteen chances to convert one of them differently."""
        four_spin_state_deviation(5, {}, COMBOS, np.array([BIG]))
        first = recorded['calls'][0][1]
        assert all(call[1] is first for call in recorded['calls'])

    def test_the_broadcast_list_is_not_mutated(self, recorded):
        """parfor's contract: the parallel path sees a copy and the serial path
        does not, so a body that mutated its broadcast would diverge by path."""
        before = [tuple(combo) for combo in COMBOS]
        four_spin_state_deviation(9, {}, COMBOS, np.array([BIG]))
        assert [tuple(combo) for combo in COMBOS] == before


class TestTheItemIsAnIndex:
    """`parfor k=1:numel(combos)` with `combos{k}`, zero-based."""

    @pytest.mark.parametrize('k', range(24))
    def test_every_item_reaches_its_own_permutation(self, recorded, k):
        four_spin_state_deviation(k, {}, COMBOS, np.array([BIG]))
        assert recorded['calls'][0][1] == list(COMBOS[k])

    def test_the_call_site_supplies_all_twenty_four_permutations(self):
        """4! items, each distinct: an item list built any other way would test
        fewer permutations and still pass the example's check."""
        assert len(COMBOS) == 24
        assert len(set(COMBOS)) == 24

    def test_the_broadcast_spin_system_reaches_every_call(self, recorded):
        spin_system = {'parent': True}
        four_spin_state_deviation(0, spin_system, COMBOS, np.array([BIG]))
        assert all(call[0] is spin_system for call in recorded['calls'])


class TestTheSixteenTerms:
    """The `four_spin_states` sum of state_consistency_1.m, term by term."""

    def test_there_are_exactly_sixteen_calls(self, recorded):
        four_spin_state_deviation(0, {}, COMBOS, np.array([BIG]))
        assert len(recorded['calls']) == 16

    def test_the_labels_are_in_the_matlab_order(self, recorded):
        four_spin_state_deviation(0, {}, COMBOS, np.array([BIG]))
        assert tuple(call[2] for call in recorded['calls']) == EXPECTED_LABELS

    def test_the_sixteen_labels_are_distinct(self):
        """A duplicated label would double one term and drop another, which no
        count-of-calls assertion would catch."""
        assert len(set(EXPECTED_LABELS)) == 16


class TestTheSumOrderIsArithmetic:
    """Floating point addition does not associate, and the sum meets a threshold."""

    def test_the_sum_is_the_left_to_right_matlab_chain(self, recorded):
        got = four_spin_state_deviation(0, {}, COMBOS, np.array([0.0]))
        terms = [np.array([BIG])] + [np.array([SMALL])] * 15
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        assert got == np.linalg.norm(total, 1)

    def test_a_reordered_sum_would_give_a_different_number(self, recorded):
        """Guard on the assertion above: without it the equality could hold for
        every ordering and prove nothing."""
        got = four_spin_state_deviation(0, {}, COMBOS, np.array([0.0]))
        terms = [np.array([SMALL])] * 15 + [np.array([BIG])]
        total = terms[0]
        for term in terms[1:]:
            total = total + term
        assert got != np.linalg.norm(total, 1)

    def test_the_unit_state_enters_once_with_a_minus_sign(self, recorded):
        """The left-to-right chain absorbs the fifteen small terms exactly, so
        the sum is BIG and the .m's `S-U` leaves nothing at all. A plus sign
        would leave 2.0, and subtracting twice would leave 1.0."""
        got = four_spin_state_deviation(0, {}, COMBOS, np.array([BIG]))
        assert got == np.linalg.norm(np.array([BIG]) - np.array([BIG]), 1)
        assert got != np.linalg.norm(np.array([BIG]) + np.array([BIG]), 1)
        assert got != np.linalg.norm(np.array([BIG]) - 2 * np.array([BIG]), 1)

    def test_the_fifteen_small_terms_are_absorbed_and_that_is_the_point(self, recorded):
        """Stated so that the fixture's magnitudes are not mistaken for a bug:
        the absorption is what makes a reordering visible at all."""
        got = four_spin_state_deviation(0, {}, COMBOS, np.array([0.0]))
        assert got == BIG
        assert got != BIG + 15 * SMALL

    def test_every_term_contributes(self, monkeypatch):
        """Distinct powers of two per label, so a dropped or duplicated term
        shows up in the total and not merely in the call count."""
        weights = {label: float(2**n) for n, label in enumerate(EXPECTED_LABELS)}
        monkeypatch.setattr(
            module,
            'four_spin_states',
            lambda spin_system, spins, spin_state: np.array([weights[spin_state]]),
        )
        assert four_spin_state_deviation(0, {}, COMBOS, np.array([0.0])) == float(2**16 - 1)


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
        monkeypatch.setattr(module, 'four_spin_states', _one_term_carries_it(column, np.zeros((2, 1))))
        got = four_spin_state_deviation(0, {}, COMBOS, np.zeros((2, 1)))
        assert got == 7.0

    def test_the_sparse_branch_is_the_scipy_one_norm(self, monkeypatch):
        column = sparse.csr_matrix(np.array([[3.0], [-4.0]]))
        monkeypatch.setattr(module, 'four_spin_states', _one_term_carries_it(column, sparse.csr_matrix((2, 1))))
        got = four_spin_state_deviation(0, {}, COMBOS, sparse.csr_matrix((2, 1)))
        assert got == 7.0

    def test_the_dense_branch_takes_the_column_sum_and_not_the_total(self, monkeypatch):
        """The two tests above feed a (2, 1) column, where max-column-sum,
        total-absolute-sum and max-row-sum are all 7.0 and so nothing is pinned.
        This one feeds a 3x4 matrix, the shape zeeman-hilb really produces: 5.0
        is the column sum, 10.0 the total, 4.0 the row sum and the largest
        entry, 4.159... the spectral norm."""
        zero = np.zeros_like(MATRIX)
        monkeypatch.setattr(module, 'four_spin_states', _one_term_carries_it(MATRIX, zero))
        got = four_spin_state_deviation(0, {}, COMBOS, zero)
        assert got == MATRIX_ONE_NORM

    def test_the_sparse_branch_takes_the_column_sum_and_not_the_total(self, monkeypatch):
        """The arm the example actually reaches, on a genuine matrix. csc, which
        is what `four_spin_states()` and `state()` in fact return."""
        zero = sparse.csc_matrix(MATRIX.shape)
        monkeypatch.setattr(module, 'four_spin_states', _one_term_carries_it(sparse.csc_matrix(MATRIX), zero))
        got = four_spin_state_deviation(0, {}, COMBOS, zero)
        assert got == MATRIX_ONE_NORM

    def test_the_matrix_norm_is_what_decides_the_callers_threshold(self, monkeypatch):
        """Why the distinction is not academic. On a 16x16 deviation whose every
        column sums to 1e-7, the .m's `norm(...,1)>1e-6` is FALSE and the example
        prints PASSED; the total absolute sum of the same matrix is 1.6e-6 and
        would print `zeeman-hilb: state construction test FAILED.` on a system
        MATLAB passes. The last assertion is the guard on the first two."""
        zero = sparse.csc_matrix(THRESHOLD_MATRIX.shape)
        monkeypatch.setattr(module, 'four_spin_states', _one_term_carries_it(sparse.csc_matrix(THRESHOLD_MATRIX), zero))
        got = four_spin_state_deviation(0, {}, COMBOS, zero)
        assert got == pytest.approx(1e-7, rel=1e-9)
        assert got <= 1e-6
        assert abs(THRESHOLD_MATRIX).sum() > 1e-6

    def test_the_sparse_branch_returns_a_plain_number(self, monkeypatch):
        """The caller compares the result against 1e-6 and pickles it back from
        a worker, so a 1x1 matrix here would silently change the comparison."""
        column = sparse.csr_matrix(np.array([[3.0], [-4.0]]))
        monkeypatch.setattr(module, 'four_spin_states', lambda *a: column)
        got = four_spin_state_deviation(0, {}, COMBOS, sparse.csr_matrix((2, 1)))
        assert np.isscalar(got) or np.ndim(got) == 0
        assert pickle.loads(pickle.dumps(got)) == got


class TestTheThresholdBelongsToTheCaller:
    """The .m raises inside the parfor; here the body returns and the client checks."""

    def test_a_huge_deviation_is_returned_and_not_raised(self, monkeypatch):
        monkeypatch.setattr(module, 'four_spin_states', lambda *a: np.array([1e9 / 16]))
        assert four_spin_state_deviation(0, {}, COMBOS, np.zeros(1)) == pytest.approx(1e9)

    def test_the_body_never_mentions_the_threshold_or_the_message(self):
        """`1e-6` and the FAILED string live at the call site, so that the
        formalism name stays out of the broadcast. The docstring is stripped
        first: documenting the caller's threshold is the point, restating it in
        code would be the defect."""
        code = _statement_source(four_spin_state_deviation)
        assert '1e-6' not in code
        assert 'FAILED' not in code


class TestTheBodyReachesOnlyItsOwnKernel:
    """The sibling body has an identical signature; only the names differ."""

    def test_the_module_holds_the_one_body_it_is_named_for(self):
        public = [name for name in vars(module) if not name.startswith('_') and callable(vars(module)[name])]
        assert 'four_spin_state_deviation' in public

    def test_the_two_spin_kernels_are_not_reachable_from_here(self):
        """The two bodies are kept apart; this is what keeping them apart means."""
        assert 'singlet' not in vars(module)
        assert 'triplet' not in vars(module)
        assert 'singlet_triplet_deviation' not in vars(module)

    def test_the_signature_matches_the_call_site(self):
        names = list(inspect.signature(four_spin_state_deviation).parameters)
        assert names == ['k', 'spin_system', 'combos', 'U']


class TestTheCallSiteCollectsAPlainList:
    """No accumulator in the .m, so no reduction and no initial."""

    def test_the_results_arrive_in_item_order(self):
        """The expected list is spelled out from the permutations themselves, as
        the sibling test file does. Building it by re-invoking
        `_deviation_algorithm` would compare the stand-in against itself and hold
        for any order the comprehension happened to walk."""
        got = parfor(_deviation_algorithm, range(len(COMBOS)), (COMBOS,), serial=True)
        assert got == [float(a + 10 * b + 100 * c + 1000 * d) for a, b, c, d in COMBOS]

    def test_there_are_exactly_twenty_four_results(self):
        got = parfor(_deviation_algorithm, range(len(COMBOS)), (COMBOS,), serial=True)
        assert len(got) == 24

    def test_an_initial_without_a_reduction_is_refused(self):
        """Why this call site carries neither kwarg: parfor's own contract."""
        with pytest.raises(ValueError, match='meaningless without a reduction'):
            parfor(_deviation_algorithm, range(len(COMBOS)), (COMBOS,), serial=True, initial=0.0)

    @needs_a_pool
    def test_the_two_paths_collect_the_same_list(self):
        serial = parfor(_deviation_algorithm, range(len(COMBOS)), (COMBOS,), serial=True)
        concurrent = parfor(_deviation_algorithm, range(len(COMBOS)), (COMBOS,), serial=False)
        assert serial == concurrent
