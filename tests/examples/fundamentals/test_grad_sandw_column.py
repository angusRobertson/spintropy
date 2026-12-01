"""Contract tests for examples/fundamentals/grad_sandw_column.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is not what the body
computes -- `grad_sandw()` is tested elsewhere, and running it here would drag
in `evolution()` and `carrier()` for every one of 1000 items -- but that the
body and everything the call site broadcasts to it **survive the transport
parfor needs**.

The second property is the ORIENTATION of the result. pfg_test_2.m
preallocates `zeros([length(rho) nsteps])` and its `parfor` loop writes
`rho_stack(:,time_idx)`: the colon is in the FIRST subscript, so the body
produces a COLUMN. A body that returned a row, or a call site that wrote
`rho_stack[time_idx, :]`, would transpose the coherence diagram and
`trajan()` would plot the wrong axis. Whether it does so quietly is only a
question of shape -- at the example's own 64 states by 1000 steps the
transposed write raises, but where the two counts matched it would be silent.
Every orientation assertion here therefore runs on a deliberately NON-SQUARE
array -- 5 states by 4 steps -- so that a transpose cannot hide behind a
square shape.

The third property is the durations copy. The loop body of pfg_test_2.m opens
with `durations_temp=durs; durations_temp(2)=time_axis(time_idx);`, and
MATLAB's assignment is copy-on-write where numpy's aliases. Without
`durs.copy()` the body would write into the broadcast, and on the SERIAL path
-- where the body sees the live object -- every later item would inherit the
damage. Only element TWO is scanned, which in Python is index 1.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too, including the sparse
  Liouvillian and the sparse propagator P;
- the result is one-dimensional and its length is the STATE count, not the
  step count;
- a reproduction of the call site fills COLUMNS of its preallocation, and the
  two wrong spellings -- a row assignment, and `np.array(parfor(...))` -- are
  shown to be wrong rather than asserted to be;
- pfg_test_2.py ITSELF, read from disk rather than reproduced, preallocates
  states-by-steps and writes `rho_stack[:, time_idx]`. A reproduced call site
  proves nothing about the example, so the real one is parsed;
- the complex preallocation, not the results, fixes the dtype;
- `grad_sandw` receives an eight-argument call in the .m's order, with the
  state vector ravelled and the scanned duration in element one;
- `durs` survives the whole loop unmodified, and the array the body hands
  `grad_sandw` really is a copy of it -- with a positive control showing that
  the write-through it guards against would in fact be caught;
- an index-assign site takes NEITHER `reduction=` nor `initial=`, at the real
  call site as well as in the reproduction;
- a lambda written in the body's place is still refused -- the guard on the
  premise.

Coverage: the transport contract, the column orientation and the
durations copy.
"""

from __future__ import annotations

import ast
import os
import pathlib
import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool
from spintropy import parfor
from spintropy.examples.fundamentals import grad_sandw_column as module
from spintropy.examples.fundamentals.grad_sandw_column import grad_sandw_column
from spintropy.kernel.utilities import parallel

# Deliberately non-square and unequal, so that a transposed result is a shape error rather than a
# plausible array. NSTEPS is 4, not 3: `durs` is a pair of equals, and at 3 steps linspace puts
# exactly 1e-3 at index 1, an item indistinguishable from `durs` untouched
NSTATES = 5
NSTEPS = 4

# The .m's own literals, from pfg_test_2.m's coherence diagram block
GRADIENT_STRENGTHS = 20 * np.array([1, 1])
SAMPLE_LENGTH = 2.5
GRADIENT_SHAPE_FACTORS = np.array([1, 1])
DURS = np.array([1, 1]) * 1e-3
TIME_AXIS = np.linspace(0, np.sum(DURS), NSTEPS)

# The example that owns this body, on disk. Asserting on a reproduction of a
# call site says nothing about the call site, so the text is parsed.
CALL_SITE = pathlib.Path(module.__file__).with_name('pfg_test_2.py')


def _one_parfor_call(path):
    """The single `parfor(...)` call in a source file, as an AST node."""
    tree = ast.parse(path.read_text(), str(path))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'parfor'
    ]
    assert len(calls) == 1, f'{path.name} should have exactly one parfor call'
    return calls[0]


def _assignments_to(path, name):
    """Every `Assign` in a source file whose target text mentions `name`."""
    tree = ast.parse(path.read_text(), str(path))
    return [
        (ast.unparse(target), ast.unparse(node.value))
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if name in ast.unparse(target)
    ]


def _fake_column(g_durs):
    """A column encoding the state index and both gradient durations.

    Real part is the one-based state index, imaginary part is the scanned
    second duration in milliseconds. The first duration is returned too, so a
    body that scanned the wrong element is visible.
    """
    body = np.arange(1, NSTATES + 1, dtype=complex) + 1j * g_durs[1] * 1e3
    return body.reshape(NSTATES, 1)


def _column_stand_in(time_idx, durs, time_axis, block):
    """A stand-in with the real body's transport shape: one column out.

    Used only where the PARALLEL path is being exercised. The real body cannot
    serve there: the pool's workers re-import every module from disk, so a
    monkeypatched `grad_sandw` in this process would not reach them and the
    real one would run a simulation (tests/conftest.py).
    """
    durations_temp = durs.copy()
    durations_temp[1] = time_axis[time_idx]
    return block[:, time_idx] * (1.0 + np.sum(durations_temp))


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `grad_sandw` replaced, recording what it was handed."""

    seen: list[tuple] = []

    def fake_grad_sandw(spin_system, L, rho, P, g_amps, s_len, g_durs, s_facs):
        # The durations array is recorded as handed, NOT copied: whether it is
        # the broadcast itself or a copy of it is the thing under test.
        seen.append((spin_system, L, rho, P, g_amps, s_len, g_durs, s_facs))
        return _fake_column(g_durs)

    monkeypatch.setattr(module, 'grad_sandw', fake_grad_sandw)
    return seen


@pytest.fixture
def broadcast():
    """The exact tuple pfg_test_2.py hands parfor, at test scale."""
    spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'inter': {'magnet': 5.9}}
    # Neither symmetric nor real, and H is not P: an identity would hide a
    # transpose, a real matrix would hide a conjugation, and two matrices that
    # differed only by a scalar would hide a swapped argument.
    H = sps.csc_matrix(np.arange(1, NSTATES**2 + 1, dtype=complex).reshape(NSTATES, NSTATES) + 1j)
    rho = np.linspace(0.1, 0.9, NSTATES).reshape(NSTATES, 1)
    P = sps.csc_matrix(1j * np.arange(NSTATES**2, 0, -1, dtype=complex).reshape(NSTATES, NSTATES))
    return (
        DURS,
        TIME_AXIS,
        spin_system,
        H,
        rho,
        P,
        GRADIENT_STRENGTHS,
        SAMPLE_LENGTH,
        GRADIENT_SHAPE_FACTORS,
    )


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(grad_sandw_column)) is grad_sandw_column

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert grad_sandw_column.__qualname__ == 'grad_sandw_column'
        assert grad_sandw_column.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self, broadcast):
        assert parallel._refuse_unpicklable(grad_sandw_column, broadcast)

    def test_the_sparse_propagator_pickles_on_its_own(self, broadcast):
        """`P` is the element grad_pulse_column's broadcast does not have.

        The fixture is asymmetric and purely imaginary, so the round trip has
        to reproduce the orientation and the sign of the imaginary part, not
        merely the set of values.
        """
        P = broadcast[5]
        assert sps.issparse(P)
        assert np.array_equal(pickle.loads(pickle.dumps(P)).toarray(), P.toarray())
        assert not np.array_equal(P.toarray(), P.toarray().T)
        assert not np.array_equal(P.toarray(), P.toarray().conj())

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        offending: tuple = (DURS, TIME_AXIS, {}, None, None, None, GRADIENT_STRENGTHS, 2.5, lambda t: t)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(grad_sandw_column, offending)
        assert 'must be picklable' in str(caught.value)


class TestOnlyTheSecondDurationIsScanned:
    """pfg_test_2.m writes durations_temp(2), which is Python's index 1."""

    def test_no_scanned_duration_coincides_with_the_nominal_one(self):
        """Fixture guard, and the reason NSTEPS is 4.

        `durs` is [1 1]*1e-3, a pair of EQUALS, so at an item whose scanned
        duration is also 1e-3 the pair handed to `grad_sandw` is bit-identical
        to `durs` untouched -- and to element ZERO having been written instead
        of element one. Every assertion in this class would then pass for three
        different implementations. `linspace(0, 2e-3, 3)` puts exactly that
        value at index 1, which is the index the argument-order test uses;
        `linspace(0, 2e-3, 4)` puts nothing there, and neither does the
        example's own nsteps=1000.
        """
        assert not np.any(np.isclose(TIME_AXIS, DURS[0]))
        assert not np.any(np.isclose(TIME_AXIS, DURS[1]))

    def test_the_scanned_element_is_index_one(self, recorded, broadcast):
        """Item 2, whose time_axis value is neither element of `durs`, so a body
        that wrote element zero, and one that wrote nothing at all, both fail."""
        grad_sandw_column(2, *broadcast)
        g_durs = recorded[0][6]
        assert g_durs[1] == TIME_AXIS[2]
        assert g_durs[0] == DURS[0]
        assert g_durs[1] != DURS[1]

    def test_the_first_duration_keeps_its_nominal_value(self, recorded, broadcast):
        """`durs` is [1 1]*1e-3 and only element two moves (`durations_temp(2)=time_axis(time_idx)`)."""
        for time_idx in range(NSTEPS):
            grad_sandw_column(time_idx, *broadcast)
        assert all(seen[6][0] == DURS[0] for seen in recorded)
        assert [seen[6][1] for seen in recorded] != [DURS[1]] * NSTEPS

    def test_the_durations_pair_still_has_two_elements(self, recorded, broadcast):
        """grad_sandw's own grumble requires exactly two, on both gradients."""
        grad_sandw_column(1, *broadcast)
        assert recorded[0][6].shape == (2,)

    def test_the_broadcast_durations_survive_the_whole_loop(self, recorded, broadcast):
        """`durs.copy()` is what makes this true. Without it the serial path --
        which hands the body the LIVE object -- would corrupt it item by item."""
        durs = broadcast[0]
        before = durs.copy()
        parfor(grad_sandw_column, range(NSTEPS), broadcast, serial=True)
        assert np.array_equal(durs, before)
        assert durs is DURS

    def test_the_copy_is_a_copy_and_not_a_view(self, recorded, broadcast):
        """The recorded durations must not alias the broadcast, or the previous
        assertion would pass for the wrong reason."""
        grad_sandw_column(1, *broadcast)
        assert not np.shares_memory(recorded[0][6], broadcast[0])


class TestTheResultIsAColumn:
    """pfg_test_2.m writes rho_stack(:,time_idx). The colon is FIRST."""

    def test_the_body_returns_a_one_dimensional_vector(self, recorded, broadcast):
        out = grad_sandw_column(1, *broadcast)
        assert out.ndim == 1

    def test_the_vector_length_is_the_state_count_not_the_step_count(self, recorded, broadcast):
        """The two differ here on purpose: 5 states, 4 steps."""
        out = grad_sandw_column(1, *broadcast)
        assert out.shape == (NSTATES,)
        assert out.shape != (NSTEPS,)

    def test_the_call_site_fills_columns_of_the_preallocation(self, recorded, broadcast):
        """The whole call site, reproduced: preallocate, parfor, slice-assign."""
        rho_stack = np.zeros((NSTATES, NSTEPS), dtype=complex)
        columns = parfor(grad_sandw_column, range(NSTEPS), broadcast, serial=True)
        for time_idx in range(NSTEPS):
            rho_stack[:, time_idx] = columns[time_idx]

        expected = np.zeros((NSTATES, NSTEPS), dtype=complex)
        for time_idx in range(NSTEPS):
            expected[:, time_idx] = _fake_column(np.array([DURS[0], TIME_AXIS[time_idx]])).ravel()
        assert np.array_equal(rho_stack, expected)

        # The state index runs down and the scanned duration runs across
        assert np.array_equal(np.real(rho_stack[:, 0]), np.arange(1, NSTATES + 1))
        assert np.array_equal(np.imag(rho_stack[0, :]), TIME_AXIS * 1e3)

    def test_a_row_assignment_of_the_same_result_is_a_shape_error(self, recorded, broadcast):
        """Non-square is what makes the wrong spelling fail loudly instead of quietly."""
        rho_stack = np.zeros((NSTATES, NSTEPS), dtype=complex)
        column = grad_sandw_column(0, *broadcast)
        with pytest.raises(ValueError):
            rho_stack[0, :] = column

    def test_np_array_of_the_result_list_is_the_transpose(self, recorded, broadcast):
        """`rho_stack = np.array(parfor(...))` is the trap, so name its shape."""
        columns = parfor(grad_sandw_column, range(NSTEPS), broadcast, serial=True)
        assert np.array(columns).shape == (NSTEPS, NSTATES)
        assert np.array(columns).shape != (NSTATES, NSTEPS)

    def test_the_complex_preallocation_and_not_the_results_fixes_the_dtype(self, monkeypatch, broadcast):
        """`zeros([length(rho) nsteps],'like',1i)` is complex; trajan needs it to stay so."""
        monkeypatch.setattr(module, 'grad_sandw', lambda *args: np.ones((NSTATES, 1)))
        rho_stack = np.zeros((NSTATES, NSTEPS), dtype=complex)
        columns = parfor(grad_sandw_column, range(NSTEPS), broadcast, serial=True)
        for time_idx in range(NSTEPS):
            rho_stack[:, time_idx] = columns[time_idx]
        assert rho_stack.dtype == np.dtype(complex)
        assert np.array(columns).dtype == np.dtype(float)


class TestTheRealCallSiteWritesColumns:
    """pfg_test_2.py itself, parsed from disk.

    Everything above reproduces the call site inside the test, and a
    reproduction proves nothing about the example: an edit to pfg_test_2.py
    that transposed the coherence diagram would leave every assertion above
    green. The orientation is only pinned by reading the file that carries it.
    """

    def test_the_preallocation_is_states_down_and_steps_across(self):
        """`rho_stack=zeros([length(rho) nsteps],'like',1i)` in pfg_test_2.m.
        States FIRST; `np.zeros((nsteps, len(rho)), ...)` is the transpose."""
        preallocation = ('rho_stack', 'np.zeros((len(rho), nsteps), dtype=complex)')
        assert preallocation in _assignments_to(CALL_SITE, 'rho_stack')

    def test_the_collect_loop_writes_a_column_and_never_a_row(self):
        """`rho_stack(:,time_idx)=` in pfg_test_2.m, the colon FIRST. Exactly
        two assignments, so `rho_stack = np.array(columns)` -- which rebinds
        instead of filling, and transposes while it is at it -- cannot hide."""
        assignments = _assignments_to(CALL_SITE, 'rho_stack')
        assert len(assignments) == 2
        assert ('rho_stack[:, time_idx]', 'columns[time_idx]') in assignments

    def test_the_site_calls_this_body_over_range_nsteps(self):
        """A site that reverted to an inline loop would still plot, and would
        silently lose the parallelism this module exists for."""
        call = _one_parfor_call(CALL_SITE)
        assert ast.unparse(call.args[0]) == 'grad_sandw_column'
        assert ast.unparse(call.args[1]) == 'range(nsteps)'

    def test_the_broadcast_is_the_m_order_of_first_mention(self):
        """The three lines of pfg_test_2.m's loop body, in order. `durations_temp`
        is absent because the body builds it, and `durs` leads because the first
        line, `durations_temp=durs;`, mentions it first -- which is also why it
        has to be copied inside the body."""
        call = _one_parfor_call(CALL_SITE)
        assert [ast.unparse(element) for element in call.args[2].elts] == [
            'durs',
            'time_axis',
            'spin_system',
            'H',
            'rho',
            'P',
            'gradient_strengths',
            'sample_length',
            'gradient_shape_factors',
        ]

    def test_the_site_passes_no_keyword_at_all(self):
        """No `reduction=`, no `initial=`, no `serial=`, and `chunksize` left at
        its default: pfg_test_2.m's loop is the plain `parfor time_idx=1:nsteps`
        form, and no timing was taken here that could justify a chunk size."""
        assert [word.arg for word in _one_parfor_call(CALL_SITE).keywords] == []


class TestTheMatlabArgumentsAreFaithful:
    """The `grad_sandw` call of pfg_test_2.m, argument by argument. Eight of them, not seven."""

    def test_the_positional_order_matches_the_m(self, recorded, broadcast):
        """spin_system, H, rho, P, g_amps, s_len, g_durs, s_facs.

        The last assertion is only discriminating because TIME_AXIS[1] is not
        1e-3: at NSTEPS=3 it would be, and `[DURS[0], TIME_AXIS[1]]` would then
        equal `DURS` itself, so the pair would match for a body that scanned the
        wrong element and for a body that scanned nothing.
        """
        grad_sandw_column(1, *broadcast)
        spin_system, H, rho, P, g_amps, s_len, g_durs, s_facs = recorded[0]
        assert spin_system is broadcast[2]
        assert H is broadcast[3]
        assert P is broadcast[5]
        assert g_amps is broadcast[6]
        assert s_len == SAMPLE_LENGTH
        assert s_facs is broadcast[8]
        assert np.array_equal(g_durs, [DURS[0], TIME_AXIS[1]])
        assert not np.array_equal(g_durs, DURS)

    def test_the_callee_takes_eight_arguments_not_seven(self, recorded, broadcast):
        """The whole case against merging with grad_pulse_column."""
        grad_sandw_column(0, *broadcast)
        assert len(recorded[0]) == 8

    def test_the_state_vector_arrives_ravelled(self, recorded, broadcast):
        """The example's `rho` is a 2-D (nstates, 1) column; grad_sandw gets a vector."""
        grad_sandw_column(0, *broadcast)
        rho_seen = recorded[0][2]
        assert broadcast[4].shape == (NSTATES, 1)
        assert rho_seen.ndim == 1
        assert np.array_equal(rho_seen, broadcast[4].ravel())

    def test_the_body_hands_the_kernel_a_view_of_the_broadcast(self, recorded, broadcast):
        """`rho.ravel()` inside the body is a VIEW, not a copy.

        `np.shares_memory(rho.ravel(), rho)` written here would be a fact about
        numpy -- the test's own ravel() call, not the body's -- and would hold
        whatever the body did. The array the BODY passed on is the one that
        matters, so that is the one checked. `flatten()` in the body's place
        copies and fails here.
        """
        grad_sandw_column(0, *broadcast)
        assert np.shares_memory(recorded[0][2], broadcast[4])

    def test_the_broadcast_is_untouched_by_the_whole_loop(self, recorded, broadcast):
        """A body that wrote through that view would poison the broadcast for
        every later item on the serial path, which is the path that hands the
        body the live object."""
        rho = broadcast[4]
        before = rho.copy()
        parfor(grad_sandw_column, range(NSTEPS), broadcast, serial=True)
        assert np.array_equal(rho, before)

    def test_a_kernel_that_wrote_through_the_view_would_be_caught(self, monkeypatch, broadcast):
        """Positive control on the assertion above.

        With a non-mutating stand-in, `np.array_equal(rho, before)` stays green
        whatever the body hands over, so on its own it is not evidence. Give
        the kernel a write-through and the broadcast IS damaged, which proves
        both that the detector fires and that the aliasing is real.
        """

        def hostile_grad_sandw(spin_system, L, rho, P, g_amps, s_len, g_durs, s_facs):
            rho[:] = 0.0
            return _fake_column(g_durs)

        monkeypatch.setattr(module, 'grad_sandw', hostile_grad_sandw)
        rho = broadcast[4]
        before = rho.copy()
        parfor(grad_sandw_column, range(NSTEPS), broadcast, serial=True)
        assert not np.array_equal(rho, before)
        assert np.array_equal(rho, np.zeros_like(rho))


class TestTheCallSiteTakesNoReduction:
    """An index-assign site returns the plain list: no reduction, no initial."""

    def test_the_plain_list_comes_back_in_item_order(self, recorded, broadcast):
        columns = parfor(grad_sandw_column, range(NSTEPS), broadcast, serial=True)
        assert isinstance(columns, list)
        assert len(columns) == NSTEPS
        assert np.array_equal([np.imag(column[0]) for column in columns], TIME_AXIS * 1e3)

    def test_initial_without_a_reduction_is_refused(self, recorded, broadcast):
        """parallel.py's _grumble: passing the preallocation as `initial` here
        would be a category error, and it is rejected rather than accepted."""
        rho_stack = np.zeros((NSTATES, NSTEPS), dtype=complex)
        with pytest.raises(ValueError) as caught:
            parfor(grad_sandw_column, range(NSTEPS), broadcast, serial=True, initial=rho_stack)
        assert 'meaningless without a reduction' in str(caught.value)


@needs_a_pool
class TestBothPathsProduceTheSameColumns:
    """Item-order collection, so the two paths agree exactly, not approximately."""

    def test_both_paths_return_the_same_columns_in_the_same_order(self):
        block = np.arange(NSTATES * NSTEPS, dtype=complex).reshape(NSTATES, NSTEPS)
        serial = parfor(_column_stand_in, range(NSTEPS), (DURS, TIME_AXIS, block), serial=True)
        concurrent = parfor(_column_stand_in, range(NSTEPS), (DURS, TIME_AXIS, block), serial=False)
        assert len(serial) == len(concurrent) == NSTEPS
        for one, other in zip(serial, concurrent):
            assert np.array_equal(one, other)

    def test_both_paths_fill_the_same_non_square_stack(self):
        """The collect loop is where a transpose would appear, so assemble on both."""
        block = np.arange(NSTATES * NSTEPS, dtype=complex).reshape(NSTATES, NSTEPS)
        stacks = []
        for serial in (True, False):
            stack = np.zeros((NSTATES, NSTEPS), dtype=complex)
            columns = parfor(_column_stand_in, range(NSTEPS), (DURS, TIME_AXIS, block), serial=serial)
            for time_idx in range(NSTEPS):
                stack[:, time_idx] = columns[time_idx]
            stacks.append(stack)
        assert stacks[0].shape == (NSTATES, NSTEPS)
        assert np.array_equal(stacks[0], stacks[1])

        # Derived without the assembly loop: entry (i, j) is block's (i, j) scaled by
        # 1 + sum([durs[0], time_axis[j]]), spelled as the stand-in spells it so that the two agree to
        # the last bit; 5 by 4 is not square, so a transposed or out-of-order assembly cannot pass
        scales = np.array([1.0 + np.sum(np.array([DURS[0], moment])) for moment in TIME_AXIS])
        expected = block * scales
        assert np.array_equal(stacks[0], expected)
        assert np.array_equal(stacks[1], expected)

    def test_neither_path_damages_the_shared_durations(self):
        """The copy inside the body is what keeps this true on BOTH paths: the
        serial one sees the live array, the parallel one an unpickled clone."""
        block = np.arange(NSTATES * NSTEPS, dtype=complex).reshape(NSTATES, NSTEPS)
        before = DURS.copy()
        parfor(_column_stand_in, range(NSTEPS), (DURS, TIME_AXIS, block), serial=True)
        parfor(_column_stand_in, range(NSTEPS), (DURS, TIME_AXIS, block), serial=False)
        assert np.array_equal(DURS, before)

    def test_the_parallel_path_was_really_taken(self):
        """Guard against this class passing vacuously.

        Had parfor fallen back to the serial path there would be no session
        pool and no installed payload, and the comparisons above would be one
        path run twice.
        """
        block = np.arange(NSTATES * NSTEPS, dtype=complex).reshape(NSTATES, NSTEPS)
        parfor(_column_stand_in, range(NSTEPS), (DURS, TIME_AXIS, block), serial=False)
        assert parallel._POOL is not None
        assert parallel._POOL_WIDTH > 1
        assert parallel._INSTALLED is not None
        assert os.getpid() not in parallel._INSTALLED[1]


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError a long way into a run."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(grad_sandw_column).parameters)
        assert names == [
            'time_idx',
            'durs',
            'time_axis',
            'spin_system',
            'H',
            'rho',
            'P',
            'gradient_strengths',
            'sample_length',
            'gradient_shape_factors',
        ]

    def test_the_module_defines_exactly_one_function_of_its_own(self):
        """One function per distinct .m loop-body text, and no accidental
        acquisition of the single-gradient sibling's callee."""
        own = [
            name
            for name, obj in vars(module).items()
            if callable(obj) and getattr(obj, '__module__', None) == module.__name__
        ]
        assert own == ['grad_sandw_column']
        assert 'grad_pulse' not in vars(module)
        assert 'grad_pulse_column' not in vars(module)
