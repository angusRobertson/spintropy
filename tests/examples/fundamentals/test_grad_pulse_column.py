"""Contract tests for examples/fundamentals/grad_pulse_column.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and pickle
cannot find it. So the first property that matters is not what the body
computes -- `grad_pulse()` is tested elsewhere, and running it here would drag
in `evolution()` and `carrier()` for every one of 100 items -- but that the
body and everything the call site broadcasts to it **survive the transport
parfor needs**.

The second property is the ORIENTATION of the result. pfg_test_1.m
preallocates `zeros([length(rho) nsteps])` and its `parfor` loop writes
`rho_stack(:,t_idx)`: the colon is in the FIRST subscript, so the body
produces a COLUMN. A body that returned a row, or a call site that wrote
`rho_stack[t_idx, :]`, would transpose the trajectory and `trajan()` would
plot a coherence-order diagram of the wrong axis. Whether it does so quietly
is only a question of shape -- at the example's own 64 states by 100 steps the
transposed write raises, but where the two counts matched it would be silent.
Every orientation assertion here therefore runs on a deliberately NON-SQUARE
array -- 5 states by 3 steps -- so that a transpose cannot hide behind a
square shape.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too, including the sparse
  Liouvillian;
- the result is one-dimensional and its length is the STATE count, not the
  step count;
- a reproduction of the call site fills COLUMNS of its preallocation, and the
  two wrong spellings -- a row assignment, and `np.array(parfor(...))` -- are
  shown to be wrong rather than asserted to be;
- pfg_test_1.py ITSELF, read from disk rather than reproduced, preallocates
  states-by-steps and writes `rho_stack[:, t_idx]`. A reproduced call site
  proves nothing about the example, so the real one is parsed;
- the complex preallocation, not the results, fixes the dtype;
- `grad_pulse` receives `time_axis[t_idx]` as its duration, in the .m's
  argument order, with the state vector ravelled;
- the broadcast state vector is not mutated, and the array the body hands
  `grad_pulse` really is a VIEW of it -- so the no-mutation assertion is armed
  rather than merely green, which a positive control demonstrates;
- an index-assign site takes NEITHER `reduction=` nor `initial=`, at the real
  call site as well as in the reproduction;
- a lambda written in the body's place is still refused -- the guard on the
  premise.

Coverage: the transport contract and the column orientation.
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
from spintropy.examples.fundamentals import grad_pulse_column as module
from spintropy.examples.fundamentals.grad_pulse_column import grad_pulse_column
from spintropy.kernel.utilities import parallel

# Deliberately non-square, and deliberately unequal to each other, so that a
# transposed result is a shape error rather than a plausible-looking array.
NSTATES = 5
NSTEPS = 3

# The .m's own literals, from pfg_test_1.m's homospoil block
DELTA_STEP = 2e-7
TIME_AXIS = np.arange(NSTEPS) * DELTA_STEP
GRADIENT_STRENGTH = 20
SAMPLE_LENGTH = 1.5
GRADIENT_SHAPE_FACTOR = 1

# The example that owns this body, on disk. Asserting on a reproduction of a
# call site says nothing about the call site, so the text is parsed.
CALL_SITE = pathlib.Path(module.__file__).with_name('pfg_test_1.py')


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


def _fake_column(g_dur):
    """A column encoding both the state index and the duration it was given.

    Real part is the one-based state index, imaginary part is the duration in
    units of 1e-7 s. A transposed result, or an out-of-order collection, is
    then visible in one component or the other.
    """
    return (np.arange(1, NSTATES + 1, dtype=complex) + 1j * g_dur * 1e7).reshape(NSTATES, 1)


def _column_stand_in(t_idx, time_axis, block):
    """A stand-in with the real body's transport shape: one column out.

    Used only where the PARALLEL path is being exercised. The real body cannot
    serve there: the pool's workers re-import every module from disk, so a
    monkeypatched `grad_pulse` in this process would not reach them and the
    real one would run a simulation (tests/conftest.py).
    """
    return block[:, t_idx] * (1.0 + time_axis[t_idx])


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `grad_pulse` replaced, recording what it was handed."""

    seen: list[tuple] = []

    def fake_grad_pulse(spin_system, L, rho, g_amp, s_len, g_dur, s_fac):
        seen.append((spin_system, L, rho, g_amp, s_len, g_dur, s_fac))
        return _fake_column(g_dur)

    monkeypatch.setattr(module, 'grad_pulse', fake_grad_pulse)
    return seen


@pytest.fixture
def broadcast():
    """The exact tuple pfg_test_1.py hands parfor, at test scale."""
    spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'inter': {'magnet': 5.9}}
    # Neither symmetric nor real: an identity would hide a transpose and a real
    # matrix would hide a conjugation anywhere in the round trip.
    L = sps.csc_matrix(np.arange(1, NSTATES**2 + 1, dtype=complex).reshape(NSTATES, NSTATES) + 1j)
    rho = np.linspace(0.1, 0.9, NSTATES).reshape(NSTATES, 1)
    return (TIME_AXIS, spin_system, L, rho, GRADIENT_STRENGTH, SAMPLE_LENGTH, GRADIENT_SHAPE_FACTOR)


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(grad_pulse_column)) is grad_pulse_column

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert grad_pulse_column.__qualname__ == 'grad_pulse_column'
        assert grad_pulse_column.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self, broadcast):
        assert parallel._refuse_unpicklable(grad_pulse_column, broadcast)

    def test_the_sparse_liouvillian_pickles_on_its_own(self, broadcast):
        """`L` is the one broadcast element that is not a plain array.

        The fixture is asymmetric and complex, so the round trip has to
        reproduce the orientation and the sign of the imaginary part, not
        merely the set of values.
        """
        L = broadcast[2]
        assert sps.issparse(L)
        assert np.array_equal(pickle.loads(pickle.dumps(L)).toarray(), L.toarray())
        assert not np.array_equal(L.toarray(), L.toarray().T)
        assert not np.array_equal(L.toarray(), L.toarray().conj())

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        offending: tuple = (TIME_AXIS, {}, None, None, 20, 1.5, lambda t: t)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(grad_pulse_column, offending)
        assert 'must be picklable' in str(caught.value)


class TestTheResultIsAColumn:
    """pfg_test_1.m writes rho_stack(:,t_idx). The colon is FIRST."""

    def test_the_body_returns_a_one_dimensional_vector(self, recorded, broadcast):
        out = grad_pulse_column(1, *broadcast)
        assert out.ndim == 1

    def test_the_vector_length_is_the_state_count_not_the_step_count(self, recorded, broadcast):
        """The two differ here on purpose: 5 states, 3 steps."""
        out = grad_pulse_column(1, *broadcast)
        assert out.shape == (NSTATES,)
        assert out.shape != (NSTEPS,)

    def test_the_call_site_fills_columns_of_the_preallocation(self, recorded, broadcast):
        """The whole call site, reproduced: preallocate, parfor, slice-assign."""
        rho_stack = np.zeros((NSTATES, NSTEPS), dtype=complex)
        columns = parfor(grad_pulse_column, range(NSTEPS), broadcast, serial=True)
        for t_idx in range(NSTEPS):
            rho_stack[:, t_idx] = columns[t_idx]

        expected = np.zeros((NSTATES, NSTEPS), dtype=complex)
        for t_idx in range(NSTEPS):
            expected[:, t_idx] = _fake_column(TIME_AXIS[t_idx]).ravel()
        assert np.array_equal(rho_stack, expected)

        # The state index runs down and the duration runs across
        assert np.array_equal(np.real(rho_stack[:, 0]), np.arange(1, NSTATES + 1))
        assert np.array_equal(np.imag(rho_stack[0, :]), TIME_AXIS * 1e7)

    def test_a_row_assignment_of_the_same_result_is_a_shape_error(self, recorded, broadcast):
        """Non-square is what makes the wrong spelling fail loudly instead of quietly."""
        rho_stack = np.zeros((NSTATES, NSTEPS), dtype=complex)
        column = grad_pulse_column(0, *broadcast)
        with pytest.raises(ValueError):
            rho_stack[0, :] = column

    def test_np_array_of_the_result_list_is_the_transpose(self, recorded, broadcast):
        """`rho_stack = np.array(parfor(...))` is the trap, so name its shape."""
        columns = parfor(grad_pulse_column, range(NSTEPS), broadcast, serial=True)
        assert np.array(columns).shape == (NSTEPS, NSTATES)
        assert np.array(columns).shape != (NSTATES, NSTEPS)

    def test_the_complex_preallocation_and_not_the_results_fixes_the_dtype(self, monkeypatch, broadcast):
        """`zeros([length(rho) nsteps],'like',1i)` is complex; trajan needs it to stay so."""
        monkeypatch.setattr(module, 'grad_pulse', lambda *args: np.ones((NSTATES, 1)))
        rho_stack = np.zeros((NSTATES, NSTEPS), dtype=complex)
        columns = parfor(grad_pulse_column, range(NSTEPS), broadcast, serial=True)
        for t_idx in range(NSTEPS):
            rho_stack[:, t_idx] = columns[t_idx]
        assert rho_stack.dtype == np.dtype(complex)
        assert np.array(columns).dtype == np.dtype(float)


class TestTheRealCallSiteWritesColumns:
    """pfg_test_1.py itself, parsed from disk.

    Everything above reproduces the call site inside the test, and a
    reproduction proves nothing about the example: an edit to pfg_test_1.py
    that transposed the trajectory would leave every assertion above green.
    The orientation is only pinned by reading the file that has to carry it.
    """

    def test_the_preallocation_is_states_down_and_steps_across(self):
        """`rho_stack=zeros([length(rho) nsteps],'like',1i)` in pfg_test_1.m.
        States FIRST; `np.zeros((nsteps, len(rho)), ...)` is the transpose."""
        preallocation = ('rho_stack', 'np.zeros((len(rho), nsteps), dtype=complex)')
        assert preallocation in _assignments_to(CALL_SITE, 'rho_stack')

    def test_the_collect_loop_writes_a_column_and_never_a_row(self):
        """`rho_stack(:,t_idx)=` in pfg_test_1.m, the colon FIRST. Exactly two
        assignments, so `rho_stack = np.array(columns)` -- which rebinds instead
        of filling, and transposes while it is at it -- cannot hide here."""
        assignments = _assignments_to(CALL_SITE, 'rho_stack')
        assert len(assignments) == 2
        assert ('rho_stack[:, t_idx]', 'columns[t_idx]') in assignments

    def test_the_site_calls_this_body_over_range_nsteps(self):
        """A site that reverted to an inline loop would still plot, and would
        silently lose the parallelism this module exists for."""
        call = _one_parfor_call(CALL_SITE)
        assert ast.unparse(call.args[0]) == 'grad_pulse_column'
        assert ast.unparse(call.args[1]) == 'range(nsteps)'

    def test_the_broadcast_is_the_m_order_of_first_mention(self):
        """The `duration=...` line of pfg_test_1.m's loop, then its `grad_pulse`
        call. `duration` is absent because the loop item is what computes it."""
        call = _one_parfor_call(CALL_SITE)
        assert [ast.unparse(element) for element in call.args[2].elts] == [
            'time_axis',
            'spin_system',
            'L',
            'rho',
            'gradient_strength',
            'sample_length',
            'gradient_shape_factor',
        ]

    def test_the_site_passes_no_keyword_at_all(self):
        """No `reduction=`, no `initial=`, no `serial=`, and `chunksize` left at
        its default: pfg_test_1.m's loop is the plain `parfor t_idx=1:nsteps` form,
        and no timing was taken here that could justify a chunk size."""
        assert [word.arg for word in _one_parfor_call(CALL_SITE).keywords] == []


class TestTheMatlabArgumentsAreFaithful:
    """The body of pfg_test_1.m's `parfor` loop, argument by argument."""

    def test_the_duration_is_time_axis_at_this_item(self, recorded, broadcast):
        """`duration=time_axis(t_idx)` -- item t_idx, not the whole axis."""
        grad_pulse_column(2, *broadcast)
        assert recorded[0][5] == TIME_AXIS[2]

    def test_the_positional_order_matches_the_m(self, recorded, broadcast):
        """spin_system, L, rho, g_amp, s_len, g_dur, s_fac -- the `grad_pulse` call of pfg_test_1.m."""
        grad_pulse_column(1, *broadcast)
        spin_system, L, rho, g_amp, s_len, g_dur, s_fac = recorded[0]
        assert spin_system is broadcast[1]
        assert L is broadcast[2]
        assert g_amp == GRADIENT_STRENGTH
        assert s_len == SAMPLE_LENGTH
        assert g_dur == TIME_AXIS[1]
        assert s_fac == GRADIENT_SHAPE_FACTOR

    def test_the_state_vector_arrives_ravelled(self, recorded, broadcast):
        """The example's `rho` is a 2-D (nstates, 1) column; grad_pulse gets a vector."""
        grad_pulse_column(0, *broadcast)
        rho_seen = recorded[0][2]
        assert broadcast[3].shape == (NSTATES, 1)
        assert rho_seen.ndim == 1
        assert np.array_equal(rho_seen, broadcast[3].ravel())

    def test_the_body_hands_the_kernel_a_view_of_the_broadcast(self, recorded, broadcast):
        """`rho.ravel()` inside the body is a VIEW, not a copy.

        `np.shares_memory(rho.ravel(), rho)` written here would be a fact about
        numpy -- the test's own ravel() call, not the body's -- and would hold
        whatever the body did. The array the BODY passed on is the one that
        matters, so that is the one checked. `flatten()` in the body's place
        copies and fails here.
        """
        grad_pulse_column(0, *broadcast)
        assert np.shares_memory(recorded[0][2], broadcast[3])

    def test_the_broadcast_is_untouched_by_the_whole_loop(self, recorded, broadcast):
        """A body that wrote through that view would poison the broadcast for
        every later item on the serial path, which is the path that hands the
        body the live object."""
        rho = broadcast[3]
        before = rho.copy()
        parfor(grad_pulse_column, range(NSTEPS), broadcast, serial=True)
        assert np.array_equal(rho, before)

    def test_a_kernel_that_wrote_through_the_view_would_be_caught(self, monkeypatch, broadcast):
        """Positive control on the assertion above.

        With a non-mutating stand-in, `np.array_equal(rho, before)` stays green
        whatever the body hands over, so on its own it is not evidence. Give
        the kernel a write-through and the broadcast IS damaged, which proves
        both that the detector fires and that the aliasing is real.
        """

        def hostile_grad_pulse(spin_system, L, rho, g_amp, s_len, g_dur, s_fac):
            rho[:] = 0.0
            return _fake_column(g_dur)

        monkeypatch.setattr(module, 'grad_pulse', hostile_grad_pulse)
        rho = broadcast[3]
        before = rho.copy()
        parfor(grad_pulse_column, range(NSTEPS), broadcast, serial=True)
        assert not np.array_equal(rho, before)
        assert np.array_equal(rho, np.zeros_like(rho))


class TestTheCallSiteTakesNoReduction:
    """An index-assign site returns the plain list: no reduction, no initial."""

    def test_the_plain_list_comes_back_in_item_order(self, recorded, broadcast):
        columns = parfor(grad_pulse_column, range(NSTEPS), broadcast, serial=True)
        assert isinstance(columns, list)
        assert len(columns) == NSTEPS
        assert np.array_equal([np.imag(column[0]) for column in columns], TIME_AXIS * 1e7)

    def test_initial_without_a_reduction_is_refused(self, recorded, broadcast):
        """parallel.py's _grumble: passing the preallocation as `initial` here
        would be a category error, and it is rejected rather than accepted."""
        rho_stack = np.zeros((NSTATES, NSTEPS), dtype=complex)
        with pytest.raises(ValueError) as caught:
            parfor(grad_pulse_column, range(NSTEPS), broadcast, serial=True, initial=rho_stack)
        assert 'meaningless without a reduction' in str(caught.value)


@needs_a_pool
class TestBothPathsProduceTheSameColumns:
    """Item-order collection, so the two paths agree exactly, not approximately."""

    def test_both_paths_return_the_same_columns_in_the_same_order(self):
        block = np.arange(NSTATES * NSTEPS, dtype=complex).reshape(NSTATES, NSTEPS)
        serial = parfor(_column_stand_in, range(NSTEPS), (TIME_AXIS, block), serial=True)
        concurrent = parfor(_column_stand_in, range(NSTEPS), (TIME_AXIS, block), serial=False)
        assert len(serial) == len(concurrent) == NSTEPS
        for one, other in zip(serial, concurrent):
            assert np.array_equal(one, other)

    def test_both_paths_fill_the_same_non_square_stack(self):
        """The collect loop is where a transpose would appear, so assemble on both."""
        block = np.arange(NSTATES * NSTEPS, dtype=complex).reshape(NSTATES, NSTEPS)
        stacks = []
        for serial in (True, False):
            stack = np.zeros((NSTATES, NSTEPS), dtype=complex)
            columns = parfor(_column_stand_in, range(NSTEPS), (TIME_AXIS, block), serial=serial)
            for t_idx in range(NSTEPS):
                stack[:, t_idx] = columns[t_idx]
            stacks.append(stack)
        assert stacks[0].shape == (NSTATES, NSTEPS)
        assert np.array_equal(stacks[0], stacks[1])

        # Derived without the assembly loop: entry (i, j) is block's (i, j) scaled by 1 + time_axis[j].
        # Agreeing with this, not only with each other, shows both paths are right; 5 by 3 is not
        # square, so neither a transposed assembly nor an out-of-order collection can pass
        expected = block * (1.0 + TIME_AXIS)
        assert np.array_equal(stacks[0], expected)
        assert np.array_equal(stacks[1], expected)

    def test_the_parallel_path_was_really_taken(self):
        """Guard against this class passing vacuously.

        Had parfor fallen back to the serial path there would be no session
        pool and no installed payload, and the two comparisons above would be
        one path run twice.
        """
        block = np.arange(NSTATES * NSTEPS, dtype=complex).reshape(NSTATES, NSTEPS)
        parfor(_column_stand_in, range(NSTEPS), (TIME_AXIS, block), serial=False)
        assert parallel._POOL is not None
        assert parallel._POOL_WIDTH > 1
        assert parallel._INSTALLED is not None
        assert os.getpid() not in parallel._INSTALLED[1]


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError a long way into a run."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        import inspect

        names = list(inspect.signature(grad_pulse_column).parameters)
        assert names == [
            't_idx',
            'time_axis',
            'spin_system',
            'L',
            'rho',
            'gradient_strength',
            'sample_length',
            'gradient_shape_factor',
        ]

    def test_the_module_defines_exactly_one_function_of_its_own(self):
        """One function per distinct .m loop-body text, and no accidental
        acquisition of the gradient-sandwich sibling's callee."""
        own = [
            name
            for name, obj in vars(module).items()
            if callable(obj) and getattr(obj, '__module__', None) == module.__name__
        ]
        assert own == ['grad_pulse_column']
        assert 'grad_sandw' not in vars(module)
        assert 'grad_sandw_column' not in vars(module)
