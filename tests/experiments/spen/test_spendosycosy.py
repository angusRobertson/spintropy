"""Serial-vs-parallel equivalence for the spendosycosy readout loop.

The parfor in ``spendosycosy.m`` is a bare ``parfor m=1:parameters.nloops``
over the readout loops of an ultrafast 3D DOSY-COSY experiment. ``spendosycosy``
runs it through the house ``parfor()`` motif, so ``_spendosycosy_algorithm`` is the
only copy of the loop text there is and the two paths cannot drift in
*source*. What they could still do is disagree *numerically*, and that is
what these tests pin -- the requirement that single-threaded and
parallelised results be confirmed equal.

``loop_stack{m}`` is a sliced input in MATLAB, so each worker receives only
its own iteration's slice. ``spendosycosy`` passes the slices as the parfor's items
and keeps them out of the broadcast, which every worker unpickles whole.
``TestEachWorkerReceivesOnlyItsOwnLoopStart`` runs the whole sequence through
the real ``imaging()`` context at a toy size and pins that.
``TestTheLoopStartsAreTheSlicedInputOfTheM`` holds the call to the .m's own
classification of its parfor variables, read by hand, and counts on the real
parallel path the bytes that each added loop start sends to the pool.

The body has no expensive inner call to stand in for: its whole cost is the
detection and the propagation step inside its acquisition loop. So instead of
a monkeypatched physics stub these tests use real operands at the smallest
size that exercises the loop -- an 8-dimensional Fokker-Planck space, four
acquisition points, three COSY points, six readout loops. At that size BLAS
runs single-threaded on both paths, so the equality assertions are exact
rather than approximate.

Most fixtures additionally use complex operands whose real and imaginary
parts are small integers. Every product and sum the body forms is then exact
in float64, which makes the closed-form comparison in
``TestTheBodyTransliteratesTheSource`` a statement about the algorithm rather
than about rounding.

This loop has **no reduction variable**: the ``.m`` writes a sliced output,
``fid(:,:,m)=local_fid``, so ``parfor()`` is called without ``reduction=`` or
``initial=`` and the reduction assertions do not apply here.

The two chirp pulses before the loop are ``rho=shaped_pulse_xy(...)`` in the
``.m``, calls that ask for the final state alone, so nothing either pulse makes
per slice outlives it. ``TestThePulsesKeepNothingForTheReadout`` pins that at
the call site and by the memory still referenced when the readout starts,
which must not grow with the number of slices in the chirps.

Coverage: the loop body and its two paths, the call site's items and
broadcast, and what the pulses before the loop ask for and leave behind. The
numbers the pulse sequence computes before the loop are verified by the corpus
example ``nmr_spen/ufdosycosy_2spin.py``, not here.
"""

from __future__ import annotations

import gc
from multiprocessing.reduction import ForkingPickler
import os
import pickle
import tracemalloc

import numpy as np
from conftest import needs_a_pool as _needs_a_pool
import pytest
import scipy.sparse as sps

from spintropy import assume, chirp_pulse, imaging, parfor, shaped_pulse_xy, spendosycosy, state
from spintropy.experiments.spen import spendosycosy as spendosycosy_module
from spintropy.experiments.spen.spendosycosy import _grumble, _spendosycosy_algorithm
from spintropy.tests.lib.test_spin_system import test_spin_system

# The cross-path tests need a real pool, or parfor() falls back to this process and they skip;
# conftest.py owns the one test of whether parfor() can reach its parallel path here
needs_a_pool = _needs_a_pool

# Toy problem dimensions: small enough for single-threaded BLAS, large enough
# that every index in the .m loop is exercised at least twice
DIM = 8
NLOOPS = 6
NPOINTS1 = 4
NPOINTS2 = 3


def _integer_complex(rng, shape):
    """Complex array whose real and imaginary parts are small integers."""
    real = rng.integers(-3, 4, size=shape).astype(float)
    imag = rng.integers(-3, 4, size=shape).astype(float)
    return real + 1j * imag


def _float_complex(rng, shape):
    """Complex array of ordinary floating-point noise."""
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _operands(enable=(), coil_format='dense', kind='integer', seed=20260728):
    """Build one set of loop operands: spin_system, parameters, loop_stack, P."""
    rng = np.random.default_rng(seed)
    draw = _integer_complex if kind == 'integer' else _float_complex
    spin_system = {'sys': {'enable': list(enable)}}
    coil = draw(rng, DIM)
    if coil_format == 'sparse':
        coil = sps.csc_matrix(coil.reshape(-1, 1))
    parameters = {
        'npoints1': NPOINTS1,
        'npoints2': NPOINTS2,
        'nloops': NLOOPS,
        'coil': coil,
    }
    loop_stack = [draw(rng, (DIM, NPOINTS2)) for _ in range(NLOOPS)]
    P = draw(rng, (DIM, DIM))
    return spin_system, parameters, loop_stack, P


def _closed_form_slice(m, loop_stack, parameters, P):
    """The .m loop body written independently: local_fid(n,:) = coil' * P^n * stack."""
    coil = parameters['coil']
    coil_row = coil.conj().T
    local_fid = np.zeros((NPOINTS1, NPOINTS2), dtype=complex)
    for n in range(NPOINTS1):
        advanced = np.linalg.matrix_power(P, n) @ loop_stack[m]
        det = coil_row @ advanced
        det = det.toarray() if hasattr(det, 'toarray') else np.asarray(det)
        local_fid[n, :] = det.ravel()
    return local_fid


# Worker-side record of which process called to_cpu, used to prove that the
# parallel path really runs in a worker rather than falling back to this process
_TO_CPU_CALLER_PIDS: list = []


def _recording_to_cpu(x):
    """Stand-in for the module's to_cpu: a no-op that records its caller's pid."""
    _TO_CPU_CALLER_PIDS.append(os.getpid())
    return x


class TestTheTwoPathsAgree:
    """The same body object, run either way, returns the same numbers."""

    @needs_a_pool
    def test_serial_and_parallel_are_identical_on_exact_operands(self):
        spin_system, parameters, loop_stack, P = _operands()
        broadcast = (spin_system, parameters, P)
        serial = parfor(_spendosycosy_algorithm, loop_stack, broadcast, serial=True)
        concurrent = parfor(_spendosycosy_algorithm, loop_stack, broadcast, serial=False)
        assert len(serial) == len(concurrent) == NLOOPS
        for m in range(NLOOPS):
            assert serial[m].shape == (NPOINTS1, NPOINTS2)
            assert serial[m].dtype == np.dtype(complex)
            assert np.array_equal(serial[m], concurrent[m])

    @needs_a_pool
    def test_serial_and_parallel_are_identical_on_floating_point_operands(self):
        """Exact equality, not a tolerance: both paths run the same numpy calls."""
        spin_system, parameters, loop_stack, P = _operands(kind='float')
        broadcast = (spin_system, parameters, P)
        serial = parfor(_spendosycosy_algorithm, loop_stack, broadcast, serial=True)
        concurrent = parfor(_spendosycosy_algorithm, loop_stack, broadcast, serial=False)
        for m in range(NLOOPS):
            assert np.array_equal(serial[m], concurrent[m])

    @needs_a_pool
    def test_the_gpu_branch_agrees_across_the_paths_and_with_the_cpu_branch(self):
        """The .m's move-to-GPU branch on the CPU backend, where to_gpu/to_cpu are no-ops."""
        _, cpu_parameters, cpu_stack, cpu_P = _operands()
        cpu_system: dict = {'sys': {'enable': []}}
        gpu_system = {'sys': {'enable': ['gpu']}}
        cpu = parfor(_spendosycosy_algorithm, cpu_stack, (cpu_system, cpu_parameters, cpu_P), serial=True)
        gpu_serial = parfor(_spendosycosy_algorithm, cpu_stack, (gpu_system, cpu_parameters, cpu_P), serial=True)
        gpu_parallel = parfor(_spendosycosy_algorithm, cpu_stack, (gpu_system, cpu_parameters, cpu_P), serial=False)
        for m in range(NLOOPS):
            assert np.array_equal(cpu[m], gpu_serial[m])
            assert np.array_equal(cpu[m], gpu_parallel[m])

    @needs_a_pool
    def test_a_sparse_coil_survives_both_branches_and_both_paths(self):
        """The dropped np.asarray() wrapper: a sparse coil must reach to_gpu intact."""
        dense_system, dense_parameters, loop_stack, P = _operands()
        _, sparse_parameters, _, _ = _operands(coil_format='sparse')
        gpu_system = {'sys': {'enable': ['gpu']}}
        dense = parfor(_spendosycosy_algorithm, loop_stack, (dense_system, dense_parameters, P), serial=True)
        sparse_serial = parfor(_spendosycosy_algorithm, loop_stack, (gpu_system, sparse_parameters, P), serial=True)
        sparse_parallel = parfor(_spendosycosy_algorithm, loop_stack, (gpu_system, sparse_parameters, P), serial=False)
        for m in range(NLOOPS):
            assert np.array_equal(dense[m], sparse_serial[m])
            assert np.array_equal(dense[m], sparse_parallel[m])


class TestTheBodyTransliteratesTheSource:
    """The body computes what the .m's acquisition loop says it computes."""

    def test_each_slice_is_the_closed_form_of_the_m_loop(self):
        spin_system, parameters, loop_stack, P = _operands()
        results = parfor(_spendosycosy_algorithm, loop_stack, (spin_system, parameters, P), serial=True)
        for m in range(NLOOPS):
            assert np.array_equal(results[m], _closed_form_slice(m, loop_stack, parameters, P))

    def test_results_arrive_in_item_order(self):
        """Slice m must come from loop_stack[m], not from whichever finished first."""
        spin_system, parameters, loop_stack, P = _operands()
        results = parfor(_spendosycosy_algorithm, loop_stack, (spin_system, parameters, P), serial=True)
        for m in range(NLOOPS):
            assert np.array_equal(results[m][0, :], _closed_form_slice(m, loop_stack, parameters, P)[0, :])
            for other in range(NLOOPS):
                if other != m:
                    assert not np.array_equal(results[m], results[other])

    def test_the_first_row_is_the_undelayed_stack(self):
        """The .m detects before it propagates, so row zero has no P applied."""
        spin_system, parameters, loop_stack, P = _operands()
        results = parfor(_spendosycosy_algorithm, loop_stack, (spin_system, parameters, P), serial=True)
        for m in range(NLOOPS):
            assert np.array_equal(results[m][0, :], parameters['coil'].conj().T @ loop_stack[m])


class TestNothingIsWrittenThrough:
    """The body must not mutate a broadcast entry or its item (parfor contract)."""

    @staticmethod
    def _run_and_compare(serial):
        spin_system, parameters, loop_stack, P = _operands()
        coil_before = parameters['coil'].copy()
        stacks_before = [stack.copy() for stack in loop_stack]
        P_before = P.copy()
        keys_before = set(parameters)
        parfor(_spendosycosy_algorithm, loop_stack, (spin_system, parameters, P), serial=serial)
        assert set(parameters) == keys_before
        assert np.array_equal(parameters['coil'], coil_before)
        assert np.array_equal(P, P_before)
        assert len(loop_stack) == NLOOPS
        for m in range(NLOOPS):
            assert np.array_equal(loop_stack[m], stacks_before[m])
        assert spin_system == {'sys': {'enable': []}}

    def test_the_serial_path_leaves_the_callers_objects_alone(self):
        """The serial path hands the body the live objects: this is where damage would show."""
        self._run_and_compare(serial=True)

    @needs_a_pool
    def test_the_parallel_path_leaves_the_callers_objects_alone(self):
        self._run_and_compare(serial=False)


class TestTheParallelPathIsReal:
    """Guard against the equivalence tests passing on a silent serial fallback."""

    @needs_a_pool
    def test_the_body_never_runs_in_this_process_on_the_parallel_path(self, monkeypatch):
        """to_cpu is called once per acquisition point, so its caller's pid is the body's."""
        spin_system, parameters, loop_stack, P = _operands()
        monkeypatch.setattr(spendosycosy_module, 'to_cpu', _recording_to_cpu)

        _TO_CPU_CALLER_PIDS.clear()
        parfor(_spendosycosy_algorithm, loop_stack, (spin_system, parameters, P), serial=False)
        assert _TO_CPU_CALLER_PIDS == []

        _TO_CPU_CALLER_PIDS.clear()
        parfor(_spendosycosy_algorithm, loop_stack, (spin_system, parameters, P), serial=True)
        assert _TO_CPU_CALLER_PIDS == [os.getpid()] * (NLOOPS * NPOINTS1)
        _TO_CPU_CALLER_PIDS.clear()


# ---------------------------------------------------------------------------
# The sliced input: each worker receives only its own loop start.
# ---------------------------------------------------------------------------

# The whole sequence at a toy size: ten spin packets of the corpus example's
# two protons, sixteen spin states each, with a short chirp and a short readout.
# Ten is the smallest grid v2fplanck accepts
SEQUENCE_NPTS = 10
SEQUENCE_DIM = SEQUENCE_NPTS * 16
SEQUENCE_NPOINTS1 = 3
SEQUENCE_NPOINTS2 = 2
SHORT_NLOOPS = 2
LONG_NLOOPS = 5


class _RecordingParfor:
    """Stand-in for the module's parfor: records its items and broadcast, then runs the real one serially."""

    def __init__(self):
        self.items: list = []
        self.broadcast: tuple = ()

    def __call__(self, body, items, broadcast=(), **options):
        self.items = list(items)
        self.broadcast = tuple(broadcast)
        options['serial'] = True
        return parfor(body, self.items, self.broadcast, **options)


@pytest.fixture(scope='module')
def sequence_spin_system():
    """The corpus example's two coupled protons, quiet, under the nmr assumption."""
    sys = {'isotopes': ['1H', '1H'], 'magnet': 14.1, 'disable': ['pt']}
    inter = {'zeeman': {'scalar': [2.0, -1.3]}, 'coupling': {'scalar': [[None, 15], [None, 0]]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return assume(test_spin_system(sys, inter, bas), 'nmr')


def _sequence_parameters(spin_system, nloops, pulsenpoints=20):
    """Parameters modelled on the corpus example's, scaled to the toy size, with nloops readout loops.

    Each chirp has pulsenpoints slices.
    """
    npts = SEQUENCE_NPTS
    return {
        'dims': 0.015,
        'npts': npts,
        'deriv': ['period', 3],
        'rlx_ph': [],
        'rlx_op': [],
        'rho0_ph': [np.ones((npts, 1))],
        'rho0_st': [state(spin_system, 'Lz', '1H')],
        'coil_ph': [np.ones((npts, 1))],
        'coil_st': [state(spin_system, 'L+', '1H')],
        'u': np.zeros((npts, 1)),
        'diff': 4e-10,
        'spins': ['1H'],
        'td': 0.010,
        'deltat': 1.5e-6,
        'sweep': 1302.0,
        'npoints1': SEQUENCE_NPOINTS1,
        'npoints2': SEQUENCE_NPOINTS2,
        'nloops': nloops,
        'Ga': 0.052,
        'offset': 600.0,
        'pulsenpoints': pulsenpoints,
        'smfactor': 0.1,
        'Te': 0.0015,
        'Tau': 0.0016,
        'BW': 2000.0,
        'Ge': 0.02535,
        'chirptype': 'smoothed',
    }


def _run_sequence(spin_system, nloops, stand_in=None, pulsenpoints=20):
    """Run the whole sequence through imaging(), with a stand-in for the module's parfor.

    The default stand-in records what the parfor is handed and runs it serially.
    """
    stand_in = _RecordingParfor() if stand_in is None else stand_in
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(spendosycosy_module, 'parfor', stand_in)
        fid = imaging(spin_system, spendosycosy, _sequence_parameters(spin_system, nloops, pulsenpoints))
    return fid, stand_in


@pytest.fixture(scope='module')
def short_run(sequence_spin_system):
    return _run_sequence(sequence_spin_system, SHORT_NLOOPS)


@pytest.fixture(scope='module')
def long_run(sequence_spin_system):
    return _run_sequence(sequence_spin_system, LONG_NLOOPS)


class TestEachWorkerReceivesOnlyItsOwnLoopStart:
    """``loop_stack{m}`` is a sliced input: a MATLAB worker receives its own slice, never the whole stack.

    The parallel path pickles the broadcast once per call and every worker
    unpickles all of it, while each item travels only to the worker that runs
    it. So the loop starts must be the items, and the broadcast must not grow
    with the number of loops.
    """

    def test_every_item_is_one_loop_start(self, short_run, long_run):
        for nloops, (_, recorder) in ((SHORT_NLOOPS, short_run), (LONG_NLOOPS, long_run)):
            assert len(recorder.items) == nloops
            for item in recorder.items:
                assert isinstance(item, np.ndarray)
                assert item.shape == (SEQUENCE_DIM, SEQUENCE_NPOINTS2)

    def test_the_broadcast_does_not_grow_with_the_number_of_loops(self, short_run, long_run):
        """Three more loops add three slices to a broadcast that carries them, and nothing to this one."""
        one_slice = SEQUENCE_DIM * SEQUENCE_NPOINTS2 * np.dtype(complex).itemsize
        short_payload = len(pickle.dumps(short_run[1].broadcast, protocol=pickle.HIGHEST_PROTOCOL))
        long_payload = len(pickle.dumps(long_run[1].broadcast, protocol=pickle.HIGHEST_PROTOCOL))
        assert abs(long_payload - short_payload) < one_slice

    def test_each_loop_reads_its_own_start(self, long_run):
        """fid(n,:,m) is coil' times P to the power n-1 times loop_stack{m}, each loop in its own place."""
        fid, recorder = long_run
        _, parameters, P = recorder.broadcast
        coil_row = parameters['coil'].conj().T
        for m, loop_start in enumerate(recorder.items):
            advanced = loop_start
            for n in range(SEQUENCE_NPOINTS1):
                assert np.array_equal(fid[n, :, m], np.ravel(coil_row @ advanced))
                advanced = P @ advanced

    def test_the_first_loops_do_not_depend_on_how_many_follow(self, short_run, long_run):
        """The loop starts are one sequence of whole-loop steps, so loops one and two agree at either length."""
        assert long_run[0].shape == (SEQUENCE_NPOINTS1, SEQUENCE_NPOINTS2, LONG_NLOOPS)
        assert np.array_equal(long_run[0][:, :, :SHORT_NLOOPS], short_run[0])
        assert np.any(short_run[0] != 0)


# ---------------------------------------------------------------------------
# The .m's parfor variables, classified by hand, checked at the call site and
# at the transport to the pool.
# ---------------------------------------------------------------------------


class _CountingParfor:
    """Stand-in for the module's parfor: runs the real one as called, counting the bytes sent to the pool.

    Every message the client sends to a pool worker, a broadcast install or an
    item, is serialised by multiprocessing's ``ForkingPickler.dumps``, so the
    sizes recorded here are the bytes that cross to the workers during exactly
    one call of the real parfor, whose options are passed on untouched.
    """

    def __init__(self):
        self.calls = 0
        self.message_sizes: list = []

    def __call__(self, body, items, broadcast=(), **options):
        self.calls += 1
        original_dumps = ForkingPickler.dumps
        message_sizes = self.message_sizes

        # Record each message's size, in whichever client thread sends it
        def counting_dumps(cls, obj, protocol=None):
            message = original_dumps(obj, protocol)
            message_sizes.append(len(message))
            return message

        # Count only while the real parfor runs
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ForkingPickler, 'dumps', classmethod(counting_dumps))
            return parfor(body, items, broadcast, **options)


def _reachable_leaves(value, seen=None):
    """Every object reachable from value through dicts, lists and tuples that is none of those."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return []
    seen.add(id(value))

    # A leaf is anything that is not a container to walk into
    if isinstance(value, dict):
        children = list(value.values())
    elif isinstance(value, (list, tuple)):
        children = list(value)
    else:
        return [value]

    # Walk every child, each object once
    leaves: list = []
    for child in children:
        leaves.extend(_reachable_leaves(child, seen))
    return leaves


class TestTheLoopStartsAreTheSlicedInputOfTheM:
    """The .m's parfor, classified by hand under MATLAB's rules for parfor variables.

    Inside ``parfor m=1:parameters.nloops`` the .m reads ``loop_stack`` only as
    ``loop_stack{m}``, which makes it a sliced input. It reads ``spin_system``,
    ``parameters`` and ``P`` whole, which makes those three the broadcast
    variables, and ``fid(:,:,m)`` is a sliced output. MATLAB sends every
    broadcast variable to every worker, and each slice of a sliced input only
    to the worker that runs its iteration. These tests hold spendosycosy to that
    classification by what crosses to the pool, not by how the call is built.
    """

    def test_the_broadcast_is_the_three_broadcast_variables_of_the_m(self, long_run):
        """No loop start, and nothing of a loop start's shape, is reachable from the broadcast."""
        _, recorder = long_run

        # The three broadcast variables of the .m, and nothing else
        assert len(recorder.broadcast) == 3
        spin_system, parameters, P = recorder.broadcast
        assert 'enable' in spin_system['sys']
        assert {'coil', 'npoints1', 'npoints2'} <= set(parameters)
        assert np.shape(P) == (SEQUENCE_DIM, SEQUENCE_DIM)

        # No loop start rides inside any of them
        loop_start_shape = (SEQUENCE_DIM, SEQUENCE_NPOINTS2)
        leaves = _reachable_leaves(recorder.broadcast)
        assert [leaf for leaf in leaves if getattr(leaf, 'shape', None) == loop_start_shape] == []

    @needs_a_pool
    def test_each_added_loop_start_crosses_to_the_pool_once(self, sequence_spin_system, long_run):
        """Three more loops add three loop starts to the bytes the client sends the pool, once each.

        Measured on the real parallel path. A loop start in the broadcast
        would reach every worker of the pool, so it would add its bytes once
        per worker, and a pool has two workers at the least.
        """

        # The same sequence at two loop counts, each through the real parfor
        _, short_counter = _run_sequence(sequence_spin_system, SHORT_NLOOPS, _CountingParfor())
        long_fid, long_counter = _run_sequence(sequence_spin_system, LONG_NLOOPS, _CountingParfor())
        assert short_counter.calls == long_counter.calls == 1

        # The parallel path computes what the serial path computes
        assert np.array_equal(long_fid, long_run[0])

        # Each added loop start crosses once: its own bytes and a task's framing
        one_loop_start = SEQUENCE_DIM * SEQUENCE_NPOINTS2 * np.dtype(complex).itemsize
        added_loop_starts = LONG_NLOOPS - SHORT_NLOOPS
        added_bytes = sum(long_counter.message_sizes) - sum(short_counter.message_sizes)
        assert added_bytes > 0.9 * added_loop_starts * one_loop_start
        assert added_bytes < 1.5 * added_loop_starts * one_loop_start


# ---------------------------------------------------------------------------
# The two chirp pulses before the readout keep nothing of their slices.
# ---------------------------------------------------------------------------

# Chirps of two lengths, the longer with ten times the slices
SHORT_PULSE = 20
LONG_PULSE = 200


class _RecordingShapedPulse:
    """Stand-in for the module's shaped_pulse_xy: records each call's arguments and options, then runs the real one."""

    def __init__(self):
        self.calls: list = []

    def __call__(self, *args, **options):
        self.calls.append((args, dict(options)))
        return shaped_pulse_xy(*args, **options)


def _memory_alive_at_the_readout(spin_system, pulsenpoints):
    """Run the whole sequence with chirps of pulsenpoints slices; return the traced bytes alive at the readout.

    The stand-in for the module's parfor collects every unreachable cycle
    before it reads the traced memory, so the number counts only what is still
    referenced when the loop starts are handed over. It then runs the real
    parfor serially.
    """

    record = {}

    # Read what is alive at the moment the readout is called, then run it
    def measuring_parfor(body, items, broadcast=(), **options):
        gc.collect()
        record['alive'], _ = tracemalloc.get_traced_memory()
        options['serial'] = True
        return parfor(body, list(items), tuple(broadcast), **options)

    # Trace the whole run through imaging(), from before the context builds its operators
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        fid, _ = _run_sequence(spin_system, SHORT_NLOOPS, measuring_parfor, pulsenpoints=pulsenpoints)
    finally:
        if not was_tracing:
            tracemalloc.stop()

    # The run reached the readout and computed a signal
    assert fid.shape == (SEQUENCE_NPOINTS1, SEQUENCE_NPOINTS2, SHORT_NLOOPS)
    assert np.any(fid != 0)
    return record['alive']


class TestThePulsesKeepNothingForTheReadout:
    """``rho=shaped_pulse_xy(...)``, twice: nargout is one, so each chirp hands on its final state alone.

    The .m asks for neither the trajectory nor the propagator, so nothing a
    chirp makes per slice survives it. The loop starts, which the .m builds
    too, are then the one allocation that grows before the readout.
    """

    def test_both_chirp_pulses_ask_for_the_state_alone(self, sequence_spin_system, short_run):
        """Two calls, each with the .m's seven arguments and no output request, on the .m's grids."""

        # Run the sequence with every shaped_pulse_xy call recorded
        recorder = _RecordingShapedPulse()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(spendosycosy_module, 'shaped_pulse_xy', recorder)
            fid, _ = _run_sequence(sequence_spin_system, SHORT_NLOOPS)

        # The chirp both calls apply, [Cx,Cy]=chirp_pulse(...) in the .m
        parameters = _sequence_parameters(sequence_spin_system, SHORT_NLOOPS)
        npoints = parameters['pulsenpoints']
        Cx, Cy, *_ = chirp_pulse(
            npoints, parameters['Te'], parameters['BW'], parameters['smfactor'], parameters['chirptype']
        )

        # Each chirp is a state-only Krylov call with three controls, under Cx, Cy and the gradient
        assert len(recorder.calls) == 2
        for args, options in recorder.calls:
            assert len(args) == 7, 'shaped_pulse_xy was given more than the seven arguments of the .m'
            assert not options.get('return_traj') and not options.get('return_prop'), f'outputs requested: {options}'
            _, _, controls, amplitudes, slice_durs, _, method = args
            assert method == 'expv-pwc'
            assert len(controls) == 3 and len(amplitudes) == 3
            assert np.array_equal(amplitudes[0], Cx) and np.array_equal(amplitudes[1], Cy)

            # gradient_amplitudes=parameters.Ge*ones(1,parameters.pulsenpoints)
            assert np.array_equal(amplitudes[2], parameters['Ge'] * np.ones(npoints))

            # time_grid=parameters.Te*ones(1,parameters.pulsenpoints)/parameters.pulsenpoints
            assert np.array_equal(slice_durs, parameters['Te'] * np.ones(npoints) / npoints)

        # The recorder passed every call through unchanged
        assert np.array_equal(fid, short_run[0])

    def test_the_memory_alive_at_the_readout_does_not_grow_with_the_pulse_length(self, sequence_spin_system):
        """Ten times the slices per chirp, the same memory alive when the readout starts.

        A state kept per slice, as a trajectory keeps it, would add one state
        per extra slice of one chirp: 180 states here. The bound is a tenth of
        that. What does grow, the chirp's shape and time grid, is four arrays
        of one value per slice.
        """

        # The first run pays for one-off caches and is not measured
        _memory_alive_at_the_readout(sequence_spin_system, SHORT_PULSE)
        short_alive = _memory_alive_at_the_readout(sequence_spin_system, SHORT_PULSE)
        long_alive = _memory_alive_at_the_readout(sequence_spin_system, LONG_PULSE)

        # What keeping one state per extra slice of one chirp would add
        one_state = SEQUENCE_DIM * np.dtype(complex).itemsize
        kept_per_slice = (LONG_PULSE - SHORT_PULSE) * one_state
        assert long_alive - short_alive < kept_per_slice / 10, (
            f'{short_alive} B alive at the readout after {SHORT_PULSE}-slice chirps and {long_alive} B after '
            f'{LONG_PULSE}-slice chirps; keeping one {one_state} B state per extra slice would add {kept_per_slice} B'
        )


# ---------------------------------------------------------------------------
# The timing contract
# ---------------------------------------------------------------------------

SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}}
MATRIX = sps.eye(2, format='csc')


def _timing_parameters(**overrides):
    """A complete parameter set at the corpus caller's timings.

    `nmr_spen/ufdosycosy_2spin.py` supplies Te=0.0015, Tau=0.0016, td=0.100, so
    td is thirty times Tau+Te and the relational guard is nowhere near
    firing on anything the corpus runs.
    """
    parameters = {
        'rho0': np.zeros((2, 1)),
        'coil': np.zeros((2, 1)),
        'dims': 0.01,
        'npts': 4,
        'spins': ['1H'],
        'g_amp': 1.0,
        'npoints1': 4,
        'npoints2': 4,
        'sweep': 1000.0,
        'deltat': 1e-4,
        'nloops': 2,
        'Ga': 0.1,
        'pulsenpoints': 10,
        'smfactor': 1.0,
        'Te': 0.0015,
        'Tau': 0.0016,
        'td': 0.100,
        'BW': 1e4,
        'Ge': 0.1,
        'chirptype': 'wurst',
        'Gp': 0.1,
        'Tp': 1e-3,
    }
    parameters.update(overrides)
    return parameters


def _check(parameters):
    _grumble(SPIN_SYSTEM, parameters, MATRIX, MATRIX, MATRIX, [MATRIX, MATRIX, MATRIX], MATRIX)


class TestTheTimingContract:
    """`spendosycosy.m`'s Te / Tau / td clauses.

    ```matlab
    elseif (numel(parameters.Te)~=1)||(~isnumeric(parameters.Te))||(~isfloat(parameters.Te))||...
           (~isreal(parameters.Te))||(~isfinite(parameters.Te))||(parameters.Te<=0)
        error('parameters.Te must be a positive finite real floating-point scalar.');
    ...
    elseif parameters.td<parameters.Tau+parameters.Te-4*eps(parameters.Tau+parameters.Te)
        error('parameters.td must not be smaller than parameters.Tau+parameters.Te.');
    ```

    The relational guard is the one with consequences: the diffusion delay is
    consumed as `step(spin_system, L, rho, td - Tau - Te)`, so a td shorter
    than Tau+Te would run the delay BACKWARDS in time and return a
    plausible-looking spectrum.
    """

    def test_the_corpus_timings_are_accepted(self):
        """Guard on everything below: a contract that refuses the corpus
        callers is a regression, not a hardening."""
        _check(_timing_parameters())

    def test_the_diffusion_delay_may_equal_tau_plus_te_exactly(self):
        _check(_timing_parameters(td=0.0031))

    def test_a_diffusion_delay_shorter_than_tau_plus_te_is_refused(self):
        with pytest.raises(ValueError, match='must not be smaller than'):
            _check(_timing_parameters(td=0.0030))

    def test_the_tolerance_is_the_spacing_at_tau_plus_te(self):
        """MATLAB's `eps(x)` is the spacing AT x -- `np.spacing`, not
        `np.finfo(float).eps`. At the 0.0031 s bound the two differ by a
        factor of 512, so the wrong one would accept inputs MATLAB refuses."""
        bound = 0.0016 + 0.0015
        _check(_timing_parameters(td=bound - 2 * np.spacing(bound)))
        with pytest.raises(ValueError, match='must not be smaller than'):
            _check(_timing_parameters(td=bound - 8 * np.spacing(bound)))

    @pytest.mark.parametrize(
        'value, why',
        [
            (0.0, 'Te<=0 is refused'),
            (-1e-3, 'and so is a negative pulse duration'),
            (np.inf, 'not finite'),
            (np.nan, 'not finite'),
            (1, 'isfloat is false for an integer type'),
            (np.array([1.5e-3, 2e-3]), 'numel is not one'),
            (1.5e-3 + 1j, 'isreal is false for a complex type'),
        ],
    )
    def test_a_malformed_pulse_duration_is_refused(self, value, why):
        with pytest.raises(ValueError, match='Te.+positive finite real floating-point scalar'):
            _check(_timing_parameters(Te=value))

    def test_a_zero_dephasing_gradient_duration_is_allowed(self):
        """Tau is `<0`, not `<=0` -- Spinach permits no extra dephasing."""
        _check(_timing_parameters(Tau=0.0))

    @pytest.mark.parametrize('value', [-1e-3, np.inf, np.nan, 1, np.array([1e-3, 2e-3])])
    def test_a_malformed_dephasing_duration_is_refused(self, value):
        with pytest.raises(ValueError, match='Tau.+non-negative finite real floating-point scalar'):
            _check(_timing_parameters(Tau=value))

    @pytest.mark.parametrize('value', [np.inf, np.nan, 1, np.array([0.1, 0.2]), 0.1 + 1j])
    def test_a_malformed_diffusion_delay_is_refused(self, value):
        with pytest.raises(ValueError, match='td.+finite real floating-point scalar'):
            _check(_timing_parameters(td=value))

    def test_single_precision_timings_are_accepted(self):
        """MATLAB `isfloat` covers `single` as well as `double`."""
        _check(_timing_parameters(Te=np.float32(1.5e-3), Tau=np.float32(1.6e-3)))
