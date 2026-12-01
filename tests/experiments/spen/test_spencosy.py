"""Serial-vs-parallel equivalence for the spencosy acquisition loop, and what each worker receives.

Target: src/spintropy/experiments/spen/spencosy.py

The parfor in ``spencosy.m`` is a bare ``parfor m=1:parameters.nloops``.
``spencosy`` runs it through the house ``parfor()`` motif with one module-level
body, ``_spencosy_algorithm``, and most of the tests here exercise that body
directly on toy operands.

``rho_stack{m}`` is a sliced input in MATLAB, so each worker receives only its
own iteration's loop start. ``spencosy`` passes the loop starts as the parfor's
items and keeps them out of the broadcast, which every worker unpickles whole.
``TestEachWorkerReceivesOnlyItsOwnLoopStart`` runs the whole sequence through
the real ``imaging()`` context at a toy size and pins that, and
``TestEachLoopStartCrossesToThePoolOnce`` counts, on the real parallel path, the
bytes that each added loop start sends to the pool.
``TestTheSlicedInputFoundByContent`` checks the same classification by what the
bytes carry rather than by how the call is built: it finds the loop starts
wherever the call puts them, then looks for their numbers in the payload every
worker unpickles, in each item, and in each message the client sends the pool.

The other claims pinned here:

- **The two paths give bit-identical answers.** The same body object runs
  serially and on the pool, so anything else would mean the motif has leaked
  state. Asserted with `np.array_equal`, not `allclose`: the two paths do the
  same arithmetic in the same order, so exact equality is the honest bar.
- **The body writes through to nothing.** The loop starts are the items, and
  `coil`, `P` and `parameters` ride the broadcast tuple. The serial path hands
  the body the live objects, so a write-through would be invisible on the
  parallel path and destructive on the serial one -- the exact class of bug the
  motif abolishes. `spencosy.m` rebinds `rho` rather than writing into
  `rho_stack{m}`, and the body must do the same.
- **The fid is assembled column-by-loop, not row-by-loop.** `spencosy.m` writes
  `fid(:,m)=local_fid`; getting the orientation wrong would transpose the 2D
  spectrum silently. Pinned against an analytic answer with a diagonal
  propagator, which is independent of the body's own expression.

There is no reduction variable at this site -- the .m writes a sliced output,
not an accumulator -- so the reduction and `initial` assertions do not apply.

Coverage: the loop body, its two paths, and the call site's items and
broadcast. The physics of the sequence before the loop is exercised by the
corpus examples `nmr_spen/ufcosy_{2,3}spin.py`, not here.
"""

from __future__ import annotations

from multiprocessing.reduction import ForkingPickler
import os
import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool, worker_cannot_see_a_patch
from spintropy import imaging, parfor, poolsize, spencosy, state
from spintropy.experiments.spen import spencosy as spencosy_module
from spintropy.experiments.spen.spencosy import _spencosy_algorithm
from spintropy.tests.lib.test_spin_system import test_spin_system

# Smallest operand set that still exercises both loops: four acquisition
# loops over five acquired points each, in a six-dimensional state space
DIM = 6
NPOINTS = 5
NLOOPS = 4


def _operands(flavour: str) -> tuple:
    """Build (rho_stack, coil, P, parameters) in one of three storage flavours.

    'dense'       coil as a 1D vector, everything else dense -- the CPU path
    'sparse-coil' coil as a sparse column, as the imaging context supplies it
    'all-sparse'  every operand sparse, which is what makes the body's
                  `det.toarray()` branch run
    """
    rng = np.random.default_rng(20260728)

    # Contraction keeps the propagated state bounded over five steps
    P = (rng.standard_normal((DIM, DIM)) + 1j * rng.standard_normal((DIM, DIM))) / DIM
    coil = rng.standard_normal(DIM) + 1j * rng.standard_normal(DIM)
    rho_stack = [(rng.standard_normal((DIM, 1)) + 1j * rng.standard_normal((DIM, 1))) for _ in range(NLOOPS)]

    # Storage flavours differ only in container type, never in value
    if flavour == 'sparse-coil':
        coil = sps.csc_matrix(coil.reshape(DIM, 1))
    elif flavour == 'all-sparse':
        coil = sps.csc_matrix(coil.reshape(DIM, 1))
        P = sps.csr_matrix(P)
        rho_stack = [sps.csc_matrix(rho) for rho in rho_stack]
    elif flavour != 'dense':
        raise ValueError(f'unknown operand flavour: {flavour!r}')

    parameters = {'npoints': NPOINTS, 'nloops': NLOOPS}
    return rho_stack, coil, P, parameters


def _dense(obj) -> np.ndarray:
    """Snapshot any operand flavour as a dense array, for before/after diffing."""
    return obj.toarray() if hasattr(obj, 'toarray') else np.asarray(obj)


def _pid_reporting_to_cpu(x):
    """Stand-in for spencosy.to_cpu that reports which process ran the body."""
    return np.asarray(float(os.getpid()))


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives the same answer."""

    @needs_a_pool
    @pytest.mark.parametrize('flavour', ['dense', 'sparse-coil', 'all-sparse'])
    def test_serial_and_parallel_results_are_identical(self, flavour):
        rho_stack, coil, P, parameters = _operands(flavour)
        serial = parfor(_spencosy_algorithm, rho_stack, (coil, P, parameters), serial=True)
        concurrent = parfor(_spencosy_algorithm, rho_stack, (coil, P, parameters), serial=False)
        assert len(serial) == len(concurrent) == NLOOPS
        for m in range(NLOOPS):
            assert serial[m].shape == (NPOINTS,)
            assert serial[m].dtype == np.dtype(complex)
            assert np.array_equal(serial[m], concurrent[m])

    def test_every_loop_gives_a_different_answer(self):
        """Guard the equivalence test above: identical columns would pass it trivially."""
        rho_stack, coil, P, parameters = _operands('dense')
        results = parfor(_spencosy_algorithm, rho_stack, (coil, P, parameters), serial=True)
        for m in range(1, NLOOPS):
            assert not np.array_equal(results[0], results[m])

    def test_no_loops_is_not_an_error(self):
        """parameters['nloops'] of zero: the .m's degenerate range, an empty stack of loop starts."""
        _, coil, P, parameters = _operands('dense')
        assert parfor(_spencosy_algorithm, [], (coil, P, parameters), serial=False) == []


class TestTheParallelPathReallyForks:
    """A serial fallback must not be able to pass as a green tick."""

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_the_body_runs_in_other_processes(self, monkeypatch):
        rho_stack, coil, P, parameters = _operands('dense')
        monkeypatch.setattr(spencosy_module, 'to_cpu', _pid_reporting_to_cpu)
        results = parfor(_spencosy_algorithm, rho_stack, (coil, P, parameters), serial=False)
        pids = {int(value.real) for local_fid in results for value in local_fid}
        assert os.getpid() not in pids
        assert len(pids) <= min(poolsize(), NLOOPS)

    def test_gate_false_runs_the_body_here(self, monkeypatch):
        rho_stack, coil, P, parameters = _operands('dense')
        monkeypatch.setattr(spencosy_module, 'to_cpu', _pid_reporting_to_cpu)
        results = parfor(_spencosy_algorithm, rho_stack, (coil, P, parameters), serial=True)
        pids = {int(value.real) for local_fid in results for value in local_fid}
        assert pids == {os.getpid()}


class TestTheBodyDoesNotWriteThrough:
    """The items and the broadcast operands survive the call unchanged, on both paths."""

    # Only the serial=False half needs a pool; the serial=True half runs everywhere,
    # because only the serial path is handed the caller's live objects
    @pytest.mark.parametrize('serial', [True, pytest.param(False, marks=needs_a_pool)])
    @pytest.mark.parametrize('flavour', ['dense', 'sparse-coil', 'all-sparse'])
    def test_broadcast_operands_are_unchanged(self, flavour, serial):
        rho_stack, coil, P, parameters = _operands(flavour)

        # Snapshot everything the body can reach before the call
        rho_before = [_dense(rho).copy() for rho in rho_stack]
        coil_before = _dense(coil).copy()
        p_before = _dense(P).copy()
        parameters_before = dict(parameters)

        parfor(_spencosy_algorithm, rho_stack, (coil, P, parameters), serial=serial)

        # Nothing the caller owns may have moved
        assert len(rho_stack) == NLOOPS
        for m in range(NLOOPS):
            assert np.array_equal(_dense(rho_stack[m]), rho_before[m])
        assert np.array_equal(_dense(coil), coil_before)
        assert np.array_equal(_dense(P), p_before)
        assert parameters == parameters_before


class TestTheFidIsAssembledCorrectly:
    """spencosy.m writes a column per loop, and spencosy must agree."""

    def test_the_fid_matches_the_analytic_answer(self):
        """Diagonal propagator, basis coil: fid[n,m] is (m+1)*decay**n exactly.

        Independent of the body's own expression, so it pins the readout
        orientation rather than restating the body.
        """
        decay = 0.5 + 0.25j
        P = np.diag(np.full(DIM, decay))
        coil = np.zeros(DIM, dtype=complex)
        coil[0] = 1.0
        rho_stack = []
        for m in range(NLOOPS):
            rho = np.zeros((DIM, 1), dtype=complex)
            rho[0, 0] = m + 1
            rho_stack.append(rho)
        parameters = {'npoints': NPOINTS, 'nloops': NLOOPS}

        # The call site of spencosy.py, reproduced verbatim
        loop_fids = parfor(_spencosy_algorithm, rho_stack, (coil, P, parameters))
        fid = np.zeros((NPOINTS, NLOOPS), dtype=complex)
        for m in range(NLOOPS):
            fid[:, m] = loop_fids[m]

        expected = np.zeros((NPOINTS, NLOOPS), dtype=complex)
        for m in range(NLOOPS):
            for n in range(NPOINTS):
                expected[n, m] = (m + 1) * decay**n
        assert fid.shape == (NPOINTS, NLOOPS)
        assert np.allclose(fid, expected, rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# The sliced input: each worker receives only its own loop start.
# ---------------------------------------------------------------------------

# The whole sequence at a toy size: ten spin packets of the corpus example's
# two coupled protons, sixteen spin states each, with a short chirp and a
# short readout
SEQUENCE_NPTS = 10
SEQUENCE_DIM = SEQUENCE_NPTS * 16
SEQUENCE_NPOINTS = 3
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


@pytest.fixture(scope='module')
def sequence_spin_system():
    """The corpus example's two coupled protons, quiet."""
    sys = {'isotopes': ['1H', '1H'], 'magnet': 14.0, 'disable': ['pt']}
    inter = {'zeeman': {'scalar': [3.70 - 4.0, 4.50 - 4.0]}, 'coupling': {'scalar': [[None, 10], [None, 0]]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return test_spin_system(sys, inter, bas)


def _sequence_parameters(spin_system, nloops):
    """Parameters modelled on the corpus example's, scaled to the toy size, with nloops acquisition loops."""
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
        'diff': 0,
        'spins': ['1H'],
        'offset': 0.0,
        'deltat': 0.5e-6,
        'npoints': SEQUENCE_NPOINTS,
        'nloops': nloops,
        'Ga': 0.50,
        'pulsenpoints': 20,
        'nWURST': 40,
        'Te': 0.015,
        'BW': 1e3,
        'Ge': 0.01,
        'Gp': 0.47,
        'Tp': 0.001,
    }


def _run_sequence(spin_system, nloops, stand_in=None):
    """Run the whole sequence through imaging(), with a stand-in for the module's parfor.

    The default stand-in records what the parfor is handed and runs it serially.
    """
    stand_in = _RecordingParfor() if stand_in is None else stand_in
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(spencosy_module, 'parfor', stand_in)
        fid = imaging(spin_system, spencosy, _sequence_parameters(spin_system, nloops))
    return fid, stand_in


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


@pytest.fixture(scope='module')
def short_run(sequence_spin_system):
    return _run_sequence(sequence_spin_system, SHORT_NLOOPS)


@pytest.fixture(scope='module')
def long_run(sequence_spin_system):
    return _run_sequence(sequence_spin_system, LONG_NLOOPS)


class TestEachWorkerReceivesOnlyItsOwnLoopStart:
    """``rho_stack{m}`` is a sliced input: a MATLAB worker receives its own loop start, never the whole stack.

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
                assert np.shape(item) in ((SEQUENCE_DIM,), (SEQUENCE_DIM, 1))

    def test_the_broadcast_does_not_grow_with_the_number_of_loops(self, short_run, long_run):
        """Three more loops add three loop starts to a broadcast that carries them, and nothing to this one."""
        one_loop_start = SEQUENCE_DIM * np.dtype(complex).itemsize
        short_payload = len(pickle.dumps(short_run[1].broadcast, protocol=pickle.HIGHEST_PROTOCOL))
        long_payload = len(pickle.dumps(long_run[1].broadcast, protocol=pickle.HIGHEST_PROTOCOL))
        assert abs(long_payload - short_payload) < one_loop_start

    def test_the_broadcast_is_the_three_broadcast_variables_of_the_m(self, long_run):
        """coil, P and parameters are read whole by the .m's parfor; no loop start is reachable from them."""
        _, recorder = long_run
        assert len(recorder.broadcast) == 3
        coil, P, parameters = recorder.broadcast
        assert np.shape(P) == (SEQUENCE_DIM, SEQUENCE_DIM)
        assert np.size(coil) == SEQUENCE_DIM
        assert {'npoints', 'nloops'} <= set(parameters)

        # No loop start rides inside any of them, by identity or by value
        for leaf in _reachable_leaves(recorder.broadcast):
            for loop_start in recorder.items:
                assert leaf is not loop_start
                if isinstance(leaf, np.ndarray) and leaf.shape == loop_start.shape:
                    assert not np.array_equal(leaf, loop_start)

    def test_each_loop_reads_its_own_start(self, long_run):
        """fid(n,m) is coil' times P to the power n-1 times rho_stack{m}, each loop in its own column."""
        fid, recorder = long_run
        coil, P, _ = recorder.broadcast
        coil_row = coil.conj().T
        for m, loop_start in enumerate(recorder.items):
            advanced = loop_start
            for n in range(SEQUENCE_NPOINTS):
                assert fid[n, m] == np.asarray(coil_row @ advanced).flat[0]
                advanced = P @ advanced

    def test_the_first_loops_do_not_depend_on_how_many_follow(self, short_run, long_run):
        """The loop starts are one sequence of whole-loop steps, so loops one and two agree at either length."""
        assert long_run[0].shape == (SEQUENCE_NPOINTS, LONG_NLOOPS)
        assert np.array_equal(long_run[0][:, :SHORT_NLOOPS], short_run[0])
        assert np.any(short_run[0] != 0)


class TestEachLoopStartCrossesToThePoolOnce:
    """MATLAB sends each slice of a sliced input only to the worker that runs its iteration."""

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
        one_loop_start = SEQUENCE_DIM * np.dtype(complex).itemsize
        added_loop_starts = LONG_NLOOPS - SHORT_NLOOPS
        added_bytes = sum(long_counter.message_sizes) - sum(short_counter.message_sizes)
        assert added_bytes > 0.9 * added_loop_starts * one_loop_start
        assert added_bytes < 1.5 * added_loop_starts * one_loop_start


# ---------------------------------------------------------------------------
# What reaches the workers, found by content rather than by the call's shape.
# ---------------------------------------------------------------------------

# A loop count that no other run of the whole sequence in this file uses, so
# that the pool's workers cannot already hold this call's broadcast and its
# install is sent
TRAFFIC_NLOOPS = 4


class _PayloadRecordingParfor:
    """Stand-in for the module's parfor: keeps its body, items and broadcast, then runs the real one serially."""

    def __init__(self):
        self.body = None
        self.items: list = []
        self.broadcast: tuple = ()

    def __call__(self, body, items, broadcast=(), **options):
        self.body = body
        self.items = list(items)
        self.broadcast = tuple(broadcast)
        options['serial'] = True
        return parfor(body, self.items, self.broadcast, **options)


class _TrafficRecordingParfor:
    """Stand-in for the module's parfor: runs the real one as called, keeping every message the client sends the pool.

    Every message to a pool worker, a broadcast install or an item, is
    serialised by multiprocessing's ``ForkingPickler.dumps``, so the messages
    kept here are the bytes that cross to the workers during exactly one call
    of the real parfor, whose options are passed on untouched.
    """

    def __init__(self):
        self.items: list = []
        self.broadcast: tuple = ()
        self.messages: list = []

    def __call__(self, body, items, broadcast=(), **options):
        self.items = list(items)
        self.broadcast = tuple(broadcast)
        original_dumps = ForkingPickler.dumps
        messages = self.messages

        # Keep a copy of each message, in whichever client thread sends it
        def recording_dumps(cls, obj, protocol=None):
            message = original_dumps(obj, protocol)
            messages.append(bytes(message))
            return message

        # Record only while the real parfor runs
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ForkingPickler, 'dumps', classmethod(recording_dumps))
            return parfor(body, self.items, self.broadcast, **options)


def _raw(array) -> bytes:
    """An array's numbers as a pickle carries them in-band: a sparse matrix's stored values, a dense array's memory."""
    if sps.issparse(array):
        return array.data.tobytes()
    return np.asarray(array).tobytes(order='A')


def _the_parameters(broadcast: tuple) -> dict:
    """The .m's parameters struct, which its parfor reads whole, found in the broadcast by its fields."""
    found = [entry for entry in broadcast if isinstance(entry, dict) and 'npoints' in entry]
    assert len(found) == 1
    return found[0]


def _the_intra_loop_propagator(broadcast: tuple):
    """The .m's P, the one broadcast entry of the Fokker-Planck problem's square size."""
    found = [entry for entry in broadcast if np.shape(entry) == (SEQUENCE_DIM, SEQUENCE_DIM)]
    assert len(found) == 1
    return found[0]


def _loop_starts_handed_over(items: list, broadcast: tuple) -> list:
    """The loop starts the call hands over, wherever it puts them, in loop order.

    The .m's parameters struct carries two whole-sequence states, rho0 and
    coil, and the .m broadcasts both. Every other array of one state's size
    that reaches the parfor, as an item or anywhere in the broadcast, is one
    of the loop starts rho_stack{m}.
    """
    parameters = _the_parameters(broadcast)
    whole_sequence_states = [_dense(parameters['rho0']).ravel(), _dense(parameters['coil']).ravel()]
    loop_starts = []
    for leaf in _reachable_leaves((items, broadcast)):
        # Only dense arrays of one state's size can be loop starts
        if not isinstance(leaf, np.ndarray) or leaf.size != SEQUENCE_DIM:
            continue

        # The two whole-sequence states are broadcast by the .m too
        if any(np.array_equal(leaf.ravel(), whole_state) for whole_state in whole_sequence_states):
            continue
        loop_starts.append(leaf)
    return loop_starts


@pytest.fixture(scope='module')
def traffic_serial_run(sequence_spin_system):
    return _run_sequence(sequence_spin_system, TRAFFIC_NLOOPS, _PayloadRecordingParfor())


@pytest.fixture(scope='module')
def traffic_pool_run(sequence_spin_system):
    return _run_sequence(sequence_spin_system, TRAFFIC_NLOOPS, _TrafficRecordingParfor())


class TestTheSlicedInputFoundByContent:
    """The .m's parfor read by MATLAB's rules for parfor variables, and checked by what the bytes carry.

    Inside ``parfor m=1:parameters.nloops`` the .m reads ``rho_stack`` only as
    ``rho_stack{m}``, a sliced input; it reads ``coil``, ``P`` and
    ``parameters`` whole, the broadcast variables; and it writes ``fid(:,m)``,
    a sliced output. MATLAB sends every broadcast variable to every worker,
    and each slice only to the worker that runs its iteration. These tests find
    the loop starts wherever the call puts them, then look for their numbers in
    the payload every worker unpickles, in each item, and in each message the
    client sends the pool, so they hold whatever shape the call takes.
    """

    def test_no_loop_start_is_in_the_payload_every_worker_unpickles(self, traffic_serial_run):
        """parfor pickles the body and the broadcast together, once per call, and installs them in every worker."""
        _, recorder = traffic_serial_run
        loop_starts = _loop_starts_handed_over(recorder.items, recorder.broadcast)

        # One loop start per loop, each a different nonzero state
        assert len(loop_starts) == TRAFFIC_NLOOPS
        for m, loop_start in enumerate(loop_starts):
            assert np.any(loop_start != 0)
            assert not any(np.array_equal(loop_start, later) for later in loop_starts[m + 1 :])

        # The payload, pickled as parfor pickles it for the install, carries a broadcast variable's numbers
        payload = pickle.dumps((recorder.body, recorder.broadcast), protocol=pickle.HIGHEST_PROTOCOL)
        propagator_in_payload = _raw(_the_intra_loop_propagator(recorder.broadcast)) in payload
        assert propagator_in_payload

        # It carries no loop start's numbers
        for m, loop_start in enumerate(loop_starts):
            loop_start_in_payload = _raw(loop_start) in payload
            assert not loop_start_in_payload, f'loop start {m + 1} is in the payload every worker unpickles'

    def test_each_loop_start_is_the_item_of_its_own_iteration_only(self, traffic_serial_run):
        """Slice m of a sliced input goes with iteration m, and with no other iteration."""
        _, recorder = traffic_serial_run
        loop_starts = _loop_starts_handed_over(recorder.items, recorder.broadcast)
        assert len(loop_starts) == TRAFFIC_NLOOPS
        assert len(recorder.items) == TRAFFIC_NLOOPS

        # Each item pickled on its own, as each travels to the worker that runs it
        item_pickles = [pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL) for item in recorder.items]
        for m, loop_start in enumerate(loop_starts):
            carriers = [k + 1 for k, item_pickle in enumerate(item_pickles) if _raw(loop_start) in item_pickle]
            assert carriers == [m + 1], f'loop start {m + 1} travels in items {carriers}'

    def test_the_m_loop_over_the_whole_stack_gives_the_same_fid(self, traffic_serial_run):
        """Old equals new: rho=rho_stack{m}, read from the whole stack as the .m reads it, gives the fid exactly."""
        fid, recorder = traffic_serial_run
        loop_starts = _loop_starts_handed_over(recorder.items, recorder.broadcast)
        coil = _the_parameters(recorder.broadcast)['coil']
        P = _the_intra_loop_propagator(recorder.broadcast)

        # The .m's loop, transliterated over the whole stack of loop starts
        expected = np.zeros((SEQUENCE_NPOINTS, TRAFFIC_NLOOPS), dtype=complex)
        for m in range(TRAFFIC_NLOOPS):
            rho = loop_starts[m]
            for n in range(SEQUENCE_NPOINTS):
                expected[n, m] = np.asarray(coil.conj().T @ rho).flat[0]
                rho = P @ rho

        assert fid.shape == (SEQUENCE_NPOINTS, TRAFFIC_NLOOPS)
        assert np.array_equal(fid, expected)
        assert np.any(fid != 0)

    @needs_a_pool
    def test_on_the_pool_each_loop_start_crosses_once_and_never_in_an_install(self, traffic_pool_run):
        """A broadcast variable reaches every worker once; a slice crosses once, to the worker that runs it."""
        _, recorder = traffic_pool_run
        loop_starts = _loop_starts_handed_over(recorder.items, recorder.broadcast)
        assert len(loop_starts) == TRAFFIC_NLOOPS

        # The installs are the messages that carry P, a broadcast variable: one to each worker of the pool
        propagator_raw = _raw(_the_intra_loop_propagator(recorder.broadcast))
        installs = [message for message in recorder.messages if propagator_raw in message]
        assert len(installs) == poolsize()

        # Each loop start crosses exactly once, and in no install
        for m, loop_start in enumerate(loop_starts):
            loop_start_raw = _raw(loop_start)
            installs_carrying_it = sum(loop_start_raw in install for install in installs)
            messages_carrying_it = sum(loop_start_raw in message for message in recorder.messages)
            assert installs_carrying_it == 0, f'loop start {m + 1} is installed in {installs_carrying_it} workers'
            assert messages_carrying_it == 1, f'loop start {m + 1} crosses to the pool {messages_carrying_it} times'

    @needs_a_pool
    def test_the_pool_computes_the_fid_that_the_client_computes(self, traffic_serial_run, traffic_pool_run):
        """Old equals new across the paths: the loop starts as items give, on the pool, the serial path's fid."""
        assert np.array_equal(traffic_pool_run[0], traffic_serial_run[0])
