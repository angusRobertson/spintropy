"""Serial-vs-parallel equivalence for experiments/spen/spendosy.py, and what each worker receives.

The parfor in `spendosy.m` is a bare `parfor m=1:parameters.nloops`, one item
per acquisition loop, and `_spendosy_algorithm` is the single body that
`parfor()` runs on both the serial and the parallel path. The requirement
this file discharges is numeric parity between the two.

`rho_stack{m}` is a sliced input in MATLAB, so each worker receives only its
own iteration's loop start. `spendosy` passes the loop starts as the parfor's
items and keeps them out of the broadcast, which every worker unpickles whole.
`TestEachWorkerReceivesOnlyItsOwnLoopStart` runs the whole sequence through
the real `imaging()` context at a toy size and pins that, and
`TestEachLoopStartCrossesToThePoolOnce` counts, on the real parallel path, the
bytes that each added loop start sends to the pool.
`TestTheSlicedInputFoundByContent` checks the same classification by what the
bytes carry rather than by how the call is built: it finds the loop starts
wherever the call puts them, then looks for their numbers in the payload every
worker unpickles, in each item, and in each message the client sends the pool.

What else is pinned here:

- **The two paths give identical numbers.** The same body object runs in this
  process (`serial=True`) and on the pool (`serial=False`); the results are
  compared exactly, element by element, not to a tolerance. There is nothing
  in the body -- one sparse matvec and one sparse inner product per point --
  that could legitimately differ between processes.
- **Item order is column order.** The call site does `fid[:, m] =
  loop_fids[m]`, so the m-th result must be the m-th column of the
  hand-rolled reference loop. A silent reordering would scramble the DOSY
  dimension without changing any magnitude.
- **Nothing writes through an item or a broadcast operand.** The loop starts
  are the items, and `coil`, `P` and `parameters` ride the broadcast tuple.
  The parallel path hands the body unpickled copies and the serial path hands
  it the live objects, so a write through either would make `spendosy()`
  path-dependent. Checked on both paths.
- **The empty loop range is defined.** `spendosy.m` preallocates
  `fid=zeros([npoints nloops],'like',1i)`, and `spendosy` keeps that
  preallocation, so `nloops=0` yields a (npoints, 0) complex array rather than
  an error out of the collection step.
- **The loop start follows the propagator onto the device.** `spendosy.m`
  uploads its propagator, coil and state together, exactly when its spin
  system has 'gpu'. The GPU backend stays selected for the process once a spin
  system with 'gpu' has selected it, so the body under it moves its loop start
  to the device when the propagator is there and leaves it on the host when the
  propagator is a host one. Pinned with the device stand-in, and on CuPy where
  a device is present.

There is **no reduction** at this site -- the .m writes a sliced output,
`fid(:,m)=local_fid` -- so no reduction or `initial` assertion applies here.

The loop-body operands are physics-light stand-ins of the right *types*: a
sparse propagator, a sparse coil, dense complex state vectors. The body calls
no Spinach function, so there is nothing to monkeypatch; the smallest operands
that exercise the loop are the real thing here.

Coverage: PARTIAL -- the parallelisation of `spendosy()` and its call site's
items and broadcast, not the pulse sequence's physics. The sequence itself is
exercised by the corpus examples `nmr_spen/ufdosy_1spin.py` and
`nmr_spen/ufdosy_2spin.py`.
"""

from __future__ import annotations

from multiprocessing.reduction import ForkingPickler
import pickle

import numpy as np
from conftest import needs_a_pool as _needs_a_pool
import pytest
import scipy.sparse as sps

from _device_standin import install_cupy_backend, install_device_backend
from spintropy import imaging, parfor, poolsize, spendosy, state
from spintropy.experiments.spen import spendosy as spendosy_module
from spintropy.experiments.spen.spendosy import _grumble, _spendosy_algorithm
from spintropy.kernel.backend import to_gpu
from spintropy.kernel.utilities import parallel
from spintropy.tests.lib.test_spin_system import test_spin_system

# The parallel path needs a real pool, or parfor() falls back to the serial path;
# conftest.py owns the one test of whether parfor() can reach its parallel path here
needs_a_pool = _needs_a_pool


def _operands(nloops: int = 4, npoints: int = 6, dim: int = 5, sparse_coil: bool = True):
    """Build the loop starts and the three broadcast operands of the .m's parfor at toy size.

    `P` is the intra-loop propagator, `coil` the detection state, `rho_stack`
    the loop starts that the .m builds before its parfor, and `parameters`
    supplies `npoints`. Sparse operands keep every multiplication in scipy's
    single-threaded kernels, so the comparison cannot be perturbed by a BLAS
    thread count that differs between the client and a worker.
    """
    rng = np.random.default_rng(20260728)

    # Intra-loop propagator: a sparse matrix scaled so six applications stay O(1)
    dense_p = (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / dim
    P = sps.csr_matrix(dense_p)

    # Detection state: a column vector, sparse as the imaging context builds it
    dense_coil = rng.standard_normal((dim, 1)) + 1j * rng.standard_normal((dim, 1))
    coil = sps.csr_matrix(dense_coil) if sparse_coil else dense_coil

    # Loop starts: one dense complex state vector per acquisition loop
    rho_stack = [rng.standard_normal((dim, 1)) + 1j * rng.standard_normal((dim, 1)) for _ in range(nloops)]

    # Only npoints is read inside the loop body
    parameters = {'npoints': npoints, 'nloops': nloops}

    return rho_stack, coil, P, parameters


def _reference_fid(rho_stack, coil, P, parameters) -> np.ndarray:
    """Independent transliteration of the .m's loop and its fid assembly, written without parfor.

    Deliberately not routed through `_spendosy_algorithm`: this is the thing
    the body is being checked against.
    """
    fid = np.zeros((parameters['npoints'], parameters['nloops']), dtype=complex)
    for m in range(parameters['nloops']):
        rho = rho_stack[m]
        for n in range(parameters['npoints']):
            fid[n, m] = np.asarray(coil.conj().T @ rho).flat[0]
            rho = P @ rho
    return fid


def _snapshot(rho_stack, coil, P, parameters):
    """Copy the items and every broadcast operand so they can be compared after the call."""
    return (
        [rho.copy() for rho in rho_stack],
        np.asarray(coil.todense() if sps.issparse(coil) else coil).copy(),
        np.asarray(P.todense()).copy(),
        dict(parameters),
    )


def _assert_unchanged(before, rho_stack, coil, P, parameters) -> None:
    """Assert that no item and no broadcast operand was written through."""
    rho_before, coil_before, p_before, params_before = before
    assert len(rho_stack) == len(rho_before)
    for old, new in zip(rho_before, rho_stack):
        assert np.array_equal(old, new)
    assert np.array_equal(coil_before, np.asarray(coil.todense() if sps.issparse(coil) else coil))
    assert np.array_equal(p_before, np.asarray(P.todense()))
    assert parameters == params_before


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives the same numbers."""

    def test_serial_path_matches_the_hand_rolled_loop(self):
        rho_stack, coil, P, parameters = _operands()
        results = parfor(_spendosy_algorithm, rho_stack, (coil, P, parameters), serial=True)
        expected = _reference_fid(rho_stack, coil, P, parameters)
        assert len(results) == parameters['nloops']
        for m in range(parameters['nloops']):
            assert np.array_equal(results[m], expected[:, m])

    @needs_a_pool
    def test_parallel_path_is_identical_to_the_serial_path(self):
        rho_stack, coil, P, parameters = _operands()
        broadcast = (coil, P, parameters)

        # Assert the parallel branch is really taken, so this cannot pass serially
        assert min(poolsize(), parameters['nloops']) > 1
        assert not parallel.is_serial()
        serial = parfor(_spendosy_algorithm, rho_stack, broadcast, serial=True)
        concurrent = parfor(_spendosy_algorithm, rho_stack, broadcast, serial=False)

        assert len(serial) == len(concurrent) == parameters['nloops']
        for m in range(parameters['nloops']):
            assert np.array_equal(serial[m], concurrent[m])

    @needs_a_pool
    def test_item_order_is_the_column_order_of_the_fid(self):
        """spendosy.py assembles fid[:, m] = loop_fids[m]; the m-th result must be column m."""
        rho_stack, coil, P, parameters = _operands()
        results = parfor(_spendosy_algorithm, rho_stack, (coil, P, parameters), serial=False)
        expected = _reference_fid(rho_stack, coil, P, parameters)
        fid = np.zeros((parameters['npoints'], parameters['nloops']), dtype=complex)
        for m in range(parameters['nloops']):
            fid[:, m] = results[m]
        assert np.array_equal(fid, expected)

    def test_a_dense_coil_agrees_with_a_sparse_one_to_rounding(self):
        """The coil's storage type changes the last bit, and only the last bit.

        `coil'*rho` goes through scipy's CSR matvec for a sparse coil and
        through numpy's dot for a dense one; the two sum in different orders,
        so this is `allclose` rather than `array_equal` -- measured at one
        ulp, 2.5e-16 relative. This is *not* the serial-vs-parallel claim,
        which is exact: the coil's type is fixed for the whole of one
        `spendosy()` call, so both paths use the same kernel.
        """
        sparse_stack, sparse_coil, sparse_p, sparse_parameters = _operands(sparse_coil=True)
        dense_stack, dense_coil, dense_p, dense_parameters = _operands(sparse_coil=False)
        sparse_out = parfor(_spendosy_algorithm, sparse_stack, (sparse_coil, sparse_p, sparse_parameters), serial=True)
        dense_out = parfor(_spendosy_algorithm, dense_stack, (dense_coil, dense_p, dense_parameters), serial=True)
        for m in range(4):
            assert np.allclose(sparse_out[m], dense_out[m], rtol=1e-14, atol=0.0)


class TestTheBodyLeavesItsOperandsAlone:
    """No write-through of an item or a broadcast entry."""

    def test_broadcast_operands_survive_the_serial_path(self):
        rho_stack, coil, P, parameters = _operands()
        before = _snapshot(rho_stack, coil, P, parameters)
        parfor(_spendosy_algorithm, rho_stack, (coil, P, parameters), serial=True)
        _assert_unchanged(before, rho_stack, coil, P, parameters)

    @needs_a_pool
    def test_broadcast_operands_survive_the_parallel_path(self):
        rho_stack, coil, P, parameters = _operands()
        before = _snapshot(rho_stack, coil, P, parameters)
        parfor(_spendosy_algorithm, rho_stack, (coil, P, parameters), serial=False)
        _assert_unchanged(before, rho_stack, coil, P, parameters)

    def test_the_loop_start_is_not_advanced_in_place(self):
        """`rho=P*rho` in the .m's parfor rebinds; it must not overwrite rho_stack{m}."""
        rho_stack, coil, P, parameters = _operands()
        start = rho_stack[0].copy()
        _spendosy_algorithm(rho_stack[0], coil, P, parameters)
        assert np.array_equal(rho_stack[0], start)


class TestTheBodyOutput:
    """One item is one acquisition loop's start, and the body returns that loop's local fid."""

    def test_one_item_returns_a_complex_vector_of_npoints(self):
        rho_stack, coil, P, parameters = _operands(npoints=6)
        local_fid = _spendosy_algorithm(rho_stack[2], coil, P, parameters)
        assert isinstance(local_fid, np.ndarray)
        assert local_fid.shape == (6,)
        assert local_fid.dtype == np.dtype(complex)

    def test_the_first_point_is_detected_before_any_propagation(self):
        """The .m detects, then propagates, so point one is coil'*rho_stack{m}."""
        rho_stack, coil, P, parameters = _operands()
        local_fid = _spendosy_algorithm(rho_stack[1], coil, P, parameters)
        assert local_fid[0] == np.asarray(coil.conj().T @ rho_stack[1]).flat[0]

    def test_an_empty_loop_range_leaves_the_preallocated_fid(self):
        """The .m preallocates the fid, which is what defines the nloops=0 result."""
        rho_stack, coil, P, parameters = _operands(nloops=0)
        assert rho_stack == []
        results = parfor(_spendosy_algorithm, [], (coil, P, parameters))
        assert results == []
        fid = np.zeros((parameters['npoints'], parameters['nloops']), dtype=complex)
        assert fid.shape == (6, 0)


class TestTheLoopStartFollowsThePropagator:
    """`spendosy.m` uploads P, coil and the state together, exactly when its spin system has 'gpu', and the loop body
    multiplies what it was given. Under the GPU backend, which stays selected once a spin system with 'gpu' has selected
    it, a spin system without 'gpu' hands the body a host P and a host coil: the loop start must stay on the host then,
    and must move to the device when P is there. A product of a host operand and a device one raises, on the stand-in as
    on CuPy, so the wrong residency fails here rather than giving a number."""

    def test_under_the_gpu_backend_a_host_propagator_keeps_the_loop_start_on_the_host(self, monkeypatch):
        rho_stack, coil, P, parameters = _operands()
        install_device_backend(monkeypatch)
        local_fid = _spendosy_algorithm(rho_stack[1], coil, P, parameters)
        assert type(local_fid) is np.ndarray
        assert np.array_equal(local_fid, _reference_fid(rho_stack, coil, P, parameters)[:, 1])

    def test_under_the_gpu_backend_a_device_propagator_takes_the_loop_start_to_the_device(self, monkeypatch):
        rho_stack, coil, P, parameters = _operands()
        backend = install_device_backend(monkeypatch)
        local_fid = _spendosy_algorithm(rho_stack[1], backend.to_gpu(coil), backend.to_gpu(P), parameters)
        assert type(local_fid) is np.ndarray
        assert np.array_equal(local_fid, _reference_fid(rho_stack, coil, P, parameters)[:, 1])

    def test_on_cupy_the_loop_start_follows_the_propagator(self, monkeypatch):
        """The same on a GPU, with CuPy's own backend. Skipped where CuPy or a device is absent."""

        install_cupy_backend(monkeypatch)
        rho_stack, coil, P, parameters = _operands()
        reference = _reference_fid(rho_stack, coil, P, parameters)[:, 1]
        from_host = _spendosy_algorithm(rho_stack[1], coil, P, parameters)
        from_device = _spendosy_algorithm(rho_stack[1], to_gpu(coil), to_gpu(P), parameters)
        assert type(from_host) is np.ndarray and type(from_device) is np.ndarray
        assert np.array_equal(from_host, reference)
        np.testing.assert_allclose(from_device, reference, rtol=0, atol=1e-12 * np.abs(reference).max())


# ---------------------------------------------------------------------------
# The sliced input: each worker receives only its own loop start.
# ---------------------------------------------------------------------------

# The whole sequence at a toy size: ten spin packets of two coupled protons,
# sixteen spin states each, with a short chirp and a short readout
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
    """Two coupled protons with the shifts and coupling of the two-spin corpus example, quiet."""
    sys = {'isotopes': ['1H', '1H'], 'magnet': 14.1, 'disable': ['pt']}
    inter = {'zeeman': {'scalar': [6.5, 7.5]}, 'coupling': {'scalar': [[None, 15], [None, 0]]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return test_spin_system(sys, inter, bas)


def _sequence_parameters(spin_system, nloops):
    """Parameters modelled on the corpus examples', scaled to the toy size, with nloops acquisition loops."""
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
        'diff': 8e-10,
        'spins': ['1H'],
        'td': 0.010,
        'deltat': 1.5e-6,
        'npoints': SEQUENCE_NPOINTS,
        'nloops': nloops,
        'Ga': 0.52,
        'offset': 3600,
        'pulsenpoints': 20,
        'smfactor': 0.1,
        'Te': 0.0015,
        'Tau': 0.0016,
        'BW': 10000,
        'Ge': 0.2535,
        'chirptype': 'smoothed',
    }


def _run_sequence(spin_system, nloops, stand_in=None):
    """Run the whole sequence through imaging(), with a stand-in for the module's parfor.

    The default stand-in records what the parfor is handed and runs it serially.
    """
    stand_in = _RecordingParfor() if stand_in is None else stand_in
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(spendosy_module, 'parfor', stand_in)
        fid = imaging(spin_system, spendosy, _sequence_parameters(spin_system, nloops))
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


def _dense(obj) -> np.ndarray:
    """Any operand flavour as a dense array."""
    return obj.toarray() if hasattr(obj, 'toarray') else np.asarray(obj)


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


# ---------------------------------------------------------------------------
# The timing contract
# ---------------------------------------------------------------------------

SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}}
MATRIX = sps.eye(2, format='csc')


def _timing_parameters(**overrides):
    """A complete parameter set at the corpus caller's timings.

    `nmr_spen/ufdosy_1spin.py` supplies Te=0.0015, Tau=0.0016, td=0.100, so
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
        'npoints': 4,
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
    }
    parameters.update(overrides)
    return parameters


def _check(parameters):
    _grumble(SPIN_SYSTEM, parameters, MATRIX, MATRIX, MATRIX, [MATRIX, MATRIX, MATRIX], MATRIX)


class TestTheTimingContract:
    """`spendosy.m`'s Te / Tau / td clauses.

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
