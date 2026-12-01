"""Serial-vs-parallel equivalence, the stripe delivery and the error analysis for ngce.

Target: src/spintropy/kernel/utilities/ngce.py

The parfor in `ngce.m` is a bare `parfor s=1:nstripes` that integrates
Redfield's tau integral over one contiguous stripe of the MD trajectory per
iteration. `ngce()` runs it through the house `parfor()` motif with one
module-level body, `_ngce_algorithm`, and that body is what most of these tests
exercise directly.

The claims pinned here:

- **Each stripe is its own loop item, and no trajectory frame rides the
  broadcast.** Inside its parfor the `.m` reads the trajectory only as
  `H1(:,s)`, a sliced input, so a MATLAB worker receives the stripes it
  integrates and nothing else. `parfor()` pickles its broadcast whole into
  every worker and sends each item only to the worker that runs it, so the
  stripes must be the items. `TestEachWorkerReceivesOnlyItsOwnStripe` records
  what `ngce()` hands `parfor()`, and counts the bytes that cross to a real pool.
- **Moving the stripes out of the broadcast changes no number.**
  `TestTheDeliveryChangesNoNumber` delivers the stripes the other way -- the
  stripe index as the item, every stripe in the broadcast, cut from the caller's
  trajectory by the `.m`'s own reshape -- and requires the same `R` and `dR`,
  bit for bit. Both deliveries run the same body, so this pins the cutting of
  the stripes, not the body's arithmetic (`KEEP: e6b7232837643bde600165` marks
  the call site).
- **What a worker receives is what MATLAB sends it.** The `.m` trims the
  trajectory to whole stripes before its parfor, and MATLAB sends the sliced
  input's column `s` to the one worker that runs iteration `s`.
  `TestEachFrameCrossesOnceInsideItsOwnStripe` finds every frame by its bytes in
  what the client sends a real pool: each frame of a whole stripe crosses once,
  inside the task of its own stripe and in order, a trimmed frame never, and the
  broadcast install carries none. `TestNoFrameIsSerialisedOutsideItsOwnTask` has
  every frame count its own serialisations, whichever pickler makes them: once
  for the pool task that carries it, and none on the serial path.
- **`R` and `dR` are the `.m`'s arithmetic.**
  `TestRAndDRAgreeWithAnIndependentTransliteration` compares `ngce()` on both
  paths with a dense transliteration of the `.m` that shares no code with
  `ngce.py`, and checks that stripes started one frame late would move `R` far
  beyond the tolerance.
- **The two paths give bit-identical stripe quadruplets**, in item order. The
  same body object runs serially and on the pool, so anything else would mean
  the motif has leaked state. Asserted with `np.array_equal`, not `allclose`.
- **Both storage branches of the extraction are carried across.** The `.m`'s
  extraction is a single `find(F)`; the body needs two branches because a
  `clean_up` result may come back sparse (`.tocoo()`) or dense (`np.nonzero`),
  and which one it is depends only on the tolerances. Both are exercised, and
  their assembled superoperators are compared against each other.
- **The extraction returns flat arrays.** Indexing an `np.matrix` gives
  `(1, nnz)` rather than `(nnz,)`; a body that returned that shape would make
  `np.concatenate` in the client either raise or produce a 2-D array that does
  not line up with the 1-D row and column indices.
- **The body writes through to nothing.** `P` and the trajectory stripes are
  read-only operands, a broadcast and the items: the `.m` aliases them
  (`H1s=H1(:,s); Ps=P;`) and never assigns into either. An in-place write would
  corrupt the serial path and leave the parallel path clean -- the
  path-dependent bug this motif exists to abolish. Asserted on both paths, in
  both storage flavours.
- **The parallel path really runs in other processes, and really runs this
  module's code.** A stand-in for `clean_up` stamps the worker's process id
  onto every element it returns, so a silent serial fallback cannot pass as a
  green tick. That test is skipped under `worker_cannot_see_a_patch`, because
  the pool's workers re-import from disk and never see the stand-in; the byte
  counts of `TestEachWorkerReceivesOnlyItsOwnStripe` and
  `TestEachFrameCrossesOnceInsideItsOwnStripe` show instead that the pool is
  used.
- **`ngce()` end to end agrees with itself under `SPINTROPY_SERIAL=1`**, on a
  real two-spin `sphten-liouv` system, bit for bit.
- **`dR` is `None` unless it is asked for, and is a real non-negative matrix of
  `R`'s shape when it is.** MATLAB gates the squared accumulator and the error
  analysis on `nargout>1`; `ngce()`'s arity never varies, so the unrequested
  slot has to carry `None` rather than a zero matrix that would read as a
  measurement.

Every claim above that depends on the parallel path having been taken carries
`needs_a_pool` from `tests/conftest.py`. Where `parfor()` cannot reach that path
it silently runs the serial one, so an unguarded serial-vs-parallel test would
compare the serial path against itself and pass green. Tests parametrized over
`serial` carry the guard on the `serial=False` case only, through
`PARALLEL_SERIAL`: the `serial=True` case asserts the same thing serially and
stays runnable everywhere.

There is no reduction at this site and therefore no reduction test: the `.m`
preallocates four sliced OUTPUT cells (`rows`, `cols`, `vals`, `vals_sq`)
before its parfor, writes them inside it, and only assembles them after the
loop. `parfor()` is called without `reduction=`.

The synthetic operands keep `clean_up` real -- it is microseconds at this size
-- and stand in only for the MD trajectory and the propagator ladder, which the
end-to-end test builds for real.

Coverage: the `parfor` motif, the delivery of the stripes to the workers,
the extraction's flat arrays, the shape of the returned superoperator, and the
`calc_err` gate. The physics of Redfield's integral is verified against MATLAB
in an oracle run rather than here. The corpus examples
`relaxation_theory/from_md/{ngce_test,sucrose_three_spins,sucrose_eight_spins}.py`
call `ngce()` on real trajectories; nothing here says how their results compare
with MATLAB's.
"""

from __future__ import annotations

from multiprocessing.reduction import ForkingPickler
import contextlib
import operator
import os
import pickle

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sps

from conftest import needs_a_pool, worker_cannot_see_a_patch
from spintropy import assume, basis, create, hamiltonian, ngce, num2str, orientation, parfor, poolsize
from spintropy.kernel.utilities import ngce as ngce_module
from spintropy.kernel.utilities.ngce import _ngce_algorithm

# Only the serial=False case claims the parallel path, so only it is marked; the serial=True case
# asserts the same thing serially and keeps running on a machine that has no pool
PARALLEL_SERIAL = [True, pytest.param(False, marks=needs_a_pool)]

# Smallest operand set that still does the corpus's per-item work: a trapezium
# rule over several distinct propagators. Five stripes is comfortably more than
# the two items a two-core mask needs to take the parallel path.
DIM = 6
N_TAU_INT_STEPS = 8
NSTRIPES = 5

# The MD time step relaxation_theory/from_md/ngce_test.py uses
DT = 4.0e-12

# The correlation time that example estimates, and the stripe it sets: the tau
# integral runs over five correlation times of 25 steps each
TAU_C = 1.0e-10
REAL_STRIPE = 125

# Two trajectory lengths that clear ngce's three input guards: 40 and 48 stripes
SHORT_FRAMES = 5001
LONG_FRAMES = 6001

# The synthetic case of the transport and transliteration tests: at dt = 1 and tau_est = 10 a stripe is
# 5*ceil(tau_est/dt) = 50 frames and ngce refuses fewer than 2001 frames, so 2026 frames are 40 whole
# stripes and 26 frames past the last of them, which the .m trims away before its parfor
TRANSPORT_DIM = 4
TRANSPORT_DT = 1.0
TRANSPORT_TAU = 10.0
TRANSPORT_STRIPE = 50
TRANSPORT_FRAMES = 2026
TRANSPORT_STRIPES = TRANSPORT_FRAMES // TRANSPORT_STRIPE
TRANSPORT_TRIMMED = TRANSPORT_STRIPES * TRANSPORT_STRIPE

# create()'s default tolerances, with the two storage knobs moved to pin one branch of the extraction each;
# at the defaults clean_up densifies a result of dim < 200, as ngce_test.py (dim 16) and
# sucrose_three_spins.py (dim 64) see, and keeps a larger one sparse, as sucrose_eight_spins.py sees
TOLS_DENSE = {'liouv_zero': 1e-10, 'small_matrix': 200, 'dense_matrix': 0.15}
TOLS_SPARSE = {'liouv_zero': 1e-10, 'small_matrix': 0, 'dense_matrix': 2.0}


def _dense_of(operand):
    """Dense ndarray view of a dense or sparse operand."""
    return operand.toarray() if sps.issparse(operand) else np.asarray(operand)


def _ramp(seed):
    """Deterministic DIM x DIM complex matrix, distinct for every seed.

    Scaled to 1e7 rad/s, the order of a laboratory frame Hamiltonian
    superoperator element, so that the clean_up tolerance grid at
    liouv_zero = 1e-10 neither chops the result to zero nor keeps every digit.
    """
    values = np.arange(DIM * DIM, dtype=float).reshape(DIM, DIM)
    return 1e7 * ((values + 3.0 * seed) * (1.0 + 0.25j) - 7.0 * seed)


def _unit_state():
    """`unit_state(spin_system)` for a sphten-liouv basis of DIM states.

    `unit_state.m` returns `sparse(1,1,1,size(bas.basis,1),1)`, so the T(0,0)
    population is the first basis element and U is the first unit vector.
    """
    return sps.csc_matrix((np.array([1.0]), (np.array([0]), np.array([0]))), shape=(DIM, 1))


def _operands(flavour, calc_err=True):
    """Build the items and the broadcast tuple of ngce.py's parfor() call site.

    Returns the trajectory cut into stripes, which are the loop items, and the
    broadcast that follows them into the body.

    'dense'  tolerances that make clean_up densify, so the accumulator F ends
             up an np.matrix and the extraction takes the np.nonzero branch
    'sparse' tolerances that keep clean_up sparse, so the extraction takes the
             .tocoo() branch
    """
    if flavour not in ('dense', 'sparse'):
        raise ValueError(f'unknown operand flavour: {flavour!r}')
    sparse = flavour == 'sparse'

    def wrap(matrix):
        return sps.csr_matrix(matrix) if sparse else matrix

    # The trimmed trajectory, cut into stripes as the .m reshapes it
    H1 = [wrap(_ramp(n)) for n in range(NSTRIPES * N_TAU_INT_STEPS)]
    H1_stripes = [H1[s * N_TAU_INT_STEPS : (s + 1) * N_TAU_INT_STEPS] for s in range(NSTRIPES)]

    # The propagator ladder, seeded with the identity
    P = [sps.eye(DIM, format='csc')]
    P.extend(wrap(_ramp(1000 + n)) for n in range(1, N_TAU_INT_STEPS))

    # The unit state projector, hoisted above the loop as the .m hoists it
    U = _unit_state()
    USP = U @ U.conj().T

    # Everything clean_up and the body read out of the spin system
    tols = dict(TOLS_SPARSE if sparse else TOLS_DENSE)
    spin_system = {'sys': {'disable': [], 'output': 'hush'}, 'tols': tols}

    broadcast = (P, spin_system, DT, N_TAU_INT_STEPS, tols['liouv_zero'], U, USP, calc_err, DIM)
    return H1_stripes, broadcast


def _assemble(stripes, part=2):
    """The client-side assembly of ngce.py, on a list of stripe quadruplets.

    Mirror of the .m's assembly after its parfor, where MATLAB's sparse() sums duplicate
    (row, col) entries exactly as scipy's csc_matrix constructor does. `part` 2
    is `vals` and gives `R_sum`; `part` 3 is `vals_sq` and gives `R_sq_sum`.
    """
    rows = np.concatenate([stripe[0] for stripe in stripes])
    cols = np.concatenate([stripe[1] for stripe in stripes])
    vals = np.concatenate([stripe[part] for stripe in stripes])
    return sps.csc_matrix((vals, (rows, cols)), shape=(DIM, DIM))


def _pid_clean_up(spin_system, a, nonzero_tol):
    """Stand-in for clean_up that stamps the process id on every element.

    Every trapezium term becomes the same constant, so the stripe integral is
    the real symmetric (N_TAU_INT_STEPS - 1) * pid everywhere except at the
    (0, 0) element, which the .m's trace-preserving projection zeroes; the
    first surviving non-zero therefore divides the process id back out exactly.
    """
    return np.full(np.shape(a), float(os.getpid()))


def _pids_of(stripes):
    """Recover the process ids the patched clean_up encodes."""
    return {round(float(stripe[2][0]) / (N_TAU_INT_STEPS - 1)) for stripe in stripes}


def _real_spin_system():
    """The two-spin dipolar system relaxation_theory/from_md/ngce_test.py builds."""
    sys_dict = {'magnet': 9.4, 'isotopes': ['1H', '13C'], 'output': 'hush'}
    inter = {
        'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.02])],
        'relaxation': ['redfield'],
        'equilibrium': 'zero',
        'rlx_keep': 'labframe',
        'tau_c': [1.0e-10],
    }
    spin_system = create(sys_dict, inter)
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def _real_trajectory(Q, n_frames=SHORT_FRAMES):
    """A trajectory long enough to clear ngce's three input guards.

    The guards demand 50 trajectory points per H0 period, 10 per tau_est
    and 200 tau_est per trajectory, which at dt = tau_c/25 forces 5001 points.
    Building 5001 distinct `orientation()` matrices costs 40 seconds, so 16
    distinct orientations are cycled instead: the walk is then periodic, which
    is physical nonsense but numerically irrelevant -- what is asserted below
    is that the two paths agree, not what they agree on. The stripe length,
    125, is coprime with 16, so no two stripes are identical.
    """
    rng = np.random.default_rng(20260728)
    eulers = rng.uniform(0.0, 2.0 * np.pi, size=(16, 3))
    base = [orientation(Q, eulers[n, :]) for n in range(eulers.shape[0])]
    return [base[n % len(base)] for n in range(n_frames)]


def _distinct_trajectory(Q, n_frames):
    """The trajectory of `_real_trajectory`, with every frame an object of its own.

    A frame's identity then says where in the trajectory it sits, and a pickle
    cannot share one frame between two places, so each frame can be traced into
    the items and counted in the bytes that cross to the pool.
    """
    return [frame.copy() for frame in _real_trajectory(Q, n_frames)]


def _reachable_leaves(value, seen=None):
    """Every object reachable from value through dicts, lists and tuples that is none of those."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return []
    seen.add(id(value))
    if isinstance(value, dict):
        return [leaf for entry in value.values() for leaf in _reachable_leaves(entry, seen)]
    if isinstance(value, (list, tuple)):
        return [leaf for entry in value for leaf in _reachable_leaves(entry, seen)]
    return [value]


class _RecordingParfor:
    """Stand-in for the module's parfor: records what it is handed, then runs the real one serially."""

    def __init__(self):
        self.calls = 0
        self.items = None
        self.broadcast = None

    def __call__(self, body, items, broadcast=(), **options):
        self.calls += 1
        self.items = list(items)
        self.broadcast = tuple(broadcast)
        options['serial'] = True
        return parfor(body, self.items, self.broadcast, **options)


class _CountingParfor:
    """Stand-in for the module's parfor: runs the real one as called, counting the bytes sent to the pool.

    Every message the client sends a pool worker, a broadcast install or an
    item, is serialised by multiprocessing's ``ForkingPickler.dumps``, so the
    sizes recorded here are the bytes that cross to the workers during exactly
    one call of the real parfor. A call whose workers already hold its
    broadcast skips the install, so the pool is first handed another one, and
    every counted call pays for its own install.
    """

    def __init__(self):
        self.calls = 0
        self.message_sizes: list = []

    def __call__(self, body, items, broadcast=(), **options):
        self.calls += 1
        parfor(operator.neg, range(2 * poolsize()), serial=False)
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


def _stripe_by_index(s, body, stripes, *broadcast):
    """The index delivery's loop body: read stripe s out of the broadcast, then integrate it."""
    return body(stripes[s], *broadcast)


class _IndexDeliveryParfor:
    """Stand-in for the module's parfor that delivers the stripes by index.

    It ignores the items it is handed and cuts the caller's trajectory itself,
    as the .m's reshape cuts H1 into columns of `stripe_length` frames. The
    stripe list rides the broadcast and the loop items are the stripe indices,
    the delivery the test compares `ngce()`'s against.
    """

    def __init__(self, H1, stripe_length):
        self.H1 = H1
        self.stripe_length = stripe_length
        self.calls = 0

    def __call__(self, body, items, broadcast=(), **options):
        self.calls += 1
        nstripes = len(self.H1) // self.stripe_length
        stripes = [self.H1[s * self.stripe_length : (s + 1) * self.stripe_length] for s in range(nstripes)]
        return parfor(_stripe_by_index, range(nstripes), (body, stripes, *broadcast), serial=True)


def _recorded_run(two_spin, n_frames):
    """ngce() on a trajectory of distinct frames, with what it hands its parfor recorded."""
    spin_system, H0, Q = two_spin
    H1 = _distinct_trajectory(Q, n_frames)
    recorder = _RecordingParfor()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ngce_module, 'parfor', recorder)
        R, dR = ngce(spin_system, H0, H1, DT, TAU_C, 1e-3, calc_err=True)
    return H1, recorder, R, dR


@pytest.fixture(scope='module')
def two_spin():
    """The two-spin system of `_real_spin_system`, its H0, and its anisotropic basis Q."""
    spin_system = _real_spin_system()
    H0, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
    return spin_system, H0, Q


@pytest.fixture(scope='module')
def short_run(two_spin):
    return _recorded_run(two_spin, SHORT_FRAMES)


@pytest.fixture(scope='module')
def long_run(two_spin):
    return _recorded_run(two_spin, LONG_FRAMES)


def _random_hermitian(rng, dim):
    """A dense dim x dim complex Hermitian matrix with entries of order one."""
    raw = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    return (raw + raw.conj().T) / 2


def _transport_case():
    """A four-state spin system, its H0, and a trajectory of distinct dense frames.

    H0 is scaled to a 2-norm of 0.05, so its shortest period holds 2*pi/0.05,
    about 126, trajectory points, above the 50 ngce demands. Every frame is a
    Hermitian matrix of its own random entries, so the bytes of one frame occur
    nowhere else. The clean-up tolerances sit far below every element, so the
    rounding ngce applies is far below the precision the transliteration test
    compares at.
    """
    rng = np.random.default_rng(20261028)
    H0 = _random_hermitian(rng, TRANSPORT_DIM)
    H0 = 0.05 * H0 / np.linalg.norm(H0, 2)
    frames = [_random_hermitian(rng, TRANSPORT_DIM) for _ in range(TRANSPORT_FRAMES)]
    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': []},
        'bas': {'formalism': 'sphten-liouv', 'basis': np.zeros((TRANSPORT_DIM, 1))},
        'tols': {'liouv_zero': 1e-14, 'prop_chop': 1e-14, 'dense_matrix': 0.5, 'small_matrix': 10},
    }
    return spin_system, H0, frames


@pytest.fixture(scope='module')
def transport_case():
    """The spin system, H0 and frames of `_transport_case`, built once."""
    return _transport_case()


@contextlib.contextmanager
def _pool_messages_kept():
    """Keep, as bytes, every message the client pickles for a pool worker inside the block.

    multiprocessing serialises each task it hands a pool worker -- a broadcast
    install or a loop item -- with ``ForkingPickler.dumps``, and each task is
    taken by exactly one worker, so every message kept is what one worker
    received.
    """
    messages: list = []
    original_dumps = ForkingPickler.dumps

    # Copy each message as it is made, in whichever client thread makes it
    def keeping_dumps(cls, obj, protocol=None):
        message = original_dumps(obj, protocol)
        messages.append(bytes(message))
        return message

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ForkingPickler, 'dumps', classmethod(keeping_dumps))
        yield messages


class _TracedFrame(np.ndarray):
    """A trajectory frame that logs its index each time any pickler serialises it.

    It pickles as the plain array it views, so a pool worker unpickles an
    ordinary ndarray and needs nothing from this module. Arrays computed from it
    carry no log and are never counted.
    """

    serialisation_log: list | None = None
    frame_index: int = -1

    def __reduce_ex__(self, protocol):
        if self.serialisation_log is not None:
            self.serialisation_log.append(self.frame_index)
        return self.view(np.ndarray).__reduce_ex__(protocol)


def _traced_trajectory(frames, serialisation_log):
    """Views of the frames that log their own trajectory index into serialisation_log."""
    traced = []
    for frame_index, frame in enumerate(frames):
        view = frame.view(_TracedFrame)
        view.serialisation_log = serialisation_log
        view.frame_index = frame_index
        traced.append(view)
    return traced


def _transliterated_ngce(H0, H1, dt, tau_est):
    """R and dR by ngce.m's own arithmetic, in dense numpy, one stripe after another.

    The .m's steps in the .m's order, and nothing of `ngce.py`: the propagator
    ladder P{1}=I, P{n}=expm(-1i*H0*dt)*P{n-1}; the trajectory trimmed to whole
    stripes of 5*ceil(tau_est/dt) points, stripe s holding points s*n to
    s*n+n-1; for each stripe the trapezium rule over
    -dt*H1s{1}*P{tau}*H1s{tau}*P{tau}', then its real symmetric part with the
    unit state projected out; R the mean of the stripes and dR the standard
    error of that mean, from the stripes' sums and sums of squares; and the
    unit state projected out of R once more. The unit state is the first basis
    vector, as unit_state.m makes it for sphten-liouv. The .m's clean-up, and
    its regularisation, which a zero reg skips, are left out.
    """
    dim = H0.shape[0]
    n_tau_int_steps = 5 * int(np.ceil(tau_est / dt))
    nstripes = len(H1) // n_tau_int_steps

    # The propagator ladder
    step = scipy.linalg.expm(-1j * dt * H0)
    P = [np.eye(dim)]
    for n in range(1, n_tau_int_steps):
        P.append(step @ P[n - 1])

    # The unit state and its projector
    U = np.zeros((dim, 1))
    U[0, 0] = 1.0
    USP = U @ U.T

    # Each stripe's integral, summed and summed in squares
    stripe_sum = np.zeros((dim, dim))
    stripe_sq_sum = np.zeros((dim, dim))
    for s in range(nstripes):
        H1s = H1[s * n_tau_int_steps : (s + 1) * n_tau_int_steps]
        F = np.zeros((dim, dim), dtype=complex)
        f_curr = -dt * H1s[0] @ P[0] @ H1s[0] @ P[0].conj().T
        for tau in range(1, n_tau_int_steps):
            f_next = -dt * H1s[0] @ P[tau] @ H1s[tau] @ P[tau].conj().T
            F = F + (f_curr + f_next) / 2
            f_curr = f_next
        F = np.real(F + F.conj().T) / 2
        F = F - (U.T @ F @ U)[0, 0] * USP
        stripe_sum = stripe_sum + F
        stripe_sq_sum = stripe_sq_sum + F**2

    # The mean, the standard error of the mean, and the unit state left undamped
    R = stripe_sum / nstripes
    variance = (stripe_sq_sum - stripe_sum**2 / nstripes) / (nstripes * (nstripes - 1))
    dR = np.sqrt(np.where(variance < 0.0, 0.0, variance))
    R = R - (U.T @ R @ U)[0, 0] * USP
    return R, dR


class TestEachWorkerReceivesOnlyItsOwnStripe:
    """``H1(:,s)`` is a sliced input: a MATLAB worker receives its own stripes, never the whole trajectory.

    The parallel path pickles the broadcast once per call and every worker
    unpickles all of it, while each item travels only to the worker that runs
    it. So the stripes must be the items, and the broadcast must not grow with
    the length of the trajectory.
    """

    def test_every_item_is_one_stripe_of_the_callers_trajectory(self, short_run, long_run):
        """Item s holds frames s*125 to s*125+124 of the caller's list, the same objects, in order."""
        for H1, recorder, _, _ in (short_run, long_run):
            assert recorder.calls == 1
            assert len(recorder.items) == len(H1) // REAL_STRIPE
            assert all(hasattr(item, '__len__') for item in recorder.items)
            for s, stripe in enumerate(recorder.items):
                assert len(stripe) == REAL_STRIPE
                assert all(frame is H1[s * REAL_STRIPE + k] for k, frame in enumerate(stripe))

    def test_no_frame_is_reachable_from_the_broadcast(self, long_run):
        """The broadcast is the .m's broadcast variables; no trajectory frame rides inside it."""
        H1, recorder, _, _ = long_run
        frame_ids = {id(frame) for frame in H1}
        leaves = _reachable_leaves(recorder.broadcast)
        assert sum(id(leaf) in frame_ids for leaf in leaves) == 0

    def test_the_broadcast_does_not_grow_with_the_trajectory(self, short_run, long_run):
        """A thousand more frames add eight stripes to a broadcast that carries them, and nothing to this one."""
        one_frame = len(pickle.dumps(short_run[0][0], protocol=pickle.HIGHEST_PROTOCOL))
        short_payload = len(pickle.dumps(short_run[1].broadcast, protocol=pickle.HIGHEST_PROTOCOL))
        long_payload = len(pickle.dumps(long_run[1].broadcast, protocol=pickle.HIGHEST_PROTOCOL))
        assert abs(long_payload - short_payload) < one_frame

    @needs_a_pool
    def test_each_added_stripe_crosses_to_the_pool_once(self, two_spin, long_run):
        """Eight more stripes add eight stripes' bytes to what the client sends the pool, once each.

        Measured on the real parallel path. A stripe in the broadcast would
        reach every worker of the pool, so it would add its bytes once per
        worker, and a pool has two workers at the least.
        """
        spin_system, H0, Q = two_spin

        # The same system at two trajectory lengths, each through the real parfor
        short_counter, long_counter = _CountingParfor(), _CountingParfor()
        long_H1 = _distinct_trajectory(Q, LONG_FRAMES)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ngce_module, 'parfor', short_counter)
            ngce(spin_system, H0, _distinct_trajectory(Q, SHORT_FRAMES), DT, TAU_C, 1e-3, calc_err=True)
            patch.setattr(ngce_module, 'parfor', long_counter)
            long_R, long_dR = ngce(spin_system, H0, long_H1, DT, TAU_C, 1e-3, calc_err=True)
        assert short_counter.calls == long_counter.calls == 1

        # The parallel path computes what the serial path computes
        assert np.array_equal(long_R.toarray(), long_run[2].toarray())
        assert np.array_equal(long_dR.toarray(), long_run[3].toarray())

        # Each added stripe crosses once: its own bytes and a task's framing
        added_stripes = LONG_FRAMES // REAL_STRIPE - SHORT_FRAMES // REAL_STRIPE
        one_stripe = len(pickle.dumps(long_H1[:REAL_STRIPE], protocol=pickle.HIGHEST_PROTOCOL))
        added_bytes = sum(long_counter.message_sizes) - sum(short_counter.message_sizes)
        assert added_bytes > 0.9 * added_stripes * one_stripe
        assert added_bytes < 1.5 * added_stripes * one_stripe


class TestTheDeliveryChangesNoNumber:
    """Delivering the stripes as the items gives the same superoperators as delivering them by index.

    Both deliveries run the same body, so this pins the cutting of the
    stripes: a stripe started one frame late fails it. It cannot see a change to
    the body's arithmetic (`KEEP: e6b7232837643bde600165` marks the call site).
    """

    def test_R_and_dR_are_those_of_the_index_delivery(self, two_spin, long_run):
        """The index delivery, rebuilt from the caller's trajectory, gives the same R and dR bit for bit."""
        spin_system, H0, _ = two_spin
        H1, _, R, dR = long_run
        index_delivery = _IndexDeliveryParfor(H1, REAL_STRIPE)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ngce_module, 'parfor', index_delivery)
            R_index, dR_index = ngce(spin_system, H0, H1, DT, TAU_C, 1e-3, calc_err=True)
        assert index_delivery.calls == 1
        assert np.abs(R.toarray()).max() > 0.0
        assert np.array_equal(R.toarray(), R_index.toarray())
        assert np.array_equal(dR.toarray(), dR_index.toarray())


class TestEachFrameCrossesOnceInsideItsOwnStripe:
    """What each pool worker receives, read from the bytes the client sends it.

    The .m trims the trajectory to whole stripes and reads it inside its parfor
    only as ``H1(:,s)``, a sliced input, which MATLAB sends to the one worker
    that runs iteration ``s``. So every frame of a whole stripe must cross to
    the pool exactly once, in a task that carries its whole stripe in
    trajectory order and no other frame; a trimmed frame must not cross at
    all; and the broadcast install, which every worker receives, must carry no
    frame. A pickle of a dense array carries the array's bytes verbatim, so
    each frame is found by its bytes, however a task packs it.
    """

    @needs_a_pool
    def test_every_frame_crosses_once_in_the_task_of_its_own_stripe(self, transport_case):
        spin_system, H0, frames = transport_case

        # Another call's broadcast first, so that this call installs its own
        parfor(operator.neg, range(2 * poolsize()), serial=False)

        # Everything the client sends the pool while ngce runs
        with _pool_messages_kept() as messages:
            ngce(spin_system, H0, frames, TRANSPORT_DT, TRANSPORT_TAU, calc_err=True)

        # How many copies of each frame each message carries
        frame_bytes = [frame.tobytes() for frame in frames]
        copies = np.zeros((len(messages), len(frames)), dtype=int)
        for k, message in enumerate(messages):
            for n, chunk in enumerate(frame_bytes):
                copies[k, n] = message.count(chunk)

        # Every frame of a whole stripe crosses once, and no trimmed frame crosses
        crossings = copies.sum(axis=0)
        assert sorted(set(crossings[:TRANSPORT_TRIMMED].tolist())) == [1]
        assert sorted(set(crossings[TRANSPORT_TRIMMED:].tolist())) == [0]

        # A message that carries a frame carries its whole stripe, in order, and nothing else
        carriers = [k for k in range(len(messages)) if copies[k].any()]
        assert len(carriers) == TRANSPORT_STRIPES
        for k in carriers:
            carried = np.flatnonzero(copies[k])
            first = int(carried[0])
            assert first % TRANSPORT_STRIPE == 0
            assert carried.tolist() == list(range(first, first + TRANSPORT_STRIPE))
            positions = [messages[k].find(frame_bytes[n]) for n in carried]
            assert positions == sorted(positions)


class TestNoFrameIsSerialisedOutsideItsOwnTask:
    """How many times the client serialises each frame, counted by the frame itself.

    MATLAB copies a sliced input only to send it, column ``s`` to the worker
    that runs iteration ``s``, and without a pool copies nothing. So a frame is
    serialised once for the pool task that carries it and at no other time:
    not into the broadcast, which ``parfor`` pickles on both paths to check it
    and keeps as the payload its workers install, and not at all on the serial
    path. Every pickler calls ``__reduce_ex__``, so the count does not depend
    on which pickler a path uses.
    """

    @pytest.mark.parametrize('serial', PARALLEL_SERIAL)
    def test_a_frame_is_serialised_once_for_the_pool_task_that_carries_it(self, transport_case, serial, monkeypatch):
        spin_system, H0, frames = transport_case
        serialisation_log: list = []
        traced = _traced_trajectory(frames, serialisation_log)

        # The serial path by the machine condition parfor owns, or the pool
        if serial:
            monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        ngce(spin_system, H0, traced, TRANSPORT_DT, TRANSPORT_TAU, calc_err=True)

        # Once for each frame of a whole stripe on the pool, never serially, never past the last stripe
        serialisations = np.bincount(np.asarray(serialisation_log, dtype=int), minlength=TRANSPORT_FRAMES)
        assert sorted(set(serialisations[:TRANSPORT_TRIMMED].tolist())) == [0 if serial else 1]
        assert sorted(set(serialisations[TRANSPORT_TRIMMED:].tolist())) == [0]

        # The log is live for both picklers, and a logged frame arrives as a plain array
        unpickled = pickle.loads(pickle.dumps(traced[TRANSPORT_TRIMMED], protocol=pickle.HIGHEST_PROTOCOL))
        ForkingPickler.dumps(traced[TRANSPORT_TRIMMED + 1])
        assert serialisation_log[-2:] == [TRANSPORT_TRIMMED, TRANSPORT_TRIMMED + 1]
        assert type(unpickled) is np.ndarray
        assert np.array_equal(unpickled, frames[TRANSPORT_TRIMMED])


class TestRAndDRAgreeWithAnIndependentTransliteration:
    """R and dR are what ngce.m's arithmetic gives on the same trajectory, on either path.

    The reference, ``_transliterated_ngce``, is a dense transliteration of the
    .m written for this test, sharing no code with `ngce.py`. It agrees with
    `ngce()` to round-off, while stripes that start one frame late -- the smallest
    misdelivery there is -- move R by orders of magnitude more than the
    tolerance, which the test checks as well.
    """

    @pytest.mark.parametrize('serial', PARALLEL_SERIAL)
    def test_R_and_dR_agree_with_the_transliteration(self, transport_case, serial, monkeypatch):
        spin_system, H0, frames = transport_case

        # The serial path by the machine condition parfor owns, or the pool
        if serial:
            monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        R, dR = ngce(spin_system, H0, frames, TRANSPORT_DT, TRANSPORT_TAU, calc_err=True)

        # The .m's arithmetic on the same trajectory
        R_reference, dR_reference = _transliterated_ngce(H0, frames, TRANSPORT_DT, TRANSPORT_TAU)
        R_tolerance = 1e-10 * np.abs(R_reference).max()
        dR_tolerance = 1e-8 * dR_reference.max()

        # Agreement to round-off, in both outputs
        assert np.abs(R.toarray() - R_reference).max() < R_tolerance
        assert np.abs(dR.toarray() - dR_reference).max() < dR_tolerance

        # Stripes that start a frame late give an R the tolerance cannot mistake
        R_late, _ = _transliterated_ngce(H0, frames[1:], TRANSPORT_DT, TRANSPORT_TAU)
        assert np.abs(R_late - R_reference).max() > 1e6 * R_tolerance


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives the same stripe quadruplets."""

    @needs_a_pool
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_serial_and_parallel_stripes_are_identical(self, flavour):
        H1_stripes, broadcast = _operands(flavour)
        serial = parfor(_ngce_algorithm, H1_stripes, broadcast, serial=True)
        concurrent = parfor(_ngce_algorithm, H1_stripes, broadcast, serial=False)
        assert len(serial) == len(concurrent) == NSTRIPES
        for s in range(NSTRIPES):
            for part in range(4):
                assert np.array_equal(serial[s][part], concurrent[s][part])

    @needs_a_pool
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_the_assembled_superoperators_are_identical(self, flavour):
        H1_stripes, broadcast = _operands(flavour)
        serial = _assemble(parfor(_ngce_algorithm, H1_stripes, broadcast, serial=True))
        concurrent = _assemble(parfor(_ngce_algorithm, H1_stripes, broadcast, serial=False))
        assert np.array_equal(serial.toarray(), concurrent.toarray())

    def test_every_stripe_gives_a_different_integral(self):
        """Guard the equivalence tests above: identical items would pass them trivially."""
        H1_stripes, broadcast = _operands('dense')
        stripes = parfor(_ngce_algorithm, H1_stripes, broadcast, serial=True)
        for s in range(1, NSTRIPES):
            assert not np.array_equal(stripes[0][2], stripes[s][2])

    def test_the_dense_and_sparse_flavours_agree(self):
        """Storage flavour is a choice about representation, not about arithmetic."""
        dense = _assemble(parfor(_ngce_algorithm, *_operands('dense'), serial=True))
        sparse = _assemble(parfor(_ngce_algorithm, *_operands('sparse'), serial=True))
        assert np.allclose(dense.toarray(), sparse.toarray(), rtol=1e-12, atol=0.0)


class TestTheExtractionReturnsFlatArrays:
    """Each stripe's extraction is four flat arrays, without which ngce() cannot assemble R."""

    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    @pytest.mark.parametrize('serial', PARALLEL_SERIAL)
    def test_the_quadruplet_is_four_matched_one_dimensional_arrays(self, flavour, serial):
        H1_stripes, broadcast = _operands(flavour)
        stripes = parfor(_ngce_algorithm, H1_stripes, broadcast, serial=serial)
        for rows, cols, vals, vals_sq in stripes:
            assert rows.ndim == cols.ndim == vals.ndim == vals_sq.ndim == 1
            assert rows.size == cols.size == vals.size == vals_sq.size
            assert rows.size > 0

    def test_the_dense_branch_really_accumulates_into_an_np_matrix(self):
        """The 'dense' flavour must reach the branch where an np.matrix arises.

        `csc_matrix + ndarray` returns np.matrix, so F is an np.matrix from the
        first trapezium step onward and `F_scaled[r, c]` would be (1, nnz).
        """
        F = sps.csc_matrix((DIM, DIM)) + np.ones((DIM, DIM), dtype=complex)
        assert isinstance(F, np.matrix)
        assert np.shape(F[np.nonzero(np.asarray(F))]) == (1, DIM * DIM)
        assert np.asarray(F)[np.nonzero(np.asarray(F))].shape == (DIM * DIM,)

    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_the_client_side_assembly_survives_concatenation(self, flavour):
        """The `.m`'s assembly: cell2mat, then sparse(rows, cols, vals, ...)."""
        H1_stripes, broadcast = _operands(flavour)
        stripes = parfor(_ngce_algorithm, H1_stripes, broadcast, serial=True)
        rows = np.concatenate([stripe[0] for stripe in stripes])
        vals = np.concatenate([stripe[2] for stripe in stripes])
        assert rows.ndim == vals.ndim == 1
        assert rows.size == sum(stripe[0].size for stripe in stripes)
        assembled = _assemble(stripes)
        assert assembled.shape == (DIM, DIM)
        assert np.isfinite(assembled.toarray()).all()


class TestTheParallelPathReallyForks:
    """A serial fallback must not be able to pass as a green tick."""

    @needs_a_pool
    @worker_cannot_see_a_patch
    def test_the_body_runs_in_other_processes(self, monkeypatch):
        monkeypatch.setattr(ngce_module, 'clean_up', _pid_clean_up)
        pids = _pids_of(parfor(_ngce_algorithm, *_operands('dense'), serial=False))
        assert os.getpid() not in pids
        assert 1 <= len(pids) <= min(poolsize(), NSTRIPES)

    def test_gate_false_runs_the_body_here(self, monkeypatch):
        monkeypatch.setattr(ngce_module, 'clean_up', _pid_clean_up)
        pids = _pids_of(parfor(_ngce_algorithm, *_operands('dense'), serial=True))
        assert pids == {os.getpid()}


class TestTheBodyDoesNotWriteThrough:
    """The items and the broadcast operands survive the call unchanged, on both paths."""

    @pytest.mark.parametrize('serial', PARALLEL_SERIAL)
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_broadcast_operands_are_unchanged(self, flavour, serial):
        H1_stripes, broadcast = _operands(flavour)
        P, spin_system = broadcast[0], broadcast[1]

        # Snapshot everything the body can reach before the call
        stripes_before = [[_dense_of(frame).copy() for frame in stripe] for stripe in H1_stripes]
        ladder_before = [_dense_of(step).copy() for step in P]
        tols_before = dict(spin_system['tols'])
        sys_before = dict(spin_system['sys'])

        parfor(_ngce_algorithm, H1_stripes, broadcast, serial=serial)

        # The .m aliases both of these into the loop body and never writes
        assert len(H1_stripes) == NSTRIPES
        for stripe, before in zip(H1_stripes, stripes_before):
            assert len(stripe) == N_TAU_INT_STEPS
            for frame, frame_before in zip(stripe, before):
                assert np.array_equal(_dense_of(frame), frame_before)
        assert len(P) == N_TAU_INT_STEPS
        for step, before in zip(P, ladder_before):
            assert np.array_equal(_dense_of(step), before)

        # clean_up reads the spin system with .get() and [] only
        assert spin_system['tols'] == tols_before
        assert spin_system['sys'] == sys_before

    @pytest.mark.parametrize('serial', PARALLEL_SERIAL)
    def test_the_propagator_ladder_is_not_densified_in_place(self, serial):
        """`clean_up` rewrites a LIST argument element by element.

        The body never hands it a list, but P is exactly the list that branch
        would eat, so its element types are pinned here.
        """
        H1_stripes, broadcast = _operands('dense')
        P = broadcast[0]
        types_before = [type(step) for step in P]
        parfor(_ngce_algorithm, H1_stripes, broadcast, serial=serial)
        assert [type(step) for step in P] == types_before
        assert sps.issparse(P[0])


class TestNgceEndToEnd:
    """The whole function, on the spin system relaxation_theory/from_md builds."""

    @needs_a_pool
    def test_the_two_paths_give_identical_superoperators(self, monkeypatch):
        spin_system = _real_spin_system()
        H0, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
        H1 = _real_trajectory(Q)
        tau_c = 1.0e-10

        # The pool path is the default: poolsize() > 1 and nstripes = 40
        parallel, parallel_dR = ngce(spin_system, H0, H1, DT, tau_c, 1e-3, calc_err=True)

        # SPINTROPY_SERIAL=1 is the machine condition parfor() owns
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        serial, serial_dR = ngce(spin_system, H0, H1, DT, tau_c, 1e-3, calc_err=True)

        assert np.array_equal(_dense_of(serial), _dense_of(parallel))
        assert np.array_equal(_dense_of(serial_dR), _dense_of(parallel_dR))

    def test_the_superoperator_is_sparse_real_and_symmetric(self):
        """The `.m` keeps the real symmetric part, and ngce_test.py calls
        .toarray() on the result, which an np.matrix does not have.

        Symmetry is asserted to round-off rather than exactly: the `.m` takes
        `real(F+F')/2` in the stripe body and not after the assembly, so R is a
        SUM of exactly symmetric stripes, and a sum is only as symmetric as its
        summation order.
        """
        spin_system = _real_spin_system()
        H0, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
        R, dR = ngce(spin_system, H0, _real_trajectory(Q), DT, 1.0e-10, 1e-3)
        assert dR is None
        assert sps.issparse(R)
        assert R.shape == H0.shape
        assert not np.iscomplexobj(R.toarray())
        dense = R.toarray()
        assert np.abs(dense).max() > 0.0
        assert np.allclose(dense, dense.T, rtol=0.0, atol=8 * np.finfo(float).eps * np.abs(dense).max())

    def test_every_stripe_is_exactly_symmetric(self):
        """Where the symmetry lives: in each stripe, as the `.m` takes it."""
        stripes = parfor(_ngce_algorithm, *_operands('dense'), serial=True)
        for rows, cols, vals, _ in stripes:
            F = np.zeros((DIM, DIM))
            F[rows, cols] = vals
            assert np.array_equal(F, F.T)

    def test_the_caller_trajectory_is_not_written_through(self):
        """H1 is the caller's list of the caller's matrices; ngce slices it."""
        spin_system = _real_spin_system()
        H0, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
        H1 = _real_trajectory(Q)
        length_before = len(H1)
        frames_before = [_dense_of(H1[n]).copy() for n in (0, 1, 2500, 5000)]
        ngce(spin_system, H0, H1, DT, 1.0e-10, 1e-3)
        assert len(H1) == length_before
        for frame, before in zip((0, 1, 2500, 5000), frames_before):
            assert np.array_equal(_dense_of(H1[frame]), before)


class TestTheErrorAnalysisIsGated:
    """The `.m`'s `calc_err=nargout>1`, as a keyword with the arity fixed."""

    def test_the_arity_is_two_either_way(self):
        """`None` in the unrequested slot, never a shorter tuple."""
        stripes = parfor(_ngce_algorithm, *_operands('dense', calc_err=False), serial=True)
        for stripe in stripes:
            assert len(stripe) == 4
            assert stripe[3] is None

    def test_the_squares_are_elementwise_not_a_matrix_power(self):
        """The `.m`'s `stripe_vals.^2` acts on the stripe's non-zero VALUES.

        The trap this pins is scipy's: `spmatrix ** 2` is a MATRIX power, so
        the body must square the extracted value array, never the matrix.
        """
        stripes = parfor(_ngce_algorithm, *_operands('dense'), serial=True)
        for _, _, vals, vals_sq in stripes:
            assert np.array_equal(vals_sq, vals * vals)
            assert (vals_sq >= 0.0).all()

    def test_the_statistic_is_the_standard_error_of_the_mean(self):
        """The `.m`'s error analysis is `std(stripes, 0, 2)/sqrt(nstripes)` in a sparse costume.

        The `.m` accumulates sums and sums of squares because it never holds
        the stripes at once; numpy can, so the same number is taken a second
        way -- two-pass, over the dense stripe matrices -- and the two are
        compared. `R_sum`, not `R`, is what enters the formula.
        """
        stripes = parfor(_ngce_algorithm, *_operands('dense'), serial=True)
        R_sum = _assemble(stripes, part=2).toarray()
        R_sq_sum = _assemble(stripes, part=3).toarray()
        variance = (R_sq_sum - (R_sum**2) / NSTRIPES) / (NSTRIPES * (NSTRIPES - 1))
        one_pass = np.sqrt(np.where(variance < 0.0, 0.0, variance))

        # The same statistic, two-pass, over the reconstructed stripe matrices
        dense = np.zeros((NSTRIPES, DIM, DIM))
        for s, (rows, cols, vals, _) in enumerate(stripes):
            dense[s][rows, cols] = vals
        assert np.allclose(dense.sum(axis=0), R_sum, rtol=1e-12, atol=0.0)
        two_pass = dense.std(axis=0, ddof=1) / np.sqrt(NSTRIPES)

        assert np.allclose(one_pass, two_pass, rtol=1e-6, atol=1e-6 * two_pass.max())

    def test_dR_is_real_non_negative_and_the_shape_of_R(self):
        spin_system = _real_spin_system()
        H0, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
        R, dR = ngce(spin_system, H0, _real_trajectory(Q), DT, 1.0e-10, 1e-3, calc_err=True)
        assert sps.issparse(dR)
        assert dR.shape == R.shape == H0.shape
        dense = dR.toarray()
        assert not np.iscomplexobj(dense)
        assert (dense >= 0.0).all()
        assert np.isfinite(dense).all()
        assert dense.max() > 0.0

    def test_R_does_not_depend_on_the_flag(self):
        """`reg` and the final deprojection are applied to R only; dR is the
        raw stripe statistic and must not change what R is."""
        spin_system = _real_spin_system()
        H0, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
        H1 = _real_trajectory(Q)
        plain, none_slot = ngce(spin_system, H0, H1, DT, 1.0e-10, 1e-3)
        with_err, dR = ngce(spin_system, H0, H1, DT, 1.0e-10, 1e-3, calc_err=True)
        assert none_slot is None
        assert dR is not None
        assert np.array_equal(plain.toarray(), with_err.toarray())

    def test_reg_does_not_reach_dR(self):
        """The `.m`'s regularisation and unit-state projection run AFTER its error analysis."""
        spin_system = _real_spin_system()
        H0, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
        H1 = _real_trajectory(Q)
        _, dR_zero = ngce(spin_system, H0, H1, DT, 1.0e-10, 0, calc_err=True)
        _, dR_reg = ngce(spin_system, H0, H1, DT, 1.0e-10, 1e3, calc_err=True)
        assert np.array_equal(dR_zero.toarray(), dR_reg.toarray())

    def test_a_zero_trajectory_gives_a_zero_dR(self):
        """Upstream's check 'ngce zero stochastic uncertainty' in test_dynamic_remaining_parallel_suite.m."""
        spin_system = {
            'sys': {'output': 'hush', 'enable': [], 'disable': []},
            'bas': {'formalism': 'sphten-liouv', 'basis': np.zeros((1, 1))},
            'tols': {
                'liouv_zero': 1e-12,
                'prop_chop': 1e-12,
                'dense_matrix': 0.5,
                'small_matrix': 10,
            },
        }
        H0 = sps.csc_matrix((np.array([1e-3]), (np.array([0]), np.array([0]))), shape=(1, 1))
        H1 = [sps.csc_matrix((1, 1)) for _ in range(2001)]
        R, dR = ngce(spin_system, H0, H1, 1, 10, 0, calc_err=True)
        assert dR.shape == R.shape == (1, 1)
        assert np.array_equal(dR.toarray(), np.zeros((1, 1)))


class TestTheTimingReport:
    """The report lines are what num2str prints, which has no field padding and five or more significant digits."""

    @staticmethod
    def _lines(monkeypatch, dt, tau_est, frames):
        """Run ngce into one of its sampling refusals and return the report lines it printed first."""
        module = ngce_module
        lines: list[str] = []
        monkeypatch.setattr(module, 'report', lambda _spin_system, message: lines.append(message))
        H0 = sps.csc_matrix(np.diag([1.0, 2.0]))
        H1 = [sps.csc_matrix(np.eye(2)) for _ in range(frames)]
        with pytest.raises(ValueError, match='insufficient'):
            ngce(_real_spin_system(), H0, H1, dt, tau_est)
        return module, H0, lines

    def test_the_exponent_fields_carry_no_padding(self, monkeypatch):
        _, _, lines = self._lines(monkeypatch, 0.03, 0.5, 50)
        assert 'Trajectory step length:          3.00000e-02 seconds' in lines
        assert 'User estimate for tau_c:         5.00000e-01 seconds' in lines

    def test_the_period_count_has_num2strs_significant_digits(self, monkeypatch):
        module, H0, lines = self._lines(monkeypatch, 0.03, 0.5, 50)
        expected = 'Trajectory points per H0 period: ' + num2str(2 * np.pi / module._normest(H0) / 0.03)
        assert expected in lines
        assert len(expected.split(': ')[1]) <= 8

    def test_the_duration_ratio_is_not_a_float_repr(self, monkeypatch):
        _, _, lines = self._lines(monkeypatch, 0.03, 0.5, 50)
        line = [line for line in lines if line.startswith('Trajectory duration / tau_est:')][0]
        assert line == 'Trajectory duration / tau_est:   ' + num2str(0.03 * 49 / 0.5)

    def test_the_lines_read_as_the_dot_m_builds_them(self, monkeypatch):
        """Literal text: 1.47 s is 0.03*49, a whole count prints bare, and 0.5/0.03 and 2.94 keep six digits at most."""
        _, _, lines = self._lines(monkeypatch, 0.03, 0.5, 50)
        for expected in [
            'Trajectory step length:          3.00000e-02 seconds',
            'Total trajectory length:         1.47000e+00 seconds',
            'Total trajectory points:         50',
            'User estimate for tau_c:         5.00000e-01 seconds',
            'Trajectory points per tau_est:   16.6667',
            'Trajectory duration / tau_est:   2.94',
        ]:
            assert expected in lines
