"""Output-request tests for kernel/pulses/shaped_pulse_xy.py.

shaped_pulse_xy.m guards its optional outputs on nargout:

    if nargout>1  ... traj=cell(1,numel(slice_durs)+1); ...
    if nargout>2, P=speye(size(drift)); end

and every caller in Spinach writes `rho=shaped_pulse_xy(...)`, so neither is
ever built. Built regardless, P is a square matrix over the whole state space,
stepped through every pulse slice. In a Fokker-Planck imaging context that
state space is 48000 dimensional, and step() densifies a sparse state (`if
issparse(rho), rho=full(rho)` -- fine for a state vector, ruinous for a
propagator): 34.3 GiB at (48000, 48000), for examples MATLAB runs on a laptop.

Python cannot see how many outputs the caller unpacks, so the guards are
explicit return_traj / return_prop flags defaulting to False.

In zeeman-hilb every method returns the Hilbert-space propagator, the
left-multiplied product of the slices' propagator(...) results. Stepping P as
if it were a density matrix, U*P*U', would return the identity whatever the
pulse. The tests below pin the ordered one-sided product for all six methods,
and count the direct propagator() calls, which is the only way to see a
formalism gate that leaks into the one-sided formalisms, where step(L,P) and
propagator(L)@P give the same number. With 'gpu' enabled on host arrays, they
also follow each slice propagator by identity through to_gpu and into its
product, which is how shaped_pulse_xy re-asserts the residency MATLAB promotes;
without it, they check that nothing is moved at all. The returned P must be
the last clean_up() result, so the chop after the formalism if/else cannot move.

A long pulse must keep nothing from one slice to the next. shaped_pulse_xy.m
rebinds slice_oper and rho at every slice, and stores a state per slice only
under nargout>1, so a state-only call holds one slice's worth of memory however
many slices the pulse has. TestALongPulseKeepsNothingFromOneSliceToTheNext pins
that twice: by weak references to every slice operator and state that step()
sees, which must be gone by the next slice, and by the traced peak of a
state-only call, which must not grow with the number of slices.

A duration and an amplitude table may have any shape. shaped_pulse_xy.m counts
them with numel and reads element n of each, so a number is a pulse of one
slice and a table of one amplitude, and a row, a column, a matrix or an N-d
array is read down its columns, as MATLAB stores it. Its grumble asks
isnumeric and isreal of the durations and isnumeric of each amplitude table,
so booleans and text are refused. MATLAB R2025b ran the .m on 2026-11-27 on
the one-proton system of toroid_proton() below, with every such shape and
type: the tests compare the port with four of its final states, with the
dense exponential of each slice, and for one slice with the closed form of
the Bloch rotation, and check that what MATLAB refused is refused here, with
the grumble's message.

Coverage: SCOPE31-PARTIAL — this pins the specific behaviours described
above. It is not full coverage of src/spintropy/kernel/pulses/shaped_pulse_xy.py.
"""

from __future__ import annotations

import gc
import tracemalloc
from typing import Any
import weakref

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps
from scipy.sparse.linalg import norm as spnorm

import spintropy.kernel.pulses.shaped_pulse_xy as spxy
from spintropy import assume, basis, create, hamiltonian, operator, pauli, shaped_pulse_xy, state

DIM = 8
NSLICES = 4

METHODS = ['expv-pwc', 'expv-pwl', 'expm-pwc', 'expm-pwl', 'evol-pwc', 'evol-pwl']
FORMALISMS = ['zeeman-hilb', 'sphten-liouv', 'zeeman-liouv', 'zeeman-wavef']

# Upstream test_hilb_pulse_prop.m's noncommuting fixture: distinct amplitudes and durations
HILB_AMP_X = 2 * np.pi * np.array([430.0, 150.0, -100.0, 240.0])
HILB_AMP_Y = 2 * np.pi * np.array([0.0, 220.0, 310.0, -70.0])
HILB_DURS = np.array([0.0001, 0.0002, 0.00015])


@pytest.fixture
def spin_system():
    """Real Spinach defaults, so the tolerances are the ones users get.

    The 'evol' branch runs the whole reduction stack (zte, path tracing,
    subspace merging), which reads a dozen tolerances; taking them from
    bootstrap is both shorter and more honest than hand-picking values.
    """
    from spintropy import bootstrap

    spin_system = bootstrap('hush')
    spin_system['sys'].update(output='hush', enable=[], disable=[])
    spin_system['bas'] = {'formalism': 'sphten-liouv'}
    return spin_system


@pytest.fixture
def pulse():
    """A small shaped pulse: drift, two controls, amplitudes, durations."""
    rng = np.random.default_rng(1234)
    herm = rng.normal(size=(DIM, DIM))
    drift = sps.csr_matrix(1e3 * (herm + herm.T) / 2)
    Lx = sps.csr_matrix(np.diag(np.ones(DIM - 1), 1) + np.diag(np.ones(DIM - 1), -1))
    Ly = sps.csr_matrix(1j * (np.diag(np.ones(DIM - 1), -1) - np.diag(np.ones(DIM - 1), 1)))
    amplitudes = [1e3 * np.ones(NSLICES), 1e3 * np.ones(NSLICES)]
    slice_durs = 1e-5 * np.ones(NSLICES)
    rho = np.zeros((DIM, 1), dtype=complex)
    rho[0, 0] = 1.0
    return drift, [Lx, Ly], amplitudes, slice_durs, rho


def test_neither_extra_output_is_built_by_default(spin_system, pulse):
    """The MATLAB nargout==1 call, which is what every caller uses."""
    drift, controls, amplitudes, slice_durs, rho0 = pulse

    rho, traj, P = shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho0, 'expv-pwc')

    assert traj is None, 'trajectory must not be built unless requested'
    assert P is None, 'propagator must not be built unless requested'
    assert rho.shape == rho0.shape


def test_propagator_is_not_even_allocated(spin_system, pulse, monkeypatch):
    """No square matrix over the state space may be created by default.

    In a 48000-dimensional state space this allocation is 34.3 GiB, so it is
    pinned directly rather than inferred from P being None.
    """
    drift, controls, amplitudes, slice_durs, rho0 = pulse

    def explode(*args, **kwargs):
        raise AssertionError(
            'shaped_pulse_xy allocated an identity propagator without being '
            'asked for one — this is the 34 GiB allocation'
        )

    monkeypatch.setattr(spxy.sps, 'eye', explode)

    shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho0, 'expv-pwc')


def test_requested_outputs_are_still_produced(spin_system, pulse):
    """Asking for them must still work — the capability is not removed."""
    drift, controls, amplitudes, slice_durs, rho0 = pulse

    rho, traj, P = shaped_pulse_xy(
        spin_system, drift, controls, amplitudes, slice_durs, rho0, 'expv-pwc', return_traj=True, return_prop=True
    )

    assert isinstance(traj, list)
    assert len(traj) == NSLICES + 1, 'traj holds the initial condition too'
    assert np.allclose(np.asarray(traj[0]).ravel(), rho0.ravel())
    assert P.shape == (DIM, DIM)
    assert np.allclose(np.asarray(traj[-1]).ravel(), np.asarray(rho).ravel())


@pytest.mark.parametrize('method', ['expv-pwc', 'expm-pwc', 'evol-pwc'])
def test_state_is_identical_whether_or_not_extras_are_requested(spin_system, pulse, method):
    """The flags must change cost only, never the physics.

    rho is computed independently of traj and P in all three branches, so
    skipping them has to leave the returned state bit-for-bit unchanged.
    """
    drift, controls, amplitudes, slice_durs, rho0 = pulse

    lean, _, _ = shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho0.copy(), method)
    full, _, _ = shaped_pulse_xy(
        spin_system, drift, controls, amplitudes, slice_durs, rho0.copy(), method, return_traj=True, return_prop=True
    )

    assert np.array_equal(
        np.asarray(lean.todense() if sps.issparse(lean) else lean),
        np.asarray(full.todense() if sps.issparse(full) else full),
    )


def test_propagator_reproduces_the_state(spin_system, pulse):
    """When asked for, P must be the propagator it claims to be: P @ rho0."""
    drift, controls, amplitudes, slice_durs, rho0 = pulse

    rho, _, P = shaped_pulse_xy(
        spin_system, drift, controls, amplitudes, slice_durs, rho0, 'expm-pwc', return_prop=True
    )

    propagated = np.asarray((P @ rho0).todense() if sps.issparse(P @ rho0) else P @ rho0)
    assert np.allclose(propagated.ravel(), np.asarray(rho).ravel(), atol=1e-8)


def _one_proton(formalism: str) -> dict:
    """A quiet one-proton system at zero field, with test_spin_system.m's output and hygiene settings."""

    # Build the spin system and its basis
    spin_system = create(
        {'magnet': 0, 'isotopes': ['1H'], 'output': 'hush', 'disable': ['hygiene']},
        {'zeeman': {'scalar': [0]}},
    )
    return basis(spin_system, {'formalism': formalism, 'approximation': 'none'})


def _hilb_pulse(method: str) -> tuple:
    """Drift, controls, amplitudes and density of the noncommuting spin-half fixture."""

    # Dense drift and density, sparse controls, as in test_hilb_pulse_prop.m
    ops = pauli(2)
    Y, Z = ops['y'].toarray(), ops['z'].toarray()
    drift = 2 * np.pi * (35 * Z + 17 * np.eye(2))
    rho = np.eye(2) / 2 + 0.3 * Z + 0.2 * Y

    # Piecewise-constant quadrature takes one amplitude fewer
    if method[5:8] == 'pwc':
        amplitudes = [HILB_AMP_X[:3].copy(), HILB_AMP_Y[:3].copy()]
    else:
        amplitudes = [HILB_AMP_X.copy(), HILB_AMP_Y.copy()]

    return drift, [ops['x'], ops['y']], amplitudes, HILB_DURS.copy(), rho


def _ordered_product(method: str, drift: np.ndarray, controls: list, amplitudes: list, slice_durs: np.ndarray):
    """Independent reference: the left-ordered product of dense slice exponentials."""

    # Latest slice on the left; pwl slices use the two-point isergen generator
    X, Y = controls[0].toarray(), controls[1].toarray()
    reference = np.eye(drift.shape[0], dtype=complex)
    for k in range(slice_durs.size):
        H = drift + amplitudes[0][k] * X + amplitudes[1][k] * Y
        if method[5:8] == 'pwl':
            right = drift + amplitudes[0][k + 1] * X + amplitudes[1][k + 1] * Y
            H = (H + right) / 2 + (1j * slice_durs[k] / 6) * (H @ right - right @ H)
        reference = sla.expm(-1j * H * slice_durs[k]) @ reference
    return reference


def _dense(value) -> np.ndarray:
    """A plain ndarray of a sparse, np.matrix or ndarray operand."""

    return value.toarray() if sps.issparse(value) else np.asarray(value)


@pytest.mark.parametrize('cutoff', [100, 0])
@pytest.mark.parametrize('method', METHODS)
def test_hilbert_propagator_is_the_ordered_one_sided_product(method, cutoff):
    """In zeeman-hilb every method returns P = U_n ... U_2 U_1.

    cutoff=100 takes propagator()'s dense expm bypass, cutoff=0 its Taylor route.
    """

    # Build the noncommuting three-slice pulse
    spin_system = _one_proton('zeeman-hilb')
    spin_system['tols']['small_matrix'] = cutoff
    drift, controls, amplitudes, slice_durs, rho0 = _hilb_pulse(method)
    reference = _ordered_product(method, drift, controls, amplitudes, slice_durs)

    # Request the state and the propagator
    rho, _, P = shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho0, method, return_prop=True)
    P = _dense(P)

    # The operator is the ordered product, and it reproduces the two-sided state
    assert np.linalg.norm(P - reference) < 1e-9, f'{method}: P is not the left-ordered slice product'
    assert np.linalg.norm(P @ rho0 @ P.conj().T - _dense(rho)) < 1e-9, f'{method}: P*rho0*P^H is not rho'


@pytest.mark.parametrize('formalism', FORMALISMS)
@pytest.mark.parametrize('method', ['expv-pwc', 'expv-pwl', 'evol-pwc', 'evol-pwl'])
def test_direct_propagator_calls_are_gated_on_zeeman_hilb(method, formalism, monkeypatch):
    """Only zeeman-hilb routes the expv and evol propagator update through propagator().

    In the three one-sided formalisms step(L,P) and propagator(L)@P agree, so a
    leaking formalism gate is numerically invisible there; a call count is not.
    evolution() binds its own propagator, so only shaped_pulse_xy's calls count.
    """

    # Count shaped_pulse_xy's own propagator() calls
    calls = []
    real_propagator = spxy.propagator

    def counting_propagator(*args, **kwargs):
        calls.append(args[2])
        return real_propagator(*args, **kwargs)

    monkeypatch.setattr(spxy, 'propagator', counting_propagator)

    # Build a one-proton pulse in the requested formalism
    spin_system = _one_proton(formalism)
    if formalism == 'zeeman-hilb':
        drift, controls, amplitudes, slice_durs, rho0 = _hilb_pulse(method)
    else:
        controls = [operator(spin_system, 'Lx', 0), operator(spin_system, 'Ly', 0)]
        drift = 2 * np.pi * 35 * operator(spin_system, 'Lz', 0)
        rho0 = np.ones((drift.shape[0], 1)) / np.sqrt(drift.shape[0])
        _, _, amplitudes, slice_durs, _ = _hilb_pulse(method)

    # Request the propagator
    shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho0, method, return_prop=True)

    # One call per slice, with that slice's duration, in zeeman-hilb only
    if formalism == 'zeeman-hilb':
        assert calls == list(slice_durs), f'{method}: expected one propagator() call per slice'
    else:
        assert calls == [], f'{method} in {formalism}: propagator() must not be called'


@pytest.mark.parametrize('method', ['expv-pwc', 'expv-pwl', 'evol-pwc', 'evol-pwl'])
def test_a_state_only_call_builds_no_hilbert_propagator(method, monkeypatch):
    """The zeeman-hilb propagator() calls sit inside MATLAB's nargout>2, which is return_prop here."""

    # Refuse every direct propagator() call
    def refuse(*args, **kwargs):
        raise AssertionError('propagator() was called although no propagator was requested')

    monkeypatch.setattr(spxy, 'propagator', refuse)

    # Ask for the state and the trajectory only
    spin_system = _one_proton('zeeman-hilb')
    drift, controls, amplitudes, slice_durs, rho0 = _hilb_pulse(method)
    _, _, P = shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho0, method, return_traj=True)

    assert P is None


@pytest.mark.parametrize('formalism', FORMALISMS)
@pytest.mark.parametrize('method', METHODS)
def test_every_propagator_update_is_chopped_at_prop_chop(method, formalism, monkeypatch):
    """P=clean_up(spin_system,P,spin_system.tols.prop_chop) follows every slice's update.

    It follows the formalism if/else in all three branches. Dropping it
    moves no number past 1e-9 (the chop grid is 1e-10), so it is counted instead.
    A chop moved in front of the if/else keeps the count and leaves the last
    update unchopped, so the returned P must also be the last clean_up() result,
    and a fixed point of clean_up() at prop_chop.
    """

    # Record the tolerance and the result of each of shaped_pulse_xy's own clean_up() calls
    tolerances = []
    results = []
    real_clean_up = spxy.clean_up

    def recording_clean_up(spin_system, a, nonzero_tol):
        tolerances.append(nonzero_tol)
        results.append(real_clean_up(spin_system, a, nonzero_tol))
        return results[-1]

    monkeypatch.setattr(spxy, 'clean_up', recording_clean_up)

    # Build a one-proton pulse in the requested formalism
    spin_system = _one_proton(formalism)
    if formalism == 'zeeman-hilb':
        drift, controls, amplitudes, slice_durs, rho0 = _hilb_pulse(method)
    else:
        controls = [operator(spin_system, 'Lx', 0), operator(spin_system, 'Ly', 0)]
        drift = 2 * np.pi * 35 * operator(spin_system, 'Lz', 0)
        rho0 = np.ones((drift.shape[0], 1)) / np.sqrt(drift.shape[0])
        _, _, amplitudes, slice_durs, _ = _hilb_pulse(method)

    # Request the propagator
    _, _, P = shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho0, method, return_prop=True)

    # One chop per slice, at prop_chop
    assert tolerances == [spin_system['tols']['prop_chop']] * slice_durs.size

    # The chop is the last thing done to P
    chopped = real_clean_up(spin_system, P, spin_system['tols']['prop_chop'])
    assert P is results[-1], f'{method} in {formalism}: the returned P is not the last clean_up() result'
    assert np.array_equal(_dense(P), _dense(chopped)), f'{method} in {formalism}: the returned P is off the chop grid'


class _Uploaded:
    """A slice propagator as to_gpu returned it, recording every product it enters."""

    def __init__(self, value, products: list):
        self.value = value
        self.products = products

    def __matmul__(self, other):
        self.products.append(self)
        return self.value @ other

    def conj(self):
        return self.value.conj()


@pytest.mark.parametrize('method', METHODS)
def test_every_slice_propagator_is_moved_to_gpu_before_its_product(method, monkeypatch):
    """Under sys.enable 'gpu', each propagator() result goes through to_gpu, and that value is multiplied.

    MATLAB promotes a host slice propagator when it meets a device P; Python does
    not, so shaped_pulse_xy re-asserts residency with to_gpu(PS) after every propagator()
    call: the expm site and DIV b72a53eab5bc720ff24155, f9808439b6863ed1c16ea5 and
    7b7c7b8cd9e5089b16d9b6. The GPU arm runs on host arrays here, where to_gpu is
    the identity, so the slice propagators are followed by object identity.
    """

    # Record shaped_pulse_xy's own propagator() results and to_gpu() arguments, in call order
    events = []
    uploads = []
    products: list[Any] = []
    real_propagator = spxy.propagator
    real_to_gpu = spxy.to_gpu

    def recording_propagator(*args, **kwargs):
        PS = real_propagator(*args, **kwargs)
        events.append(('propagator', PS))
        return PS

    # A slice propagator comes back wrapped, so the product it enters is seen
    def recording_to_gpu(x):
        events.append(('to_gpu', x))
        if any(kind == 'propagator' and value is x for kind, value in events):
            uploads.append(_Uploaded(real_to_gpu(x), products))
            return uploads[-1]
        return real_to_gpu(x)

    monkeypatch.setattr(spxy, 'propagator', recording_propagator)
    monkeypatch.setattr(spxy, 'to_gpu', recording_to_gpu)

    # The GPU arm runs on host arrays here, where to_gpu and to_cpu are no-ops
    spin_system = _one_proton('zeeman-hilb')
    spin_system['sys']['enable'] = sorted(set(spin_system['sys']['enable']) | {'gpu'})
    drift, controls, amplitudes, slice_durs, rho0 = _hilb_pulse(method)
    reference = _ordered_product(method, drift, controls, amplitudes, slice_durs)

    # Request the state and the propagator
    rho, _, P = shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho0, method, return_prop=True)

    # One slice propagator per slice, each handed to to_gpu as the very next call
    positions = [k for k, (kind, _) in enumerate(events) if kind == 'propagator']
    assert len(positions) == slice_durs.size, f'{method}: expected one propagator() call per slice'
    for k in positions:
        assert k + 1 < len(events), f'{method}: the last slice propagator never reached to_gpu'
        assert events[k + 1][0] == 'to_gpu', f'{method}: a slice propagator was not moved to GPU'
        assert events[k + 1][1] is events[k][1], f'{method}: to_gpu was given something other than the slice propagator'

    # Each uploaded value, not the host one, entered a product
    assert len(uploads) == slice_durs.size
    for upload in uploads:
        assert any(product is upload for product in products), f'{method}: an uploaded PS was never multiplied'

    # The GPU arm on host arrays still returns the ordered product
    P = _dense(P)
    assert np.linalg.norm(P - reference) < 1e-9, f'{method}: P is not the left-ordered slice product'
    assert np.linalg.norm(P @ rho0 @ P.conj().T - _dense(rho)) < 1e-9, f'{method}: P*rho0*P^H is not rho'


@pytest.mark.parametrize('method', METHODS)
def test_nothing_is_moved_to_gpu_unless_gpu_is_enabled(method, monkeypatch):
    """Without 'gpu' in sys.enable, shaped_pulse_xy calls neither to_gpu nor to_cpu.

    Every upload and gather, the slice propagator re-assertions included, sits
    inside want_gpu, the .m's ismember('gpu',spin_system.sys.enable). The
    backend is process-global and create() switches it to 'gpu' but never back,
    so an unguarded to_gpu(PS) would upload into a later CPU system's product.
    """

    # Record shaped_pulse_xy's own to_gpu() and to_cpu() calls
    moves = []
    real_to_gpu = spxy.to_gpu
    real_to_cpu = spxy.to_cpu

    def recording_to_gpu(x):
        moves.append('to_gpu')
        return real_to_gpu(x)

    def recording_to_cpu(x):
        moves.append('to_cpu')
        return real_to_cpu(x)

    monkeypatch.setattr(spxy, 'to_gpu', recording_to_gpu)
    monkeypatch.setattr(spxy, 'to_cpu', recording_to_cpu)

    # A CPU system, with both optional outputs requested so that every guarded site is reachable
    spin_system = _one_proton('zeeman-hilb')
    assert 'gpu' not in spin_system['sys']['enable']
    drift, controls, amplitudes, slice_durs, rho0 = _hilb_pulse(method)
    shaped_pulse_xy(
        spin_system, drift, controls, amplitudes, slice_durs, rho0, method, return_traj=True, return_prop=True
    )

    assert moves == [], f'{method}: {moves} without gpu in sys.enable'


# ---------------------------------------------------------------------------
# A long state-only pulse keeps nothing from one slice to the next.
# ---------------------------------------------------------------------------

# A state space large enough that one kept state or slice operator per slice
# would dwarf the interpreter's own bookkeeping, and a stack of sixteen states
LONG_DIM = 256
LONG_STACK = 16


def _long_pulse(nslices: int, method: str, seed: int = 20261029) -> tuple:
    """Drift, controls, amplitudes, durations and state stack of a pulse with nslices slices."""

    # A sparse symmetric drift with about a fifth of its elements filled
    rng = np.random.default_rng(seed)
    filled = (rng.random((LONG_DIM, LONG_DIM)) < 0.1) * rng.standard_normal((LONG_DIM, LONG_DIM))
    drift = sps.csr_matrix(1e2 * (filled + filled.T) / 2)

    # Nearest-neighbour controls, as in the small fixture
    off_diagonal = np.ones(LONG_DIM - 1)
    Lx = sps.csr_matrix(np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1))
    Ly = sps.csr_matrix(1j * (np.diag(off_diagonal, -1) - np.diag(off_diagonal, 1)))

    # A different amplitude in every slice, one more for the two-point quadrature
    npoints = nslices + 1 if method[5:8] == 'pwl' else nslices
    amplitudes = [1e3 * rng.uniform(-1, 1, npoints), 1e3 * rng.uniform(-1, 1, npoints)]
    slice_durs = 1e-4 * np.ones(nslices)

    # Sixteen states side by side, so that one kept state is 64 KiB
    rho = rng.standard_normal((LONG_DIM, LONG_STACK)) + 1j * rng.standard_normal((LONG_DIM, LONG_STACK))
    return drift, [Lx, Ly], amplitudes, slice_durs, rho


def _bytes_of(value) -> int:
    """Bytes of the arrays that hold a dense or compressed sparse matrix."""

    if sps.issparse(value):
        return value.data.nbytes + value.indices.nbytes + value.indptr.nbytes
    return np.asarray(value).nbytes


def _traced_state_only_call(spin_system: dict, nslices: int) -> tuple:
    """Run one state-only expv-pwc pulse of nslices slices; return its traced peak, its result and its inputs.

    The inputs are built before tracing starts, and the cyclic collector is
    off during the call, so the peak is what the call itself holds at once,
    whenever the collector would have run.
    """

    # Build the inputs outside the traced window
    pulse = _long_pulse(nslices, 'expv-pwc')
    drift, controls, amplitudes, slice_durs, rho0 = pulse
    gc.collect()

    # Trace the call alone, with the collector held off
    was_tracing = tracemalloc.is_tracing()
    collector_was_enabled = gc.isenabled()
    if not was_tracing:
        tracemalloc.start()
    gc.disable()
    try:
        tracemalloc.reset_peak()
        start, _ = tracemalloc.get_traced_memory()
        rho, traj, P = shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho0, 'expv-pwc')
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if collector_was_enabled:
            gc.enable()
        if not was_tracing:
            tracemalloc.stop()

    # A state-only call returns neither extra output
    assert traj is None and P is None
    return peak - start, rho, pulse


class TestALongPulseKeepsNothingFromOneSliceToTheNext:
    """shaped_pulse_xy.m keeps one slice's operator and state at a time unless nargout asks for more.

    Its slice loop rebinds slice_oper=drift and rho=step(...) at every slice,
    and stores a state per slice only under ``if nargout>1``. Every library,
    example and experiment caller in Spinach asks it for one output, so a
    1000-slice chirp holds no more at its last slice than at its first. These
    tests hold shaped_pulse_xy to that: an operator or a state kept per slice, by a
    list, a trajectory built whether or not it was asked for, or a reference
    cycle the collector has not reached, makes one of them fail.
    """

    @pytest.mark.parametrize('method', ['expv-pwc', 'expv-pwl'])
    def test_no_slice_operator_or_state_outlives_its_slice(self, spin_system, method, monkeypatch):
        """At each slice, every earlier slice operator is gone, and every earlier state but the one handed in.

        The collector is off for the call, so only reference counts free
        anything: an object a cycle still holds counts as kept.
        """

        nslices = 60
        operator_refs: list = []
        state_refs: list = []
        kept: list = []
        real_step = spxy.step

        # Look back at every earlier slice before running this one, holding nothing strongly
        def watching_step(spin_system, L, rho, time_step):
            operators_alive = sum(ref() is not None for ref in operator_refs)
            states_alive = [ref() for ref in state_refs if ref() is not None]
            handed_in_only = (
                (states_alive == []) if not state_refs else (len(states_alive) == 1 and states_alive[0] is rho)
            )
            if operators_alive or not handed_in_only:
                kept.append((len(state_refs), operators_alive, len(states_alive)))
            del states_alive

            # Record this slice's generators and its result
            for generator in L if isinstance(L, list) else [L]:
                operator_refs.append(weakref.ref(generator))
            result = real_step(spin_system, L, rho, time_step)
            state_refs.append(weakref.ref(result))
            return result

        monkeypatch.setattr(spxy, 'step', watching_step)

        # A state-only call, as every Spinach caller makes it, with only reference counting to free memory
        drift, controls, amplitudes, slice_durs, rho0 = _long_pulse(nslices, method)
        collector_was_enabled = gc.isenabled()
        gc.disable()
        try:
            rho, traj, P = shaped_pulse_xy(spin_system, drift, controls, amplitudes, slice_durs, rho0, method)
        finally:
            if collector_was_enabled:
                gc.enable()

        # One step() per slice, each seeing nothing of the slices before the last
        assert len(state_refs) == nslices
        assert len(operator_refs) == nslices * (2 if method[5:8] == 'pwl' else 1)
        assert kept == [], (
            f'{method}: (slice, operators alive, states alive) where earlier slices were kept: {kept[:5]}'
        )

        # After the call, the returned state is all that is left of the pulse
        assert traj is None and P is None
        assert [ref() for ref in operator_refs if ref() is not None] == []
        survivors = [ref() for ref in state_refs if ref() is not None]
        assert len(survivors) == 1 and survivors[0] is rho

    def test_the_traced_peak_does_not_grow_with_the_number_of_slices(self, spin_system):
        """Four times the slices, the same peak: a state or a slice operator kept per slice would add 150 of them.

        The bound is a tenth of what keeping the smaller of the two per extra
        slice would add. The short pulse's result is also checked against the
        ordered product of the slices' exact exponentials, so the call that is
        measured is the whole computation.
        """

        short_nslices = 50
        long_nslices = 200

        # The first call pays for imports and one-off caches, and is not measured
        _traced_state_only_call(spin_system, 4)
        short_peak, short_rho, short_pulse = _traced_state_only_call(spin_system, short_nslices)
        long_peak, _, long_pulse = _traced_state_only_call(spin_system, long_nslices)

        # What keeping one state, or one slice operator, per extra slice would add
        drift, controls, amplitudes, slice_durs, rho0 = short_pulse
        first_slice_oper = drift + amplitudes[0][0] * controls[0] + amplitudes[1][0] * controls[1]
        per_slice = min(_bytes_of(rho0), _bytes_of(first_slice_oper))
        kept_per_slice = (long_nslices - short_nslices) * per_slice
        assert per_slice >= 65536 and long_pulse[3].size == long_nslices
        assert long_peak - short_peak < kept_per_slice / 10, (
            f'traced peak {short_peak} B over {short_nslices} slices and {long_peak} B over {long_nslices}; '
            f'keeping one {per_slice} B object per extra slice would add {kept_per_slice} B'
        )

        # The measured call computed the pulse: the ordered product of the slices' exact exponentials
        reference = rho0.copy()
        for k in range(short_nslices):
            generator = (drift + amplitudes[0][k] * controls[0] + amplitudes[1][k] * controls[1]).toarray()
            reference = sla.expm(-1j * generator * slice_durs[k]) @ reference
        assert np.linalg.norm(_dense(short_rho) - reference) <= 1e-10 * np.linalg.norm(reference)


# ---------------------------------------------------------------------------
# A duration and an amplitude table are what shaped_pulse_xy.m takes them to be.
# ---------------------------------------------------------------------------

# The amplitude tables of the MATLAB run, rad/s, one element more than its longest pulse has slices
PROBE_AMP_X = 2 * np.pi * np.array([2e4, -1e4, 5e3, 1.5e4, -7e3])
PROBE_AMP_Y = 2 * np.pi * np.array([2.5e4, 3e3, -1.2e4, 8e3, 1e4])

# One slice as long as the toroid study's hard pulse, and four slices in row order and in a 2x2 matrix's column order
ONE_SLICE_S = 3.74e-6
ROW_ORDER_S = np.array([1e-6, 2e-6, 3e-6, 4e-6])
MATRIX_S = np.array([[1e-6, 2e-6], [3e-6, 4e-6]])
COLUMN_ORDER_S = np.array([1e-6, 3e-6, 2e-6, 4e-6])

# Final states MATLAB R2025b gave on 2026-11-27 from toroid_proton()'s system: one slice of ONE_SLICE_S,
# and the durations of MATRIX_S, with the first slices' amplitudes of PROBE_AMP_X and PROBE_AMP_Y
# fmt: off
MATLAB_ONE_SLICE = {
    'expv-pwc': np.array([0, -0.38281998548098911 - 0.29480598922645396j, 0.73012093167166114,
                          0.38281998548098911 - 0.29480598922645396j]),
    'expv-pwl': np.array([0, -0.2309841421413158 - 0.07848733348908904j, 0.93860115550857171,
                          0.2309841421413158 - 0.07848733348908904j]),
}
MATLAB_MATRIX_OF_DURATIONS = {
    'expv-pwc': np.array([0, -0.18622674304530665 - 0.24776131170676305j, 0.89881470014245002,
                          0.18622674304530665 - 0.24776131170676305j]),
    'expv-pwl': np.array([0, -0.14508666866804246 - 0.14511798855558916j, 0.95696460537722028,
                          0.14508666866804246 - 0.14511798855558916j]),
}
# fmt: on

# The message shaped_pulse_xy.m's grumble gives for durations it refuses
DURATIONS_REFUSED = 'slice_durs must be a vector of finite non-negative real numbers.'

# Spellings of one slice of ONE_SLICE_S
ONE_SLICE_SPELLINGS = {
    'number': ONE_SLICE_S,
    'numpy number': np.float64(ONE_SLICE_S),
    'zero-dimensional array': np.array(ONE_SLICE_S),
    'one-element array': np.array([ONE_SLICE_S]),
    '1x1 array': np.array([[ONE_SLICE_S]]),
    'list': [ONE_SLICE_S],
    'sparse 1x1': sps.csr_matrix([[ONE_SLICE_S]]),
}


@pytest.fixture(scope='module')
def toroid_proton():
    """One proton at 14.1 T, 1.5 kHz off resonance, with Lx and Ly as controls, from the normalised Lz.

    The system toroid_response_map builds, and the one MATLAB ran the .m on.
    """

    # The spin system and its basis
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [0]}})
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})

    # The normalised initial state, the drift and the controls
    rho_z = state(spin_system, 'Lz', 0)
    rho_z = rho_z / spnorm(rho_z)
    H, _ = hamiltonian(assume(spin_system, 'nmr'))
    drift = H + 2 * np.pi * 1.5e3 * operator(spin_system, 'Lz', 0)
    controls = [operator(spin_system, 'Lx', 0), operator(spin_system, 'Ly', 0)]
    return spin_system, drift, controls, rho_z


def _probe_amplitudes(n_slices: int, method: str) -> list:
    """The MATLAB run's amplitude tables for a pulse of n_slices slices, one point more for the two-point rule."""

    n_points = n_slices + 1 if method[5:8] == 'pwl' else n_slices
    return [PROBE_AMP_X[:n_points].copy(), PROBE_AMP_Y[:n_points].copy()]


def _pulse_reference(toroid_proton, durations: np.ndarray, method: str) -> np.ndarray:
    """The final state by the dense exponential of each slice, from the MATLAB run's amplitudes."""

    _, drift, controls, rho_z = toroid_proton
    amplitudes = _probe_amplitudes(durations.size, method)
    return _ordered_product(method, _dense(drift), controls, amplitudes, durations) @ _dense(rho_z)


def _scale_relative(observed, expected) -> float:
    """max|observed - expected| over the larger of the two largest magnitudes."""

    observed, expected = _dense(observed).ravel(), np.asarray(expected).ravel()
    return float(np.max(np.abs(observed - expected)) / max(np.max(np.abs(observed)), np.max(np.abs(expected))))


@pytest.mark.parametrize('spelling', sorted(ONE_SLICE_SPELLINGS))
@pytest.mark.parametrize('method', METHODS)
def test_a_number_is_a_pulse_of_one_slice(toroid_proton, method, spelling):
    """A number, or any one-element array, is one slice: its state, a two-point trajectory and its propagator."""

    spin_system, drift, controls, rho_z = toroid_proton
    durations = ONE_SLICE_SPELLINGS[spelling]

    # Ask for everything a slice gives
    amplitudes = _probe_amplitudes(1, method)
    rho, traj, P = shaped_pulse_xy(
        spin_system, drift, controls, amplitudes, durations, rho_z, method, return_traj=True, return_prop=True
    )

    # The state is the exponential of the one slice's generator acting on the initial state
    reference = _pulse_reference(toroid_proton, np.array([ONE_SLICE_S]), method)
    assert np.linalg.norm(_dense(rho) - reference) < 1e-12

    # The trajectory is the initial state and the final one, and the propagator takes one to the other
    assert len(traj) == 2
    assert np.array_equal(_dense(traj[0]), _dense(rho_z))
    assert np.array_equal(_dense(traj[1]), _dense(rho))
    assert np.linalg.norm(_dense(P) @ _dense(rho_z) - reference) < 1e-9


@pytest.mark.parametrize('method', ['expv-pwc', 'expv-pwl'])
def test_the_one_slice_pulse_gives_matlabs_state(toroid_proton, method):
    """The number 3.74e-6, as toroid_oc_optim.m hands it over, gives the state MATLAB R2025b gave."""

    spin_system, drift, controls, rho_z = toroid_proton
    rho, _, _ = shaped_pulse_xy(spin_system, drift, controls, _probe_amplitudes(1, method), ONE_SLICE_S, rho_z, method)
    assert _scale_relative(rho, MATLAB_ONE_SLICE[method]) < 1e-13


@pytest.mark.parametrize('method', ['expv-pwc', 'expm-pwc', 'evol-pwc'])
def test_the_one_slice_pulse_is_the_bloch_rotation(toroid_proton, method):
    """Lz projection after the slice: n_z**2 + (1 - n_z**2) cos(|w| t), with w = (w_x, w_y, offset) in rad/s."""

    spin_system, drift, controls, rho_z = toroid_proton
    rho, _, _ = shaped_pulse_xy(spin_system, drift, controls, _probe_amplitudes(1, method), ONE_SLICE_S, rho_z, method)

    # The effective field of the slice, and the rotation about it
    field = np.array([PROBE_AMP_X[0], PROBE_AMP_Y[0], 2 * np.pi * 1.5e3])
    n_z = field[2] / np.linalg.norm(field)
    expected = n_z**2 + (1 - n_z**2) * np.cos(np.linalg.norm(field) * ONE_SLICE_S)
    projection = (_dense(rho_z).conj().T @ _dense(rho))[0, 0]
    assert projection == pytest.approx(expected, rel=0, abs=1e-10)


@pytest.mark.parametrize('method', METHODS)
def test_a_matrix_of_durations_is_read_down_its_columns(toroid_proton, method):
    """[[1, 2], [3, 4]] microseconds are the slices 1, 3, 2, 4, as MATLAB's slice_durs(n) reads them."""

    spin_system, drift, controls, rho_z = toroid_proton
    amplitudes = _probe_amplitudes(4, method)

    # The matrix, the same durations in column order, and in row order
    from_matrix, _, _ = shaped_pulse_xy(spin_system, drift, controls, amplitudes, MATRIX_S, rho_z, method)
    from_columns, _, _ = shaped_pulse_xy(spin_system, drift, controls, amplitudes, COLUMN_ORDER_S, rho_z, method)
    from_rows, _, _ = shaped_pulse_xy(spin_system, drift, controls, amplitudes, ROW_ORDER_S, rho_z, method)

    # The matrix is its columns, to the bit, and a pulse in another order is another pulse
    assert np.array_equal(_dense(from_matrix), _dense(from_columns))
    assert np.linalg.norm(_dense(from_matrix) - _dense(from_rows)) > 1e-2
    assert np.linalg.norm(_dense(from_matrix) - _pulse_reference(toroid_proton, COLUMN_ORDER_S, method)) < 1e-12

    # The state is the one MATLAB gave
    if method in MATLAB_MATRIX_OF_DURATIONS:
        assert _scale_relative(from_matrix, MATLAB_MATRIX_OF_DURATIONS[method]) < 1e-13


@pytest.mark.parametrize('shape', [(1, 4), (4, 1), (1, 2, 2)])
@pytest.mark.parametrize('method', ['expv-pwc', 'expm-pwl', 'evol-pwc'])
def test_a_row_a_column_and_an_nd_array_of_durations_are_read_in_linear_order(toroid_proton, method, shape):
    """The four durations of ROW_ORDER_S in any shape give the bits of the one-dimensional array."""

    spin_system, drift, controls, rho_z = toroid_proton
    amplitudes = _probe_amplitudes(4, method)
    shaped = np.reshape(ROW_ORDER_S, shape, order='F')
    from_shape, _, _ = shaped_pulse_xy(spin_system, drift, controls, amplitudes, shaped, rho_z, method)
    from_vector, _, _ = shaped_pulse_xy(spin_system, drift, controls, amplitudes, ROW_ORDER_S, rho_z, method)
    assert np.array_equal(_dense(from_shape), _dense(from_vector))


@pytest.mark.parametrize('method', ['expv-pwc', 'expv-pwl', 'expm-pwc'])
def test_sparse_durations_are_their_elements(toroid_proton, method):
    """A SciPy sparse row of durations gives the bits of the dense one, as a sparse slice_durs does in MATLAB."""

    spin_system, drift, controls, rho_z = toroid_proton
    amplitudes = _probe_amplitudes(4, method)
    from_sparse, _, _ = shaped_pulse_xy(
        spin_system, drift, controls, amplitudes, sps.csr_matrix(ROW_ORDER_S.reshape(1, 4)), rho_z, method
    )
    from_dense, _, _ = shaped_pulse_xy(spin_system, drift, controls, amplitudes, ROW_ORDER_S, rho_z, method)
    assert np.array_equal(_dense(from_sparse), _dense(from_dense))


def _amplitude_spellings(tables: list, method: str) -> dict:
    """The MATLAB run's amplitude tables as numbers, columns, a matrix or an N-d array, and sparse rows."""

    spellings = {'column': [table.reshape(-1, 1) for table in tables]}
    spellings['sparse row'] = [sps.csr_matrix(table.reshape(1, -1)) for table in tables]
    if tables[0].size % 2 == 0:
        spellings['matrix'] = [np.reshape(table, (2, -1), order='F') for table in tables]
    else:
        spellings['n-d array'] = [np.reshape(table, (1, 1, -1), order='F') for table in tables]
    if tables[0].size == 1:
        spellings['number'] = [float(table[0]) for table in tables]
        spellings['zero-dimensional array'] = [np.array(table[0]) for table in tables]
    return spellings


@pytest.mark.parametrize('n_slices', [1, 4])
@pytest.mark.parametrize('method', METHODS)
def test_an_amplitude_table_is_read_in_linear_order_whatever_its_shape(toroid_proton, method, n_slices):
    """Every spelling of an amplitude table gives the bits of the one-dimensional table."""

    spin_system, drift, controls, rho_z = toroid_proton
    durations = ROW_ORDER_S if n_slices == 4 else ONE_SLICE_S
    tables = _probe_amplitudes(n_slices, method)
    from_vectors, _, _ = shaped_pulse_xy(spin_system, drift, controls, tables, durations, rho_z, method)
    for name, spelled in _amplitude_spellings(tables, method).items():
        observed, _, _ = shaped_pulse_xy(spin_system, drift, controls, spelled, durations, rho_z, method)
        assert np.array_equal(_dense(observed), _dense(from_vectors)), f'{method}: amplitude tables as {name}'


@pytest.mark.parametrize(
    'empty', [np.array([]), [], np.zeros((1, 0)), np.zeros((0, 1))], ids=['0', 'list', '1x0', '0x1']
)
@pytest.mark.parametrize('method', METHODS)
def test_a_pulse_of_no_slices_returns_the_state_it_was_given(toroid_proton, method, empty):
    """No durations, one amplitude for the two-point rule and none otherwise: the state comes back as it went in."""

    spin_system, drift, controls, rho_z = toroid_proton
    rho, traj, _ = shaped_pulse_xy(
        spin_system, drift, controls, _probe_amplitudes(0, method), empty, rho_z, method, return_traj=True
    )
    assert np.array_equal(_dense(rho), _dense(rho_z))
    assert len(traj) == 1


def test_a_python_integer_duration_is_the_double_it_stands_for(toroid_proton):
    """One second written 1 and written 1.0 are the same pulse, as MATLAB's 1 is a double."""

    # The drift and the amplitudes weakened, so that one second is a short pulse
    spin_system, drift, controls, rho_z = toroid_proton
    weak = [1e-5 * table for table in _probe_amplitudes(1, 'expv-pwc')]
    from_integer, _, _ = shaped_pulse_xy(spin_system, 1e-5 * drift, controls, weak, 1, rho_z, 'expv-pwc')
    from_float, _, _ = shaped_pulse_xy(spin_system, 1e-5 * drift, controls, weak, 1.0, rho_z, 'expv-pwc')
    assert np.array_equal(_dense(from_integer), _dense(from_float))
    assert np.linalg.norm(_dense(from_float) - _dense(rho_z)) > 1e-3


# What MATLAB's grumble refused as slice_durs, in the port's spelling
REFUSED_DURATIONS = {
    'boolean': True,
    'numpy boolean': np.True_,
    'boolean array': np.array([True]),
    'text': '1',
    'complex': ONE_SLICE_S + 1e-7j,
    'complex with no imaginary part': np.array([ONE_SLICE_S + 0j]),
    'not a number': np.nan,
    'infinite': np.inf,
    'negative': -1e-6,
    'array holding a nan': np.array([1e-6, np.nan]),
    'nothing': None,
}


@pytest.mark.parametrize('name', sorted(REFUSED_DURATIONS))
def test_durations_matlab_refuses_are_refused_with_its_message(toroid_proton, name):
    """Booleans and text are not numeric, a complex array is not real, and durations are finite and not negative."""

    spin_system, drift, controls, rho_z = toroid_proton
    with pytest.raises(ValueError, match=f'^{DURATIONS_REFUSED}$'):
        shaped_pulse_xy(
            spin_system, drift, controls, _probe_amplitudes(1, 'expv-pwc'), REFUSED_DURATIONS[name], rho_z, 'expv-pwc'
        )


@pytest.mark.parametrize(
    'tables', [[np.ones(4, dtype=bool), np.zeros(4, dtype=bool)], ['aaaa', 'bbbb']], ids=['booleans', 'text']
)
def test_amplitude_tables_matlab_refuses_are_refused(toroid_proton, tables):
    """MATLAB's grumble asks isnumeric of each amplitude table, which a boolean or a character table is not."""

    spin_system, drift, controls, rho_z = toroid_proton
    with pytest.raises(ValueError, match='^all elements of amplitudes list must be arrays.$'):
        shaped_pulse_xy(spin_system, drift, controls, tables, ROW_ORDER_S, rho_z, 'expv-pwc')
