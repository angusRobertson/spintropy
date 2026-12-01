"""Serial-vs-parallel equivalence for the eqmag grid loop.

Target: src/spintropy/experiments/eqmag.py

Spinach's grid loop is a bare `parfor k=1:numel(weights)` whose body accumulates
a reduction variable, `magn=magn+sph_grid.weights(k)*[...]`, into the
preallocated `magn=[0 0 0]`. eqmag runs it through the house `parfor()` motif
with one module-level body, `_eqmag_algorithm`, and that body is what these
tests exercise directly -- the surrounding `eqmag()` needs a
`create()`/`basis()` spin system in `zeeman-hilb` and a real spherical grid file,
which no unit test should be paying for.

The claims pinned here:

- **The two paths give bit-identical answers.** The same body object runs
  serially and on the pool, so anything else would mean the motif has leaked
  state. Asserted with `np.array_equal`, not `allclose`: `parfor()` folds
  client-side in item order on both paths, so exact equality is the honest bar.
- **The fold equals the hand-rolled serial sum, in item order.** The
  `test_the_fold_follows_item_order` case first proves its own operands
  discriminate -- forward and reverse folds of the very same per-item values
  differ in the last bits -- and only then asserts that both paths match the
  forward fold. Without that first assertion the order claim would be vacuous.
- **The `initial` array is not mutated.** `eqmag()` passes the caller-visible
  `magn` preallocation straight in as `initial`; a fold that wrote through it
  would corrupt a second call.
- **The body writes through to nothing.** `alphas`, `betas`, `gammas`, `g`,
  `Sx`, `Sy`, `Sz`, `spin_system`, `I_ham`, `Q_ham` and `weights` all ride the
  broadcast tuple. The serial path hands the body the live objects, so a
  write-through would be invisible on the parallel path and destructive on the
  serial one -- the exact class of bug the motif abolishes.
- **The parallel path really forks, and really runs this module's code.** A
  stand-in for `_trace_product` -- a module attribute the body calls -- reports
  the process id, so a silent serial fallback cannot pass as a green tick, and
  the fact that the stand-in reaches the workers exercises fork inheritance
  rather than assuming it.
- **The g-tensor rotation is indexed row-first.** Spinach builds `mx`
  from row 1 of `g_rot` and `my` from row 2; a transposed index would swap two
  Cartesian components of the magnetisation and nothing else would notice.
  Pinned against an analytic answer with a one-hot g-tensor at zero Euler
  angles, which is independent of the body's own expression. The one-hot sits
  at `[0,2]`, the entry whose analytic answer is non-zero here, and the test
  asserts that it is non-zero before relying on it.

Every `serial=False` case carries `needs_a_pool`, not just the fork proof. Where
no pool can be built -- one core, `SPINTROPY_SERIAL=1`, a loaded GPU runtime --
`parfor()` runs the body in this process, and an unguarded parallel case would
then compare serial against serial and report a pass. Those cases skip instead.

The expensive inner call, `equilibrium()`, is monkeypatched on the module with a
deterministic angle-dependent stand-in; `euler2dcm()` is cheap and real, and the
sparse operator arithmetic is real.

Coverage: the `parfor` loop only. `eqmag()` itself, its `_grumble` and the
physics are unverified here; the corpus examples
`giant_spin/triple_{dy,tb}_eqmag_{field,temp}.py` are what exercise those.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from conftest import needs_a_pool as _needs_a_pool, worker_cannot_see_a_patch
import scipy.io
import scipy.sparse as sps

from spintropy import basis, create, matload, parfor, poolsize
from spintropy.experiments import eqmag as eqmag_module
from spintropy.experiments.eqmag import _eqmag_algorithm

# Every serial=False case carries this guard: it skips exactly when `parfor()` would fall back to serial (one core,
# SPINTROPY_SERIAL=1), where an unguarded case would assert serial == serial and pass while exercising nothing. It is
# imported from tests/conftest.py, which owns the one definition, so it cannot drift from what parfor() itself tests
needs_a_pool = _needs_a_pool

# The two site conditions every equivalence case is run under. serial=True is
# always meaningful; serial=False is only a parallel run where a pool exists, so
# it is skipped rather than silently demoted.
SERIALS = [True, pytest.param(False, marks=needs_a_pool)]

# Smallest operand set that still exercises the loop: two spins-1/2 in a
# four-dimensional Hilbert space, over seven grid orientations
NSPINS = 2
DIM = 4
NGRID = 7

# The .m's preallocation, magn=[0 0 0]
INITIAL = np.array([0.0, 0.0, 0.0])

# Two deliberately non-symmetric g-tensors: R @ g @ R.T is then sensitive to
# every index convention of the .m's g-tensor rotation
G_TENSORS = [
    np.array([[2.00, 0.10, 0.20], [0.30, 2.10, 0.40], [0.50, 0.60, 2.20]]),
    np.array([[1.90, -0.20, 0.30], [0.10, 2.30, -0.40], [-0.50, 0.20, 2.00]]),
]

# Weights spanning sixteen decades, so that folding them in a different order
# lands on a different double. Used only by the summation-order test, which
# asserts the discrimination before relying on it.
ORDER_SENSITIVE_WEIGHTS = np.array([1e16, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])


def _dense(obj) -> np.ndarray:
    """Snapshot any operand flavour as a dense array, for before/after diffing."""
    return obj.toarray() if hasattr(obj, 'toarray') else np.asarray(obj)


def _on_spin(single_spin_op, n: int):
    """Lift a one-spin 2x2 operator onto spin n of the two-spin product space."""
    unit = sps.eye(2, format='csc', dtype=complex)
    left, right = (unit, single_spin_op) if n else (single_spin_op, unit)
    return sps.csc_matrix(sps.kron(left, right))


def _spin_half_operators() -> tuple[list, list, list]:
    """Sx, Sy, Sz for two spins-1/2, in the same shape eqmag() builds them.

    `eqmag.py` fills these lists from `operator(spin_system, ['L+'], [n])` and
    friends; here they are the textbook Kronecker products, which keeps the
    test free of `create()` while leaving the body's arithmetic entirely real.
    """
    raise_op = sps.csc_matrix(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    lower_op = sps.csc_matrix(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex))
    z_op = sps.csc_matrix(np.array([[0.5, 0.0], [0.0, -0.5]], dtype=complex))

    Sx, Sy, Sz = [], [], []
    for n in range(NSPINS):
        Lp = _on_spin(raise_op, n)
        Lm = _on_spin(lower_op, n)
        Sx.append((Lp + Lm) / 2)
        Sy.append((Lp - Lm) / 2j)
        Sz.append(_on_spin(z_op, n))
    return Sx, Sy, Sz


def _grid(npoints: int = NGRID) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A deterministic stand-in for a loaded spherical grid file."""
    alphas = np.linspace(0.0, 2.0 * np.pi, npoints, endpoint=False)
    betas = np.linspace(0.1, np.pi - 0.1, npoints)
    gammas = np.linspace(0.0, np.pi, npoints, endpoint=False)
    weights = np.linspace(0.05, 0.35, npoints)
    return alphas, betas, gammas, weights


def _operands(npoints: int = NGRID, weights: np.ndarray | None = None) -> tuple:
    """The broadcast tuple, in the order eqmag() passes it."""
    alphas, betas, gammas, default_weights = _grid(npoints)
    if weights is None:
        weights = default_weights
    Sx, Sy, Sz = _spin_half_operators()
    spin_system = {'sys': {'output': 'hush'}, 'comp': {'nspins': NSPINS, 'mults': [2, 2]}}
    I_ham = sps.csc_matrix(np.diag(np.array([1.0, 2.0, 3.0, 4.0], dtype=complex)))
    Q_ham = [np.eye(DIM, dtype=complex)]
    g = [tensor.copy() for tensor in G_TENSORS]
    return (alphas, betas, gammas, DIM, NSPINS, g, Sx, Sy, Sz, spin_system, I_ham, Q_ham, weights)


def _fake_equilibrium(spin_system, H, Q, euler_angles):
    """Physics-light stand-in for equilibrium(): a dense, angle-dependent rho.

    Module-level, and installed on `eqmag` before the fork, so the workers
    inherit the patched module dictionary along with the address space. The
    diagonal offset keeps the trace comfortably away from zero, which is what
    the .m's density normalisation divides by.
    """
    alpha, beta, gamma = (float(angle) for angle in np.asarray(euler_angles).ravel())
    dim = H.shape[0]
    index = np.arange(dim, dtype=float)
    rho = np.exp(1j * (alpha * index[:, None] - beta * index[None, :] + gamma))
    return rho + np.diag(2.0 + index + np.cos(beta))


def _fake_equilibrium_sparse(spin_system, H, Q, euler_angles):
    """As above, returned sparse: the other branch of eqmag.py's trace handling."""
    return sps.csc_matrix(_fake_equilibrium(spin_system, H, Q, euler_angles))


def _pid_reporting_trace_product(rho_mat, op):
    """Stand-in for eqmag._trace_product that reports which process ran the body."""
    return complex(os.getpid())


def _patch_equilibrium(monkeypatch, flavour: str) -> None:
    """Install the requested equilibrium() stand-in on the eqmag module."""
    if flavour == 'dense':
        monkeypatch.setattr(eqmag_module, 'equilibrium', _fake_equilibrium)
    elif flavour == 'sparse':
        monkeypatch.setattr(eqmag_module, 'equilibrium', _fake_equilibrium_sparse)
    else:
        raise ValueError(f'unknown rho flavour: {flavour!r}')


def _serial_fold(broadcast: tuple, npoints: int = NGRID) -> np.ndarray:
    """The serial loop, hand-rolled: magn = magn + body(k), in item order."""
    total = INITIAL.copy()
    for k in range(npoints):
        total = total + _eqmag_algorithm(k, *broadcast)
    return total


def _add(a, b):
    """The reduction operator, spelled out.

    `eqmag()` passes `lambda a, b: a + b` at its call site -- `operator` in that
    module is spintropy's `operator()`, so `operator.add` is not available there.
    This is the same binary op under a name, which keeps the tests readable.
    """
    return a + b


class TestTheTwoPathsAgree:
    """The same body object, folded either way, gives the same answer."""

    @worker_cannot_see_a_patch
    @needs_a_pool
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_serial_and_parallel_folds_are_identical(self, monkeypatch, flavour):
        _patch_equilibrium(monkeypatch, flavour)
        broadcast = _operands()
        serial = parfor(_eqmag_algorithm, range(NGRID), broadcast, serial=True, reduction=_add, initial=INITIAL.copy())
        concurrent = parfor(
            _eqmag_algorithm, range(NGRID), broadcast, serial=False, reduction=_add, initial=INITIAL.copy()
        )
        assert serial.shape == (3,)
        assert serial.dtype == np.dtype(complex)
        assert np.array_equal(serial, concurrent)

    @worker_cannot_see_a_patch
    @pytest.mark.parametrize('serial', SERIALS)
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_the_fold_equals_the_hand_rolled_serial_fold(self, monkeypatch, flavour, serial):
        _patch_equilibrium(monkeypatch, flavour)
        broadcast = _operands()
        expected = _serial_fold(broadcast)
        result = parfor(
            _eqmag_algorithm, range(NGRID), broadcast, serial=serial, reduction=_add, initial=INITIAL.copy()
        )
        assert np.array_equal(result, expected)

    @worker_cannot_see_a_patch
    @pytest.mark.parametrize('serial', SERIALS)
    def test_the_fold_follows_item_order(self, monkeypatch, serial):
        """Item order fixes the summation, and these operands can tell the difference."""
        _patch_equilibrium(monkeypatch, 'dense')
        broadcast = _operands(weights=ORDER_SENSITIVE_WEIGHTS)
        per_item = [_eqmag_algorithm(k, *broadcast) for k in range(NGRID)]

        forward = INITIAL.copy()
        for value in per_item:
            forward = forward + value
        backward = INITIAL.copy()
        for value in reversed(per_item):
            backward = backward + value

        # Without this, the order claim below would be vacuous
        assert not np.array_equal(forward, backward)

        result = parfor(
            _eqmag_algorithm, range(NGRID), broadcast, serial=serial, reduction=_add, initial=INITIAL.copy()
        )
        assert np.array_equal(result, forward)

    def test_every_grid_point_gives_a_different_answer(self, monkeypatch):
        """Guard the equivalence tests above: identical terms would pass them trivially."""
        _patch_equilibrium(monkeypatch, 'dense')
        broadcast = _operands()
        terms = parfor(_eqmag_algorithm, range(NGRID), broadcast, serial=True)
        for k in range(1, NGRID):
            assert not np.array_equal(terms[0], terms[k])

    def test_an_empty_grid_returns_the_preallocation(self, monkeypatch):
        """numel(weights)==0: MATLAB leaves magn at [0 0 0], and so must this.

        No `needs_a_pool` guard here, and deliberately: with no items
        `n_workers = min(poolsize(), 0)` is zero, so `parfor()` takes the serial
        path whatever `gate` says. There is no parallel behaviour to lose, so a
        skip would be claiming a coverage gap that does not exist.
        """
        _patch_equilibrium(monkeypatch, 'dense')
        broadcast = _operands(npoints=0)
        for serial in (True, False):
            result = parfor(
                _eqmag_algorithm, range(0), broadcast, serial=serial, reduction=_add, initial=INITIAL.copy()
            )
            assert np.array_equal(result, np.zeros(3))


class TestTheInitialIsNotMutated:
    """eqmag() hands its own `magn` preallocation to `initial`."""

    @worker_cannot_see_a_patch
    @pytest.mark.parametrize('serial', SERIALS)
    def test_the_initial_array_survives_the_fold(self, monkeypatch, serial):
        _patch_equilibrium(monkeypatch, 'dense')
        broadcast = _operands()
        magn = INITIAL.copy()
        result = parfor(_eqmag_algorithm, range(NGRID), broadcast, serial=serial, reduction=_add, initial=magn)
        assert np.array_equal(magn, np.zeros(3))
        assert magn.dtype == np.dtype(float)
        assert result is not magn


class TestTheParallelPathReallyForks:
    """A serial fallback must not be able to pass as a green tick."""

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_the_body_runs_in_other_processes(self, monkeypatch):
        _patch_equilibrium(monkeypatch, 'dense')
        monkeypatch.setattr(eqmag_module, '_trace_product', _pid_reporting_trace_product)
        broadcast = _operands(weights=np.ones(NGRID))
        terms = parfor(_eqmag_algorithm, range(NGRID), broadcast, serial=False)
        pids = {int(round(component.real)) for term in terms for component in term}
        assert os.getpid() not in pids
        assert 0 < len(pids) <= min(poolsize(), NGRID)

    def test_gate_false_runs_the_body_here(self, monkeypatch):
        _patch_equilibrium(monkeypatch, 'dense')
        monkeypatch.setattr(eqmag_module, '_trace_product', _pid_reporting_trace_product)
        broadcast = _operands(weights=np.ones(NGRID))
        terms = parfor(_eqmag_algorithm, range(NGRID), broadcast, serial=True)
        pids = {int(round(component.real)) for term in terms for component in term}
        assert pids == {os.getpid()}


class TestTheBodyDoesNotWriteThrough:
    """Broadcast operands survive the call unchanged, on both paths."""

    @worker_cannot_see_a_patch
    @pytest.mark.parametrize('serial', SERIALS)
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_broadcast_operands_are_unchanged(self, monkeypatch, flavour, serial):
        _patch_equilibrium(monkeypatch, flavour)
        broadcast = _operands()
        alphas, betas, gammas, problem_dim, nspins, g, Sx, Sy, Sz, spin_system, I_ham, Q_ham, weights = broadcast

        # Snapshot everything the body can reach before the call
        angles_before = [alphas.copy(), betas.copy(), gammas.copy(), weights.copy()]
        g_before = [tensor.copy() for tensor in g]
        ops_before = [[_dense(op).copy() for op in ops] for ops in (Sx, Sy, Sz)]
        spin_system_before = {'sys': dict(spin_system['sys']), 'comp': dict(spin_system['comp'])}
        i_before = _dense(I_ham).copy()
        q_before = [block.copy() for block in Q_ham]

        parfor(_eqmag_algorithm, range(NGRID), broadcast, serial=serial, reduction=_add, initial=INITIAL.copy())

        # Nothing the caller owns may have moved
        for after, before in zip([alphas, betas, gammas, weights], angles_before):
            assert np.array_equal(after, before)
        for after, before in zip(g, g_before):
            assert np.array_equal(after, before)
        for ops, before in zip((Sx, Sy, Sz), ops_before):
            assert len(ops) == nspins
            for op, op_before in zip(ops, before):
                assert np.array_equal(_dense(op), op_before)
        assert spin_system == spin_system_before
        assert np.array_equal(_dense(I_ham), i_before)
        for block, before in zip(Q_ham, q_before):
            assert np.array_equal(block, before)
        assert problem_dim == DIM


class TestTheGTensorIsIndexedRowFirst:
    """The .m's magnetic moment operators read rows of g_rot, and swapping them would be silent."""

    def test_a_one_hot_g_tensor_lands_in_the_x_component(self, monkeypatch):
        """g_rot[0,2] alone: mx must be -Sz, and my and mz must be exactly zero.

        With every Euler angle at zero, euler2dcm returns the identity exactly,
        so g_rot is the supplied g-tensor and the expected answer can be written
        down without repeating the body's expression.

        [0,2] is the entry that makes the headline assertion bite. Against this
        stand-in rho, `trace(rho @ Sy)` is structurally zero -- rho is real and
        symmetric, Sy is purely imaginary and antisymmetric -- so a one-hot at
        [0,1] would compare 0.0 to 0.0 and pin nothing, leaving the transposition
        to be caught only by the `term[1]` line. At [0,2] the expected x
        component is `-trace(rho @ Sz)`, which is not zero, and a column-first
        read moves it out of `term[0]` and into `term[2]` -- so the headline
        assertion fails on its own, rather than leaning on a neighbour. Checked
        by mutation: a transposed body returns `[0, 0, -0.0909...]` here.
        """
        _patch_equilibrium(monkeypatch, 'dense')
        Sx, Sy, Sz = _spin_half_operators()
        one_hot = np.zeros((3, 3))
        one_hot[0, 2] = 1.0
        spin_system = {'sys': {'output': 'hush'}}
        I_ham = sps.csc_matrix(np.diag(np.array([1.0, 2.0, 3.0, 4.0], dtype=complex)))
        broadcast = (
            np.zeros(1),
            np.zeros(1),
            np.zeros(1),
            DIM,
            1,
            [one_hot],
            Sx,
            Sy,
            Sz,
            spin_system,
            I_ham,
            [np.eye(DIM, dtype=complex)],
            np.ones(1),
        )

        term = parfor(_eqmag_algorithm, range(1), broadcast, serial=True)[0]

        rho = _fake_equilibrium(spin_system, I_ham, None, np.zeros(3))
        rho = rho / np.trace(rho)
        expected_x = -np.trace(rho @ _dense(Sz[0]))

        # Without this, the assertion below could be 0.0 == 0.0 and prove nothing
        assert abs(expected_x) > 1e-3

        assert term[0] == pytest.approx(expected_x, rel=0.0, abs=1e-12)
        assert term[1] == 0.0
        assert term[2] == 0.0


class _GridLoaded(Exception):
    """Stops the experiment at its grid load."""


def test_the_grid_is_loaded_through_matload_as_float64_columns(monkeypatch, tmp_path):
    """The grid columns are doubles, as MATLAB's load returns them, and keep the stored values."""
    loaded = []

    def recording_matload(path):
        loaded.append((path, matload(path)))
        raise _GridLoaded

    monkeypatch.setattr(eqmag_module, 'matload', recording_matload)
    monkeypatch.setattr(eqmag_module, '_grumble', lambda spin_system, parameters: None)
    sys_spec = {
        'magnet': 0.33,
        'isotopes': ['E'],
        'output': 'hush',
        'disable': ['hygiene'],
        'parallel': ['processes', 1],
        'parprops': [],
        'scratch': str(tmp_path),
        'enable': [],
    }
    inter = {'zeeman': {'matrix': [np.diag([2.0, 2.0, 2.2])]}}
    spin_system = basis(create(sys_spec, inter), {'formalism': 'zeeman-hilb', 'approximation': 'none'})

    with pytest.raises(_GridLoaded):
        eqmag_module.eqmag(spin_system, {'grid': 'leb_2ang_rank_11'})

    path, grid = loaded[0]
    assert os.path.basename(path).startswith('leb_2ang_rank_11')
    for column in ('alphas', 'betas', 'gammas', 'weights'):
        assert grid[column].dtype == np.float64
    assert np.array_equal(grid['alphas'], scipy.io.loadmat(path)['alphas'])
