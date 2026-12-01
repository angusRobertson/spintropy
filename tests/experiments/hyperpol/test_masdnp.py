"""Serial-vs-parallel equivalence for the masdnp powder loop.

Target: src/spintropy/experiments/hyperpol/masdnp.py

`masdnp.m` runs a bare `parfor n=1:numel(sph_grid.weights)` whose body
accumulates a weighted enhancement into the reduction variable `dnp`. masdnp()
runs it through the house `parfor()` motif with one module-level body,
`_masdnp_algorithm`, and that body is what these tests exercise directly --
one real iteration builds a rotor stack, chains 1601 propagators and takes a
dense matrix logarithm, which no unit test can afford.

The claims pinned here:

- **The two paths give bit-identical answers**, per item and after the fold.
  The same body object runs serially and on the pool, so anything else would
  mean the motif has leaked state. Asserted with `np.array_equal`, not
  `allclose`: `parfor()` folds client-side in strict item order, as a serial
  loop does, so exact equality is the honest bar.
- **The fold is the same arithmetic as the hand-rolled serial sum**, started
  from the `dnp=0` that the `.m` preallocates, and it leaves that initial
  value alone.
- **The body writes through to nothing.** `parameters` is the operand at risk:
  the `.m`'s loop body writes `orientation`, `masframe` and `rframes` into a
  copy of its own, and `_masdnp_algorithm` must write into a `dict(parameters)`
  of its own. A write-through would leave those three keys on the caller's dict
  on the serial path and not on the parallel one -- a path-dependent side
  effect, which is the class of bug this motif exists to abolish.
- **The parallel path really forks, and really runs this module's code.**
  Stand-ins for `evolution` and `step` report the process id through the
  returned enhancement, so a silent serial fallback cannot pass as a green
  tick, and the fact that the stand-ins reach the workers exercises fork
  inheritance rather than assuming it.

The four expensive module attributes -- `rotor_stack`, `propagator`,
`evolution` and `step` -- are replaced by cheap deterministic stand-ins.
`scipy.linalg.logm` is left real: on a 4x4 it costs microseconds, and keeping
one genuine LAPACK call inside the body is what makes the cross-fork equality
claim worth something.

Every case whose claim depends on the parallel path having been taken carries
`needs_a_pool` from `tests/conftest.py`. Where no pool can be reached --
`SPINTROPY_SERIAL=1`, a one-core `taskset` mask, no fork, a live GPU runtime --
`parfor()` silently runs the body in this process, so an unguarded case would
compare the serial path against itself and report a pass. Those cases skip
instead. Cases parametrized over the gate are guarded on the `serial=False`
parameter alone, because `serial=True` is meaningful on any machine -- and for
the write-through claim it is in fact the only path that could ever hand a body
the caller's own object.

Coverage: the `parfor` loop only. `masdnp()` itself, its `_grumble` and
the physics are unverified here; the corpus examples
`dnp_mas/{cross_effect,solid_effect}_mas_powder.py` are what exercise those.
"""

from __future__ import annotations

import functools
import os

import numpy as np
import pytest
import scipy.io
import scipy.sparse as sps

from _device_standin import device_step, install_device_backend, to_host
from conftest import needs_a_pool, worker_cannot_see_a_patch
from spintropy import basis, create, matload, parfor, poolsize
from spintropy.experiments.hyperpol import masdnp as masdnp_module
from spintropy.experiments.hyperpol.masdnp import _masdnp_algorithm

# Smallest operand set that still exercises both inner loops: five grid
# orientations, three rotor ticks each, in a four-dimensional state space
DIM = 4
NSTEPS = 3
NITEMS = 5

# Spinning rate, Hz -- the one operand kept at its physical magnitude, because
# the body uses it twice, in the time step and in the effective Liouvillian
RATE = 12.5e3

# The accumulator the .m preallocates, and which masdnp() passes as
# initial= so that the tests fold exactly as the shipped code does
INITIAL = 0.0 + 0.0j

# The two site conditions the gate-parametrized cases run under. Only serial=False is
# guarded on a pool: serial=True is meaningful everywhere, and guarding the whole case
# would drop the serial half of the claim on any machine that cannot fork
SERIALS = [True, pytest.param(False, marks=needs_a_pool)]


def _fold(a, b):
    """The reduction operator at the masdnp() call site, `lambda a, b: a + b`."""
    return a + b


def _dense_of(operand):
    """Dense ndarray view of a dense or sparse operand."""
    return operand.toarray() if sps.issparse(operand) else np.asarray(operand)


def _like(template, values):
    """Return values in the storage flavour of template."""
    return sps.csc_matrix(values) if sps.issparse(template) else values


def _fake_rotor_stack(spin_system, localpar, assumptions):
    """Stand-in for rotor_stack: NSTEPS blocks keyed on the orientation.

    Every block depends on all three Euler angles, so two grid points can
    never accidentally produce the same answer and make the equivalence
    assertions vacuous.
    """
    alpha, beta, gamma = (float(angle) for angle in localpar['orientation'])
    ramp = np.arange(DIM * DIM, dtype=float).reshape(DIM, DIM)
    stack = []
    for k in range(NSTEPS):
        block = (ramp + alpha + 10.0 * beta + 100.0 * gamma + 1000.0 * (k + 1)) * (1.0 + 0.5j)
        stack.append(sps.csc_matrix(block) if spin_system['sparse'] else block)
    return stack, np.zeros(NSTEPS)


def _fake_propagator(spin_system, L, timestep):
    """Stand-in for propagator: the first two terms of the Taylor series."""
    L_dense = _dense_of(L)
    return _like(L, np.eye(L_dense.shape[0]) + timestep * L_dense)


def _fake_evolution(spin_system, L, coil, rho, time, nsteps, mode):
    """Stand-in for evolution: one deterministic linear map of the state."""
    rho_dense = _dense_of(rho)
    return _like(rho, rho_dense + time * (_dense_of(L) @ rho_dense))


def _fake_step(spin_system, L, rho, timestep):
    """Stand-in for step: one deterministic linear map of the state."""
    rho_dense = _dense_of(rho)
    return _like(L, rho_dense + timestep * (_dense_of(L) @ rho_dense))


def _pid_evolution(spin_system, L, coil, rho, time, nsteps, mode):
    """Stand-in for evolution that reports which process ran the body."""
    return np.full((DIM, 1), float(os.getpid()), dtype=complex)


def _pid_step(spin_system, L, rho, timestep):
    """Stand-in for step that carries the process id along the trajectory."""
    return rho


def _install(monkeypatch, evolution=_fake_evolution, step=_fake_step):
    """Put the stand-ins on the module, before any fork, so workers inherit them."""
    monkeypatch.setattr(masdnp_module, 'rotor_stack', _fake_rotor_stack)
    monkeypatch.setattr(masdnp_module, 'propagator', _fake_propagator)
    monkeypatch.setattr(masdnp_module, 'evolution', evolution)
    monkeypatch.setattr(masdnp_module, 'step', step)


def _operands(flavour):
    """Build the broadcast tuple of masdnp.py's parfor() call site.

    'dense'  every operand a numpy array -- what create()/state() actually hand
             masdnp() today
    'sparse' the rotor stack, Hmw, R and rho_eq all scipy sparse, which is what
             makes the body's three `sps.issparse(...)` branches run
    """
    if flavour not in ('dense', 'sparse'):
        raise ValueError(f'unknown operand flavour: {flavour!r}')
    sparse = flavour == 'sparse'

    # The powder grid: five orientations with distinct angles and weights
    alphas = np.array([0.1, 0.7, 1.3, 2.9, 4.4])
    betas = np.array([0.3, 1.1, 2.2, 0.5, 3.1])
    gammas = np.array([0.9, 2.4, 0.2, 1.7, 5.2])
    weights = np.array([0.11, 0.19, 0.27, 0.23, 0.20])

    # Microwave operator, relaxation superoperator, thermal equilibrium state
    ramp = np.arange(DIM * DIM, dtype=float).reshape(DIM, DIM)
    Hmw = (ramp - 7.5) / 3.0
    R = (ramp[::-1, :] - 7.5) / 5.0
    rho_eq = np.arange(1.0, DIM + 1.0).reshape(DIM, 1) * (1.0 + 0.25j)
    if sparse:
        Hmw = sps.csc_matrix(Hmw)
        R = sps.csc_matrix(R)
        rho_eq = sps.csc_matrix(rho_eq)

    # The 'sparse' key is read only by _fake_rotor_stack; the body itself
    # passes spin_system straight through to its callees
    spin_system = {'sys': {'output': 'hush'}, 'sparse': sparse}
    parameters = {
        'rate': RATE,
        'mw_pwr': 1.0,
        'mw_time': 1,
        'coil': np.arange(1.0, DIM + 1.0).reshape(DIM, 1),
        'spins': ['E'],
        'grid': 'rep_2ang_100pts_sph',
        'verbose': 0,
    }
    return alphas, betas, gammas, weights, spin_system, parameters, Hmw, R, rho_eq


def _pid_operands():
    """Operands rigged so that the body's answer is exactly the worker's pid.

    Unit weights, a basis-vector coil and a rho_eq that normalises Hz_eq to
    one, so `weights[n]*Hz_dnp/Hz_eq` collapses to the mean of the trajectory,
    which _pid_evolution and _pid_step hold constant at the process id.
    """
    alphas, betas, gammas, _, spin_system, parameters, Hmw, R, _ = _operands('dense')
    weights = np.ones(NITEMS)
    coil = np.zeros((DIM, 1))
    coil[0, 0] = 1.0
    rho_eq = np.ones((DIM, 1))
    parameters = dict(parameters)
    parameters['coil'] = coil
    return alphas, betas, gammas, weights, spin_system, parameters, Hmw, R, rho_eq


def _pids_of(results):
    """Recover the process ids the pid-rigged operands encode."""
    return {int(round(complex(np.asarray(value).ravel()[0]).real)) for value in results}


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives the same answer."""

    @worker_cannot_see_a_patch
    @needs_a_pool
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_serial_and_parallel_results_are_identical(self, monkeypatch, flavour):
        _install(monkeypatch)
        broadcast = _operands(flavour)
        serial = parfor(_masdnp_algorithm, range(NITEMS), broadcast, serial=True)
        concurrent = parfor(_masdnp_algorithm, range(NITEMS), broadcast, serial=False)
        assert len(serial) == len(concurrent) == NITEMS
        for n in range(NITEMS):
            assert np.asarray(serial[n]).shape == (1, 1)
            assert np.asarray(serial[n]).dtype == np.dtype(complex)
            assert np.array_equal(np.asarray(serial[n]), np.asarray(concurrent[n]))

    @worker_cannot_see_a_patch
    @needs_a_pool
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_serial_and_parallel_folds_are_identical(self, monkeypatch, flavour):
        _install(monkeypatch)
        broadcast = _operands(flavour)
        serial = parfor(_masdnp_algorithm, range(NITEMS), broadcast, serial=True, reduction=_fold, initial=INITIAL)
        concurrent = parfor(_masdnp_algorithm, range(NITEMS), broadcast, serial=False, reduction=_fold, initial=INITIAL)
        assert np.array_equal(np.asarray(serial), np.asarray(concurrent))

    def test_every_orientation_gives_a_different_answer(self, monkeypatch):
        """Guard the equivalence tests above: identical items would pass them trivially."""
        _install(monkeypatch)
        results = parfor(_masdnp_algorithm, range(NITEMS), _operands('dense'), serial=True)
        for n in range(1, NITEMS):
            assert not np.array_equal(np.asarray(results[0]), np.asarray(results[n]))

    def test_the_dense_and_sparse_flavours_agree(self, monkeypatch):
        """The three sps.issparse() branches are storage choices, not arithmetic."""
        _install(monkeypatch)
        dense = parfor(_masdnp_algorithm, range(NITEMS), _operands('dense'), serial=True)
        sparse = parfor(_masdnp_algorithm, range(NITEMS), _operands('sparse'), serial=True)
        for n in range(NITEMS):
            assert np.allclose(np.asarray(dense[n]), np.asarray(sparse[n]), rtol=1e-12, atol=0.0)


class TestTheReduction:
    """The .m accumulates into the dnp it preallocates before the loop."""

    @worker_cannot_see_a_patch
    @pytest.mark.parametrize('serial', SERIALS)
    def test_the_fold_equals_the_hand_rolled_serial_fold(self, monkeypatch, serial):
        _install(monkeypatch)
        broadcast = _operands('dense')
        per_item = parfor(_masdnp_algorithm, range(NITEMS), broadcast, serial=True)
        expected = functools.reduce(_fold, per_item, INITIAL)
        folded = parfor(_masdnp_algorithm, range(NITEMS), broadcast, serial=serial, reduction=_fold, initial=INITIAL)
        assert np.array_equal(np.asarray(folded), np.asarray(expected))

    @worker_cannot_see_a_patch
    @pytest.mark.parametrize('serial', SERIALS)
    def test_the_initial_value_is_not_mutated(self, monkeypatch, serial):
        """`dnp=0` is a scalar here, so the fold cannot write into it in place."""
        _install(monkeypatch)
        initial = 0.0 + 0.0j
        parfor(_masdnp_algorithm, range(NITEMS), _operands('dense'), serial=serial, reduction=_fold, initial=initial)
        assert initial == 0.0 + 0.0j

    @pytest.mark.parametrize('serial', [True, False])
    def test_an_empty_grid_returns_the_preallocated_zero(self, monkeypatch, serial):
        """What `initial` is for: the empty-range result is defined, not an error.

        Unguarded on purpose, and not an oversight: `parfor()` takes
        `n_workers = min(poolsize(), len(items))` and requires `n_workers > 1`,
        so a zero-length item range is serial on every machine. There is no
        parallel path here to lose, and a pool guard would only delete the case.
        """
        _install(monkeypatch)
        folded = parfor(
            _masdnp_algorithm, range(0), _operands('dense'), serial=serial, reduction=_fold, initial=INITIAL
        )
        assert folded == 0.0 + 0.0j


class TestTheParallelPathReallyForks:
    """A serial fallback must not be able to pass as a green tick."""

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_the_body_runs_in_other_processes(self, monkeypatch):
        _install(monkeypatch, evolution=_pid_evolution, step=_pid_step)
        results = parfor(_masdnp_algorithm, range(NITEMS), _pid_operands(), serial=False)
        pids = _pids_of(results)
        assert os.getpid() not in pids
        assert len(pids) <= min(poolsize(), NITEMS)

    def test_gate_false_runs_the_body_here(self, monkeypatch):
        _install(monkeypatch, evolution=_pid_evolution, step=_pid_step)
        results = parfor(_masdnp_algorithm, range(NITEMS), _pid_operands(), serial=True)
        assert _pids_of(results) == {os.getpid()}


class TestTheBodyDoesNotWriteThrough:
    """Broadcast operands and the item survive the call unchanged, on both paths."""

    @worker_cannot_see_a_patch
    @pytest.mark.parametrize('serial', SERIALS)
    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_broadcast_operands_are_unchanged(self, monkeypatch, flavour, serial):
        _install(monkeypatch)
        alphas, betas, gammas, weights, spin_system, parameters, Hmw, R, rho_eq = _operands(flavour)

        # Snapshot everything the body can reach before the call
        grid_before = [array.copy() for array in (alphas, betas, gammas, weights)]
        operators_before = [_dense_of(operand).copy() for operand in (Hmw, R, rho_eq)]
        parameter_keys_before = set(parameters)
        coil_before = parameters['coil'].copy()
        spin_system_before = {'keys': set(spin_system), 'output': spin_system['sys']['output']}

        broadcast = (alphas, betas, gammas, weights, spin_system, parameters, Hmw, R, rho_eq)
        parfor(_masdnp_algorithm, range(NITEMS), broadcast, serial=serial)

        # Nothing the caller owns may have moved
        for array, before in zip((alphas, betas, gammas, weights), grid_before):
            assert np.array_equal(array, before)
        for operand, before in zip((Hmw, R, rho_eq), operators_before):
            assert np.array_equal(_dense_of(operand), before)
        assert np.array_equal(parameters['coil'], coil_before)
        assert set(spin_system) == spin_system_before['keys']
        assert spin_system['sys']['output'] == spin_system_before['output']

        # The .m writes these three onto a copy of its own, so a write-through
        # here would be visible serially and invisible in a worker
        assert set(parameters) == parameter_keys_before
        for key in ('orientation', 'masframe', 'rframes'):
            assert key not in parameters


class _GridLoaded(Exception):
    """Stops the experiment at its grid load."""


def test_the_grid_is_loaded_through_matload_as_float64_columns(monkeypatch, tmp_path):
    """The grid columns are doubles, as MATLAB's load returns them, and keep the stored values."""
    loaded = []

    def recording_matload(path):
        loaded.append((path, matload(path)))
        raise _GridLoaded

    monkeypatch.setattr(masdnp_module, 'matload', recording_matload)
    monkeypatch.setattr(masdnp_module, '_grumble', lambda spin_system, parameters: None)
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
    spin_system = basis(create(sys_spec, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})

    with pytest.raises(_GridLoaded):
        masdnp_module.masdnp(spin_system, {'grid': 'icos_2ang_12pts', 'mw_frq': 9.5e9, 'spins': ['E']})

    path, grid = loaded[0]
    assert os.path.basename(path).startswith('icos_2ang_12pts')
    for column in ('alphas', 'betas', 'gammas', 'weights'):
        assert grid[column].dtype == np.float64
    assert np.array_equal(grid['alphas'], scipy.io.loadmat(path)['alphas'])


def test_the_caller_keeps_its_parameters_and_its_output_setting(monkeypatch):
    """masdnp.m writes parameters.offset and spin_system.sys.output on its own copies of the structs."""
    seen = {}

    def fake_parfor(_body, _items, broadcast, **_options):
        seen['spin_system'], seen['parameters'] = broadcast[4], broadcast[5]
        return 0.0

    monkeypatch.setattr(masdnp_module, 'parfor', fake_parfor)
    monkeypatch.setattr(masdnp_module, '_grumble', lambda spin_system, parameters: None)
    monkeypatch.setattr(masdnp_module, 'operator', lambda *_args: np.zeros((2, 2)))
    monkeypatch.setattr(masdnp_module, 'relaxation', lambda *_args: np.zeros((2, 2)))
    monkeypatch.setattr(masdnp_module, 'assume', lambda spin_system, *_args: spin_system)
    monkeypatch.setattr(masdnp_module, 'hamiltonian', lambda *_args: (np.zeros((2, 2)), None))
    monkeypatch.setattr(masdnp_module, 'equilibrium', lambda *_args: np.zeros(2))
    grid = {name: np.ones(1) for name in ('weights', 'alphas', 'betas', 'gammas')}
    monkeypatch.setattr(masdnp_module, 'matload', lambda _path: grid)
    spin_system = {'inter': {'magnet': 0.33}, 'sys': {'root_dir': '', 'output': 'hush_not'}}
    monkeypatch.setattr(masdnp_module, 'report', lambda *_args: None)
    parameters = {'grid': 'one', 'mw_frq': 9.5e9, 'spins': ['E'], 'verbose': 0}
    before = dict(parameters)

    masdnp_module.masdnp(spin_system, parameters)

    assert parameters == before
    assert spin_system['sys']['output'] == 'hush_not'
    assert seen['spin_system']['sys']['output'] == 'hush'
    assert 'offset' in seen['parameters']


class TestADeviceStep:
    """Under 'gpu', `step()` returns a device state, as `step.m` returns a gpuArray, and `masdnp.m` stores it into a
    host trajectory allocated with zeros(), which gathers it. masdnp() gathers each step's answer at that store, the
    state itself being the column stored. The stand-in computes in NumPy, so the answer must equal the host one."""

    @pytest.mark.parametrize('flavour', ['dense', 'sparse'])
    def test_the_device_answer_is_the_host_answer(self, monkeypatch, flavour):
        _install(monkeypatch)
        broadcast = _operands(flavour)
        host = [_masdnp_algorithm(n, *broadcast) for n in range(NITEMS)]
        install_device_backend(monkeypatch)
        monkeypatch.setattr(masdnp_module, 'step', device_step(_fake_step))
        device = [_masdnp_algorithm(n, *broadcast) for n in range(NITEMS)]
        for device_answer, host_answer in zip(device, host, strict=True):
            np.testing.assert_array_equal(_dense_of(to_host(device_answer)), _dense_of(host_answer))
