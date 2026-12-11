"""Serial-vs-parallel equivalence for endor_davies.

Target: src/spintropy/experiments/esr_hyperfine/endor_davies.py

`endor_davies.m` runs a bare `parfor` over the entries of
`parameters.n_frq`, and endor_davies() runs it through the house `parfor()`
motif with a single module-level body, `_endor_davies_algorithm`. The claim
the motif makes is that **the same body object, run in this process or
across a pool, produces the same numbers in the same order**. That is what
this file pins, in the three places it can fail:

- the body itself, run twice over one broadcast tuple, once with
  `serial=True` and once with `serial=False`;
- the same again with `parameters['tau']` set, which is the only branch
  inside the body (the spin echo) and would otherwise never be executed by
  a test;
- the caller's broadcast objects, which must come back untouched on
  **both** paths -- the serial path hands the body the live objects, the
  parallel path a fork-time copy, so a body that wrote through would be
  silently path-dependent.

The public function is then exercised end to end, with the same
stand-ins, to pin the two things the call site owns: the collected list
is reshaped to the shape of `parameters['n_frq']`, and it is in item
order.

The physics is stood in for. `shaped_pulse_af` and `evolution` are the
expensive calls -- a real invocation builds a Fokker-Planck generator of
dimension (2*rank+1)*spn_dim and exponentiates it -- and neither is under
test here. They are replaced by deterministic linear maps that depend on
every argument the real ones are given, which is what makes each item's
answer finite and distinct from its neighbours' and so stops the
comparisons below from passing on a degenerate constant. Fork inherits
the monkeypatch, so the workers see the same stand-ins.

What this file does NOT do is observe a value against a baseline. Every
assertion here is relative -- serial against parallel, rotated against
straight, with-echo against without, after against before -- so
transposing two operands inside the body changes every number and still
passes all eleven tests: swapping Ex with Ey, and Nx with Ny, leaves
serial==parallel, all-finite, all-distinct, echo-changes-the-answer and the
rotation identity all holding. Operand fidelity is therefore not among the
things this suite proves. It rests instead on reading the body against the
`.m`'s `parfor` body.

This file does not verify the ENDOR physics; that is the corpus's job,
through esr_sol_pulsed/endor_davies_nox_{crystal,powder}.py.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from conftest import needs_a_pool as _needs_a_pool, worker_cannot_see_a_patch

from spintropy import parfor
from spintropy.experiments.esr_hyperfine import endor_davies as endor_davies_module

# The parallel path needs a real pool: under a single-core mask, or with SPINTROPY_SERIAL
# exported, parfor() falls back to the serial path. conftest.py owns the one definition of
# whether parfor() can reach its parallel path here, so it is imported, not restated
needs_a_pool = _needs_a_pool


# --- Physics-light stand-ins for the expensive inner calls ---


def _fake_shaped_pulse_af(spin_system, L0, Lx, Ly, rho, rf_frq, rf_pwr, rf_dur, rf_phi, max_rank, method):
    """Deterministic stand-in: one Euler step under L0, then an RF kick.

    Touches every numeric argument, so a swapped or dropped operand in the
    migrated body changes the answer instead of passing unnoticed. Returns
    the (rho, traj, P) triple the real function returns.
    """
    rho = np.asarray(rho, dtype=complex).ravel()
    drift = rho + rf_dur * (np.asarray(L0, dtype=complex) @ rho)
    kick = np.cos(rf_pwr * rf_dur) * (np.asarray(Lx) @ drift) + np.sin(rf_pwr * rf_dur + rf_phi) * (
        np.asarray(Ly) @ drift
    )
    return drift + 0.01 * max_rank * np.exp(1j * rf_frq * rf_dur) * kick, None, None


def _fake_evolution(spin_system, L, coil, rho, timestep, nsteps, output):
    """Deterministic stand-in for evolution(): nsteps Euler steps under L."""
    rho = np.asarray(rho, dtype=complex).ravel()
    for _ in range(nsteps):
        rho = rho + timestep * (np.asarray(L, dtype=complex) @ rho)
    return rho


def _fake_operator(spin_system, opspec, spins):
    """Deterministic stand-in for operator(): a distinct matrix per spin."""
    dim = spin_system['test_dim']
    grid = np.arange(dim * dim, dtype=float).reshape(dim, dim) / 10.0
    offset = 1.0 if spins == 'E' else 2.0
    return np.eye(dim) * offset + grid + 1j * grid.T


def _fake_spin(name):
    """Stand-in for spin(): (multiplicity, gamma, data), with a tame gamma and no data."""
    return 2, 0.5, None


def _pid_algorithm(n):
    """Report which process ran this item; the fork-liveness guard."""
    return os.getpid()


# --- Operands and comparison helpers ---


def _operands(with_echo: bool = False):
    """Small, deterministic stand-ins for the loop's broadcast variables.

    Mirrors what endor_davies() has built by the time it reaches the
    `parfor`: the shifted frequency list, the Liouvillian, the four
    pulse operators, the state after the electron pi pulse, and the
    shifted electron frequency.
    """
    dim = 4
    grid = np.arange(dim * dim, dtype=float).reshape(dim, dim) / 10.0
    n_frq = np.linspace(-3.0, 3.0, 6)
    L = (grid + 1j * grid.T) / 5.0
    Ex = np.eye(dim) + grid / 3.0
    Ey = np.eye(dim) - grid.T / 4.0
    Nx = np.eye(dim) * 2.0 + (grid + grid.T) / 6.0
    Ny = np.eye(dim) * 0.5 + (grid - grid.T) / 7.0
    rho0 = np.array([1.0, -2.0, 0.5, 3.0], dtype=complex)
    spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'inter': {'magnet': 3.5}, 'test_dim': dim}
    parameters = {
        'n_pwr': 0.7,
        'n_dur': 0.3,
        'n_phi': 0.2,
        'n_rnk': 2,
        'e_pwr': 1.1,
        'e_dur': 0.4,
        'e_phi': 0.5,
        'e_rnk': 3,
        'method': 'expm',
        'coil': np.array([1.0, -2.0, 3.0, -0.5], dtype=complex),
    }
    if with_echo:
        parameters['tau'] = 0.25
    e_frq = 1.3
    broadcast = (n_frq, spin_system, parameters, L, Ex, Ey, Nx, Ny, rho0, e_frq)
    return list(range(n_frq.size)), broadcast


def _public_operands():
    """Arguments for a full endor_davies() call, with the stand-ins in place."""
    dim = 4
    grid = np.arange(dim * dim, dtype=float).reshape(dim, dim) / 10.0
    spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'inter': {'magnet': 3.5}, 'test_dim': dim}
    H = grid + grid.T
    R = np.eye(dim) * 0.3
    K = np.eye(dim) * 0.1
    parameters = {
        'spins': ['E', '1H'],
        'offset': [0.5, 0.0],
        'rho0': np.array([1.0, -2.0, 0.5, 3.0], dtype=complex),
        'coil': np.array([1.0, -2.0, 3.0, -0.5], dtype=complex),
        'method': 'expm',
        'e_frq': 1.8,
        'e_phi': 0.5,
        'e_pwr': 1.1,
        'e_dur': 0.4,
        'e_rnk': 3,
        'n_frq': np.linspace(-3.0, 3.0, 6),
        'n_phi': 0.2,
        'n_pwr': 0.7,
        'n_dur': 0.3,
        'n_rnk': 2,
    }
    return spin_system, parameters, H, R, K


def _deep_snapshot(obj):
    """Copy every array and container, so a later mutation cannot be missed."""
    if isinstance(obj, np.ndarray):
        return obj.copy()
    if isinstance(obj, dict):
        return {key: _deep_snapshot(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_deep_snapshot(value) for value in obj]
    if isinstance(obj, tuple):
        return tuple(_deep_snapshot(value) for value in obj)
    return obj


def _same(left, right) -> bool:
    """Structural equality that copes with arrays inside dicts and tuples."""
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return np.array_equal(np.asarray(left), np.asarray(right))
    if isinstance(left, dict):
        return isinstance(right, dict) and set(left) == set(right) and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same(one, other) for one, other in zip(left, right))
    return bool(left == right)


@pytest.fixture
def stand_ins(monkeypatch):
    """Point the module's inner calls at the deterministic stand-ins.

    The body reads shaped_pulse_af and evolution as module globals, so
    patching the module attribute reaches it on both paths: fork copies
    the already-patched module object into every worker.
    """
    monkeypatch.setattr(endor_davies_module, 'shaped_pulse_af', _fake_shaped_pulse_af)
    monkeypatch.setattr(endor_davies_module, 'evolution', _fake_evolution)
    monkeypatch.setattr(endor_davies_module, 'operator', _fake_operator)
    monkeypatch.setattr(endor_davies_module, 'spin', _fake_spin)


class TestTheBodyIsWellFormed:
    """Preconditions without which the equivalence tests prove nothing."""

    def test_the_body_is_a_module_level_function(self):
        """parfor()'s _grumble refuses lambdas and closures unconditionally."""
        body = endor_davies_module._endor_davies_algorithm
        assert body.__name__ == '_endor_davies_algorithm'
        assert '<locals>' not in body.__qualname__

    def test_the_stand_ins_produce_a_non_degenerate_answer(self, stand_ins):
        """A body that returned the same number every time would pass everything below."""
        items, broadcast = _operands()
        results = parfor(endor_davies_module._endor_davies_algorithm, items, broadcast, serial=True)
        assert len(results) == len(items)
        assert all(np.isfinite(value) for value in results)
        assert len(set(results)) == len(results)

    @needs_a_pool
    def test_the_parallel_path_really_forks(self):
        """Guard against the equivalence tests passing on a silent serial fallback."""
        pids = parfor(_pid_algorithm, range(4), serial=False)
        assert all(pid != os.getpid() for pid in pids)


class TestTheTwoPathsAgree:
    """The requirement: single-threaded and parallelised must be identical."""

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_serial_and_parallel_agree_element_by_element(self, stand_ins):
        items, broadcast = _operands()
        serial = parfor(endor_davies_module._endor_davies_algorithm, items, broadcast, serial=True)
        concurrent = parfor(endor_davies_module._endor_davies_algorithm, items, broadcast, serial=False)
        assert len(serial) == len(concurrent) == len(items)
        for n, (one, other) in enumerate(zip(serial, concurrent)):
            assert one == other, f'item {n} differs between the two paths'

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_serial_and_parallel_agree_through_the_spin_echo_branch(self, stand_ins):
        """The spin echo is the body's only branch; exercise it too."""
        items, broadcast = _operands(with_echo=True)
        serial = parfor(endor_davies_module._endor_davies_algorithm, items, broadcast, serial=True)
        concurrent = parfor(endor_davies_module._endor_davies_algorithm, items, broadcast, serial=False)
        assert serial == concurrent

    def test_the_spin_echo_branch_changes_the_answer(self, stand_ins):
        """Otherwise the branch test above would be passing on a dead branch."""
        items, plain = _operands()
        _, echoed = _operands(with_echo=True)
        without = parfor(endor_davies_module._endor_davies_algorithm, items, plain, serial=True)
        with_tau = parfor(endor_davies_module._endor_davies_algorithm, items, echoed, serial=True)
        assert without != with_tau


class TestBroadcastIsNotMutated:
    """The body must not write through to a broadcast entry."""

    def test_the_serial_path_leaves_the_caller_objects_alone(self, stand_ins):
        items, broadcast = _operands(with_echo=True)
        snapshot = _deep_snapshot(broadcast)
        parfor(endor_davies_module._endor_davies_algorithm, items, broadcast, serial=True)
        assert _same(broadcast, snapshot)

    @worker_cannot_see_a_patch
    @needs_a_pool
    def test_the_parallel_path_leaves_the_caller_objects_alone(self, stand_ins):
        items, broadcast = _operands(with_echo=True)
        snapshot = _deep_snapshot(broadcast)
        parfor(endor_davies_module._endor_davies_algorithm, items, broadcast, serial=False)
        assert _same(broadcast, snapshot)


class TestThePublicFunction:
    """What the call site owns: the shape of the answer and its order."""

    @worker_cannot_see_a_patch
    def test_the_answer_has_one_entry_per_frequency(self, stand_ins):
        spin_system, parameters, H, R, K = _public_operands()
        answer = endor_davies_module.endor_davies(spin_system, parameters, H, R, K)
        assert answer.shape == np.asarray(parameters['n_frq']).shape
        assert answer.dtype == complex
        assert np.all(np.isfinite(answer))

    @worker_cannot_see_a_patch
    def test_the_answer_is_in_item_order(self, stand_ins):
        """Rotating the frequency list must rotate the answer, exactly.

        Each item is independent, so this pins the ordering of the
        collected results without restating the function's internals. The
        rotation is deliberate: a *reversal* would be invisible here,
        because a collection step that reversed the results would cancel
        against a reversed input, whereas no permutation but the identity
        commutes with a one-place rotation.
        """
        spin_system, parameters, H, R, K = _public_operands()
        straight = endor_davies_module.endor_davies(spin_system, parameters, H, R, K)

        spin_system, parameters, H, R, K = _public_operands()
        parameters['n_frq'] = np.roll(parameters['n_frq'], -1)
        rotated = endor_davies_module.endor_davies(spin_system, parameters, H, R, K)

        assert len(set(straight.tolist())) == straight.size
        assert np.array_equal(rotated, np.roll(straight, -1))

    @worker_cannot_see_a_patch
    def test_the_callers_parameters_dict_survives_the_call(self, stand_ins):
        """The .m's writes to parameters go to MATLAB's by-value copy, not the caller's."""
        spin_system, parameters, H, R, K = _public_operands()
        snapshot = _deep_snapshot(parameters)
        endor_davies_module.endor_davies(spin_system, parameters, H, R, K)
        assert _same(parameters, snapshot)


class TestAComplexZeroIsNotReal:
    """The real-scalar checks refuse a complex dtype even when its imaginary part is zero."""

    @pytest.mark.parametrize('key', ['e_frq', 'e_pwr', 'n_dur'])
    def test_a_complex_scalar_with_zero_imaginary_part_is_refused(self, key):
        spin_system, parameters, H, R, K = _public_operands()
        with pytest.raises(ValueError, match='real'):
            endor_davies_module.endor_davies(spin_system, dict(parameters, **{key: complex(1.8, 0.0)}), H, R, K)
