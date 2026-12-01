"""The ensemble optimal-control loop: an spmd over case blocks.

Target: src/spintropy/kernel/optimcon/ensemble.py

`ensemble.m` does not loop over cases. `optimcon.m` cuts the drift-sorted catalog
into `nblocks = max(poolsize, 1)` contiguous blocks (`worker_cases`), publishes the
common problem without its drifts (`invariants`) and one drift slice per block
(`drift_slices`), and `ensemble.m` runs `ens_block.m` once per block, concatenating
fidelities and trajectories and summing gradients and Hessians. `ensemble()` runs that
spmd as a `parfor()` over blocks whose item is `(block, drift_slice)`.

**The reference is the per-case algorithm.** `_reference_case` below states the
ensemble one case at a time -- the complex-number phase loop, the `cum_sizes` offset
loop, the four-index complex Hessian un-rotation, the catalog-order
`np.column_stack` sums -- with its operands passed explicitly. With the CONFIGS
below it agreed bit for bit with a per-case `ensemble()`, every configuration at
every level, on fidelity, gradient, Hessian and per-case trajectories. Every
rotation, index and scaling the block code re-expresses (the R matrix, `ind2sub`
with the first channel fastest, the K-kron Hessian, `sortrows` then
`fidelities(order)`) is therefore checked against an independent statement of the
same arithmetic.

The claims pinned here:

- **The ensemble agrees with the reference at every partition**, `nblocks` in
  {1, 2, 3, n_cases+2} (the last forces empty blocks), on the serial path. The
  fidelity is bit-identical wherever the reference and the block code apply the
  same operations (no phase cycle, at most one offset channel) and within
  `1e-12 * sum|f_i|/n` otherwise. Gradients and Hessians are within
  `1e-12 * sum_i|term_i|/n`, ELEMENTWISE, with no `max(1, .)` floor: the block
  partition changes the summation order and nothing else.
- **The configurations are built to kill the mutations that survive a weak
  fixture**: three drifts, so the drift-sort permutation is not its own inverse;
  two distortion chains with non-symmetric, non-commuting, waveform-dependent
  Jacobians (checked against finite differences here); two offset channels of
  unequal size; a phase cycle with two distinct non-unit power levels at the
  Hessian level; a budget-permuted catalog; the trapezium integrator.
- **The block body reads the live values and the frozen operators.** After
  `optimcon()` the live `offsets`, `pwr_levels`, `rho_init`, `rho_targ`, `phase_cycle`
  and `fidelity` are each rebound to a new object the grumble accepts, and the answer
  is the reference computed with the new value, which the stale value misses by far
  more than the bound; a spy on the engine sees the live values beside the snapshot's
  `operators` and `off_ops`. Until such a rebind the shallow snapshot shares every one
  of these objects with the live control, so no other test here can tell the halves
  apart.
- **Per-case trajectories come back in catalog order**, `'average'` works on
  Liouville arrays, on Hilbert lists (element-wise, length `nsteps+1`) and with
  trajectories off (`None`), and the fidelities handed to `ctrl_trajan` are in
  catalog order.
- **The drift slice travels in the item and nowhere else**: a spy on `parfor` sees
  `items == [(b, drift_slices[b])]` by identity, and no drift generator is
  reachable from the broadcast.
- **The no-pool arm runs end to end**, and the parallel path agrees with the serial
  one on a real pool no wider than this process's CPU set, with real GRAPE (workers
  re-import from disk, so no stand-in can reach them). A drift that does not pickle
  fails on that pool with the pickling error, through the drain.
- **`_grumble` refuses what `ensemble.m`'s grumble refuses, in its order**: seven
  tail fields, the client-on-the-same-pool check (worker brand and width change,
  each with the other clause held true), the frozen fields, and the two Hessian
  clauses with their pass cases and a name impostor.
- **Nothing the caller owns is written through**, across two consecutive calls, by
  SHA-256 of the pickled structure, and that check is shown to have teeth.

Tests that monkeypatch GRAPE, `poolsize` or `ctrl_trajan` force `SPINTROPY_SERIAL=1`,
because a pool worker cannot see a parent-side patch (`tests/conftest.py`).
"""

from __future__ import annotations

import hashlib
import inspect
import pickle
import time

import numpy as np
import pytest
import scipy.sparse as sps
from conftest import needs_a_pool

import spintropy
from spintropy import ensemble, no_dist, optimcon, pauli
from spintropy.kernel.optimcon import ensemble as ensemble_module
from spintropy.kernel.optimcon import grape_hilb as grape_hilb_module
from spintropy.kernel.optimcon import grape_liouv as grape_liouv_module
from spintropy.kernel.optimcon.output_levels import DistortionOutputs, GrapeOutputs

# Relative tolerance on a sum, scaled by the sum of the magnitudes of its terms
REL = 1e-12

# A two-line phase cycle for two controls: ncontrols/2 + 2 columns per line
PHASE_CYCLE = np.array([[0.3, 1.1, 2.5], [-0.7, 0.4, 1.9]])


# ---------------------------------------------------------------------------
# Test-local distortion stages (serial path only: a worker cannot import them)
# ---------------------------------------------------------------------------


def _lag_dist(w, n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM):
    """`w + a*(w delayed one step)`: a non-symmetric bidiagonal Jacobian in F-order vectorisation."""

    a = 0.3
    ncont, npts = w.shape
    lagged = np.zeros_like(w)
    lagged[:, 1:] = w[:, :-1]
    J = None
    if n_outputs > 1:
        rows = [c + ncont * t for t in range(1, npts) for c in range(ncont)]
        cols = [c + ncont * (t - 1) for t in range(1, npts) for c in range(ncont)]
        J = sps.eye(w.size, format='csc') + a * sps.csc_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(w.size, w.size)
        )
    return w + a * lagged, J


def _cubic_dist(w, n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM):
    """`w + b*w**3`: a diagonal Jacobian that depends on the waveform it is handed."""

    b = 0.05
    J = None
    if n_outputs > 1:
        J = sps.diags(1.0 + 3.0 * b * w.ravel(order='F') ** 2, format='csc')
    return w + b * w**3, J


def _mix_dist(w, n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM):
    """Channel 0 picks up `m` times channel 1: an upper-triangular Jacobian across channels."""

    m = 0.4
    out = w.copy()
    out[0, :] = w[0, :] + m * w[1, :]
    J = None
    if n_outputs > 1:
        ncont, npts = w.shape
        rows = [ncont * t for t in range(npts)]
        cols = [1 + ncont * t for t in range(npts)]
        J = sps.eye(w.size, format='csc') + m * sps.csc_matrix((np.ones(npts), (rows, cols)), shape=(w.size, w.size))
    return out, J


def _gain_dist(w, n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM):
    """A flat gain: any chain holding it is not all `no_dist`."""

    J = 0.75 * sps.eye(w.size, format='csc') if n_outputs > 1 else None
    return 0.75 * w, J


def _impostor(w, n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM):
    """An identity distortion that is NOT `no_dist`, wearing its name."""

    J = sps.eye(w.size, format='csc') if n_outputs > 1 else None
    return w, J


_impostor.__name__ = 'no_dist'
_impostor.__qualname__ = 'no_dist'


# ---------------------------------------------------------------------------
# Problems, built through the real optimcon()
# ---------------------------------------------------------------------------


def _quiet(formalism):
    """Smallest quiet Spinach object optimcon() accepts."""

    return {
        'sys': {'output': 'hush', 'enable': [], 'disable': [], 'scratch': 'tmp'},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': formalism},
        'comp': {'isotopes': ['E']},
    }


def _herm4(seed):
    """A fixed 4 x 4 Hermitian matrix."""

    rng = np.random.default_rng(seed)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    return (A + A.conj().T) / 2


def _common_control():
    """The optimcon() inputs every configuration shares."""

    return {
        'isotopes': ['E'],
        'channels': np.array([1, 1]),
        'method': 'lbfgs',
        'max_iter': 0,
        'penalties': ['none'],
        'p_weights': 0,
        'l_bound': -100,
        'u_bound': 100,
        'plotting': [],
    }


def _hilb_control(n_drifts=3, n_pairs=2, pwr_levels=(0.75, 1.5), **extra):
    """One spin-1/2 in Hilbert space: state pairs x drifts x power levels."""

    S = pauli(2)
    X, Y, Z = S['x'].toarray(), S['y'].toarray(), S['z'].toarray()
    control = _common_control()
    control.update(
        operators=[sps.csc_matrix(X), sps.csc_matrix(Y)],
        rho_init=[X, Y][:n_pairs],
        rho_targ=[Z, X][:n_pairs],
        pwr_levels=np.array(pwr_levels),
        pulse_dt=np.array([0.02, 0.03, 0.04]),
        drifts=[[sps.csc_matrix((0.5 + k) * Z + 0.2 * k * X)] for k in range(n_drifts)],
    )
    control.update(extra)
    return control


def _liouv_control(n_drifts=3, n_pairs=2, pwr_levels=(0.75, 1.5), n_slices=1, **extra):
    """A four-dimensional state-vector problem: state pairs x drifts x power levels."""

    control = _common_control()
    control.update(
        operators=[_herm4(1), _herm4(2)],
        rho_init=[np.array([1.0, 0.2, -0.3, 0.1]), np.array([0.1, 1.0, 0.4, -0.2])][:n_pairs],
        rho_targ=[np.array([0.3, 1.0, 0.2, -0.1]), np.array([1.0, -0.2, 0.1, 0.5])][:n_pairs],
        pwr_levels=np.array(pwr_levels),
        pulse_dt=np.array([0.05, 0.07, 0.06]),
        drifts=[
            [sps.csc_matrix((1.0 + 0.5 * k + 0.25 * s) * _herm4(10 + k)) for s in range(n_slices)]
            for k in range(n_drifts)
        ],
    )
    control.update(extra)
    return control


# id -> (formalism, control factory, levels, fidelity bit-identical to the reference)
CONFIGS = {
    # 2 x 3 x 2, a non-involutive drift order, Hilbert-space lists
    'hilb': ('zeeman-hilb', lambda: _hilb_control(), (2, 3), True),
    # A phase cycle, two distinct non-unit power levels, the Hessian
    'phased': (
        'sphten-liouv',
        lambda: _liouv_control(method='newton', phase_cycle=PHASE_CYCLE.copy()),
        (2, 3, 4),
        False,
    ),
    # Two offset channels of unequal size over time-dependent drifts
    'offsets': (
        'zeeman-liouv',
        lambda: _liouv_control(
            n_slices=3, offsets=[np.array([-1.0, 0.0, 1.0]), np.array([0.5, -0.5])], off_ops=[_herm4(21), _herm4(22)]
        ),
        (2, 3),
        False,
    ),
    # Two chains of non-symmetric, non-commuting Jacobians
    'distorted': (
        'zeeman-liouv',
        lambda: _liouv_control(distortion=[[_lag_dist, _cubic_dist], [_mix_dist, _cubic_dist]]),
        (2, 3),
        True,
    ),
    # A budget-permuted catalog, so the sort meets ties in shuffled order
    'budget': ('zeeman-liouv', lambda: _liouv_control(pwr_levels=(0.5, 1.0, 1.25), budget=0.7), (2, 3), True),
    # The Hilbert-space Hessian
    'hilb_newton': ('zeeman-hilb', lambda: _hilb_control(method='newton'), (4,), True),
    # The trapezium integrator, one more waveform column
    'trapezium': ('zeeman-liouv', lambda: _liouv_control(integrator='trapezium'), (2, 3), True),
    # A single case, so every partition wider than one has empty blocks
    'single': ('zeeman-hilb', lambda: _hilb_control(n_drifts=1, n_pairs=1, pwr_levels=(1.25,)), (2, 3), True),
}


def _serial(monkeypatch):
    """Keep every block in this process, where the patches below are visible."""

    monkeypatch.setenv('SPINTROPY_SERIAL', '1')


def _pin_width(monkeypatch, width):
    """Pin the pool width optimcon() partitions for and ensemble() checks; parfor() keeps its own."""

    monkeypatch.setattr(spintropy, 'poolsize', lambda: width, raising=False)


def _build(name, monkeypatch, width, **live):
    """Config `name` through the real optimcon() at pool width `width`, then live-control edits."""

    formalism, factory, _, _ = CONFIGS[name]
    _pin_width(monkeypatch, width)
    spin_system = optimcon(_quiet(formalism), factory())
    spin_system['control'].update(live)
    return spin_system


def _n_cases(name):
    """Catalog length of config `name`."""

    formalism, factory, _, _ = CONFIGS[name]
    return optimcon(_quiet(formalism), factory())['control']['catalog'].shape[0]


def _width(name, nblocks):
    """Resolve the `'n+2'` partition to a width."""

    return _n_cases(name) + 2 if nblocks == 'n+2' else nblocks


def _waveform(spin_system):
    """A fixed real waveform of the shape the integrator needs."""

    control = spin_system['control']
    ncols = control['pulse_nsteps'] + (control['integrator'] == 'trapezium')
    return (np.arange(1.0, control['ncontrols'] * ncols + 1.0).reshape(control['ncontrols'], ncols) - 3.3) / 2.0


# ---------------------------------------------------------------------------
# The independent reference: the per-case algorithm
# ---------------------------------------------------------------------------


def _reference_case(n, spin_system, drifts, waveform, n_outputs):
    """The per-case ensemble algorithm, one case at a time, operands passed explicitly.

    `drifts` is the list the test handed optimcon(), never anything optimcon()
    published, so the reference does not read the structure under test.
    """

    # The engines, off their defining modules
    grape_liouv = grape_liouv_module.grape_liouv
    grape_hilb = grape_hilb_module.grape_hilb

    # The live control: everything but the published handles
    live = spin_system['control']
    control = {
        key: value
        for key, value in live.items()
        if key not in ('invariants', 'drift_slices', 'worker_cases', 'pool_id')
    }
    control['return_traj'] = bool(control.get('return_traj', False))
    catalog = control['catalog']
    ncont, nsteps = waveform.shape
    off_ens_sizes = [int(np.size(off)) for off in control['offsets']]

    # The per-case graft: the frozen names over the live control
    ss = dict(live['invariants'])
    frozen = ss['control']
    ss['control'] = {**control, **{name: frozen[name] for name in control['frozen_fields'] if name in frozen}}

    # Ensemble indices, zero-based
    n_rho, n_sys, n_pwr, n_off, n_phi, n_dis = (int(value) - 1 for value in catalog[n])
    rho_init = control['rho_init'][n_rho]
    rho_targ = control['rho_targ'][n_rho]
    local_waveform = waveform.copy()

    # Phase cycle, one complex channel pair at a time
    phase_cycle = control['phase_cycle']
    if phase_cycle.size > 0:
        rho_init = np.exp(1j * phase_cycle[n_phi, 0]) * rho_init
        rho_targ = np.exp(1j * phase_cycle[n_phi, -1]) * rho_targ
        for k in range(ncont // 2):
            cplx_wave = local_waveform[2 * k, :] + 1j * local_waveform[2 * k + 1, :]
            cplx_wave = np.exp(1j * phase_cycle[n_phi, k + 1]) * cplx_wave
            local_waveform[2 * k, :] = np.real(cplx_wave)
            local_waveform[2 * k + 1, :] = np.imag(cplx_wave)

    # Offsets, last channel first through the cumulative sizes
    L = drifts[n_sys]
    if off_ens_sizes:
        cum_sizes = list(reversed(np.cumprod(off_ens_sizes).tolist()))
        cum_sizes = cum_sizes[1:] + [1]
        lin_idx = n_off + 1
        for k in range(len(off_ens_sizes)):
            vi = ((lin_idx - 1) % cum_sizes[k]) + 1
            vj = (lin_idx - vi) // cum_sizes[k] + 1
            oper_idx = len(off_ens_sizes) - 1 - k
            offset_term = 2 * np.pi * control['offsets'][oper_idx][vj - 1] * ss['control']['off_ops'][oper_idx]
            L = [Lk + offset_term for Lk in L]
            lin_idx = vi

    # Power level
    power_lvl = control['pwr_levels'][n_pwr]
    local_waveform = power_lvl * local_waveform

    # Distortion chain of this case
    distortion = control['distortion']
    dist_funcs = distortion[n_dis] if isinstance(distortion[0], list) else distortion

    # GRAPE at the requested level; this reference applies no distortion at level 4
    grape = grape_hilb if ss['bas']['formalism'] == 'zeeman-hilb' else grape_liouv
    gradient = hessian = None
    operands = (ss, L, ss['control']['operators'])
    if n_outputs == 2:
        for dist_function in dist_funcs:
            local_waveform, _ = dist_function(local_waveform)
        traj, fid, _, _ = grape(
            *operands, local_waveform, rho_init, rho_targ, control['fidelity'], n_outputs=GrapeOutputs.FIDELITY
        )
    elif n_outputs == 3:
        J = sps.eye(local_waveform.size, format='csc')
        for dist_function in dist_funcs:
            local_waveform, stage_jacobian = dist_function(local_waveform, n_outputs=DistortionOutputs.JACOBIAN)
            J = stage_jacobian @ J
        traj, fid, gradient, _ = grape(
            *operands, local_waveform, rho_init, rho_targ, control['fidelity'], n_outputs=GrapeOutputs.GRADIENT
        )
        n_rows, n_cols = gradient.shape
        gradient = (J.T @ gradient.ravel(order='F')).ravel().reshape(n_rows, n_cols, order='F')
    else:
        traj, fid, gradient, hessian = grape(
            *operands, local_waveform, rho_init, rho_targ, control['fidelity'], n_outputs=GrapeOutputs.HESSIAN
        )

    # Un-phase the gradient, one complex channel pair at a time
    if phase_cycle.size > 0 and n_outputs > 2:
        gradient = gradient.copy()
        for k in range(ncont // 2):
            cplx_grad = gradient[2 * k, :] + 1j * gradient[2 * k + 1, :]
            cplx_grad = np.exp(-1j * phase_cycle[n_phi, k + 1]) * cplx_grad
            gradient[2 * k, :] = np.real(cplx_grad)
            gradient[2 * k + 1, :] = np.imag(cplx_grad)

    # Un-phase the Hessian on both of its control indices
    if phase_cycle.size > 0 and n_outputs > 3:
        hessian = hessian.reshape(ncont, nsteps, ncont, nsteps, order='F').copy()
        for k in range(ncont // 2):
            phi = phase_cycle[n_phi, k + 1]
            cplx_hess = np.exp(-1j * phi) * (hessian[2 * k, :, :, :] + 1j * hessian[2 * k + 1, :, :, :])
            hessian[2 * k, :, :, :] = np.real(cplx_hess)
            hessian[2 * k + 1, :, :, :] = np.imag(cplx_hess)
            cplx_hess = np.exp(-1j * phi) * (hessian[:, :, 2 * k, :] + 1j * hessian[:, :, 2 * k + 1, :])
            hessian[:, :, 2 * k, :] = np.real(cplx_hess)
            hessian[:, :, 2 * k + 1, :] = np.imag(cplx_hess)
        hessian = hessian.reshape(ncont * nsteps, ncont * nsteps, order='F')

    # Power level on the derivatives, as flat F-order columns
    if n_outputs > 2:
        gradient = power_lvl * gradient.ravel(order='F')
    if n_outputs > 3:
        hessian = power_lvl * power_lvl * hessian.ravel(order='F')
    return traj, fid, gradient, hessian


_REFERENCES: dict = {}


def _reference(name, n_outputs, **live):
    """The per-case fold over config `name`, in catalog order, with the term-magnitude sums.

    Cached per (config, level, live edits): it does not depend on the partition. It
    calls the real engines, so it is never computed inside a test that patches them.
    """

    key = (name, int(n_outputs), repr(sorted(live.items())))
    if key not in _REFERENCES:
        _REFERENCES[key] = _compute_reference(name, n_outputs, **live)
    return _REFERENCES[key]


def _compute_reference(name, n_outputs, **live):
    """One uncached reference fold."""

    formalism, factory, _, _ = CONFIGS[name]
    drifts = factory()['drifts']
    spin_system = optimcon(_quiet(formalism), factory())
    spin_system['control'].update(live)
    waveform = _waveform(spin_system)
    n_cases = spin_system['control']['catalog'].shape[0]
    members = [_reference_case(n, spin_system, drifts, waveform, n_outputs) for n in range(n_cases)]

    # Fidelity, summed in catalog order
    fidelities = np.array([member[1] for member in members])
    out = {'members': members, 'fidelities': fidelities, 'waveform': waveform, 'n_cases': n_cases}
    out['fidelity'] = np.sum(fidelities) / n_cases
    out['fidelity_scale'] = np.sum(np.abs(fidelities)) / n_cases

    # Gradient and Hessian, each with its elementwise term-magnitude sum
    if n_outputs > 2:
        G = np.column_stack([member[2] for member in members])
        out['gradient'] = (np.sum(G, axis=1) / n_cases).reshape(waveform.shape, order='F')
        out['gradient_scale'] = (np.sum(np.abs(G), axis=1) / n_cases).reshape(waveform.shape, order='F')
    if n_outputs > 3:
        H = np.column_stack([member[3] for member in members])
        out['hessian'] = (np.sum(H, axis=1) / n_cases).reshape(waveform.size, waveform.size, order='F')
        out['hessian_scale'] = (np.sum(np.abs(H), axis=1) / n_cases).reshape(waveform.size, waveform.size, order='F')
    return out


def _assert_within(actual, expected, scale, what):
    """`|actual - expected| <= REL * scale`, elementwise, where `scale` is the sum of term magnitudes."""

    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape, what
    excess = np.abs(actual - expected) - REL * np.asarray(scale)
    assert np.all(excess <= 0.0), f'{what}: worst excess over the bound {np.max(excess):.3e}'


def _assert_matches_reference(result, reference, n_outputs, exact_fidelity):
    """One ensemble() 4-tuple against the reference fold."""

    _, fidelity, gradient, hessian = result
    if exact_fidelity:
        assert fidelity == reference['fidelity']
    else:
        _assert_within(fidelity, reference['fidelity'], reference['fidelity_scale'], 'fidelity')
    if n_outputs > 2:
        _assert_within(gradient, reference['gradient'], reference['gradient_scale'], 'gradient')
    else:
        assert gradient is None
    if n_outputs > 3:
        _assert_within(hessian, reference['hessian'], reference['hessian_scale'], 'hessian')
    else:
        assert hessian is None


def _mean_forward(members):
    """The reference trajectory mean and its elementwise term-magnitude sum, array or Hilbert list."""

    forwards = [member[0]['forward'] for member in members]
    n_cases = len(forwards)
    if isinstance(forwards[0], list):
        mean = [sum((1 / n_cases) * forward[k] for forward in forwards) for k in range(len(forwards[0]))]
        scale = [sum(np.abs(forward[k]) for forward in forwards) / n_cases for k in range(len(forwards[0]))]
        return mean, scale
    return sum((1 / n_cases) * forward for forward in forwards), sum(np.abs(forward) for forward in forwards) / n_cases


PARTITIONS = [1, 2, 3, 'n+2']


# ---------------------------------------------------------------------------
# The fixtures are strong enough to be worth testing against
# ---------------------------------------------------------------------------


class TestTheFixturesDiscriminate:
    """Guards on the configurations themselves, so a weakened fixture fails here rather than passing below."""

    @pytest.mark.parametrize('name', ['hilb', 'phased', 'offsets', 'distorted', 'budget', 'trapezium'])
    def test_the_drift_sort_is_not_an_involution(self, name):
        """`fidelities(order)=fid` and `fid(order)` differ only if `order` is not its own inverse."""

        formalism, factory, _, _ = CONFIGS[name]
        catalog = optimcon(_quiet(formalism), factory())['control']['catalog']
        order = np.array(sorted(range(catalog.shape[0]), key=lambda row: catalog[row, 1]))
        assert not np.array_equal(order[order], np.arange(catalog.shape[0]))

    @pytest.mark.parametrize('stage', [_lag_dist, _cubic_dist, _mix_dist])
    def test_each_stage_jacobian_is_its_finite_difference(self, stage):
        """The reference trusts the stage Jacobians, so they are checked against central differences."""

        w = (np.arange(1.0, 7.0).reshape(2, 3) - 3.3) * 1.5
        _, J = stage(w, n_outputs=DistortionOutputs.JACOBIAN)
        h = 1e-5
        numeric = np.zeros((w.size, w.size))
        for j in range(w.size):
            step = np.zeros(w.size)
            step[j] = h
            step = step.reshape(w.shape, order='F')
            numeric[:, j] = (stage(w + step)[0] - stage(w - step)[0]).ravel(order='F') / (2 * h)
        assert np.max(np.abs(J.toarray() - numeric)) < 1e-8

    @pytest.mark.parametrize('chain', [[_lag_dist, _cubic_dist], [_mix_dist, _cubic_dist]])
    def test_each_chain_jacobian_is_neither_symmetric_nor_order_free(self, chain):
        """`J` for `J.T`, and `J*stage` for `stage*J`, must both change the answer."""

        w = (np.arange(1.0, 7.0).reshape(2, 3) - 3.3) * 1.5
        stages = []
        x = w
        for stage in chain:
            x, stage_jacobian = stage(x, n_outputs=DistortionOutputs.JACOBIAN)
            stages.append(stage_jacobian.toarray())
        forward = stages[1] @ stages[0]
        assert not np.allclose(forward, forward.T)
        assert not np.allclose(forward, stages[0] @ stages[1])


# ---------------------------------------------------------------------------
# Identities against the reference, serial path
# ---------------------------------------------------------------------------


def _cases():
    """Every (config, level, partition) the identity tests run."""

    return [
        pytest.param(name, level, nblocks, id=f'{name}-L{level}-b{nblocks}')
        for name, (_, _, levels, _) in CONFIGS.items()
        for level in levels
        for nblocks in PARTITIONS
    ]


class TestTheEnsembleAgreesWithThePerCaseReference:
    """Every partition gives the reference's answer, to the summation-order bound."""

    @pytest.mark.parametrize('name, level, nblocks', _cases())
    def test_fidelity_gradient_and_hessian(self, monkeypatch, name, level, nblocks):
        _serial(monkeypatch)
        reference = _reference(name, level)
        spin_system = _build(name, monkeypatch, _width(name, nblocks))
        result = ensemble(reference['waveform'], spin_system, n_outputs=GrapeOutputs(level))
        _assert_matches_reference(result, reference, level, CONFIGS[name][3])

    @pytest.mark.parametrize('name', ['phased', 'offsets'])
    def test_the_fidelity_does_not_depend_on_the_partition(self, monkeypatch, name):
        """Per-case values are block-independent and the sum runs in catalog order: bit-identical."""

        _serial(monkeypatch)
        fidelities = []
        for nblocks in PARTITIONS:
            spin_system = _build(name, monkeypatch, _width(name, nblocks))
            fidelities.append(ensemble(_waveform(spin_system), spin_system, n_outputs=GrapeOutputs.GRADIENT)[1])
        assert all(fidelity == fidelities[0] for fidelity in fidelities)

    @pytest.mark.parametrize('level', [2, 3])
    def test_more_blocks_than_cases(self, monkeypatch, level):
        """One case over four blocks, three of them empty, through the whole stack.

        `round(linspace(0,1,5))` is `[0 0 1 1 1]` with ties away from zero, so the case sits in
        block 1 and blocks 0, 2 and 3 are empty.
        """

        _serial(monkeypatch)
        reference = _reference('single', level)
        spin_system = _build('single', monkeypatch, 4)
        assert [block.size for block in spin_system['control']['worker_cases']] == [0, 1, 0, 0]
        result = ensemble(reference['waveform'], spin_system, n_outputs=GrapeOutputs(level))
        _assert_matches_reference(result, reference, level, True)

    def test_without_a_pool_the_one_block_runs_end_to_end(self, monkeypatch):
        """Width 0, `drift_slices == [drifts]`, and the answer is the reference's."""

        _serial(monkeypatch)
        reference = _reference('offsets', GrapeOutputs.GRADIENT)
        spin_system = _build('offsets', monkeypatch, 0)
        assert spin_system['control']['pool_id'] == 0
        assert len(spin_system['control']['drift_slices']) == 1
        assert all(slot is not None for slot in spin_system['control']['drift_slices'][0])
        result = ensemble(reference['waveform'], spin_system, n_outputs=GrapeOutputs.GRADIENT)
        _assert_matches_reference(result, reference, 3, False)

    def test_a_level_below_fidelity_is_raised_to_it(self, monkeypatch):
        """`n_outputs=max(nargout,2)`, so a bare 1 is the fidelity level, not a refusal."""

        _serial(monkeypatch)
        spin_system = _build('hilb', monkeypatch, 2)
        low = ensemble(_waveform(spin_system), spin_system, n_outputs=1)
        fid = ensemble(_waveform(spin_system), spin_system, n_outputs=GrapeOutputs.FIDELITY)
        assert low[1] == fid[1]
        assert low[2] is None and low[3] is None


# ---------------------------------------------------------------------------
# The block body reads the live values and the frozen operators
# ---------------------------------------------------------------------------


def _pauli_states(*names):
    """Fresh complex 2 x 2 spin-1/2 states, the type optimcon() stores for `zeeman-hilb`."""

    S = pauli(2)
    return [S[name].toarray() for name in names]


# field -> (config, level, the live values rebound after optimcon()): each a NEW object of the
# type and shape optimcon() stored, so the catalog is unchanged and ensemble()'s grumble accepts it
LIVE_REBINDS = {
    'offsets': (
        'offsets',
        3,
        lambda: {'offsets': [np.array([-2.0, 0.5, 1.5]), np.array([0.25, -1.25])]},
    ),
    'pwr_levels': ('phased', 4, lambda: {'pwr_levels': np.array([0.6, 1.9])}),
    'rho_init': ('hilb', 3, lambda: {'rho_init': _pauli_states('z', 'x')}),
    'rho_targ': (
        'offsets',
        3,
        lambda: {'rho_targ': [np.array([0.5, -0.4, 1.0, 0.2]), np.array([-0.3, 0.8, 0.6, 1.0])]},
    ),
    'phase_cycle': ('phased', 3, lambda: {'phase_cycle': np.array([[1.2, -0.5, 0.8], [0.1, 2.2, -1.4]])}),
    'fidelity': ('hilb', 3, lambda: {'fidelity': 'square'}),
}


class TestTheBodyReadsTheLiveValuesAndTheFrozenOperators:
    """`ens_block.m` reads states, power levels, offsets, phase cycle and fidelity type from the LIVE `control`.

    The operators, the offset operators and the formalism come from the frozen
    `spin_system.control`. `optimcon()`'s snapshot is two levels shallow, so until the
    caller rebinds a live value both halves hold the same object and a body reading the
    wrong half still gives the right answer. Each test therefore rebinds live values
    after `optimcon()` to new objects `ensemble()`'s grumble accepts, and requires the
    answer the new values give. Swapping the halves is a silent numerical error, not an
    exception.
    """

    @pytest.mark.parametrize('field', list(LIVE_REBINDS))
    def test_a_value_rebound_after_optimcon_reaches_the_answer(self, monkeypatch, field):
        _serial(monkeypatch)
        name, level, rebind = LIVE_REBINDS[field]
        live = rebind()
        spin_system = _build(name, monkeypatch, 2, **live)
        waveform = _waveform(spin_system)
        frozen = spin_system['control']['invariants']['control']

        # The snapshot still holds the value optimcon() stored, and the grumble accepts the new one
        for key, value in live.items():
            assert frozen[key] is not value
            assert _digest(frozen[key]) != _digest(value)
        ensemble_module._grumble(spin_system, waveform, GrapeOutputs(level))
        assert [cases.size > 0 for cases in spin_system['control']['worker_cases']] == [True, True]

        # The stale value moves the fidelity far outside the bound, so reading it could not pass
        fresh = _reference(name, level, **live)
        stale = _reference(name, level)
        assert abs(fresh['fidelity'] - stale['fidelity']) > 1e6 * REL * fresh['fidelity_scale']

        # The ensemble gives the answer of the live value
        result = ensemble(waveform, spin_system, n_outputs=GrapeOutputs(level))
        _assert_matches_reference(result, fresh, level, False)

    def test_the_engine_is_handed_live_values_and_frozen_operators(self, monkeypatch):
        """Offset VALUES, states, power level and fidelity type are live; the operators and offset operators frozen."""

        _serial(monkeypatch)
        live = {
            'offsets': [np.array([-2.0, 0.5, 1.5]), np.array([0.25, -1.25])],
            'rho_init': [np.array([0.4, -1.0, 0.3, 0.9]), np.array([1.0, 0.1, -0.6, 0.2])],
            'rho_targ': [np.array([0.5, -0.4, 1.0, 0.2]), np.array([-0.3, 0.8, 0.6, 1.0])],
            'pwr_levels': np.array([0.6, 1.9]),
            'fidelity': 'imag',
        }
        spin_system = _build('offsets', monkeypatch, 2, **live)
        waveform = _waveform(spin_system)
        control = spin_system['control']
        frozen = control['invariants']['control']
        drifts_in = CONFIGS['offsets'][1]()['drifts']
        assert not {'operators', 'off_ops'} & set(control)
        ensemble_module._grumble(spin_system, waveform, GrapeOutputs.FIDELITY)

        # Record every operand the engine is handed, in call order
        calls = []

        def spy(ss, drifts, controls, local_waveform, rho_init, rho_targ, fidelity_type, n_outputs=2):
            calls.append((drifts, controls, local_waveform.copy(), rho_init, rho_targ, fidelity_type))
            return {'forward': None}, 0.0, None, None

        monkeypatch.setattr(grape_liouv_module, 'grape_liouv', spy)
        ensemble(waveform, spin_system, n_outputs=GrapeOutputs.FIDELITY)

        # Serial blocks in order, each block's cases in block order
        order = np.concatenate(control['worker_cases'])
        catalog = control['catalog']
        assert len(calls) == order.size == 72
        for n, (L, controls, handed, rho_init, rho_targ, fidelity_type) in zip(order, calls):
            n_rho, n_sys, n_pwr, n_off = (int(value) - 1 for value in catalog[n, :4])

            # Frozen: the control operators, by identity
            assert controls is frozen['operators']

            # Live: the fidelity type, the states by identity, and the power level
            assert fidelity_type == 'imag' != frozen['fidelity']
            assert rho_init is live['rho_init'][n_rho] and rho_init is not frozen['rho_init'][n_rho]
            assert rho_targ is live['rho_targ'][n_rho] and rho_targ is not frozen['rho_targ'][n_rho]
            assert np.array_equal(handed, live['pwr_levels'][n_pwr] * waveform)
            assert not np.array_equal(handed, frozen['pwr_levels'][n_pwr] * waveform)

            # Live offset values on frozen offset operators, the first channel (size 3) fastest
            first, second = n_off % 3, n_off // 3
            live_terms = [
                2 * np.pi * live['offsets'][0][first] * frozen['off_ops'][0],
                2 * np.pi * live['offsets'][1][second] * frozen['off_ops'][1],
            ]
            stale_terms = [
                2 * np.pi * frozen['offsets'][0][first] * frozen['off_ops'][0],
                2 * np.pi * frozen['offsets'][1][second] * frozen['off_ops'][1],
            ]
            assert np.max(np.abs(sum(live_terms) - sum(stale_terms))) > 1.0
            assert len(L) == len(drifts_in[n_sys])
            for got, base in zip(L, drifts_in[n_sys]):
                base = base.toarray()
                scale = np.abs(base) + np.abs(live_terms[0]) + np.abs(live_terms[1])
                _assert_within(np.asarray(got), base + sum(live_terms), scale, 'offset drift')


# ---------------------------------------------------------------------------
# Trajectories and the plotting hand-off
# ---------------------------------------------------------------------------


class TestTheTrajectories:
    """The ensemble with trajectories switched on."""

    @pytest.mark.parametrize('name', ['hilb', 'budget'])
    @pytest.mark.parametrize('nblocks', [2, 3, 'n+2'])
    def test_per_case_trajectories_come_back_in_catalog_order(self, monkeypatch, name, nblocks):
        """`traj_data(order)=results.traj`: the inverse permutation would put case p[k] where k belongs."""

        _serial(monkeypatch)
        reference = _reference(name, GrapeOutputs.FIDELITY, return_traj=True)
        spin_system = _build(name, monkeypatch, _width(name, nblocks), return_traj=True)
        traj_data, _, _, _ = ensemble(reference['waveform'], spin_system)
        assert len(traj_data) == reference['n_cases']
        for member, (expected, _, _, _) in zip(traj_data, reference['members']):
            got, want = member['forward'], expected['forward']
            assert want is not None
            if isinstance(want, list):
                assert len(got) == len(want)
                assert all(np.array_equal(a, b) for a, b in zip(got, want))
            else:
                assert np.array_equal(got, want)

    @pytest.mark.parametrize('name', ['hilb', 'budget'])
    @pytest.mark.parametrize('nblocks', [1, 2, 'n+2'])
    def test_the_average_trajectory(self, monkeypatch, name, nblocks):
        """Width 2 has a block of several cases AND two non-empty blocks; `n+2` adds empty ones."""

        _serial(monkeypatch)
        reference = _reference(name, GrapeOutputs.FIDELITY, return_traj=True)
        spin_system = _build(name, monkeypatch, _width(name, nblocks), return_traj=True, traj_opts=['average'])
        sizes = [block.size for block in spin_system['control']['worker_cases']]
        if nblocks == 2:
            assert min(sizes) >= 2
        traj_data, _, _, _ = ensemble(reference['waveform'], spin_system)
        assert len(traj_data) == 1
        mean, scale = _mean_forward(reference['members'])
        forward = traj_data[0]['forward']
        if isinstance(mean, list):
            # A Hilbert trajectory is a list: `+` would concatenate it
            assert isinstance(forward, list)
            assert len(forward) == spin_system['control']['pulse_nsteps'] + 1 == len(mean)
            for k in range(len(mean)):
                _assert_within(forward[k], mean[k], scale[k], f'forward[{k}]')
        else:
            _assert_within(forward, mean, scale, 'forward')

    @pytest.mark.parametrize('name', ['hilb', 'budget'])
    def test_the_average_of_no_trajectories_is_none(self, monkeypatch, name):
        """MATLAB `[]+[]` is `[]`: with trajectories off the average is None, not a TypeError."""

        _serial(monkeypatch)
        spin_system = _build(name, monkeypatch, 3, traj_opts=['average'])
        traj_data, _, _, _ = ensemble(_waveform(spin_system), spin_system)
        assert traj_data == [{'forward': None}]

    def test_the_plotter_receives_catalog_order_fidelities(self, monkeypatch):
        """The only guard on `fidelities(order)`, since the scalar mean is order-blind."""

        from spintropy.kernel.optimcon import ctrl_trajan as ctrl_trajan_module

        _serial(monkeypatch)
        seen = []

        def spy(spin_system, waveform, traj_data, fidelities):
            seen.append((np.array(fidelities, copy=True), len(traj_data)))

        monkeypatch.setattr(ctrl_trajan_module, 'ctrl_trajan', spy)
        reference = _reference('hilb', GrapeOutputs.FIDELITY, plotting=['xy_controls'])
        spin_system = _build('hilb', monkeypatch, 3, plotting=['xy_controls'])
        ensemble(reference['waveform'], spin_system)
        assert len(seen) == 1
        assert np.array_equal(seen[0][0], reference['fidelities'])
        assert seen[0][1] == reference['n_cases']


# ---------------------------------------------------------------------------
# The call site: items, broadcast, adapter
# ---------------------------------------------------------------------------


def _reachable_ids(obj, seen=None):
    """ids of every object reachable through dicts, lists and tuples."""

    if seen is None:
        seen = set()
    if id(obj) in seen:
        return seen
    seen.add(id(obj))
    if isinstance(obj, dict):
        for value in obj.values():
            _reachable_ids(value, seen)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _reachable_ids(value, seen)
    return seen


class TestTheDriftSliceTravelsInTheItem:
    """`(block, drift_slices[block])` is the item, and the broadcast holds no drift."""

    @pytest.mark.parametrize('nblocks', [1, 2, 5])
    def test_the_items_and_the_broadcast(self, monkeypatch, nblocks):
        _serial(monkeypatch)
        calls = []
        real_parfor = ensemble_module.parfor

        def spy(body, items, broadcast, **kwargs):
            items = list(items)
            calls.append((body, items, broadcast, kwargs))
            return real_parfor(body, items, broadcast, **kwargs)

        monkeypatch.setattr(ensemble_module, 'parfor', spy)
        spin_system = _build('hilb', monkeypatch, nblocks)
        ensemble(_waveform(spin_system), spin_system, n_outputs=GrapeOutputs.GRADIENT)
        assert len(calls) == 1
        body, items, broadcast, kwargs = calls[0]
        drift_slices = spin_system['control']['drift_slices']

        # One item per block, the block index and that block's slice by identity
        assert body is ensemble_module._ensemble_algorithm
        assert [item[0] for item in items] == list(range(nblocks))
        assert all(item[1] is drift_slices[b] for b, item in enumerate(items))

        # No site-specific serial= at the new call
        assert 'serial' not in kwargs

        # Nothing drift-shaped is reachable from the broadcast
        drift_ids = {id(drift_slice) for drift_slice in drift_slices}
        for drift_slice in drift_slices:
            for slot in drift_slice:
                if slot is not None:
                    drift_ids.add(id(slot))
                    drift_ids.update(id(generator) for generator in slot)
        assert not drift_ids & _reachable_ids(broadcast)
        assert not any('drift_slices' in part for part in broadcast if isinstance(part, dict))

    def test_the_adapter_hands_ens_block_its_arguments_in_matlab_order(self, monkeypatch):
        """`ens_block(invariants.Value,drift_slices.Value,control,spmdIndex,waveform,n_outputs)`, zero-based."""

        _serial(monkeypatch)
        from spintropy.kernel.optimcon import ens_block as ens_block_module

        seen = []
        real = ens_block_module.ens_block

        def spy(spin_system, drifts, control, block, waveform, n_outputs):
            seen.append((spin_system, drifts, control, block, waveform, n_outputs))
            return real(spin_system, drifts, control, block, waveform, n_outputs)

        monkeypatch.setattr(ens_block_module, 'ens_block', spy)
        spin_system = _build('hilb', monkeypatch, 3)
        waveform = _waveform(spin_system)
        ensemble(waveform, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        assert [call[3] for call in seen] == [0, 1, 2]
        for block, (frozen, drifts, control, _, handed, n_outputs) in enumerate(seen):
            assert frozen is spin_system['control']['invariants']
            assert drifts is spin_system['control']['drift_slices'][block]
            assert handed is waveform
            assert n_outputs == GrapeOutputs.GRADIENT
            assert not {'invariants', 'drift_slices', 'worker_cases', 'basis'} & set(control)
            assert control['return_traj'] is False


class TestTheParallelPath:
    """A real pool, real GRAPE, the serial answer to the summation-order bound."""

    @needs_a_pool
    @pytest.mark.parametrize(
        'name, level, nblocks', [('hilb', 3, 2), ('hilb', 3, 3), ('phased', 4, 2), ('phased', 3, 'n+2')]
    )
    def test_the_pool_gives_the_serial_answer(self, monkeypatch, name, level, nblocks):
        from spintropy.kernel.utilities import parallel as parallel_module

        width = _width(name, nblocks)
        monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)

        # Serial answer first, in this process
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        reference = _reference(name, level)
        serial = ensemble(reference['waveform'], _build(name, monkeypatch, width), n_outputs=GrapeOutputs(level))
        monkeypatch.delenv('SPINTROPY_SERIAL')

        # The same partition through the pool, which must really be taken
        drained = []
        real_drain = parallel_module._drain_guarded

        def counting_drain(*args, **kwargs):
            drained.append(True)
            return real_drain(*args, **kwargs)

        monkeypatch.setattr(parallel_module, '_drain_guarded', counting_drain)
        pooled = ensemble(reference['waveform'], _build(name, monkeypatch, width), n_outputs=GrapeOutputs(level))
        assert drained, 'parfor() took the serial path'

        # Both answers against the reference, and the pool against the serial path
        _assert_matches_reference(serial, reference, level, CONFIGS[name][3])
        _assert_within(pooled[1], serial[1], reference['fidelity_scale'], 'pooled fidelity')
        _assert_within(pooled[2], serial[2], reference['gradient_scale'], 'pooled gradient')
        if level > 3:
            _assert_within(pooled[3], serial[3], reference['hessian_scale'], 'pooled hessian')

    @needs_a_pool
    def test_an_unpicklable_drift_fails_promptly_on_the_pool(self, monkeypatch):
        """`parfor()` checks only the broadcast, so a drift in an item fails when the item is sent.

        `optimcon()`'s deepcopy keeps a function attribute as it is, and pickle refuses
        it. The failure must reach the caller as the pickling error, through the drain,
        rather than leave the client waiting on a result that was never computed.

        CPython 3.14 refuses a local object with `PicklingError` ("Can't pickle local
        object"); 3.10 to 3.12 raise `AttributeError` with the same words, and 3.13
        `AttributeError` ("Can't get local object"). The class expected is the one this
        interpreter's pickler gives the hook on its own, so what reaches the caller must
        be an error of that class, and the pattern is what rejects an unrelated
        `AttributeError`.
        """

        from spintropy.kernel.utilities import parallel as parallel_module

        monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
        _pin_width(monkeypatch, 2)
        control = _liouv_control()
        control['drifts'][0][0].hook = lambda: None
        spin_system = optimcon(_quiet('zeeman-liouv'), control)
        hooked = [
            [n for n, slot in enumerate(drift_slice) if slot is not None and hasattr(slot[0], 'hook')]
            for drift_slice in spin_system['control']['drift_slices']
        ]
        assert hooked == [[0], []]

        # What this interpreter's pickler raises for the hook on its own
        with pytest.raises(Exception, match="Can't (pickle|get) local object") as refused:
            pickle.dumps(control['drifts'][0][0].hook)

        # The pool must really be taken, and the item's pickling error must come back through the drain
        drained = []
        real_drain = parallel_module._drain_guarded

        def counting_drain(*args, **kwargs):
            drained.append(True)
            return real_drain(*args, **kwargs)

        monkeypatch.setattr(parallel_module, '_drain_guarded', counting_drain)
        started = time.monotonic()
        with pytest.raises(refused.type, match="Can't (pickle|get) local object"):
            ensemble(_waveform(spin_system), spin_system, n_outputs=GrapeOutputs.GRADIENT)
        assert drained, 'parfor() took the serial path'
        assert time.monotonic() - started < 60.0


# ---------------------------------------------------------------------------
# Nothing is written through
# ---------------------------------------------------------------------------


def _digest(obj):
    """SHA-256 of the pickled object."""

    return hashlib.sha256(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()


class TestNothingIsWrittenThrough:
    """MATLAB passes by value; two consecutive calls must leave every operand byte-identical."""

    @pytest.mark.parametrize('name, level', [('phased', 4), ('offsets', 3), ('hilb', 3)])
    def test_two_calls_leave_every_operand_unchanged(self, monkeypatch, name, level):
        _serial(monkeypatch)
        spin_system = _build(name, monkeypatch, 3, return_traj=True, traj_opts=['average'])
        waveform = _waveform(spin_system)
        control = spin_system['control']
        before = {
            'invariants': _digest(control['invariants']),
            'drift_slices': _digest(control['drift_slices']),
            'waveform': _digest(waveform),
            'everything': _digest(spin_system),
        }
        keys = list(control)
        snapshot_control = control['invariants']['control']
        first = ensemble(waveform, spin_system, n_outputs=GrapeOutputs(level))
        second = ensemble(waveform, spin_system, n_outputs=GrapeOutputs(level))
        after = {
            'invariants': _digest(control['invariants']),
            'drift_slices': _digest(control['drift_slices']),
            'waveform': _digest(waveform),
            'everything': _digest(spin_system),
        }
        assert after == before
        assert list(control) == keys
        assert control['invariants']['control'] is snapshot_control
        assert first[1] == second[1]
        assert np.array_equal(first[2], second[2])

    def test_the_digest_check_has_teeth(self, monkeypatch):
        """A GRAPE that writes into the structure it is handed reaches the caller's snapshot, and the digest sees it."""

        _serial(monkeypatch)
        real = grape_hilb_module.grape_hilb

        def leaky(spin_system, *args, **kwargs):
            spin_system['bas']['leaked'] = True
            return real(spin_system, *args, **kwargs)

        monkeypatch.setattr(grape_hilb_module, 'grape_hilb', leaky)
        spin_system = _build('hilb', monkeypatch, 2)
        before = _digest(spin_system['control']['invariants'])
        ensemble(_waveform(spin_system), spin_system)
        assert _digest(spin_system['control']['invariants']) != before
        assert spin_system['control']['invariants']['bas']['leaked'] is True


# ---------------------------------------------------------------------------
# The grumble
# ---------------------------------------------------------------------------

POOL_MESSAGE = (
    'ensemble() must run on the client, on the pool that was open when optimcon() ran; '
    're-run optimcon() after changing the pool.'
)


def _refused(message):
    """pytest.raises on a verbatim message."""

    import re

    return pytest.raises(ValueError, match='^' + re.escape(message) + '$')


class TestTheGrumble:
    """`ensemble.m`'s grumble, clause by clause and in its order."""

    def test_a_structure_without_control_is_refused(self):
        with _refused('control data missing from spin_system, run optimcon() first.'):
            ensemble_module._grumble({}, np.zeros((2, 3)), GrapeOutputs.FIDELITY)

    @pytest.mark.parametrize(
        'missing', ['catalog', 'ens_sizes', 'invariants', 'drift_slices', 'frozen_fields', 'worker_cases', 'pool_id']
    )
    def test_each_of_the_seven_tail_fields_is_required(self, monkeypatch, missing):
        spin_system = _build('hilb', monkeypatch, 2)
        del spin_system['control'][missing]
        with _refused('ensemble catalog missing from spin_system, run optimcon() first.'):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.FIDELITY)

    def test_a_clean_structure_passes_at_every_level(self, monkeypatch):
        spin_system = _build('phased', monkeypatch, 2)
        for level in (1, 2, 3, 4):
            ensemble_module._grumble(spin_system, _waveform(spin_system), level)

    def test_a_worker_is_refused_even_at_the_matching_width(self, monkeypatch):
        """`poolsize` is pinned to `pool_id`, so only the worker clause can fire."""

        spin_system = _build('hilb', monkeypatch, 2)
        assert spin_system['control']['pool_id'] == 2
        monkeypatch.setenv('SPINTROPY_WORKER', '1')
        with _refused(POOL_MESSAGE):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.FIDELITY)

    @pytest.mark.parametrize('later_width', [1, 3, 0])
    def test_a_different_pool_width_is_refused_on_the_client(self, monkeypatch, later_width):
        """The worker brand is off, so only the width clause can fire."""

        monkeypatch.delenv('SPINTROPY_WORKER', raising=False)
        spin_system = _build('hilb', monkeypatch, 2)
        _pin_width(monkeypatch, later_width)
        with _refused(POOL_MESSAGE):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.FIDELITY)

    def test_the_pool_check_comes_before_the_frozen_check(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2)
        spin_system['control']['operators'] = spin_system['control']['invariants']['control']['operators']
        with _refused('generators and operators are frozen after optimcon(), re-run optimcon() to change them.'):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.FIDELITY)
        _pin_width(monkeypatch, 3)
        with _refused(POOL_MESSAGE):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.FIDELITY)

    @pytest.mark.parametrize('name', ['operators', 'off_ops', 'drifts'])
    def test_putting_a_frozen_field_back_is_refused(self, monkeypatch, name):
        spin_system = _build('hilb', monkeypatch, 2)
        spin_system['control'][name] = []
        with _refused('generators and operators are frozen after optimcon(), re-run optimcon() to change them.'):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.FIDELITY)

    @pytest.mark.parametrize('chain', [[_gain_dist], [_impostor], [no_dist, _gain_dist]])
    def test_a_hessian_with_a_distortion_is_refused(self, monkeypatch, chain):
        """`isequal(f,@no_dist)` is identity: a function merely NAMED `no_dist` is refused."""

        spin_system = _build('phased', monkeypatch, 2)
        spin_system['control']['distortion'] = chain
        with _refused('Hessians are not available with waveform distortions.'):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.HESSIAN)

    def test_the_distortion_clause_is_silent_below_the_hessian(self, monkeypatch):
        spin_system = _build('phased', monkeypatch, 2)
        spin_system['control']['distortion'] = [_gain_dist]
        ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.GRADIENT)

    @pytest.mark.parametrize(
        'distortion, refused',
        [
            ([no_dist], False),
            ([[no_dist], [no_dist]], False),
            ([[no_dist], [_impostor]], True),
            ([[no_dist, no_dist]], False),
        ],
    )
    def test_a_hessian_passes_only_all_no_dist_chains_in_either_shape(self, monkeypatch, distortion, refused):
        """A 1-D list is one chain and a list of lists is rows; the flatten must see through both."""

        _pin_width(monkeypatch, 2)
        control = _liouv_control(distortion=distortion)
        spin_system = optimcon(_quiet('zeeman-liouv'), control)
        if refused:
            with _refused('Hessians are not available with waveform distortions.'):
                ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.HESSIAN)
        else:
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.HESSIAN)

    def test_a_hessian_with_the_trapezium_is_refused_before_the_column_count(self, monkeypatch):
        """The trapezium clause fires even on a waveform whose column count is also wrong."""

        spin_system = _build('trapezium', monkeypatch, 2)
        with _refused('Hessians are only available with the rectangle integrator.'):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.HESSIAN)
        wrong = _waveform(spin_system)[:, :-1]
        with _refused('Hessians are only available with the rectangle integrator.'):
            ensemble_module._grumble(spin_system, wrong, GrapeOutputs.HESSIAN)
        with _refused('the number of columns in waveform must be (number of time steps)+1.'):
            ensemble_module._grumble(spin_system, wrong, GrapeOutputs.GRADIENT)

    def test_the_distortion_clause_comes_before_the_integrator_clause(self, monkeypatch):
        spin_system = _build('trapezium', monkeypatch, 2)
        spin_system['control']['distortion'] = [_gain_dist]
        with _refused('Hessians are not available with waveform distortions.'):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.HESSIAN)

    def test_the_hessian_refusal_reaches_the_caller_before_grape(self, monkeypatch):
        """The grumble answers first, before grape_liouv's own message can."""

        _serial(monkeypatch)
        spin_system = _build('trapezium', monkeypatch, 2)
        with _refused('Hessians are only available with the rectangle integrator.'):
            ensemble(_waveform(spin_system), spin_system, n_outputs=GrapeOutputs.HESSIAN)

    def test_a_complex_waveform_is_refused(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2)
        with _refused('waveform must be an array of real numbers.'):
            ensemble_module._grumble(spin_system, _waveform(spin_system).astype(complex), GrapeOutputs.FIDELITY)

    def test_the_row_count_is_read_from_ncontrols(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2)
        assert 'operators' not in spin_system['control']
        with _refused('the number of rows in waveform must equal to the number of controls.'):
            ensemble_module._grumble(spin_system, np.zeros((3, 3)), GrapeOutputs.FIDELITY)

    @pytest.mark.parametrize(
        'name, delta, message',
        [
            ('hilb', 1, 'the number of columns in waveform must be equal to the number of time steps.'),
            ('trapezium', -1, 'the number of columns in waveform must be (number of time steps)+1.'),
        ],
    )
    def test_the_column_count_follows_the_integrator(self, monkeypatch, name, delta, message):
        spin_system = _build(name, monkeypatch, 2)
        waveform = _waveform(spin_system)
        with _refused(message):
            ensemble_module._grumble(spin_system, np.zeros((2, waveform.shape[1] + delta)), GrapeOutputs.GRADIENT)

    def test_an_unknown_integrator_is_refused(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2)
        spin_system['control']['integrator'] = 'no-such-integrator'
        with _refused('unknown time propagation algorithm.'):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.FIDELITY)

    def test_a_resized_timing_grid_is_refused(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2)
        spin_system['control']['pulse_dt'] = np.full(4, 1e-2)
        with _refused('the length of control.pulse_dt has changed, re-run optimcon().'):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.FIDELITY)

    @pytest.mark.parametrize(
        'edit',
        [
            lambda control: control.update(rho_targ=control['rho_targ'][:1]),
            lambda control: control.update(pwr_levels=np.array([0.75, 1.5, 2.0])),
            lambda control: control.update(ens_corrs=['rho_drift']),
        ],
        ids=['state_pairs', 'power_levels', 'correlation'],
    )
    def test_a_moved_ensemble_composition_is_refused(self, monkeypatch, edit):
        spin_system = _build('hilb', monkeypatch, 2)
        edit(spin_system['control'])
        with _refused('ensemble composition changed after optimcon(), re-run optimcon().'):
            ensemble_module._grumble(spin_system, _waveform(spin_system), GrapeOutputs.FIDELITY)

    def test_ensemble_builds_no_catalog_and_no_blocks_of_its_own(self):
        """One implementation of each: `ens_catalog` builds the catalog, `optimcon` cuts the blocks."""

        source = inspect.getsource(ensemble_module)
        for construct in ('np.kron(', 'default_rng(', 'argsort(', 'linspace('):
            assert construct not in source
