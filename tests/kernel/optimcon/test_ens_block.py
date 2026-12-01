"""One block of ensemble cases, as `ens_block.m` evaluates it on its worker.

Target: src/spintropy/kernel/optimcon/ens_block.py

`ens_block(spin_system, drifts, control, block, waveform, n_outputs)` takes the frozen
problem `optimcon()` published (without its drifts), the drift slice of its block,
the live control `ensemble()` strips, a ZERO-based block index into
`spin_system['control']['worker_cases']`, the waveform and the output level. It
returns the block's per-case trajectories (or one block sum under `'average'`), its
per-case fidelities in block order, and the SUM over the block of the gradients and
Hessians as flat F-order columns, or None below their level.

The claims pinned here:

- **The grumble refuses each of the nine `.m` clauses with its message**, the house
  substitution of `list` for `cell array` and the zero-based block message
  included, and an empty block passes.
- **The graft is `setdiff`, not a `frozen_fields` loop**: the live control
  wins on every shared name, and everything only the frozen copy holds -- the
  operators, `worker_cases`, `basis` -- comes back from it. Neither structure the
  caller owns is rebound or grows a key.
- **The cases come from the frozen `worker_cases` and the rows from the LIVE catalog**,
  and the drift comes from the `drifts` argument, not the snapshot.
- **The block physics is the per-case algorithm, summed over the block**:
  the same per-case reference `tests/kernel/optimcon/test_ensemble.py` uses, with the
  phase cycle and two non-unit power levels at the
  Hessian level, two unequal offset channels, and two chains of non-symmetric,
  non-commuting distortion Jacobians. The reference is repeated rather than imported
  because the test mirror runs under `--import-mode=importlib`, where one test module
  cannot import another.
- **The `'average'` collapse sums a Liouville array, a Hilbert list element-wise and a
  `None`**, and is skipped on an empty block.
- **The formalism dispatch** sends `zeeman-wavef` to `grape_liouv`, and an unknown
  formalism raises even on an empty block.
- **The freeze mask** is held back
  from GRAPE: below the gradient level, and when nothing is frozen, the engine
  sees an empty mask; otherwise it sees, per member, the PHYSICAL coordinates no
  free input can reach through the phase rotation and the distortion Jacobian,
  up to the summation-error bound, which is pinned from both sides, in its
  count of non-zeros and in its denominator. The input mask is applied column-major to
  the block's gradient and Hessian after the whole pullback, and the caller's
  live mask is left in place.

Every test runs in this process with `SPINTROPY_SERIAL=1`, so a spy on a GRAPE engine
is the function the block calls and the engines' own inner loops open no pool.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy
from spintropy import ens_block, no_dist, optimcon, pauli
from spintropy.kernel.optimcon import ens_block as ens_block_module
from spintropy.kernel.optimcon import grape_hilb as grape_hilb_module
from spintropy.kernel.optimcon import grape_liouv as grape_liouv_module
from spintropy.kernel.optimcon.output_levels import DistortionOutputs, GrapeOutputs

# Relative tolerance on a sum, scaled by the sum of the magnitudes of its terms
REL = 1e-12

# A two-line phase cycle for two controls: ncontrols/2 + 2 columns per line
PHASE_CYCLE = np.array([[0.3, 1.1, 2.5], [-0.7, 0.4, 1.9]])

MESSAGE_SPIN_SYSTEM = 'spin_system must be the frozen problem published by optimcon().'
MESSAGE_CONTROL = 'control must be the live control structure from ensemble().'
MESSAGE_BLOCK = 'block must be a non-negative integer less than the number of case blocks.'
MESSAGE_DRIFTS = (
    'drifts must hold, at every index used by the cases of this block, '
    'a list of generators of the same size as the control operators.'
)
MESSAGE_REAL = 'waveform must be an array of real numbers.'
MESSAGE_SHAPE = 'waveform must be a [ncontrols x nsteps] array, nsteps+1 columns for the trapezium integrator.'
MESSAGE_LEVEL = 'n_outputs must be 2, 3, or 4.'
MESSAGE_DISTORTION = 'Hessians are not available with waveform distortions.'
MESSAGE_INTEGRATOR = 'Hessians are only available with the rectangle integrator.'


@pytest.fixture(autouse=True)
def _in_this_process(monkeypatch):
    """Keep every engine call in this process, where the spies are visible."""

    monkeypatch.setenv('SPINTROPY_SERIAL', '1')


# ---------------------------------------------------------------------------
# Test-local distortion stages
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
# Problems, built through the real optimcon(), and the operands ensemble() hands a block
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


# id -> (formalism, control factory, fidelity bit-identical to the reference)
CONFIGS = {
    'hilb': ('zeeman-hilb', lambda: _hilb_control(), True),
    'phased': ('sphten-liouv', lambda: _liouv_control(method='newton', phase_cycle=PHASE_CYCLE.copy()), False),
    'offsets': (
        'zeeman-liouv',
        lambda: _liouv_control(
            n_slices=3, offsets=[np.array([-1.0, 0.0, 1.0]), np.array([0.5, -0.5])], off_ops=[_herm4(21), _herm4(22)]
        ),
        False,
    ),
    'distorted': (
        'zeeman-liouv',
        lambda: _liouv_control(distortion=[[_lag_dist, _cubic_dist], [_mix_dist, _cubic_dist]]),
        True,
    ),
    'trapezium': ('zeeman-liouv', lambda: _liouv_control(integrator='trapezium'), True),
    'hilb_newton': ('zeeman-hilb', lambda: _hilb_control(method='newton'), True),
}


def _build(name, monkeypatch, width, **live):
    """Config `name` through the real optimcon() at pool width `width`, then live-control edits."""

    formalism, factory, _ = CONFIGS[name]
    monkeypatch.setattr(spintropy, 'poolsize', lambda: width, raising=False)
    spin_system = optimcon(_quiet(formalism), factory())
    spin_system['control'].update(live)
    return spin_system


def _operands(spin_system, block):
    """What ensemble() hands block `block`: the snapshot, the block's slice, the stripped live control."""

    published = spin_system['control']
    control = {
        name: value
        for name, value in published.items()
        if name not in ('invariants', 'drift_slices', 'worker_cases', 'basis')
    }
    control['return_traj'] = bool(control.get('return_traj', False))
    return published['invariants'], published['drift_slices'][block], control


def _waveform(control):
    """A fixed real waveform of the shape the integrator needs."""

    ncols = control['pulse_nsteps'] + (control['integrator'] == 'trapezium')
    return (np.arange(1.0, control['ncontrols'] * ncols + 1.0).reshape(control['ncontrols'], ncols) - 3.3) / 2.0


def _refused(message):
    """pytest.raises on a verbatim message."""

    return pytest.raises(ValueError, match='^' + re.escape(message) + '$')


# ---------------------------------------------------------------------------
# The independent reference: the per-case algorithm
# ---------------------------------------------------------------------------


def _reference_case(n, spin_system, drifts, waveform, n_outputs):
    """The per-case ensemble algorithm, one case at a time, operands passed explicitly."""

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


def _assert_within(actual, expected, scale, what):
    """`|actual - expected| <= REL * scale`, elementwise, where `scale` is the sum of term magnitudes."""

    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape, what
    excess = np.abs(actual - expected) - REL * np.asarray(scale)
    assert np.all(excess <= 0.0), f'{what}: worst excess over the bound {np.max(excess):.3e}'


# ---------------------------------------------------------------------------
# Stand-in engines, for the structural tests
# ---------------------------------------------------------------------------


def _mask_copy(freeze):
    """The mask an engine saw, copied, because the grafted control is rebound per member."""

    return None if freeze is None else np.array(freeze, dtype=bool)


def _install_spy(monkeypatch, calls, forward=None):
    """Replace both engines with a recorder that returns well-shaped, operand-dependent outputs."""

    def spy(
        spin_system, drifts, controls, waveform, rho_init, rho_targ, fidelity_type, n_outputs=GrapeOutputs.FIDELITY
    ):
        calls.append(
            {
                'spin_system': spin_system,
                'control': spin_system['control'],
                'freeze': _mask_copy(spin_system['control'].get('freeze')),
                'drifts': drifts,
                'controls': controls,
                'waveform': waveform.copy(),
                'rho_init': rho_init,
                'rho_targ': rho_targ,
                'n_outputs': n_outputs,
            }
        )
        signature = float(np.sum(waveform)) + float(np.real(np.sum(rho_init)))
        traj = {'forward': forward}
        gradient = hessian = None
        if n_outputs > 2:
            gradient = signature * (1.0 + np.arange(waveform.size, dtype=float).reshape(waveform.shape, order='F'))
        if n_outputs > 3:
            hessian = np.outer(gradient.ravel(order='F'), np.ones(waveform.size))
        return traj, signature, gradient, hessian

    monkeypatch.setattr(grape_liouv_module, 'grape_liouv', spy)
    monkeypatch.setattr(grape_hilb_module, 'grape_hilb', spy)


# ---------------------------------------------------------------------------
# The grumble
# ---------------------------------------------------------------------------


class TestTheGrumble:
    """The nine clauses of `ens_block.m`'s grumble, each with its message, and their order."""

    @staticmethod
    def _call(published, block=0, **replace):
        invariants, drifts, control = _operands(published, block)
        arguments = {
            'spin_system': invariants,
            'drifts': drifts,
            'control': control,
            'block': block,
            'waveform': _waveform(control),
            'n_outputs': GrapeOutputs.GRADIENT,
        }
        arguments.update(replace)
        return ens_block(**arguments)

    def test_a_clean_block_passes(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2)
        self._call(spin_system, block=1)

    def test_a_structure_without_control_is_refused(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2)
        with _refused(MESSAGE_SPIN_SYSTEM):
            self._call(spin_system, spin_system={'sys': {}, 'bas': {'formalism': 'zeeman-hilb'}})

    def test_a_structure_without_worker_cases_is_refused(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2)
        invariants = dict(spin_system['control']['invariants'])
        invariants['control'] = {k: v for k, v in invariants['control'].items() if k != 'worker_cases'}
        with _refused(MESSAGE_SPIN_SYSTEM):
            self._call(spin_system, spin_system=invariants)

    @pytest.mark.parametrize('control', [None, ['catalog'], 'catalog'])
    def test_a_control_that_is_not_a_dict_is_refused(self, monkeypatch, control):
        spin_system = _build('hilb', monkeypatch, 2)
        with _refused(MESSAGE_CONTROL):
            self._call(spin_system, control=control)

    def test_a_control_without_a_catalog_is_refused(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2)
        _, _, control = _operands(spin_system, 0)
        del control['catalog']
        with _refused(MESSAGE_CONTROL):
            self._call(spin_system, control=control)

    @pytest.mark.parametrize('block', [-1, 2, 1.5, 0.0, True, False, '0', None])
    def test_a_block_that_is_not_a_valid_zero_based_index_is_refused(self, monkeypatch, block):
        """Zero-based, an integer type, and never a bool."""

        spin_system = _build('hilb', monkeypatch, 2)
        invariants, drifts, control = _operands(spin_system, 0)
        with _refused(MESSAGE_BLOCK):
            ens_block(invariants, drifts, control, block, _waveform(control), GrapeOutputs.GRADIENT)

    @pytest.mark.parametrize('block', [np.int64(1), np.int32(0), 1])
    def test_numpy_integer_blocks_pass(self, monkeypatch, block):
        spin_system = _build('hilb', monkeypatch, 2)
        invariants, drifts, control = _operands(spin_system, int(block))
        ens_block(invariants, drifts, control, block, _waveform(control), GrapeOutputs.GRADIENT)

    def test_drifts_that_are_not_a_list_are_refused(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 1)
        with _refused(MESSAGE_DRIFTS):
            self._call(spin_system, drifts=tuple(spin_system['control']['drift_slices'][0]))

    def test_drifts_too_short_for_the_block_are_refused(self, monkeypatch):
        """The block needs drift 3 (one-based); a two-slot list must be refused, not indexed past its end."""

        spin_system = _build('hilb', monkeypatch, 1)
        with _refused(MESSAGE_DRIFTS):
            self._call(spin_system, drifts=spin_system['control']['drift_slices'][0][:2])

    @pytest.mark.parametrize('slot', [None, []])
    def test_an_empty_needed_slot_is_refused(self, monkeypatch, slot):
        spin_system = _build('hilb', monkeypatch, 2)
        drifts = list(spin_system['control']['drift_slices'][0])
        assert drifts[1] is not None
        drifts[1] = slot
        with _refused(MESSAGE_DRIFTS):
            self._call(spin_system, drifts=drifts)

    def test_a_needed_slot_of_the_wrong_size_is_refused(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2)
        drifts = list(spin_system['control']['drift_slices'][0])
        drifts[0] = [sps.csc_matrix((3, 3))]
        with _refused(MESSAGE_DRIFTS):
            self._call(spin_system, drifts=drifts)

    def test_an_unneeded_slot_may_be_none(self, monkeypatch):
        """At width 2 block 0 needs drifts 1 and 2; slot 3 is None in its slice and may stay so."""

        spin_system = _build('hilb', monkeypatch, 2)
        drifts = spin_system['control']['drift_slices'][0]
        assert drifts[2] is None
        self._call(spin_system, drifts=drifts)

    def test_the_needed_drifts_are_read_through_the_live_catalog(self, monkeypatch):
        """`needed=unique(control.catalog(worker_cases{block},2))`: the live catalog, not the frozen one."""

        spin_system = _build('hilb', monkeypatch, 2)
        invariants, drifts, control = _operands(spin_system, 0)
        assert drifts[2] is None
        live_catalog = control['catalog'].copy()
        live_catalog[:, 1] = 3
        control['catalog'] = live_catalog
        with _refused(MESSAGE_DRIFTS):
            ens_block(invariants, drifts, control, 0, _waveform(control), GrapeOutputs.GRADIENT)

    def test_a_complex_waveform_is_refused(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2)
        _, _, control = _operands(spin_system, 0)
        with _refused(MESSAGE_REAL):
            self._call(spin_system, waveform=_waveform(control).astype(complex))

    @pytest.mark.parametrize(
        'name, rows, cols',
        [('hilb', 0, 1), ('hilb', 0, -1), ('hilb', 1, 0), ('trapezium', 0, -1), ('trapezium', 0, 1)],
    )
    def test_a_waveform_of_the_wrong_shape_is_refused(self, monkeypatch, name, rows, cols):
        spin_system = _build(name, monkeypatch, 2)
        _, _, control = _operands(spin_system, 0)
        shape = _waveform(control).shape
        with _refused(MESSAGE_SHAPE):
            self._call(spin_system, waveform=np.zeros((shape[0] + rows, shape[1] + cols)))

    def test_the_trapezium_takes_one_more_column(self, monkeypatch):
        spin_system = _build('trapezium', monkeypatch, 2)
        _, _, control = _operands(spin_system, 0)
        assert _waveform(control).shape == (2, control['pulse_nsteps'] + 1)
        self._call(spin_system)

    @pytest.mark.parametrize('n_outputs', [0, 1, 5])
    def test_an_output_level_outside_two_to_four_is_refused(self, monkeypatch, n_outputs):
        spin_system = _build('hilb', monkeypatch, 2)
        with _refused(MESSAGE_LEVEL):
            self._call(spin_system, n_outputs=n_outputs)

    @pytest.mark.parametrize('n_outputs', [2.0, np.float64(3.0), np.int32(4)])
    def test_a_whole_number_output_level_of_any_numeric_type_passes(self, monkeypatch, n_outputs):
        """`isnumeric && isscalar && ismember(n_outputs,[2 3 4])` accepts a double 2, so `ens_block` accepts 2.0."""

        spin_system = _build('hilb_newton', monkeypatch, 2)
        invariants, drifts, control = _operands(spin_system, 0)
        ens_block_module._grumble(invariants, drifts, control, 0, _waveform(control), n_outputs)

    @pytest.mark.parametrize('n_outputs', [True, '3', None, 3.5, np.array([3])])
    def test_an_output_level_that_is_not_a_numeric_scalar_in_range_is_refused(self, monkeypatch, n_outputs):
        """MATLAB's `isnumeric(true)` is false; a string, an empty, a fraction and an array are refused too."""

        spin_system = _build('hilb', monkeypatch, 2)
        with _refused(MESSAGE_LEVEL):
            self._call(spin_system, n_outputs=n_outputs)

    @pytest.mark.parametrize(
        'distortion, refused',
        [
            ([_gain_dist], True),
            ([_impostor], True),
            ([[no_dist], [_gain_dist]], True),
            ([no_dist], False),
            ([[no_dist, no_dist]], False),
            ([[no_dist], [no_dist]], False),
        ],
    )
    def test_a_hessian_needs_every_distortion_to_be_no_dist(self, monkeypatch, distortion, refused):
        """`isequal(f,@no_dist)` over `distortion(:)`: identity with the one `no_dist`, in either list shape."""

        spin_system = _build('hilb_newton', monkeypatch, 2)
        _, _, control = _operands(spin_system, 0)
        control['distortion'] = distortion
        if refused:
            with _refused(MESSAGE_DISTORTION):
                self._call(spin_system, control=control, n_outputs=GrapeOutputs.HESSIAN)
        else:
            self._call(spin_system, control=control, n_outputs=GrapeOutputs.HESSIAN)

    def test_a_cell_matrix_of_distortions_is_read_row_by_row(self):
        """The two list shapes `optimcon()` stores, and a 2-D object array, all give rows of stages."""

        assert ens_block_module._chains([no_dist]) == [[no_dist]]
        assert ens_block_module._chains([[no_dist, _gain_dist], [_gain_dist, no_dist]]) == [
            [no_dist, _gain_dist],
            [_gain_dist, no_dist],
        ]
        cell_matrix = np.empty((2, 2), dtype=object)
        cell_matrix[0, 0], cell_matrix[0, 1], cell_matrix[1, 0], cell_matrix[1, 1] = (
            no_dist,
            _gain_dist,
            _lag_dist,
            no_dist,
        )
        assert ens_block_module._chains(cell_matrix) == [[no_dist, _gain_dist], [_lag_dist, no_dist]]

    def test_a_hessian_with_the_trapezium_is_refused(self, monkeypatch):
        spin_system = _build('trapezium', monkeypatch, 2)
        with _refused(MESSAGE_INTEGRATOR):
            self._call(spin_system, n_outputs=GrapeOutputs.HESSIAN)

    def test_an_empty_block_passes_with_a_slice_of_nothing(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 14)
        empty = [b for b, cases in enumerate(spin_system['control']['worker_cases']) if cases.size == 0]
        assert empty
        invariants, drifts, control = _operands(spin_system, empty[0])
        assert drifts == [None, None, None]
        ens_block(invariants, drifts, control, empty[0], _waveform(control), GrapeOutputs.HESSIAN)

    def test_the_clauses_fire_in_matlab_order(self, monkeypatch):
        """Each pair breaks two adjacent clauses; the earlier one must answer."""

        spin_system = _build('trapezium', monkeypatch, 2)
        invariants, drifts, control = _operands(spin_system, 0)
        waveform = _waveform(control)
        bad_drifts = [None, None, None]
        with _refused(MESSAGE_SPIN_SYSTEM):
            ens_block({'bas': invariants['bas']}, drifts, {'no': 'catalog'}, 0, waveform, GrapeOutputs.GRADIENT)
        with _refused(MESSAGE_CONTROL):
            ens_block(invariants, drifts, {'no': 'catalog'}, -1, waveform, 7)
        with _refused(MESSAGE_BLOCK):
            ens_block(invariants, bad_drifts, control, -1, waveform, GrapeOutputs.GRADIENT)
        with _refused(MESSAGE_DRIFTS):
            ens_block(invariants, bad_drifts, control, 0, waveform.astype(complex), GrapeOutputs.GRADIENT)
        with _refused(MESSAGE_REAL):
            ens_block(invariants, drifts, control, 0, waveform[:, :-1].astype(complex), GrapeOutputs.GRADIENT)
        with _refused(MESSAGE_SHAPE):
            ens_block(invariants, drifts, control, 0, waveform[:, :-1], 7)
        control['distortion'] = [_gain_dist]
        with _refused(MESSAGE_LEVEL):
            ens_block(invariants, drifts, control, 0, waveform, 5)
        with _refused(MESSAGE_DISTORTION):
            ens_block(invariants, drifts, control, 0, waveform, GrapeOutputs.HESSIAN)


# ---------------------------------------------------------------------------
# The graft and the operands the engine is handed
# ---------------------------------------------------------------------------


class TestTheGraft:
    """`spin_system.control=control` plus `setdiff(fieldnames(frozen),fieldnames(control))` from the frozen copy."""

    def test_the_live_control_wins_and_only_the_frozen_remainder_comes_back(self, monkeypatch):
        """Every live name is the live object, except `freeze`, which `spin_system.control.freeze=[]` rebinds."""

        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        spin_system = _build('offsets', monkeypatch, 2)
        invariants, drifts, control = _operands(spin_system, 0)
        control['pwr_levels'] = np.array([0.5, 2.5])
        frozen = invariants['control']
        ens_block(invariants, drifts, control, 0, _waveform(control), GrapeOutputs.GRADIENT)
        grafted = calls[0]['control']
        assert set(grafted) == set(control) | set(frozen)
        for name in set(control) - {'freeze'}:
            assert grafted[name] is control[name]
        assert np.size(grafted['freeze']) == 0 and grafted['freeze'] is not control['freeze']
        for name in set(frozen) - set(control):
            assert grafted[name] is frozen[name]
        assert {'worker_cases', 'basis', 'operators', 'off_ops'} <= set(frozen) - set(control)
        assert grafted['pwr_levels'] is not frozen['pwr_levels']

    def test_the_other_top_level_fields_are_the_snapshots_own(self, monkeypatch):
        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        spin_system = _build('hilb', monkeypatch, 1)
        invariants, drifts, control = _operands(spin_system, 0)
        ens_block(invariants, drifts, control, 0, _waveform(control), GrapeOutputs.FIDELITY)
        handed = calls[0]['spin_system']
        assert handed is not invariants
        assert set(handed) == set(invariants)
        for key in invariants:
            if key != 'control':
                assert handed[key] is invariants[key]

    def test_neither_structure_the_caller_owns_is_rebound_or_grows(self, monkeypatch):
        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        spin_system = _build('offsets', monkeypatch, 2)
        invariants, drifts, control = _operands(spin_system, 1)
        frozen = invariants['control']
        frozen_keys, live_keys = list(frozen), list(control)
        ens_block(invariants, drifts, control, 1, _waveform(control), GrapeOutputs.HESSIAN)
        assert invariants['control'] is frozen
        assert list(frozen) == frozen_keys
        assert list(control) == live_keys

    def test_the_operators_come_from_the_snapshot(self, monkeypatch):
        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        spin_system = _build('hilb', monkeypatch, 1)
        invariants, drifts, control = _operands(spin_system, 0)
        assert 'operators' not in control
        ens_block(invariants, drifts, control, 0, _waveform(control), GrapeOutputs.FIDELITY)
        assert all(call['controls'] is invariants['control']['operators'] for call in calls)

    def test_the_drift_comes_from_the_argument_not_the_snapshot(self, monkeypatch):
        """`L=drifts{n_sys}`: a slice holding other generators is what the engine sees."""

        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        spin_system = _build('hilb', monkeypatch, 1)
        invariants, drifts, control = _operands(spin_system, 0)
        replacement = [[sps.csc_matrix(np.full((2, 2), 7.0 + k))] for k in range(3)]
        ens_block(invariants, replacement, control, 0, _waveform(control), GrapeOutputs.FIDELITY)
        order = spin_system['control']['worker_cases'][0]
        for m, call in enumerate(calls):
            n_sys = control['catalog'][order[m], 1] - 1
            assert call['drifts'] is replacement[n_sys]

    def test_the_cases_are_the_frozen_blocks_and_the_rows_are_the_live_catalog(self, monkeypatch):
        """Reversed live rows move both the state pair and the drift the engine sees."""

        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        spin_system = _build('hilb', monkeypatch, 1)
        invariants, drifts, control = _operands(spin_system, 0)
        frozen_catalog = invariants['control']['catalog']
        control['catalog'] = frozen_catalog[::-1].copy()
        ens_block(invariants, drifts, control, 0, _waveform(control), GrapeOutputs.FIDELITY)
        order = invariants['control']['worker_cases'][0]
        assert len(calls) == order.size == 12
        moved = 0
        for m, call in enumerate(calls):
            live_row = control['catalog'][order[m]]
            assert call['rho_init'] is control['rho_init'][live_row[0] - 1]
            assert call['drifts'] is drifts[live_row[1] - 1]
            moved += int(not np.array_equal(live_row[:2], frozen_catalog[order[m]][:2]))
        assert moved > 0

    def test_the_waveform_and_the_slice_are_not_written_through(self, monkeypatch):
        """No `.copy()` in the `.m`: every later assignment must rebind, never write in place."""

        spin_system = _build('offsets', monkeypatch, 2)
        invariants, drifts, control = _operands(spin_system, 0)
        waveform = _waveform(control)
        waveform_before = waveform.copy()
        slots_before = [None if slot is None else [Lk.toarray() for Lk in slot] for slot in drifts]
        ids_before = [None if slot is None else [id(Lk) for Lk in slot] for slot in drifts]
        ens_block(invariants, drifts, control, 0, waveform, GrapeOutputs.GRADIENT)
        assert np.array_equal(waveform, waveform_before)
        for slot, was, was_ids in zip(drifts, slots_before, ids_before):
            if slot is None:
                assert was is None
                continue
            assert [id(Lk) for Lk in slot] == was_ids
            assert all(np.array_equal(Lk.toarray(), w) for Lk, w in zip(slot, was))

    def test_a_phased_waveform_is_not_written_through(self, monkeypatch):
        spin_system = _build('phased', monkeypatch, 2)
        invariants, drifts, control = _operands(spin_system, 0)
        waveform = _waveform(control)
        waveform_before = waveform.copy()
        ens_block(invariants, drifts, control, 0, waveform, GrapeOutputs.HESSIAN)
        assert np.array_equal(waveform, waveform_before)


class TestTheFormalismDispatch:
    """One `switch` before the loop: three state-vector formalisms to `grape_liouv`, one to `grape_hilb`."""

    @pytest.mark.parametrize(
        'formalism, engine',
        [('sphten-liouv', 'liouv'), ('zeeman-liouv', 'liouv'), ('zeeman-wavef', 'liouv'), ('zeeman-hilb', 'hilb')],
    )
    def test_each_formalism_reaches_its_engine(self, monkeypatch, formalism, engine):
        seen = []

        def tagged(tag):
            def spy(spin_system, drifts, controls, waveform, rho_init, rho_targ, fidelity_type, n_outputs=2):
                seen.append(tag)
                return {'forward': None}, 0.0, None, None

            return spy

        monkeypatch.setattr(grape_liouv_module, 'grape_liouv', tagged('liouv'))
        monkeypatch.setattr(grape_hilb_module, 'grape_hilb', tagged('hilb'))
        spin_system = _build('hilb', monkeypatch, 1)
        invariants, drifts, control = _operands(spin_system, 0)
        relabelled = dict(invariants)
        relabelled['bas'] = {**invariants['bas'], 'formalism': formalism}
        ens_block(relabelled, drifts, control, 0, _waveform(control), GrapeOutputs.FIDELITY)
        assert seen == [engine] * 12

    @pytest.mark.parametrize('empty', [False, True])
    def test_an_unknown_formalism_raises_even_on_an_empty_block(self, monkeypatch, empty):
        """The dispatch sits before the loop, so a block with no cases still bombs out."""

        spin_system = _build('hilb', monkeypatch, 14 if empty else 1)
        sizes = [cases.size for cases in spin_system['control']['worker_cases']]
        block = sizes.index(0) if empty else 0
        assert (sizes[block] == 0) is empty
        invariants, drifts, control = _operands(spin_system, block)
        relabelled = dict(invariants)
        relabelled['bas'] = {**invariants['bas'], 'formalism': 'no-such-formalism'}
        with _refused('unrecognised formalism specification.'):
            ens_block(relabelled, drifts, control, block, _waveform(control), GrapeOutputs.FIDELITY)


# ---------------------------------------------------------------------------
# Outputs and the block physics
# ---------------------------------------------------------------------------


class TestTheOutputs:
    """Shapes, types and the empty block."""

    @pytest.mark.parametrize('level', [2, 3, 4])
    def test_an_empty_block_returns_empty_outputs_and_zero_buffers(self, monkeypatch, level):
        spin_system = _build('hilb_newton', monkeypatch, 14, traj_opts=['average'], return_traj=True)
        block = next(b for b, cases in enumerate(spin_system['control']['worker_cases']) if cases.size == 0)
        invariants, drifts, control = _operands(spin_system, block)
        waveform = _waveform(control)
        traj, fid, grad, hess = ens_block(invariants, drifts, control, block, waveform, level)
        assert traj == []
        assert isinstance(fid, np.ndarray) and fid.shape == (0,) and fid.dtype == np.float64
        if level > 2:
            assert grad.shape == (waveform.size,) and not np.any(grad)
        else:
            assert grad is None
        if level > 3:
            assert hess.shape == (waveform.size**2,) and not np.any(hess)
        else:
            assert hess is None

    @pytest.mark.parametrize('level', [2, 3, 4])
    def test_a_block_returns_one_float64_fidelity_per_case_and_flat_sums(self, monkeypatch, level):
        spin_system = _build('hilb_newton', monkeypatch, 3)
        invariants, drifts, control = _operands(spin_system, 1)
        waveform = _waveform(control)
        traj, fid, grad, hess = ens_block(invariants, drifts, control, 1, waveform, level)
        n_mine = spin_system['control']['worker_cases'][1].size
        assert isinstance(traj, list) and len(traj) == n_mine
        assert fid.shape == (n_mine,) and fid.dtype == np.float64
        assert (grad is None) is (level < 3)
        assert (hess is None) is (level < 4)
        if level > 2:
            assert grad.shape == (waveform.size,)
        if level > 3:
            assert hess.shape == (waveform.size**2,)


def _block_cases():
    """Every (config, level) the block physics runs."""

    return [
        pytest.param('hilb', 3, id='hilb-L3'),
        pytest.param('phased', 3, id='phased-L3'),
        pytest.param('phased', 4, id='phased-L4'),
        pytest.param('offsets', 3, id='offsets-L3'),
        pytest.param('distorted', 2, id='distorted-L2'),
        pytest.param('distorted', 3, id='distorted-L3'),
        pytest.param('trapezium', 3, id='trapezium-L3'),
        pytest.param('hilb_newton', 4, id='hilb_newton-L4'),
    ]


class TestTheBlockPhysics:
    """Each block is the reference's per-case answers in block order, and their sums."""

    @pytest.mark.parametrize('name, level', _block_cases())
    def test_every_block_of_a_three_way_partition(self, monkeypatch, name, level):
        spin_system = _build(name, monkeypatch, 3, return_traj=True)
        drifts_in = CONFIGS[name][1]()['drifts']
        worker_cases = spin_system['control']['worker_cases']
        assert all(cases.size >= 2 for cases in worker_cases)
        for block in range(3):
            invariants, drifts, control = _operands(spin_system, block)
            waveform = _waveform(control)
            traj, fid, grad, hess = ens_block(invariants, drifts, control, block, waveform, level)
            members = [_reference_case(int(n), spin_system, drifts_in, waveform, level) for n in worker_cases[block]]

            # Fidelities, in block order
            expected_fid = np.array([member[1] for member in members])
            if CONFIGS[name][2]:
                assert np.array_equal(fid, expected_fid)
            else:
                _assert_within(fid, expected_fid, np.abs(expected_fid), 'fidelities')

            # Trajectories, in block order
            assert len(traj) == len(members)
            for got, (want, _, _, _) in zip(traj, members):
                if isinstance(want['forward'], list):
                    scale = [np.abs(step) for step in want['forward']]
                    assert len(got['forward']) == len(want['forward'])
                    for k, step in enumerate(want['forward']):
                        _assert_within(got['forward'][k], step, scale[k], 'forward step')
                else:
                    _assert_within(got['forward'], want['forward'], np.abs(want['forward']), 'forward')

            # Derivatives, summed over the block
            if level > 2:
                terms = np.column_stack([member[2] for member in members])
                _assert_within(grad, np.sum(terms, axis=1), np.sum(np.abs(terms), axis=1), 'gradient sum')
            if level > 3:
                terms = np.column_stack([member[3] for member in members])
                _assert_within(hess, np.sum(terms, axis=1), np.sum(np.abs(terms), axis=1), 'hessian sum')

    def test_a_non_symmetric_hessian_is_unrotated_on_both_indices_in_column_major_order(self, monkeypatch):
        """GRAPE symmetrises its Hessian, and for a symmetric `K*H*K'` the raveling order is invisible.

        A stand-in engine returns a NON-symmetric Hessian, so `hess_n(:)` must be
        column-major and `R'` must reach the row AND the column index -- checked
        against the reference's four-index complex un-rotation, which knows
        nothing of `K`.
        """

        def engine(spin_system, drifts, controls, waveform, rho_init, rho_targ, fidelity_type, n_outputs=2):
            size = waveform.size
            base = float(np.sum(waveform)) + float(np.real(np.sum(rho_init)))
            gradient = hessian = None
            if n_outputs > 2:
                gradient = base * (1.0 + np.arange(size, dtype=float).reshape(waveform.shape, order='F'))
            if n_outputs > 3:
                hessian = base * np.arange(1.0, size * size + 1.0).reshape(size, size)
            return {'forward': None}, base, gradient, hessian

        monkeypatch.setattr(grape_liouv_module, 'grape_liouv', engine)
        monkeypatch.setattr(grape_hilb_module, 'grape_hilb', engine)
        spin_system = _build('phased', monkeypatch, 2)
        drifts_in = CONFIGS['phased'][1]()['drifts']
        for block, cases in enumerate(spin_system['control']['worker_cases']):
            invariants, drifts, control = _operands(spin_system, block)
            waveform = _waveform(control)
            _, _, grad, hess = ens_block(invariants, drifts, control, block, waveform, GrapeOutputs.HESSIAN)
            members = [_reference_case(int(n), spin_system, drifts_in, waveform, 4) for n in cases]
            hess_terms = np.column_stack([member[3] for member in members])
            assert not np.allclose(
                hess_terms[:, 0].reshape(waveform.size, waveform.size),
                hess_terms[:, 0].reshape(waveform.size, waveform.size).T,
            )
            _assert_within(hess, np.sum(hess_terms, axis=1), np.sum(np.abs(hess_terms), axis=1), 'hessian sum')
            grad_terms = np.column_stack([member[2] for member in members])
            _assert_within(grad, np.sum(grad_terms, axis=1), np.sum(np.abs(grad_terms), axis=1), 'gradient sum')

    def test_the_phased_fixture_has_two_distinct_non_unit_power_levels(self, monkeypatch):
        """Otherwise `power_lvl` in place of `power_lvl**2` in the Hessian scale would survive."""

        spin_system = _build('phased', monkeypatch, 1)
        assert len(set(spin_system['control']['pwr_levels'].tolist()) - {1.0}) == 2


class TestTheAverageCollapse:
    """`traj={struct('forward',{traj_sum})}` on a non-empty block, with MATLAB's overloaded `plus`."""

    @pytest.mark.parametrize('name', ['hilb', 'trapezium'])
    def test_a_block_collapses_to_the_sum_of_its_forwards(self, monkeypatch, name):
        spin_system = _build(name, monkeypatch, 2, return_traj=True, traj_opts=['average'])
        drifts_in = CONFIGS[name][1]()['drifts']
        invariants, drifts, control = _operands(spin_system, 0)
        waveform = _waveform(control)
        traj, _, _, _ = ens_block(invariants, drifts, control, 0, waveform, GrapeOutputs.FIDELITY)
        cases = spin_system['control']['worker_cases'][0]
        assert cases.size >= 2
        forwards = [_reference_case(int(n), spin_system, drifts_in, waveform, 2)[0]['forward'] for n in cases]
        assert len(traj) == 1 and set(traj[0]) == {'forward'}
        got = traj[0]['forward']
        if isinstance(forwards[0], list):
            # A Hilbert trajectory is a list of steps: `+` on lists would concatenate them
            assert isinstance(got, list) and len(got) == control['pulse_nsteps'] + 1
            for k in range(len(got)):
                steps = [forward[k] for forward in forwards]
                _assert_within(got[k], sum(steps), sum(np.abs(step) for step in steps), f'step {k}')
        else:
            _assert_within(got, sum(forwards), sum(np.abs(forward) for forward in forwards), 'forward')

    def test_no_trajectories_collapse_to_none(self, monkeypatch):
        """MATLAB `[]+[]` is `[]`."""

        spin_system = _build('hilb', monkeypatch, 2, traj_opts=['average'])
        invariants, drifts, control = _operands(spin_system, 1)
        traj, _, _, _ = ens_block(invariants, drifts, control, 1, _waveform(control), GrapeOutputs.GRADIENT)
        assert traj == [{'forward': None}]

    def test_without_average_the_block_keeps_one_trajectory_per_case(self, monkeypatch):
        spin_system = _build('hilb', monkeypatch, 2, return_traj=True)
        invariants, drifts, control = _operands(spin_system, 1)
        traj, _, _, _ = ens_block(invariants, drifts, control, 1, _waveform(control), GrapeOutputs.FIDELITY)
        assert len(traj) == spin_system['control']['worker_cases'][1].size
        assert all(isinstance(member['forward'], list) for member in traj)


# ---------------------------------------------------------------------------
# The freeze mask
# ---------------------------------------------------------------------------


def _cancel_last(w, n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM):
    """`test_freeze_map.m`'s `cancel_last`: the last column becomes `[sum; 0]`, a rank-one Jacobian block."""

    rows = (w.shape[1] - 1) * w.shape[0] + np.arange(2)
    J = np.eye(w.size)
    J[rows, :] = 0
    J[rows[0], rows] = 1
    out = w.copy()
    out[:, -1] = [np.sum(w[:, -1]), 0.0]
    return out, sps.csc_matrix(J)


# After a pi/4 rotation these coefficients leave a residual of 0.71 and of 1.33 times the bound
NEAR_ONE = 1.0 + 5.0 * np.finfo(float).eps
ABOVE_ONE = 1.0 + 10.0 * np.finfo(float).eps

# A row whose influence, exactly 2**-49, lies between the bound without and with its denominator
LAST_ULP_ROW = (float.fromhex('0x1.6a09e667f3bc6p+0'), float.fromhex('0x1.6a09e667f3bd0p+0'))


def _near_cancel(own, partner):
    """A stage whose channel 0 at the last step becomes `own*w0 + partner*w1` of that step."""

    def stage(w, n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM):
        row = (w.shape[1] - 1) * w.shape[0]
        J = sps.lil_matrix(sps.eye(w.size))
        J[row, row] = own
        J[row, row + 1] = partner
        out = w.copy()
        out[0, -1] = own * w[0, -1] + partner * w[1, -1]
        return out, J.tocsc()

    return stage


def _residual_and_bound(own, partner, terms=2):
    """The influence of the row `[own, partner]` on the free channel after a pi/4 rotation, and its bound.

    Both are computed operation by operation the way the sparse products compute them:
    two rounded products and one rounded sum, then one rounded scaling.
    """

    eps = np.finfo(float).eps
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    residual = own * -s + partner * c
    magnitudes = abs(own) * s + abs(partner) * c
    return abs(residual), (2 * eps * terms) / (1 - 2 * eps * terms) * magnitudes


def _build_control(formalism, control, monkeypatch, width, **live):
    """A control dictionary through the real optimcon() at pool width `width`, then live-control edits."""

    monkeypatch.setattr(spintropy, 'poolsize', lambda: width, raising=False)
    spin_system = optimcon(_quiet(formalism), control)
    spin_system['control'].update(live)
    return spin_system


def _block_zero(spin_system, level, waveform=None):
    """Run block 0 of a single-block problem, handing back the outputs and the operands."""

    invariants, drifts, control = _operands(spin_system, 0)
    waveform = _waveform(control) if waveform is None else waveform
    return ens_block(invariants, drifts, control, 0, waveform, level), control


def _pi_over_4_mask(monkeypatch, stage):
    """The physical mask the engine sees behind a pi/4 phase and `stage`, channel 0 frozen at both steps."""

    calls: list[dict[str, Any]] = []
    _install_spy(monkeypatch, calls)
    control = _liouv_control(
        n_drifts=1,
        n_pairs=1,
        pwr_levels=(1.0,),
        pulse_dt=np.array([0.02, 0.03]),
        phase_cycle=np.array([[0.0, np.pi / 4, 0.0]]),
        distortion=[stage],
    )
    freeze = np.array([[True, True], [False, False]])
    spin_system = _build_control('zeeman-liouv', control, monkeypatch, 1, freeze=freeze)
    _block_zero(spin_system, GrapeOutputs.GRADIENT)
    assert len(calls) == 1
    return calls[0]['freeze']


class TestTheFreezeMask:
    """`ens_block.m` holds the input mask back from GRAPE and applies it after the whole pullback."""

    @pytest.mark.parametrize('live', [{'freeze': np.array([[True, False, False], [False, False, False]])}, {}])
    def test_below_the_gradient_level_the_engine_sees_no_freeze(self, monkeypatch, live):
        """`spin_system.control.freeze=[]` is unconditional; the physical mask needs `n_outputs>2`."""

        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        spin_system = _build('phased', monkeypatch, 1, **live)
        _block_zero(spin_system, GrapeOutputs.FIDELITY)
        assert len(calls) == 24
        assert all(np.size(call['freeze']) == 0 for call in calls)

    @pytest.mark.parametrize(
        'freeze', [np.array([], dtype=bool), np.zeros((2, 3), dtype=bool)], ids=['empty', 'all-false']
    )
    def test_with_nothing_frozen_the_engine_sees_no_freeze_at_the_gradient_level(self, monkeypatch, freeze):
        """`any(freeze(:))` is false for an empty mask and for an all-false one."""

        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        spin_system = _build('phased', monkeypatch, 1, freeze=freeze)
        _block_zero(spin_system, GrapeOutputs.GRADIENT)
        assert calls and all(np.size(call['freeze']) == 0 for call in calls)

    @pytest.mark.parametrize('level', [GrapeOutputs.GRADIENT, GrapeOutputs.HESSIAN])
    def test_a_rotation_reaches_the_partner_channel(self, monkeypatch, level):
        """Freezing one channel of step 0 leaves it reachable through R; freezing both channels of step 1 does not."""

        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        freeze = np.array([[True, True, False], [False, True, False]])
        spin_system = _build('phased', monkeypatch, 1, freeze=freeze)
        _block_zero(spin_system, level)
        assert len(calls) == 24
        for call in calls:
            assert call['freeze'].dtype == bool
            assert np.array_equal(call['freeze'], np.array([[False, True, False], [False, True, False]]))

    def test_a_filter_reaches_the_next_step(self, monkeypatch):
        """`w + 0.3 w(t-1)`: frozen steps 1 and 2 are physically frozen at step 2 only (MATLAB probe)."""

        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        freeze = np.array([[False, True, True], [False, True, True]])
        control = _liouv_control(distortion=[_lag_dist])
        spin_system = _build_control('zeeman-liouv', control, monkeypatch, 1, freeze=freeze)
        _block_zero(spin_system, GrapeOutputs.GRADIENT)
        assert calls
        for call in calls:
            assert np.array_equal(call['freeze'], np.array([[False, False, True], [False, False, True]]))

    def test_rounding_level_cancellation_is_unreachable(self, monkeypatch):
        """`test_freeze_map.m`'s last fixture: cos(pi/4)-sin(pi/4) is one rounding error, below the bound (MATLAB)."""

        assert np.cos(np.pi / 4) != np.sin(np.pi / 4)
        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        freeze = np.array([[False, False, True, True], [False, False, True, False]])
        control = _liouv_control(
            n_drifts=1,
            n_pairs=1,
            pwr_levels=(1.0,),
            pulse_dt=np.array([0.02, 0.03, 0.03, 0.04]),
            phase_cycle=np.array([[0.0, np.pi / 4, 0.0]]),
            distortion=[_cancel_last],
        )
        spin_system = _build_control('zeeman-liouv', control, monkeypatch, 1, freeze=freeze)
        _block_zero(spin_system, GrapeOutputs.GRADIENT)
        assert len(calls) == 1
        assert np.array_equal(calls[0]['freeze'], np.array([[False, False, True, True], [False, False, True, True]]))

    def test_the_bound_is_the_summation_error_bound_of_two_terms(self, monkeypatch):
        """A residual between half the bound and the bound is unreachable: the TIGHT side.

        A MATLAB probe measured the same residual, `8.8817841970012523e-16`, and the
        same answer for step 1 with channel 0 of step 1 frozen alone.

        `2*eps*terms/(1-2*eps*terms)` with `terms=2` scales `|J|*|free_map|`. Halving
        it -- `eps/2`, the factor 2 dropped, or `terms` taken as 1 -- makes the same
        residual reachable, and so does an exact-zero test.
        """

        residual, bound = _residual_and_bound(1.0, NEAR_ONE)
        assert bound / 2 < residual < bound

        # The rotation reaches step 0; only the bound hides step 1
        mask = _pi_over_4_mask(monkeypatch, _near_cancel(1.0, NEAR_ONE))
        assert np.array_equal(mask, np.array([[False, True], [False, False]]))

    def test_a_residual_above_the_bound_is_reached(self, monkeypatch):
        """A residual 1.33 times the bound is reachable: the LOOSE side (MATLAB probe).

        The probe measured the same residual, `1.6653345369377348e-15`, the same
        bound, `1.2560739669470227e-15`, and an all-false mask. Any bound more than
        1.33 times this one leaves step 1 frozen: `terms` counted as 3, `4*eps` for
        `2*eps`, or single-precision `eps`.
        """

        residual, bound = _residual_and_bound(1.0, ABOVE_ONE)
        assert bound < residual < 1.5 * bound

        # Every physical coordinate is reached, so the engine skips nothing
        mask = _pi_over_4_mask(monkeypatch, _near_cancel(1.0, ABOVE_ONE))
        assert mask.dtype == bool
        assert np.array_equal(mask, np.zeros((2, 2), dtype=bool))

    def test_terms_counts_the_nonzeros_not_their_magnitudes(self, monkeypatch):
        """`sum(J~=0,2)`: the TIGHT-side row scaled by 0.25 keeps step 1 frozen (MATLAB probe).

        Scaling by a power of two scales the residual and `|J|*|free_map|` exactly
        and leaves the count of non-zeros at 2, so the answer is the TIGHT side's.
        Summing the magnitudes instead, `0.25+0.25*NEAR_ONE`, would quarter the
        bound and reach step 1.
        """

        own, partner = 0.25, 0.25 * NEAR_ONE
        residual, bound = _residual_and_bound(own, partner)
        _, magnitude_bound = _residual_and_bound(own, partner, terms=own + partner)
        assert bound / 2 < residual < bound
        assert magnitude_bound < residual

        mask = _pi_over_4_mask(monkeypatch, _near_cancel(own, partner))
        assert np.array_equal(mask, np.array([[False, True], [False, False]]))

    def test_the_bound_keeps_its_denominator(self, monkeypatch):
        """An influence of exactly `2**-49` is not above `2*eps*terms/(1-2*eps*terms)` (MATLAB probe).

        The row's products round to `1+3*2**-52` and `-(1-10*2**-53)`, whose
        exact difference is `2**-49`, and the magnitudes sum to `2-2**-51`. The
        bound is `0x3ce0000000000003`; without its denominator, `2*eps*terms`,
        it would be `0x3cdffffffffffffe`, below the influence, and step 1
        would be reached. The probe measured the same three bit patterns and
        the same mask.
        """

        own, partner = LAST_ULP_ROW
        eps = np.finfo(float).eps
        c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
        assert (partner * c, own * s) == (1 + 3 * 2.0**-52, 1 - 10 * 2.0**-53)
        residual, bound = _residual_and_bound(own, partner)
        assert residual == 2.0**-49
        assert 2 * eps * 2 * (own * s + partner * c) < residual < bound

        mask = _pi_over_4_mask(monkeypatch, _near_cancel(own, partner))
        assert np.array_equal(mask, np.array([[False, True], [False, False]]))

    def test_the_physical_mask_is_rebuilt_per_member(self, monkeypatch):
        """A zero phase leaves step 0 channel 0 unreachable; a 0.7 phase reaches it. Both members share one block."""

        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        freeze = np.array([[True, False, False], [False, False, False]])
        control = _liouv_control(
            n_drifts=1, n_pairs=1, pwr_levels=(1.0,), phase_cycle=np.array([[0.0, 0.0, 0.0], [0.0, 0.7, 0.0]])
        )
        spin_system = _build_control('zeeman-liouv', control, monkeypatch, 1, freeze=freeze)
        (_, _, _, _), live = _block_zero(spin_system, GrapeOutputs.GRADIENT)
        cases = spin_system['control']['worker_cases'][0]
        assert len(spin_system['control']['worker_cases']) == 1 and cases.size == 2 and len(calls) == 2
        seen = {int(live['catalog'][case, 4]): call['freeze'] for case, call in zip(cases, calls)}
        assert np.array_equal(seen[1], freeze)
        assert np.array_equal(seen[2], np.zeros((2, 3), dtype=bool))

    def test_frozen_entries_are_zeroed_after_the_pullback(self, monkeypatch):
        """Only input (1,0) -- F index 1, C index 3 -- is zeroed, in the gradient and both Hessian indices.

        The stand-in engine ignores the mask, so the masked and unmasked blocks differ
        by the final masking alone, and the rotation that mixes (1,0) with (0,0)
        would carry an earlier zeroing into the free partner.
        """

        def engine(spin_system, drifts, controls, waveform, rho_init, rho_targ, fidelity_type, n_outputs=2):
            size = waveform.size
            base = float(np.sum(waveform)) + float(np.real(np.sum(rho_init)))
            gradient = hessian = None
            if n_outputs > 2:
                gradient = base * (1.0 + np.arange(size, dtype=float).reshape(waveform.shape, order='F'))
            if n_outputs > 3:
                hessian = base * np.arange(1.0, size * size + 1.0).reshape(size, size)
            return {'forward': None}, base, gradient, hessian

        monkeypatch.setattr(grape_liouv_module, 'grape_liouv', engine)
        monkeypatch.setattr(grape_hilb_module, 'grape_hilb', engine)
        freeze = np.array([[False, False, False], [True, False, False]])
        free = _build('phased', monkeypatch, 1)
        (_, _, grad_free, hess_free), _ = _block_zero(free, GrapeOutputs.HESSIAN)
        masked = _build('phased', monkeypatch, 1, freeze=freeze)
        (_, _, grad, hess), _ = _block_zero(masked, GrapeOutputs.HESSIAN)
        assert np.all(grad_free != 0.0) and np.all(hess_free != 0.0)
        expected_grad = grad_free.copy()
        expected_grad[1] = 0.0
        expected_hess = hess_free.reshape(6, 6, order='F').copy()
        expected_hess[1, :] = 0.0
        expected_hess[:, 1] = 0.0
        assert np.array_equal(grad, expected_grad)
        assert np.array_equal(hess, expected_hess.ravel(order='F'))

    def test_the_live_control_keeps_its_freeze(self, monkeypatch):
        """MATLAB clears the mask on its own copy: the caller's live and frozen masks are untouched."""

        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        freeze = np.array([[True, True, False], [False, True, False]])
        spin_system = _build('phased', monkeypatch, 1, freeze=freeze)
        invariants, drifts, control = _operands(spin_system, 0)
        frozen_freeze = invariants['control']['freeze']
        ens_block(invariants, drifts, control, 0, _waveform(control), GrapeOutputs.GRADIENT)
        assert control['freeze'] is freeze
        assert np.array_equal(freeze, np.array([[True, True, False], [False, True, False]]))
        assert invariants['control']['freeze'] is frozen_freeze and np.size(frozen_freeze) == 0

    @pytest.mark.parametrize('dtype', [int, float], ids=['int', 'float'])
    @pytest.mark.parametrize('level', [GrapeOutputs.GRADIENT, GrapeOutputs.HESSIAN])
    def test_a_numeric_mask_reads_as_the_bool_mask(self, monkeypatch, level, dtype):
        """A 0/1 mask of numbers is cast to `bool` on reading: the same physical mask, the same zeroed inputs.

        Uncast, `~freeze` of an integer mask is -1 and -2, an integer column index
        into `free_map`, and `grad[freeze.ravel(order='F')]` hits entries 0 and 1;
        a float mask has no `~` at all.
        """

        freeze = np.array([[True, True, False], [False, True, False]])
        frozen = freeze.ravel(order='F')
        calls_ref: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls_ref)
        (_, fid_ref, grad_ref, hess_ref), _ = _block_zero(_build('phased', monkeypatch, 1, freeze=freeze), level)
        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        numeric = _build('phased', monkeypatch, 1, freeze=freeze.astype(dtype))
        (_, fid, grad, hess), _ = _block_zero(numeric, level)
        assert len(calls) == len(calls_ref) == 24
        physical = np.array([[False, True, False], [False, True, False]])
        assert all(np.array_equal(call['freeze'], physical) for call in calls)
        assert np.all(grad[frozen] == 0.0) and np.all(grad[~frozen] != 0.0)
        assert np.array_equal(fid, fid_ref) and np.array_equal(grad, grad_ref)
        assert (hess is None and hess_ref is None) or np.array_equal(hess, hess_ref)

    @pytest.mark.parametrize('spelling', ['none', 'empty', 'absent'])
    @pytest.mark.parametrize('level', [GrapeOutputs.GRADIENT, GrapeOutputs.HESSIAN])
    def test_every_empty_spelling_passes(self, monkeypatch, spelling, level):
        """`None`, `np.array([], bool)` and a missing key all mean `[]`, at both derivative levels."""

        calls: list[dict[str, Any]] = []
        _install_spy(monkeypatch, calls)
        reference = _build('phased', monkeypatch, 1)
        (_, fid_ref, grad_ref, hess_ref), _ = _block_zero(reference, level)
        spin_system = _build('phased', monkeypatch, 1)
        invariants, drifts, control = _operands(spin_system, 0)
        if spelling == 'none':
            control['freeze'] = None
        elif spelling == 'empty':
            control['freeze'] = np.array([], dtype=bool)
        else:
            del control['freeze']
            invariants = dict(invariants)
            invariants['control'] = {k: v for k, v in invariants['control'].items() if k != 'freeze'}
        _, fid, grad, hess = ens_block(invariants, drifts, control, 0, _waveform(control), level)
        assert np.array_equal(fid, fid_ref) and np.array_equal(grad, grad_ref)
        assert (hess is None and hess_ref is None) or np.array_equal(hess, hess_ref)
        assert all(np.size(call['freeze']) == 0 for call in calls)

    def test_the_real_engine_skips_exactly_the_unreachable_steps(self, monkeypatch):
        """Through the real `grape_liouv`: step 1 is skipped, every free input keeps its full pullback."""

        engine = grape_liouv_module.grape_liouv
        physical: list[np.ndarray] = []

        def recorder(spin_system, drifts, controls, waveform, rho_init, rho_targ, fidelity_type, n_outputs=2):
            outputs = engine(spin_system, drifts, controls, waveform, rho_init, rho_targ, fidelity_type, n_outputs)
            if np.size(spin_system['control'].get('freeze')) > 0:
                physical.append(outputs[2].copy())
            return outputs

        monkeypatch.setattr(grape_liouv_module, 'grape_liouv', recorder)
        freeze = np.array([[True, True, False], [False, True, False]])
        (_, fid_free, grad_free, _), _ = _block_zero(_build('phased', monkeypatch, 1), GrapeOutputs.GRADIENT)
        assert physical == []
        (_, fid, grad, _), _ = _block_zero(_build('phased', monkeypatch, 1, freeze=freeze), GrapeOutputs.GRADIENT)
        assert len(physical) == 24
        assert all(np.all(g[:, 1] == 0.0) and np.all(g[:, [0, 2]] != 0.0) for g in physical)
        frozen = freeze.ravel(order='F')
        assert np.array_equal(fid, fid_free)
        assert np.all(grad[frozen] == 0.0) and np.all(grad_free[frozen] != 0.0)
        assert np.array_equal(grad[~frozen], grad_free[~frozen])
