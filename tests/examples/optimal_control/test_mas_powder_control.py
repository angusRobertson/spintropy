"""Tests for examples/optimal_control/mas_powder_control.py (SCOPE31-PARTIAL).

The ensemble loop that closes the example. `mas_powder_control.m` ends with

    parfor n=1:numel(control.drifts)
        rho=shaped_pulse_xy(spin_system,control.drifts{n}{1},control.operators,...
                            {pulse_x,pulse_y},control.pulse_dt,rho_init,'expv-pwc');
        fid(n)=real(rho_targ'*rho);
    end

and each pass reads one member of the drift ensemble. `parfor()` installs its
broadcast in every worker of the pool and sends an item to the one worker that
runs it, so the member's drift is the item and the broadcast holds what every
member reads whole.

`optimcon()` freezes the ensemble for the optimiser and leaves it in the spin
system it returns: the drift generators in `control['drift_slices']`, the case
catalog, the cases of each worker, and a snapshot of the problem. The loop
bodies read none of that, so the loop is sent a spin system whose control block
leaves those four fields out, and the example's own spin system keeps them.

The example is `hours` tier: 100 powder orientations of a spinning 87Rb and a
100-iteration L-BFGS optimisation. Nothing here runs either. `drifts` is
replaced by a stand-in that builds a few generators on the example's own spin
system, tensored with a three-point classical space as the example tensors its
states and operators, and `fmaxnewton` hands back a fixed phase profile.
`create`, `basis`, `state`, `operator`, `optimcon`, the loop body and
`shaped_pulse_xy` run for real, and the loop runs in this process.

Coverage: what the ensemble loop sends as items and as broadcast, the spin
system it leaves with the example, and the fidelity it stores for each member.
The optimisation is not checked here.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import operator
from spintropy.examples.optimal_control import mas_powder_control as module
from spintropy.examples.optimal_control.drift_member_fidelity import drift_member_fidelity

#: The classical space of the stand-in ensemble, and the phase profile the stand-in optimiser returns
SPACE_DIM = 3
PHASE_PROFILE = (np.pi / 2) * np.ones(100) + np.linspace(0, 1, 100)

#: mean(control.pwr_levels) of mas_powder_control.m: 2*pi*[110 120 130]*1e3/sqrt(2)
MEAN_POWER = 2 * np.pi * 120e3 / np.sqrt(2)

#: What optimcon() freezes for the optimiser, which the loop's spin system leaves out
FROZEN_ENSEMBLE = ['catalog', 'drift_slices', 'invariants', 'worker_cases']


def _dense(matrix):
    """A dense copy of a sparse or dense array."""

    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def _run_example(member_count):
    """Run the example on a stand-in ensemble of `member_count` drifts and keep what its loop was handed."""

    box: dict = {'calls': []}
    real_parfor = module.parfor
    real_optimcon = module.optimcon

    def stub_drifts(spin_system, context, parameters, assumptions):
        # A different offset and nutation per member, and an offset that varies over the classical space
        Lz = operator(spin_system, 'Lz', '87Rb')
        Lx = operator(spin_system, 'Lx', '87Rb')
        spinner = sps.diags(np.arange(SPACE_DIM) - 1.0)
        box['drifts'] = [
            [
                sps.csc_matrix(
                    sps.kron(sps.eye(SPACE_DIM), 2 * np.pi * (2e3 * (n + 1) * Lz + 5e2 * n * Lx))
                    + sps.kron(spinner, 2 * np.pi * 1e3 * Lz)
                )
            ]
            for n in range(member_count)
        ]
        return box['drifts'], SPACE_DIM

    def recording_optimcon(spin_system, control):
        # The real optimcon(), which freezes the ensemble into the spin system it returns
        box['control'] = control
        box['spin_system'] = real_optimcon(spin_system, control)
        return box['spin_system']

    def stub_fmaxnewton(spin_system, objective, guess):
        return PHASE_PROFILE.copy(), None

    def recording_parfor(body, items, broadcast=(), **options):
        # Keep the call as it was made, then run the real loop in this process
        returned = real_parfor(body, items, broadcast, **{**options, 'serial': True})
        box['calls'].append({'body': body, 'items': items, 'broadcast': broadcast, 'options': options})
        return returned

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, 'drifts', stub_drifts)
        mp.setattr(module, 'optimcon', recording_optimcon)
        mp.setattr(module, 'fmaxnewton', stub_fmaxnewton)
        mp.setattr(module, 'parfor', recording_parfor)
        mp.setattr(module, 'spinach_capture', lambda **captured: box.update(captured=captured))
        module.mas_powder_control()

    return box


@pytest.fixture(scope='module')
def three_members():
    """The example's loop over three stand-in drifts."""

    return _run_example(3)


def _parts(value, seen=None):
    """Every object reachable from a broadcast element through tuples, lists and dicts, each once."""

    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    seen.add(id(value))
    yield value
    if isinstance(value, dict):
        for part in value.values():
            yield from _parts(part, seen)
    elif isinstance(value, (list, tuple)):
        for part in value:
            yield from _parts(part, seen)


def _frozen_generators(spin_system):
    """The distinct drift generators optimcon() left in a spin system, which holds one block of members per worker."""

    held = {
        id(generator): generator
        for block in spin_system['control']['drift_slices']
        for member in block
        if member is not None
        for generator in member
    }
    return list(held.values())


def test_each_member_drift_is_an_item_and_the_broadcast_holds_no_drift(three_members):
    """Every worker is sent the broadcast, so it holds a spin system without the frozen ensemble, the control
    operators, the slice grid, the waveform and the two states; an item is one member's entry of the drift ensemble."""

    # One loop, over the hoisted body, with neither a reduction nor a seed
    assert len(three_members['calls']) == 1
    call = three_members['calls'][0]
    assert call['body'] is drift_member_fidelity
    assert call['options'] == {}

    # The items: the members' entries themselves, in ensemble order
    drifts = three_members['drifts']
    items = list(call['items'])
    assert len(items) == len(drifts) == 3
    assert all(item is member for item, member in zip(items, drifts))

    # The broadcast: a spin system, then the two control fields every member reads, the waveform and the states
    control = three_members['control']
    loop_system, member_control, pulse_x, pulse_y, rho_init, rho_targ = call['broadcast']
    assert sorted(member_control) == ['operators', 'pulse_dt']
    assert member_control['operators'] is control['operators']
    assert member_control['pulse_dt'] is control['pulse_dt']
    np.testing.assert_allclose(pulse_x, MEAN_POWER * np.cos(PHASE_PROFILE), rtol=1e-14)
    np.testing.assert_allclose(pulse_y, MEAN_POWER * np.sin(PHASE_PROFILE), rtol=1e-14)
    assert rho_init is control['rho_init'][0]
    assert rho_targ is control['rho_targ'][0]

    # The spin system of the loop: the one optimcon() returned, field for field, less the frozen ensemble
    spin_system = three_members['spin_system']
    assert sorted(loop_system) == sorted(spin_system)
    assert all(loop_system[name] is spin_system[name] for name in spin_system if name != 'control')
    assert sorted(set(spin_system['control']) - set(loop_system['control'])) == FROZEN_ENSEMBLE
    assert set(loop_system['control']) < set(spin_system['control'])
    assert all(field is spin_system['control'][name] for name, field in loop_system['control'].items())

    # Premise: optimcon() froze a copy of every member's generator into the spin system it returned
    frozen = _frozen_generators(spin_system)
    assert len(frozen) == 3 and all(sps.issparse(generator) for generator in frozen)
    assert not {id(generator) for generator in frozen} & {id(member[0]) for member in drifts}

    # Nothing in the broadcast is the ensemble, a member, a generator or a frozen copy of one
    ensemble_objects = {id(drifts)} | {id(member) for member in drifts} | {id(member[0]) for member in drifts}
    ensemble_objects |= {id(spin_system['control'][name]) for name in FROZEN_ENSEMBLE}
    ensemble_objects |= {id(block) for block in spin_system['control']['drift_slices']}
    ensemble_objects |= {id(generator) for generator in frozen}
    reached = [part for part in _parts(call['broadcast'])]
    assert not ensemble_objects & {id(part) for part in reached}

    # Nor does it hold any other matrix of the generators' shape than the two control operators
    generator_shape = drifts[0][0].shape
    same_shape = [part for part in reached if sps.issparse(part) and part.shape == generator_shape]
    assert len(same_shape) == 2 and all(any(part is op for op in control['operators']) for part in same_shape)


def test_what_every_worker_is_sent_does_not_grow_with_the_ensemble():
    """Pickled whole, spin system included, the broadcast is the same size for two members and for five, while
    the spin system optimcon() returned grows by more than the three added generators."""

    # The same loop at two ensemble sizes
    small_run = _run_example(2)
    large_run = _run_example(5)
    small, large = small_run['calls'][0], large_run['calls'][0]
    assert len(list(small['items'])) == 2 and len(list(large['items'])) == 5

    # Premise: the ensemble grew, and with it the spin system that optimcon() returned
    added_members = len(pickle.dumps(list(large['items']))) - len(pickle.dumps(list(small['items'])))
    assert added_members > len(pickle.dumps(list(small['items'])))
    grown = len(pickle.dumps(large_run['spin_system'])) - len(pickle.dumps(small_run['spin_system']))
    assert grown > added_members

    # The broadcast did not
    assert len(pickle.dumps(large['broadcast'])) == len(pickle.dumps(small['broadcast']))


def test_the_examples_own_spin_system_keeps_the_frozen_ensemble(three_members):
    """The loop is sent a spin system of its own: the one optimcon() returned is a different dictionary with a
    different control block, and after the loop it still holds every field, the frozen ensemble among them."""

    # The loop's spin system and its control block are new dictionaries
    spin_system = three_members['spin_system']
    loop_system = three_members['calls'][0]['broadcast'][0]
    assert loop_system is not spin_system
    assert loop_system['control'] is not spin_system['control']

    # After the loop the returned spin system still answers the optimiser's needs
    assert all(name in spin_system['control'] for name in FROZEN_ENSEMBLE)
    assert len(_frozen_generators(spin_system)) == 3
    assert spin_system['control']['catalog'].shape[0] == 3 * 3 * 5
    assert sum(len(cases) for cases in spin_system['control']['worker_cases']) == 3 * 3 * 5
    assert 'control' in spin_system['control']['invariants']


def test_each_fidelity_is_its_members_against_matrix_exponentials(three_members):
    """`fid(n)=real(rho_targ'*rho)` after the 100 slices under member n's drift, from scipy's expm slice by slice."""

    # What the example stored and captured
    fid = three_members['captured']['fid']
    assert fid.shape == (3,) and fid.dtype == np.float64

    # Each member's pulse, propagated as dense matrix exponentials
    control = three_members['control']
    Lx, Ly = (_dense(control_operator) for control_operator in control['operators'])
    rho_init = _dense(control['rho_init'][0])
    rho_targ = _dense(control['rho_targ'][0])
    expected = []
    for member in three_members['drifts']:
        rho = rho_init.astype(complex)
        for phase, slice_dt in zip(PHASE_PROFILE, control['pulse_dt']):
            generator = _dense(member[0]) + MEAN_POWER * (np.cos(phase) * Lx + np.sin(phase) * Ly)
            rho = sla.expm(-1j * generator * slice_dt) @ rho
        expected.append(np.real(np.vdot(rho_targ, rho)))

    # Premise: the members end apart, so a fidelity stored against the wrong drift would show
    assert min(abs(expected[n] - expected[k]) for n in range(3) for k in range(n)) > 1e-3
    np.testing.assert_allclose(fid, expected, rtol=1e-8, atol=1e-10)
