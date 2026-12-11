"""Tests for examples/optimal_control/static_powder_control.py (SCOPE31-PARTIAL).

The ensemble's resonance-offset generator. `static_powder_control.m` builds it as

    Dz=operator(spin_system,'Lz','2H');

and hands it to `optimcon` as `control.off_ops={Dz}` beside
`control.offsets={linspace(-1e3,1e3,5)}`. `ens_block` then adds
`2*pi*offset*off_ops{k}` to every drift, so the pulse is optimised for
robustness against a +/-1 kHz offset of the 2H resonance. Built from `'Ly'`,
the ensemble would be a +/-1 kHz transverse field instead, which is a
different objective and so a different optimised waveform, while every run
would still converge and plot without error.

The example is `minutes` tier: it averages 100 powder orientations through
`parfor` and then runs a 100-iteration Newton-GRAPE optimisation. Nothing here
runs either. `drifts` is replaced by a stub, so no powder average and no pool,
and `optimcon` by a recorder that raises once it has the control structure, so
the example stops before the optimisation. `create`, `basis` and `operator` run
for real on the example's own single 2H.

Two independent checks on the offset generator:

- it is the object `static_powder_control.m` builds, `operator(...,'Lz','2H')`;
- it is diagonal in the spherical tensor basis with the projection number `m`
  of each basis state on its diagonal, because [Lz, T(l,m)] = m T(l,m). That
  identity does not go through `operator()` at all, and `ad(Ly)` fails it.

The echo test that closes the example. `static_powder_control.m` ends its
calculation with

    parfor n=1:numel(control.drifts)
        rho=shaped_pulse_xy(spin_system,control.drifts{n}{1},{Dx,Dy},{CLx,CLy},...
                            control.pulse_dt,rho_init,'expv-pwc');
        fid_optim=fid_optim+evolution(spin_system,control.drifts{n}{1},...
                                      rho_targ,rho,0.5e-6,499,'observable');
        fid_ideal=fid_ideal+evolution(spin_system,control.drifts{n}{1},...
                                      rho_targ,rho_targ,0.5e-6,499,'observable');
    end

and each pass reads one member of the drift ensemble. `parfor()` installs its
broadcast in every worker of the pool and sends an item to the one worker that
runs it, so the member's drift is the item and the broadcast holds what every
member reads whole. `optimcon()` freezes the ensemble for the optimiser and
leaves it in the spin system it returns: the drift generators in
`control['drift_slices']`, the case catalog, the cases of each worker, and a
snapshot of the problem. The loop bodies read none of that, so the loop is sent
a spin system whose control block leaves those four fields out, and the
example's own spin system, which it apodises with after the loop, keeps them.
For these tests `drifts` returns a few generators built on the example's own
spin system, `fmaxnewton` hands back a fixed waveform, and `kfigure` stops the
example once the loop has returned. `optimcon`, the loop body,
`shaped_pulse_xy` and `evolution` run for real, in this process.

Coverage: the control and offset operators and the offset grid handed to
`optimcon`; what the echo loop sends as items and as broadcast, the spin system
it leaves with the example, and the two trajectories it sums. The optimisation
and the figure are not checked here.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sps

from spintropy import lin2lm, operator
from spintropy.examples.optimal_control import static_powder_control as module
from spintropy.examples.optimal_control.drift_member_echo import drift_member_echo

#: The waveform the stand-in optimiser returns, one row per channel
PULSE_PROFILE = np.vstack([np.cos(np.linspace(0, 2, 100)), np.sin(np.linspace(0, 3, 100))]) / 2

#: mean(control.pwr_levels) of static_powder_control.m: 2*pi*[46 48 50 52 54]*1e3
MEAN_POWER = 2 * np.pi * 50e3

#: What optimcon() freezes for the optimiser, which the loop's spin system leaves out
FROZEN_ENSEMBLE = ['catalog', 'drift_slices', 'invariants', 'worker_cases']


class _Captured(Exception):
    """Raised by the stand-in optimcon() once the control structure is recorded."""


@pytest.fixture(scope='module')
def handed_to_optimcon():
    """The (spin_system, control) the example hands to optimcon(), before any optimisation."""

    box = {}

    def stub_drifts(spin_system, context, parameters, assumptions):
        box['drifts_args'] = (context, parameters, assumptions)
        return [], 1

    def recording_optimcon(spin_system, control):
        box['spin_system'] = spin_system
        box['control'] = control
        raise _Captured()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, 'drifts', stub_drifts)
        mp.setattr(module, 'optimcon', recording_optimcon)
        with pytest.raises(_Captured):
            module.static_powder_control()

    return box['spin_system'], box['control']


def _dense(matrix):
    """A dense copy of a sparse or dense operator."""

    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def test_the_offset_generator_is_lz(handed_to_optimcon):
    """`control.off_ops={Dz}`, with `Dz` built from 'Lz' as static_powder_control.m builds it.

    A generator built from 'Ly' fails this comparison on every element that
    ad(Ly) couples.
    """

    spin_system, control = handed_to_optimcon

    assert len(control['off_ops']) == 1
    expected = _dense(operator(spin_system, 'Lz', '2H'))
    np.testing.assert_array_equal(_dense(control['off_ops'][0]), expected)


def test_the_offset_generator_is_diagonal_in_the_projection_numbers(handed_to_optimcon):
    """[Lz, T(l,m)] = m T(l,m): the offset commutation superoperator is diag(m) in the IST basis.

    For one spin-1 the nine basis states carry m = 0; 1, 0, -1; 2, 1, 0, -1, -2.
    The diagonal is read off the basis table through lin2lm, not through
    operator(), so this holds the generator to physics rather than to itself.
    """

    spin_system, control = handed_to_optimcon

    generator = _dense(control['off_ops'][0])
    _, projections = lin2lm(_dense(spin_system['bas']['basis']).ravel())

    np.testing.assert_allclose(generator, np.diag(projections.astype(float)), rtol=0, atol=1e-12)
    assert sorted(projections.tolist()) == [-2, -1, -1, 0, 0, 0, 1, 1, 2]


def test_the_offset_grid_is_five_points_over_one_kilohertz(handed_to_optimcon):
    """`control.offsets={linspace(-1e3,1e3,5)}` as the .m sets it, the generator's partner."""

    _, control = handed_to_optimcon

    assert len(control['offsets']) == 1
    np.testing.assert_array_equal(control['offsets'][0], np.array([-1000.0, -500.0, 0.0, 500.0, 1000.0]))


def test_the_controls_are_lx_and_ly(handed_to_optimcon):
    """`control.operators={Dx,Dy}`, built from 'Lx' and 'Ly' as static_powder_control.m builds them.

    The transverse pair, which must stay transverse while the offset generator
    is longitudinal.
    """

    spin_system, control = handed_to_optimcon

    assert len(control['operators']) == 2
    np.testing.assert_array_equal(_dense(control['operators'][0]), _dense(operator(spin_system, 'Lx', '2H')))
    np.testing.assert_array_equal(_dense(control['operators'][1]), _dense(operator(spin_system, 'Ly', '2H')))


def _run_echo(member_count):
    """Run the example on a stand-in ensemble of `member_count` drifts and keep what its echo loop was handed."""

    box: dict = {'calls': []}
    real_parfor = module.parfor
    real_optimcon = module.optimcon

    def stub_drifts(spin_system, context, parameters, assumptions):
        # A different offset and nutation per member
        Dz = operator(spin_system, 'Lz', '2H')
        Dy = operator(spin_system, 'Ly', '2H')
        box['drifts'] = [
            [sps.csc_matrix(2 * np.pi * (4e3 * (n + 1) * Dz + 1.5e3 * n * Dy))] for n in range(member_count)
        ]
        return box['drifts'], 1

    def recording_optimcon(spin_system, control):
        # The real optimcon(), which freezes the ensemble into the spin system it returns
        box['control'] = control
        box['spin_system'] = real_optimcon(spin_system, control)
        return box['spin_system']

    def stub_fmaxnewton(spin_system, objective, guess):
        return PULSE_PROFILE.copy(), None

    def recording_parfor(body, items, broadcast=(), **options):
        # Run the real loop in this process, and keep the call as it was made and what it returned
        returned = real_parfor(body, items, broadcast, **{**options, 'serial': True})
        box['calls'].append({'body': body, 'items': items, 'broadcast': broadcast, 'options': options})
        box['returned'] = returned
        return returned

    def stopping_kfigure():
        raise _Captured()

    # The example draws its waveform guess from the global generator, whose state is put back
    random_state = np.random.get_state()
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(module, 'drifts', stub_drifts)
            mp.setattr(module, 'optimcon', recording_optimcon)
            mp.setattr(module, 'fmaxnewton', stub_fmaxnewton)
            mp.setattr(module, 'parfor', recording_parfor)
            mp.setattr(module, 'kfigure', stopping_kfigure)
            with pytest.raises(_Captured):
                module.static_powder_control()
    finally:
        np.random.set_state(random_state)

    return box


@pytest.fixture(scope='module')
def three_member_echo():
    """The example's echo loop over three stand-in drifts."""

    return _run_echo(3)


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


def test_each_member_drift_is_an_item_and_the_broadcast_holds_no_drift(three_member_echo):
    """Every worker is sent the broadcast, so it holds a spin system without the frozen ensemble, the slice grid, the
    two control operators, the waveform and the two states; an item is one member's entry of the drift ensemble."""

    # One loop, over the hoisted body, folded pairwise from the two preallocated accumulators
    assert len(three_member_echo['calls']) == 1
    call = three_member_echo['calls'][0]
    assert call['body'] is drift_member_echo
    assert sorted(call['options']) == ['initial', 'reduction']
    assert [(seed.shape, seed.dtype, np.count_nonzero(seed)) for seed in call['options']['initial']] == [
        ((500,), np.dtype(complex), 0)
    ] * 2
    assert call['options']['reduction']((1, 2), (10, 20)) == (11, 22)

    # The items: the members' entries themselves, in ensemble order
    drifts = three_member_echo['drifts']
    items = list(call['items'])
    assert len(items) == len(drifts) == 3
    assert all(item is member for item, member in zip(items, drifts))

    # The broadcast: a spin system, the one control field every member reads, the operators, waveform and states
    control = three_member_echo['control']
    loop_system, member_control, Dx, Dy, CLx, CLy, rho_init, rho_targ = call['broadcast']
    assert sorted(member_control) == ['pulse_dt']
    assert member_control['pulse_dt'] is control['pulse_dt']
    assert Dx is control['operators'][0] and Dy is control['operators'][1]
    np.testing.assert_allclose(CLx, MEAN_POWER * PULSE_PROFILE[0], rtol=1e-14)
    np.testing.assert_allclose(CLy, MEAN_POWER * PULSE_PROFILE[1], rtol=1e-14)
    assert rho_init is control['rho_init'][0]
    assert rho_targ is control['rho_targ'][0]

    # The spin system of the loop: the one optimcon() returned, field for field, less the frozen ensemble
    spin_system = three_member_echo['spin_system']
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

    # Nor does it hold any other matrix of the generators' shape and type than the two control operators
    generator = drifts[0][0]
    alike = [part for part in reached if type(part) is type(generator) and part.shape == generator.shape]
    assert len(alike) == 2 and alike[0] is Dx and alike[1] is Dy


def test_what_every_worker_is_sent_does_not_grow_with_the_ensemble():
    """Pickled whole, spin system included, the broadcast is the same size for two members and for five, while
    the spin system optimcon() returned grows by more than the three added generators."""

    # The same loop at two ensemble sizes
    small_run = _run_echo(2)
    large_run = _run_echo(5)
    small, large = small_run['calls'][0], large_run['calls'][0]
    assert len(list(small['items'])) == 2 and len(list(large['items'])) == 5

    # Premise: the ensemble grew, and with it the spin system that optimcon() returned
    added_members = len(pickle.dumps(list(large['items']))) - len(pickle.dumps(list(small['items'])))
    assert added_members > len(pickle.dumps(list(small['items'])))
    grown = len(pickle.dumps(large_run['spin_system'])) - len(pickle.dumps(small_run['spin_system']))
    assert grown > added_members

    # The broadcast did not
    assert len(pickle.dumps(large['broadcast'])) == len(pickle.dumps(small['broadcast']))


def test_the_examples_own_spin_system_keeps_the_frozen_ensemble(three_member_echo):
    """The loop is sent a spin system of its own: the one optimcon() returned is a different dictionary with a
    different control block, and after the loop it still holds every field, the frozen ensemble among them."""

    # The loop's spin system and its control block are new dictionaries
    spin_system = three_member_echo['spin_system']
    loop_system = three_member_echo['calls'][0]['broadcast'][0]
    assert loop_system is not spin_system
    assert loop_system['control'] is not spin_system['control']

    # After the loop the returned spin system still answers the optimiser's needs
    assert all(name in spin_system['control'] for name in FROZEN_ENSEMBLE)
    assert len(_frozen_generators(spin_system)) == 3
    assert spin_system['control']['catalog'].shape[0] == 3 * 5 * 5
    assert sum(len(cases) for cases in spin_system['control']['worker_cases']) == 3 * 5 * 5
    assert 'control' in spin_system['control']['invariants']


def test_the_two_trajectories_are_the_members_summed_against_matrix_exponentials(three_member_echo):
    """`fid_optim` sums `rho_targ'*expm(-1i*L*dt)^k*rho` over the members with `rho` the pulsed state, and
    `fid_ideal` the same with the target itself, from scipy's expm."""

    # What the loop returned
    fid_optim, fid_ideal = three_member_echo['returned']
    assert fid_optim.shape == fid_ideal.shape == (500,)
    assert np.iscomplexobj(fid_optim) and np.iscomplexobj(fid_ideal)

    # Each member's pulse and its two 500-point trajectories, as dense matrix exponentials
    control = three_member_echo['control']
    Dx, Dy = (_dense(control_operator) for control_operator in control['operators'])
    rho_init = _dense(control['rho_init'][0]).astype(complex)
    rho_targ = _dense(control['rho_targ'][0]).astype(complex)
    expected_optim = np.zeros(500, dtype=complex)
    expected_ideal = np.zeros(500, dtype=complex)
    member_echoes = []
    for member in three_member_echo['drifts']:
        drift = _dense(member[0])
        rho = rho_init
        for amplitude_x, amplitude_y, slice_dt in zip(PULSE_PROFILE[0], PULSE_PROFILE[1], control['pulse_dt']):
            generator = drift + MEAN_POWER * (amplitude_x * Dx + amplitude_y * Dy)
            rho = sla.expm(-1j * generator * slice_dt) @ rho
        step_operator = sla.expm(-1j * drift * 0.5e-6)
        pulsed, ideal = rho, rho_targ
        member_echo = np.zeros(500, dtype=complex)
        for point in range(500):
            member_echo[point] = np.vdot(rho_targ, pulsed)
            expected_ideal[point] += np.vdot(rho_targ, ideal)
            pulsed, ideal = step_operator @ pulsed, step_operator @ ideal
        expected_optim += member_echo
        member_echoes.append(member_echo)

    # Premise: the members' echoes differ, and the echo is not the ideal decay
    assert np.max(np.abs(member_echoes[0] - member_echoes[1])) > 1e-2
    assert np.max(np.abs(expected_optim - expected_ideal)) > 1e-2
    np.testing.assert_allclose(fid_optim, expected_optim, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(fid_ideal, expected_ideal, rtol=1e-7, atol=1e-9)
