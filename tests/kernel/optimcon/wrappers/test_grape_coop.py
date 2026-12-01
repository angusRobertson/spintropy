"""Gradient-assembly parity for kernel/optimcon/wrappers/grape_coop.py.

grape_coop.m combines the four gradients as

    gradient=cat(1,gradient_a,gradient_b)/2;
    gradient(:,:,1)=gradient(:,:,1)-2*cat(1,gradient_c(:,:,1),gradient_d(:,:,1));

so the impurity-cancellation gradient is subtracted from slice 1 of the third
dimension only. Slice 1 is the fidelity; slices 2..end are the penalty
gradients, one per entry of `control.penalties`. `optimcon` defaults
`penalties=['SNS']`, so a penalty slice always exists, and `objeval` then forms
`grad(:,:,1)-sum(grad(:,:,2:end),3)`. Subtracting from EVERY slice, as

    gradient=cat(1,gradient_a,gradient_b)/2-2*cat(1,gradient_c,gradient_d);

does, would turn the penalty contribution's sign around, because the impurity
run is taken on the SAME waveform and a penalty gradient is a function of the
waveform alone.

The four `grape_phase` calls are faked here rather than simulated. What these
tests pin is the arithmetic that combines their four gradients, and that
arithmetic is exactly what a fake pins: real propagators would add
minutes of runtime and would not make the assertion sharper. The one exception
is the last test, which reaches the real `grape_phase` on the oracle's two-state
fixture to show the normalised projector is on the path a real run takes.

grape_coop.m sets `control.fidelity='real'` before the two impurity runs,
because the derivative of the squared impurity norm needs the real linear overlap. The
tests at the end record the measure each `grape_phase` call sees, in both formalisms, and
the restore of the caller's setting, including when an impurity run raises.

Coverage: SCOPE31-PARTIAL — this pins the gradient assembly and the
`spin_system` restoration around it, the grumble's refusal of trajectory cost
terms, and the normalised impurity projector and the zero-norm refusal,
including the grumble's acceptance, through a scaled
norm (KEEP 15eb7411a44140affd7d86), of a nonzero target whose squared norm
underflows, which the body then carries to NaN as the .m's body does, and of a
NaN target, and its acceptance of a nonzero complex target whose plain square
sum or real part is zero, and the split of the freeze mask into the two
pulses' row blocks and its restore. It is not full
coverage of src/spintropy/kernel/optimcon/wrappers/grape_coop.py.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import grape_coop
from spintropy.kernel.optimcon.output_levels import GrapeOutputs

N_CHANNELS = 1
NSTEPS = 3
NPENTERMS = 1

# One distinct gradient per grape_phase call, in call order: the two fidelity
# runs (a, b) and then the two impurity-cancellation runs (c, d). Every slice
# is non-zero, so a term leaking into the wrong slice cannot cancel to nothing.
# fmt: off
GRADS = [
    np.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]),      # a
    np.array([[[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]]),   # b
    np.array([[[13.0, 14.0], [15.0, 16.0], [17.0, 18.0]]]),  # c
    np.array([[[19.0, 20.0], [21.0, 22.0], [23.0, 24.0]]]),  # d
]
# fmt: on


def _no_dist(waveform, n_outputs=1):
    """Identity distortion, the optimcon.py default; ens_catalog counts its rows."""
    return waveform, None


def _spin_system():
    """Smallest object grape_coop's Liouville-space branch will accept.

    The `ens_catalog` call after `ens_corrs={'rho_ens'}` in
    grape_coop.m rebuilds the ensemble catalog after it overwrites
    `rho_init`/`rho_targ`/`ens_corrs`, so the fixture has to carry
    every field `ens_catalog.m`'s grumble demands. It also
    carries `fid_type` and `traj_pen`, which grape_coop's own grumble reads to
    refuse trajectory cost terms, and `freeze`, which grape_coop splits between
    the two pulses. The values are the `optimcon()` defaults for a
    single-member ensemble; an absent freeze mask is stored empty.
    """
    return {
        'bas': {'formalism': 'sphten-liouv'},
        'control': {
            'ncontrols': 2 * N_CHANNELS,
            'rho_init': [np.array([1.0, 0.0])],
            'rho_targ': [np.array([1.0, 0.0])],
            'ndrifts': 1,
            'pwr_levels': np.array([1.0]),
            'offsets': [],
            'phase_cycle': np.zeros((1, 0)),
            'distortion': [_no_dist],
            'ens_corrs': [],
            'budget': np.inf,
            'fid_type': 'terminal',
            'traj_pen': [],
            'freeze': np.array([], dtype=bool),
        },
    }


def _fake_grape_phase(calls):
    """A grape_phase whose gradient depends only on which call this is."""

    def grape_phase(profile, spin_system, n_outputs=GrapeOutputs.FIDELITY):
        index = len(calls)
        calls.append(np.array(profile, copy=True))
        traj_data = [{'forward': np.array([[0.0, 0.0, 0.1], [0.0, 0.0, 0.4]])}]
        fidelity = np.array([0.5, 0.25])
        return traj_data, fidelity, GRADS[index].copy(), None

    return grape_phase


@pytest.fixture
def calls(monkeypatch):
    """Bind the fake onto the module that DEFINES grape_phase.

    `spintropy.__getattr__` resolves on each access and caches nothing
    (see `src/spintropy/_lazy.py`), so patching the defining module is what
    grape_coop's own `from spintropy import grape_phase` will see.
    """
    from spintropy.kernel.optimcon.wrappers import grape_phase as module

    record: list[np.ndarray] = []
    monkeypatch.setattr(module, 'grape_phase', _fake_grape_phase(record))
    return record


def _run(calls):
    phi_profile = np.zeros((2 * N_CHANNELS, NSTEPS))
    phi_profile[1, :] = 1.0
    spin_system = _spin_system()
    _, fidelity, gradient, hessian = grape_coop(phi_profile, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    return spin_system, fidelity, gradient, hessian


class TestGradientAssembly:
    def test_four_grape_phase_calls_in_the_documented_order(self, calls):
        """a and b on the real targets, then c and d on the impurity sums."""
        _run(calls)
        assert len(calls) == 4
        np.testing.assert_array_equal(calls[0], calls[2])
        np.testing.assert_array_equal(calls[1], calls[3])

    def test_shape_is_channels_by_steps_by_penalty_terms(self, calls):
        _, _, gradient, _ = _run(calls)
        assert gradient.shape == (2 * N_CHANNELS, NSTEPS, NPENTERMS + 1)

    def test_fidelity_slice_carries_the_impurity_term(self, calls):
        """MATLAB slice 1 is Python index 0."""
        _, _, gradient, _ = _run(calls)
        a, b, c, d = GRADS
        expected = np.concatenate([a[:, :, 0], b[:, :, 0]], axis=0) / 2 - 2 * np.concatenate(
            [c[:, :, 0], d[:, :, 0]], axis=0
        )
        np.testing.assert_allclose(gradient[:, :, 0], expected)

    def test_penalty_slice_is_free_of_the_impurity_term(self, calls):
        """The whole point of subtracting the impurity term from slice 1 alone."""
        _, _, gradient, _ = _run(calls)
        a, b = GRADS[0], GRADS[1]
        expected = np.concatenate([a[:, :, 1], b[:, :, 1]], axis=0) / 2
        np.testing.assert_allclose(gradient[:, :, 1], expected)

    def test_penalty_slice_differs_from_the_pre_fix_value(self, calls):
        """Guards the assertion above against a fixture that cannot tell.

        If the impurity gradients happened to be zero in the penalty slice the
        test above would pass on an every-slice subtraction too, so pin the gap.
        """
        _, _, gradient, _ = _run(calls)
        a, b, c, d = GRADS
        pre_fix = np.concatenate([a[:, :, 1], b[:, :, 1]], axis=0) / 2 - 2 * np.concatenate(
            [c[:, :, 1], d[:, :, 1]], axis=0
        )
        assert not np.allclose(gradient[:, :, 1], pre_fix)


def test_hessian_slot_is_always_none(calls):
    _, _, _, hessian = _run(calls)
    assert hessian is None


def test_control_settings_are_restored(calls):
    """grape_coop rebinds rho_targ, rho_init, ens_corrs and the catalog while it works.

    MATLAB structs have copy-on-write value semantics and Python dicts do not,
    so grape_coop restores them in a `finally`.
    """
    spin_system, _, _, _ = _run(calls)
    np.testing.assert_array_equal(spin_system['control']['rho_targ'][0], np.array([1.0, 0.0]))
    np.testing.assert_array_equal(spin_system['control']['rho_init'][0], np.array([1.0, 0.0]))
    assert spin_system['control']['ens_corrs'] == []

    # grape_coop.m's ens_catalog call writes catalog and ens_sizes; the fixture
    # had neither, so the finally must DELETE them rather than leave a stale pair
    assert 'catalog' not in spin_system['control']
    assert 'ens_sizes' not in spin_system['control']


def test_an_absent_ens_corrs_is_deleted_rather_than_left_behind(calls):
    """The `elif 'ens_corrs' in ...: del` arm, which the fixture above cannot reach.

    `_spin_system()` supplies `'ens_corrs': []` so that `ens_catalog`'s
    mandatory-field grumble is satisfied, which sends the restore down the
    `if orig_ens_corrs is not None` arm every time. A caller that never set the
    field at all is the other case: `grape_coop` writes `['rho_ens']` into it
    partway through, so leaving it behind would hand the caller an ensemble
    correction it never asked for.
    """
    spin_system = _spin_system()
    del spin_system['control']['ens_corrs']

    phi_profile = np.zeros((2 * N_CHANNELS, NSTEPS))
    phi_profile[1, :] = 1.0
    grape_coop(phi_profile, spin_system, n_outputs=GrapeOutputs.GRADIENT)

    assert 'ens_corrs' not in spin_system['control']

    # The sibling delete arms, on the same never-set-by-the-caller path
    assert 'return_traj' not in spin_system['control']
    assert 'catalog' not in spin_system['control']
    assert 'ens_sizes' not in spin_system['control']


def test_the_impurity_catalog_is_rebuilt_before_the_last_two_runs(calls, monkeypatch):
    """The ens_catalog call after ens_corrs={'rho_ens'} -- without it, ensemble()'s grumble refuses the run.

    `rho_init`/`rho_targ` go from one entry to `numel(traj_data_a)` and
    `ens_corrs` becomes `['rho_ens']`, all three of which feed `ens_catalog`.
    The stored catalog has to move with them.
    """
    from spintropy.kernel.optimcon.wrappers import grape_phase as module

    seen: list = []
    inner = module.grape_phase

    def recording_grape_phase(profile, spin_system, n_outputs=GrapeOutputs.FIDELITY):
        control = spin_system['control']
        seen.append(
            (
                list(control['ens_corrs']),
                len(control['rho_init']),
                None if 'catalog' not in control else control['catalog'].copy(),
            )
        )
        return inner(profile, spin_system, n_outputs=n_outputs)

    monkeypatch.setattr(module, 'grape_phase', recording_grape_phase)
    _run(calls)

    # Calls a and b run on the untouched ensemble, with no catalog of our making
    assert seen[0][0] == [] and seen[0][2] is None
    assert seen[1][0] == [] and seen[1][2] is None

    # Calls c and d run on the impurity ensemble, with a catalog that matches it
    for corrs, n_states, catalog in seen[2:]:
        assert corrs == ['rho_ens']
        assert catalog is not None
        assert catalog.shape == (n_states, 6)


# ---------------------------------------------------------------------------
# Trajectory cost terms are refused
# ---------------------------------------------------------------------------
#
# grape_coop.m grumble, last check:
#
#     if strcmp(spin_system.control.fid_type,'average')||(~isempty(spin_system.control.traj_pen))
#         error('trajectory cost terms are not available in grape_coop.');


@pytest.mark.parametrize(
    'terms',
    [{'fid_type': 'average'}, {'traj_pen': [np.array([1.0, 0.0])]}, {'fid_type': 'average', 'traj_pen': [np.eye(2)]}],
    ids=['average', 'traj_pen', 'both'],
)
def test_trajectory_cost_terms_are_refused_before_any_grape_phase_call(calls, terms):
    phi_profile = np.zeros((2 * N_CHANNELS, NSTEPS))
    spin_system = _spin_system()
    spin_system['control'].update(terms)
    with pytest.raises(ValueError, match='^trajectory cost terms are not available in grape_coop.$'):
        grape_coop(phi_profile, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    assert calls == []


def test_the_point_to_point_check_comes_first():
    spin_system = _spin_system()
    spin_system['control']['rho_init'] = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    spin_system['control']['rho_targ'] = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    spin_system['control']['fid_type'] = 'average'
    with pytest.raises(ValueError, match='^this function only supports point-to-point transformations.$'):
        grape_coop(np.zeros((2 * N_CHANNELS, NSTEPS)), spin_system, n_outputs=GrapeOutputs.GRADIENT)


def test_the_even_control_count_check_comes_before_the_trajectory_one():
    spin_system = _spin_system()
    spin_system['control']['ncontrols'] = 3
    spin_system['control']['fid_type'] = 'average'
    with pytest.raises(ValueError, match='^grape_coop is phase-modulated, number of controls must be even.$'):
        grape_coop(np.zeros((3, NSTEPS)), spin_system, n_outputs=GrapeOutputs.GRADIENT)


def test_the_trajectory_refusal_comes_before_the_port_only_hessian_check():
    """The .m's grumble ends with this check; DIV 39af82073bf012bcec577d follows it in the Python grumble."""

    spin_system = _spin_system()
    spin_system['control']['fid_type'] = 'average'
    with pytest.raises(ValueError, match='^trajectory cost terms are not available in grape_coop.$'):
        grape_coop(np.zeros((2 * N_CHANNELS, NSTEPS)), spin_system, n_outputs=GrapeOutputs.HESSIAN)


@pytest.mark.parametrize('field', ['fid_type', 'traj_pen'])
def test_the_refusal_reads_both_fields_unconditionally(calls, field):
    spin_system = _spin_system()
    del spin_system['control'][field]
    with pytest.raises(KeyError, match=field):
        grape_coop(np.zeros((2 * N_CHANNELS, NSTEPS)), spin_system, n_outputs=GrapeOutputs.GRADIENT)


# ---------------------------------------------------------------------------
# The impurity projector is normalised
# ---------------------------------------------------------------------------
#
# grape_coop.m, Liouville branch of the projector block:
#
#     targ_norm=rho_targ'*rho_targ;
#     P_dirt=eye(numel(rho_targ))-rho_targ*rho_targ'/targ_norm;
#
# and a grumble check between the point-to-point and even-controls ones:
#
#     if norm(spin_system.control.rho_targ{1},'fro')==0
#         error('target state has zero norm.');
#     end
#
# The fake grape_phase above puts every final state at x = [0.1, 0.4] with
# fidelity [0.5, 0.25], so each expected value below is the closed form
# 2*(x - r*vdot(r, x)/vdot(r, r)) for the impurity sum and 0.5 - |that|^2 for
# fidelity[0], computed here independently of grape_coop.

FINAL_STATE = np.array([0.1, 0.4])


def _impurity_sum(target):
    """Twice the component of FINAL_STATE orthogonal to target, conjugating inner product."""
    r = np.asarray(target.toarray() if sps.issparse(target) else target).ravel()
    return 2 * (FINAL_STATE - r * np.vdot(r, FINAL_STATE) / np.vdot(r, r))


def _run_with_target(calls, target):
    """_run with rho_targ replaced; returns the fidelity and the impurity targets of calls c and d."""
    from spintropy.kernel.optimcon.wrappers import grape_phase as module

    seen: list = []
    inner = module.grape_phase

    def recording_grape_phase(profile, spin_system, n_outputs=GrapeOutputs.FIDELITY):
        seen.append([np.array(r, copy=True) for r in spin_system['control']['rho_targ']])
        return inner(profile, spin_system, n_outputs=n_outputs)

    phi_profile = np.zeros((2 * N_CHANNELS, NSTEPS))
    phi_profile[1, :] = 1.0
    spin_system = _spin_system()
    spin_system['control']['rho_targ'] = [target]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'grape_phase', recording_grape_phase)
        _, fidelity, _, _ = grape_coop(phi_profile, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    return fidelity, seen[2:]


def test_a_scaled_liouville_target_gives_the_unit_target_penalty(calls):
    """[3, 0] and [1, 0] span the same state, so the impurity penalty must agree.

    The unnormalised projector I - r*r' is not a projector unless |r| = 1, and
    gives -2.70 here; dividing by |r| rather than |r|^2 gives -0.30.
    """
    fid_scaled, _ = _run_with_target(calls, np.array([3.0, 0.0]))
    calls.clear()
    fid_unit, _ = _run_with_target(calls, np.array([1.0, 0.0]))
    np.testing.assert_allclose(fid_scaled[0], -0.14, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fid_scaled[0], fid_unit[0], rtol=0, atol=1e-12)
    assert fid_scaled[1] == 0.25


def test_a_scaled_two_component_target_gives_the_unit_target_impurity(calls):
    """[3, 4] against [0.6, 0.8]: kills a normaliser a one-hot target cannot see.

    max(|r|)^2 and sum(|r|)^2 both equal |r|^2 on a one-hot vector; here they
    give 0.2148 and 0.2590 where the answer is 0.3976.
    """
    fid_scaled, dirt_scaled = _run_with_target(calls, np.array([3.0, 4.0]))
    calls.clear()
    fid_unit, dirt_unit = _run_with_target(calls, np.array([0.6, 0.8]))
    np.testing.assert_allclose(fid_scaled[0], 0.3976, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fid_scaled[0], fid_unit[0], rtol=0, atol=1e-12)
    for dirt in (dirt_scaled, dirt_unit):
        np.testing.assert_allclose(dirt[0][0], [-0.256, 0.192], rtol=0, atol=1e-12)
        np.testing.assert_allclose(dirt[0][0], _impurity_sum(np.array([3.0, 4.0])), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    'target',
    [np.array([3j, 4.0]), sps.csc_matrix(np.array([[3j], [4.0]]))],
    ids=['dense', 'sparse-column'],
)
def test_the_impurity_is_the_component_orthogonal_to_a_complex_target(calls, target):
    """rho_targ'*rho_targ conjugates, and rho_targ*rho_targ' is r times r^H, not its transpose.

    The transposed projector outer(conj(r), r) leaves fidelity[0] unchanged for
    this real final state and conjugates the impurity, so only the impurity
    assertion catches it. r @ r without conjugation gives -2.5596, outer(r, r)
    gives 0.1864, and the unnormalised projector gives -243.98. The sparse column is
    the corpus case (`state_transfer_coop` passes a csc target); a normaliser
    taken on it before densifying, or the grumble's unsquared norm, gives -6.54.
    """
    fidelity, dirt = _run_with_target(calls, target)
    assert len(calls) == 4
    np.testing.assert_allclose(fidelity[0], 0.244, rtol=0, atol=1e-12)
    for impurity_targets in dirt:
        assert len(impurity_targets) == 1
        np.testing.assert_allclose(impurity_targets[0], [0.128 - 0.384j, 0.288 + 0.096j], rtol=0, atol=1e-12)
        np.testing.assert_allclose(impurity_targets[0], _impurity_sum(target), rtol=0, atol=1e-12)


def _explicit_zero_column():
    """A (2, 1) csc column that STORES a 0.0, so nnz == 1 while its norm is 0."""
    column = sps.csc_matrix((np.array([0.0]), (np.array([0]), np.array([0]))), shape=(2, 1))
    assert column.nnz == 1
    return column


@pytest.mark.parametrize(
    'target',
    [np.zeros(2), sps.csc_matrix((2, 1)), _explicit_zero_column()],
    ids=['dense', 'sparse-empty', 'sparse-stored-zero'],
)
def test_a_zero_liouville_target_is_refused_before_any_grape_phase_call(calls, target):
    """Without the refusal a zero Liouville target would run to completion with P_dirt = I."""
    phi_profile = np.zeros((2 * N_CHANNELS, NSTEPS))
    spin_system = _spin_system()
    spin_system['control']['rho_targ'] = [target]
    with pytest.raises(ValueError, match=r'^target state has zero norm\.$'):
        grape_coop(phi_profile, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    assert calls == []
    assert 'return_traj' not in spin_system['control']


def test_a_tiny_nonzero_target_is_accepted(calls):
    """MATLAB's ==0 is exact: a target of norm 1e-100 is a state, not a refusal."""
    fidelity, _ = _run_with_target(calls, np.array([1e-100, 0.0]))
    assert len(calls) == 4
    np.testing.assert_allclose(fidelity[0], -0.14, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    'target, fidelity_0, impurity',
    [
        (np.array([1.0, 1j]) / np.sqrt(2), 0.16, [0.1 + 0.4j, 0.4 - 0.1j]),
        (sps.csc_matrix(np.array([[1.0], [1j]])), 0.16, [0.1 + 0.4j, 0.4 - 0.1j]),
        (np.array([1j, 0.0]), -0.14, [0.0, 0.8]),
        (sps.csc_matrix(np.array([[0.0], [2j]])), 0.46, [0.2, 0.0]),
    ],
    ids=['dense-unsquarable', 'sparse-unsquarable', 'dense-imaginary', 'sparse-imaginary'],
)
def test_a_nonzero_complex_target_is_not_refused(calls, target, fidelity_0, impurity):
    """norm(x,'fro') is sqrt(sum(|x|^2)): it conjugates, and it reads the imaginary part.

    [1, 1j] has a non-conjugated square sum of exactly 0, and [1j, 0] has a real
    part of exactly 0. Both are states. MATLAB R2026a, evaluating grape_coop.m's
    grumble expression and projector lines on these targets and the fake's
    x = [0.1, 0.4], refused none of the four and printed these fidelities and
    impurities. A grumble that squares without conjugating refuses the first
    pair, and one that reads only the real part refuses the second.
    """
    fidelity, dirt = _run_with_target(calls, target)
    assert len(calls) == 4
    np.testing.assert_allclose(fidelity[0], fidelity_0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fidelity[0], 0.5 - np.linalg.norm(_impurity_sum(target)) ** 2, rtol=0, atol=1e-12)
    for impurity_targets in dirt:
        assert len(impurity_targets) == 1
        np.testing.assert_allclose(impurity_targets[0], impurity, rtol=0, atol=1e-12)
        np.testing.assert_allclose(impurity_targets[0], _impurity_sum(target), rtol=0, atol=1e-12)


def _target_recording_grape_phase(seen, hilb):
    """A grape_phase that records the targets of each call, with the MATLAB probes' final state."""

    def grape_phase(profile, spin_system, n_outputs=GrapeOutputs.FIDELITY):
        seen.append(list(spin_system['control']['rho_targ']))
        if hilb:
            forward = [np.eye(2), np.array([[0.1, 0.2], [0.3, 0.4]])]
        else:
            forward = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, 0.4]])
        gradient = np.ones((N_CHANNELS, NSTEPS, 1 + NPENTERMS))
        return [{'forward': forward}], np.array([0.5, 0.25]), gradient, None

    return grape_phase


@pytest.mark.parametrize(
    'target, formalism',
    [
        (np.array([1e-170, 0.0]), 'sphten-liouv'),
        (sps.csc_matrix(np.array([[1e-170], [0.0]])), 'sphten-liouv'),
        (1e-170 * np.eye(2), 'zeeman-hilb'),
    ],
    ids=['dense', 'sparse-column', 'hilbert'],
)
def test_an_underflowing_nonzero_target_is_accepted_and_carried_to_nan(monkeypatch, target, formalism):
    """grape_coop.m's grumble accepts a nonzero target whose squared norm underflows, and its body gives NaN.

    The grumble's norm(x,'fro') does not underflow: MATLAB R2026a prints 1e-170
    for [1e-170;0] and sparse([1e-170;0]), and 1.41421e-170 for 1e-170*eye(2),
    so none of the three is refused. The body's targ_norm, rho_targ'*rho_targ in
    Liouville space and hdot in Hilbert space, then underflows to 0. R2026a,
    evaluating the .m's own lines on these targets, formed an all-NaN P_dirt in
    Liouville space, and an all-NaN impurity in Hilbert space on the final
    state [0.1 0.2; 0.3 0.4] this fake returns, so the penalty, and with it
    fidelity(1), is NaN. np.linalg.norm and scipy.sparse.linalg.norm return 0
    for all three targets, and a grumble built on either refuses them
    (KEEP 15eb7411a44140affd7d86).
    """
    from spintropy.kernel.optimcon.wrappers import grape_phase as module

    seen: list = []
    hilb = formalism == 'zeeman-hilb'
    monkeypatch.setattr(module, 'grape_phase', _target_recording_grape_phase(seen, hilb))
    spin_system = _hilbert_spin_system() if hilb else _spin_system()
    spin_system['control']['rho_targ'] = [target]

    # The .m divides by the underflowed norm without a word, where numpy warns
    with np.errstate(divide='ignore', invalid='ignore'):
        _, fidelity, _, _ = grape_coop(np.zeros((2 * N_CHANNELS, NSTEPS)), spin_system, n_outputs=GrapeOutputs.GRADIENT)

    # Accepted: both experiments and both impurity runs are made
    assert len(seen) == 4

    # The impurity runs are given the all-NaN impurity the .m forms
    for impurity_targets in seen[2:]:
        assert len(impurity_targets) == 1
        assert np.all(np.isnan(impurity_targets[0]))

    # The NaN penalty reaches fidelity(1) and nothing else
    assert np.isnan(fidelity[0])
    assert fidelity[1] == 0.25


@pytest.mark.parametrize('exponent', range(150, 301, 10))
@pytest.mark.parametrize(
    'make_target',
    [
        lambda scale: np.array([scale, 0.0]),
        lambda scale: np.array([0.0, 1j * scale]),
        lambda scale: sps.csc_matrix(np.array([[0.0], [-scale]])),
    ],
    ids=['dense', 'dense-imaginary', 'sparse-column'],
)
def test_the_refusal_fires_only_when_every_entry_is_zero(calls, make_target, exponent):
    """A norm is zero exactly when every entry is, so norm(x,'fro')==0 refuses no nonzero target.

    That is an identity of the norm, and it holds for the .m's test at every
    scale down to the smallest normal double. Every target here has one entry
    of magnitude 10**-exponent, a normal double, and none may be refused,
    whether or not its square underflows.
    """
    target = make_target(10.0**-exponent)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        _run_with_target(calls, target)
    assert len(calls) == 4


@pytest.mark.parametrize(
    'target',
    [np.array([np.nan, 0.0]), sps.csc_matrix(np.array([[np.nan], [0.0]]))],
    ids=['dense', 'sparse-column'],
)
def test_a_nan_target_is_not_refused(calls, target):
    """norm([NaN;0],'fro')==0 is false, so grape_coop.m's grumble lets a NaN target through.

    MATLAB R2026a printed 0 for that comparison. The scaled norm grape_coop takes
    refuses a non-finite argument with a ValueError of its own unless it is told
    not to check (check_finite=False), and the .m raises nothing here. Past the
    grumble the NaN runs through the projector into fidelity(1).
    """
    fidelity, _ = _run_with_target(calls, target)
    assert len(calls) == 4
    assert np.isnan(fidelity[0])
    assert fidelity[1] == 0.25


@pytest.mark.parametrize(
    'control, n_rows, n_outputs, message',
    [
        (
            {'rho_init': [np.array([1.0, 0.0])] * 2, 'rho_targ': [np.zeros(2), np.array([1.0, 0.0])]},
            2 * N_CHANNELS,
            GrapeOutputs.GRADIENT,
            r'^this function only supports point-to-point transformations\.$',
        ),
        ({'ncontrols': 3}, 3, GrapeOutputs.GRADIENT, r'^target state has zero norm\.$'),
        ({'fid_type': 'average'}, 2 * N_CHANNELS, GrapeOutputs.GRADIENT, r'^target state has zero norm\.$'),
        ({}, 2 * N_CHANNELS, GrapeOutputs.HESSIAN, r'^target state has zero norm\.$'),
    ],
    ids=['after-point-to-point', 'before-even-controls', 'before-trajectory', 'before-port-only-hessian'],
)
def test_the_zero_norm_refusal_sits_where_the_m_puts_it(calls, control, n_rows, n_outputs, message):
    """point-to-point, then zero norm, then even controls, then trajectory, then DIV 39af82073bf012bcec577d."""
    spin_system = _spin_system()
    spin_system['control']['rho_targ'] = [np.zeros(2)]
    spin_system['control'].update(control)
    with pytest.raises(ValueError, match=message):
        grape_coop(np.zeros((n_rows, NSTEPS)), spin_system, n_outputs=n_outputs)
    assert calls == []


@pytest.mark.parametrize('target', [np.zeros((2, 2)), sps.csc_matrix((2, 2))], ids=['dense', 'sparse'])
def test_a_zero_hilbert_target_is_refused_by_the_grumble(calls, target):
    """The grumble refuses a zero Hilbert target, ahead of the even-controls check.

    With an odd control count, a zero-norm check in the body would never be
    reached: the grumble's even-controls message would come first.
    """
    spin_system = _spin_system()
    spin_system['bas']['formalism'] = 'zeeman-hilb'
    spin_system['control']['rho_targ'] = [target]
    spin_system['control']['ncontrols'] = 3
    with pytest.raises(ValueError, match=r'^target state has zero norm\.$'):
        grape_coop(np.zeros((3, NSTEPS)), spin_system, n_outputs=GrapeOutputs.GRADIENT)
    assert calls == []


def _sphten_control_system(scale):
    """The oracle's tiny cooperative-control fixture, with the target scaled before optimcon().

    A copy of `_local_sphten_control_system` in
    `src/spintropy/tests/kernel/test_dynamic_optimcon_remaining.py`, kept local
    rather than imported across test modules. `optimcon()` stores `rho_targ`
    without normalising it, so the scale reaches grape_coop.
    """
    from spintropy import optimcon

    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': [], 'scratch': 'tmp'},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': 'sphten-liouv', 'basis': np.array([[0], [1]])},
        'comp': {'isotopes': ['E']},
    }
    control = {
        'isotopes': ['E'],
        'channels': np.array([1, 1]),
        'operators': [np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0, -1j], [1j, 0]])],
        'rho_init': [np.array([1.0, 0.2])],
        'rho_targ': [scale * np.array([0.3, 1.0])],
        'pwr_levels': 1,
        'pulse_dt': np.array([0.02, 0.03]),
        'drifts': [[sps.csc_matrix((2, 2))]],
        'method': 'lbfgs',
        'max_iter': 0,
        'penalties': ['none'],
        'p_weights': 0,
        'l_bound': -100,
        'u_bound': 100,
        'plotting': ['correlation_order'],
        'amplitudes': np.array([4.0, 5.0]),
    }
    return optimcon(spin_system, control)


def test_the_impurity_terms_do_not_depend_on_the_target_scale_through_the_real_grape_phase(monkeypatch):
    """The scale invariance of the normalised projector, reached through real propagation.

    fidelity_a and fidelity_b are linear in the target, so the whole fidelity
    is not scale-invariant. The impurity penalty (their mean minus the returned
    fidelity[0]) and the impurity gradient (their mean gradient minus the
    returned slice 0) are functions of the projected state alone, and must not
    move when the target is tripled. The oracle target [0.3, 1.0] has squared
    norm 1.09, so an unnormalised projector is wrong even at scale 1.
    """
    from spintropy.kernel.optimcon.wrappers import grape_phase as module

    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    inner = module.grape_phase
    phi_pair = np.array([[0.2, -0.3], [-0.1, 0.4]])

    def impurity_terms(scale):
        seen: list = []

        def recording_grape_phase(profile, spin_system, n_outputs=GrapeOutputs.FIDELITY):
            answer = inner(profile, spin_system, n_outputs=n_outputs)
            seen.append((np.array(answer[1], copy=True), np.array(answer[2], copy=True)))
            return answer

        spin_system = _sphten_control_system(scale)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(module, 'grape_phase', recording_grape_phase)
            _, fidelity, gradient, _ = grape_coop(phi_pair, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        assert len(seen) == 4
        (fid_a, grad_a), (fid_b, grad_b) = seen[0], seen[1]
        penalty = (fid_a[0] + fid_b[0]) / 2 - fidelity[0]
        impurity_gradient = np.concatenate([grad_a[:, :, 0], grad_b[:, :, 0]], axis=0) / 2 - gradient[:, :, 0]
        return penalty, impurity_gradient

    penalty_1, gradient_1 = impurity_terms(1.0)
    penalty_3, gradient_3 = impurity_terms(3.0)
    assert penalty_1 > 1e-6
    assert np.max(np.abs(gradient_1)) > 1e-6
    assert penalty_3 == pytest.approx(penalty_1, rel=1e-10)
    np.testing.assert_allclose(gradient_3, gradient_1, rtol=1e-10, atol=0)


# ---------------------------------------------------------------------------
# The impurity runs use a real linear overlap
# ---------------------------------------------------------------------------
#
# grape_coop.m, after the rho_init replication and before ens_corrs:
#
#     % The squared impurity norm requires a real linear overlap
#     spin_system.control.fidelity='real';
#
# d||dirt||^2/dphi = 2 Re<dirt|d rho>, which is the 'real' fidelity's derivative with
# the impurity as its target. Under 'square' the two impurity runs would return the
# derivative of |<dirt|rho>|^2 instead, which test_coop_gradient.m's
# `square h=...` checks catch.


def _hilbert_spin_system():
    """_spin_system() in zeeman-hilb, with density-matrix states."""
    spin_system = _spin_system()
    spin_system['bas']['formalism'] = 'zeeman-hilb'
    spin_system['control']['rho_init'] = [np.array([[0.5, 0.0], [0.0, -0.5]])]
    spin_system['control']['rho_targ'] = [np.array([[0.0, 0.5], [0.5, 0.0]])]
    return spin_system


def _fidelity_recording_grape_phase(seen, hilb):
    """A grape_phase that records the fidelity measure each call is made under."""

    def grape_phase(profile, spin_system, n_outputs=GrapeOutputs.FIDELITY):
        seen.append(spin_system['control'].get('fidelity'))
        if hilb:
            forward = [np.eye(2), np.array([[0.1, 0.2], [0.3, 0.4]])]
        else:
            forward = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, 0.4]])
        gradient = np.ones((N_CHANNELS, NSTEPS, 1 + NPENTERMS))
        return [{'forward': forward}], np.array([0.5, 0.25]), gradient, None

    return grape_phase


@pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-hilb'])
@pytest.mark.parametrize('fidelity', ['square', 'imag', 'real'])
def test_the_impurity_runs_use_a_real_overlap(monkeypatch, formalism, fidelity):
    """The two primary runs keep the caller's measure; the two impurity runs use 'real'."""
    from spintropy.kernel.optimcon.wrappers import grape_phase as module

    seen: list = []
    hilb = formalism == 'zeeman-hilb'
    monkeypatch.setattr(module, 'grape_phase', _fidelity_recording_grape_phase(seen, hilb))
    spin_system = _hilbert_spin_system() if hilb else _spin_system()
    spin_system['control']['fidelity'] = fidelity
    phi_profile = np.zeros((2 * N_CHANNELS, NSTEPS))
    grape_coop(phi_profile, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    assert seen == [fidelity, fidelity, 'real', 'real']


def test_the_fidelity_setting_is_restored(monkeypatch):
    """The caller's measure comes back after the call, and an absent one stays absent."""
    from spintropy.kernel.optimcon.wrappers import grape_phase as module

    seen: list = []
    monkeypatch.setattr(module, 'grape_phase', _fidelity_recording_grape_phase(seen, False))
    phi_profile = np.zeros((2 * N_CHANNELS, NSTEPS))

    # A caller that chose a measure gets it back
    spin_system = _spin_system()
    spin_system['control']['fidelity'] = 'square'
    grape_coop(phi_profile, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    assert spin_system['control']['fidelity'] == 'square'

    # A caller that never set one is not handed the 'real' written partway through
    spin_system = _spin_system()
    grape_coop(phi_profile, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    assert 'fidelity' not in spin_system['control']
    assert seen[-2:] == ['real', 'real']


class ImpurityRunFailed(Exception):
    """Raised by the stand-in grape_phase on its third call, the first impurity run."""


@pytest.mark.parametrize('caller', ['square', None], ids=['square', 'absent'])
def test_the_fidelity_setting_is_restored_when_an_impurity_run_raises(monkeypatch, caller):
    """The restore sits in the finally, so an exception does not leave the caller holding 'real'.

    MATLAB changes only its by-value copy of the structure, whether or not the call
    completes. The third grape_phase call is the first impurity run, made after
    grape_coop has written 'real', and it raises.
    """
    from spintropy.kernel.optimcon.wrappers import grape_phase as module

    seen: list = []
    recording = _fidelity_recording_grape_phase(seen, False)

    def failing_grape_phase(profile, spin_system, n_outputs=GrapeOutputs.FIDELITY):
        answer = recording(profile, spin_system, n_outputs=n_outputs)
        if len(seen) == 3:
            raise ImpurityRunFailed()
        return answer

    monkeypatch.setattr(module, 'grape_phase', failing_grape_phase)
    spin_system = _spin_system()
    if caller is not None:
        spin_system['control']['fidelity'] = caller
    with pytest.raises(ImpurityRunFailed):
        grape_coop(np.zeros((2 * N_CHANNELS, NSTEPS)), spin_system, n_outputs=GrapeOutputs.GRADIENT)

    # Reachability: the call that raised ran under the 'real' grape_coop wrote
    assert seen == [caller, caller, 'real']

    # A caller's measure comes back, and an absent one stays absent
    if caller is None:
        assert 'fidelity' not in spin_system['control']
    else:
        assert spin_system['control']['fidelity'] == caller


# ---------------------------------------------------------------------------
# Each pulse is given its own rows of the freeze mask
# ---------------------------------------------------------------------------
#
# grape_coop.m, after the phase profiles are extracted:
#
#     freeze_a=spin_system.control.freeze; freeze_b=freeze_a;
#     if ~isempty(freeze_a)
#         freeze_a=freeze_a(1:n_channels,:);
#         freeze_b=freeze_b((n_channels+1):end,:);
#     end
#
# and spin_system.control.freeze=freeze_a, or freeze_b, before each of the four
# grape_phase calls. Given the whole mask, two row blocks deep, grape_phase would
# double it to Cartesian rows against a single pulse's waveform, so any
# non-empty mask would fail or be misapplied.


def _freeze_recording_grape_phase(seen, n_channels):
    """A grape_phase that records the freeze mask each call is given, and returns n_channels gradient rows."""

    def grape_phase(profile, spin_system, n_outputs=GrapeOutputs.FIDELITY):
        seen.append(spin_system['control']['freeze'])
        traj_data = [{'forward': np.array([[0.0, 0.0, 0.1], [0.0, 0.0, 0.4]])}]
        gradient = np.ones((n_channels, NSTEPS, 1 + NPENTERMS))
        return traj_data, np.array([0.5, 0.25]), gradient, None

    return grape_phase


def test_each_pulse_is_given_its_own_row_block_of_the_freeze_mask(monkeypatch):
    """Calls a and c are given the first n_channels rows of the mask, calls b and d the rest.

    Two channels per pulse, so the two row blocks differ from a split into
    alternate rows and from a swapped one.
    """
    from spintropy.kernel.optimcon.wrappers import grape_phase as module

    seen: list = []
    monkeypatch.setattr(module, 'grape_phase', _freeze_recording_grape_phase(seen, 2))
    spin_system = _spin_system()
    spin_system['control']['ncontrols'] = 4
    # fmt: off
    mask = np.array([[True,  False, False],
                     [False, True,  False],
                     [False, False, True ],
                     [True,  True,  False]])
    # fmt: on
    spin_system['control']['freeze'] = mask
    grape_coop(np.zeros((4, NSTEPS)), spin_system, n_outputs=GrapeOutputs.GRADIENT)

    # The primary runs, then the impurity runs, each with its own pulse's rows
    assert len(seen) == 4
    for call in (0, 2):
        np.testing.assert_array_equal(seen[call], mask[:2, :])
    for call in (1, 3):
        np.testing.assert_array_equal(seen[call], mask[2:, :])


def test_an_empty_freeze_mask_reaches_every_call_empty(monkeypatch):
    """An empty mask is not split: both pulses keep it, and it freezes nothing."""
    from spintropy.kernel.optimcon.wrappers import grape_phase as module

    seen: list = []
    monkeypatch.setattr(module, 'grape_phase', _freeze_recording_grape_phase(seen, N_CHANNELS))
    spin_system = _spin_system()
    grape_coop(np.zeros((2 * N_CHANNELS, NSTEPS)), spin_system, n_outputs=GrapeOutputs.GRADIENT)
    assert len(seen) == 4
    for mask in seen:
        assert np.size(mask) == 0


@pytest.mark.parametrize(
    'mask',
    [np.array([[True, False, False], [False, False, True]]), np.array([], dtype=bool)],
    ids=['partial', 'empty'],
)
def test_the_freeze_mask_is_restored(calls, mask):
    """grape_coop.m changes only its own copy of the structure; grape_coop puts the caller's mask back."""
    spin_system = _spin_system()
    spin_system['control']['freeze'] = mask
    grape_coop(np.zeros((2 * N_CHANNELS, NSTEPS)), spin_system, n_outputs=GrapeOutputs.GRADIENT)
    assert len(calls) == 4
    assert spin_system['control']['freeze'] is mask


def test_the_freeze_mask_is_restored_when_an_impurity_run_raises(monkeypatch):
    """The restore sits in the finally, so an exception does not leave the caller holding one pulse's rows."""
    from spintropy.kernel.optimcon.wrappers import grape_phase as module

    seen: list = []
    recording = _freeze_recording_grape_phase(seen, N_CHANNELS)

    def failing_grape_phase(profile, spin_system, n_outputs=GrapeOutputs.FIDELITY):
        answer = recording(profile, spin_system, n_outputs=n_outputs)
        if len(seen) == 3:
            raise ImpurityRunFailed()
        return answer

    monkeypatch.setattr(module, 'grape_phase', failing_grape_phase)
    spin_system = _spin_system()
    mask = np.array([[True, False, False], [False, False, True]])
    spin_system['control']['freeze'] = mask
    with pytest.raises(ImpurityRunFailed):
        grape_coop(np.zeros((2 * N_CHANNELS, NSTEPS)), spin_system, n_outputs=GrapeOutputs.GRADIENT)

    # Reachability: the call that raised was given the first pulse's row
    np.testing.assert_array_equal(seen[2], mask[:1, :])
    assert spin_system['control']['freeze'] is mask


def test_the_freeze_field_is_read_unconditionally(calls):
    """grape_coop.m reads spin_system.control.freeze whether or not a mask was given; optimcon() always stores one."""
    spin_system = _spin_system()
    del spin_system['control']['freeze']
    with pytest.raises(KeyError, match='freeze'):
        grape_coop(np.zeros((2 * N_CHANNELS, NSTEPS)), spin_system, n_outputs=GrapeOutputs.GRADIENT)
    assert calls == []
    assert 'freeze' not in spin_system['control']
    assert 'return_traj' not in spin_system['control']


@pytest.mark.parametrize('complement', [False, True], ids=['mask', 'complement'])
def test_a_partial_mask_zeros_only_its_own_coordinates_through_the_real_grape_phase(monkeypatch, complement):
    """Freezing changes no objective, zeroes exactly the frozen phase derivatives, and leaves the others.

    The mask freezes the first step of pulse a and the last step of pulse b, or
    their complement, as test_coop_gradient.m's masks 2 and 3 do, and both
    calls run on the oracle's two-state fixture. Were the whole two-row mask to
    reach grape_phase, it would double it to four Cartesian rows against a
    two-row single-pulse waveform, and the call would raise.
    """
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    phi_pair = np.array([[0.2, -0.3], [-0.1, 0.4]])
    spin_system = _sphten_control_system(1.0)
    _, fidelity, gradient, _ = grape_coop(phi_pair, spin_system, n_outputs=GrapeOutputs.GRADIENT)

    # The frozen coordinates have derivatives to zero
    freeze = np.zeros(phi_pair.shape, dtype=bool)
    freeze[0, 0] = True
    freeze[1, -1] = True
    if complement:
        freeze = ~freeze
    assert np.all(np.abs(gradient[:, :, 0][freeze]) > 1e-6)

    # The same call with each pulse's own coordinates frozen
    spin_system['control']['freeze'] = freeze
    _, masked_fidelity, masked_gradient, _ = grape_coop(phi_pair, spin_system, n_outputs=GrapeOutputs.GRADIENT)
    np.testing.assert_array_equal(masked_fidelity, fidelity)
    np.testing.assert_array_equal(masked_gradient[:, :, 0][freeze], 0)
    np.testing.assert_allclose(masked_gradient[:, :, 0][~freeze], gradient[:, :, 0][~freeze], rtol=1e-12, atol=0)
    assert spin_system['control']['freeze'] is freeze


def _two_channel_control_system():
    """The oracle's one-spin fixture driven by two phase channels per pulse.

    Four control operators, X, Y, X and Y, so each pulse's phase profile has
    two rows, each with an amplitude profile of its own, and grape_coop's row
    blocks are two rows deep. Every phase coordinate then has a derivative of its own.
    """
    from spintropy import optimcon

    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': [], 'scratch': 'tmp'},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': 'sphten-liouv', 'basis': np.array([[0], [1]])},
        'comp': {'isotopes': ['E']},
    }
    sigma_x = np.array([[0.0, 1.0], [1.0, 0.0]])
    sigma_y = np.array([[0, -1j], [1j, 0]])
    control = {
        'isotopes': ['E'],
        'channels': np.array([1, 1, 1, 1]),
        'operators': [sigma_x, sigma_y, sigma_x, sigma_y],
        'rho_init': [np.array([1.0, 0.2])],
        'rho_targ': [np.array([0.3, 1.0])],
        'pwr_levels': 1,
        'pulse_dt': np.array([0.02, 0.03, 0.025]),
        'drifts': [[sps.csc_matrix((2, 2))]],
        'method': 'lbfgs',
        'max_iter': 0,
        'penalties': ['none'],
        'p_weights': 0,
        'l_bound': -100,
        'u_bound': 100,
        'plotting': ['correlation_order'],
        'amplitudes': np.array([[4.0, 5.0, 3.0], [2.0, 3.5, 4.5]]),
    }
    return optimcon(spin_system, control)


def test_two_channel_pulses_freeze_their_own_row_blocks_against_centred_differences(monkeypatch):
    """Frozen phase derivatives are zero and free ones match centred differences of the objective.

    An identity, independent of how grape_coop assembles the gradient: the
    derivative of fidelity[0] with respect to each free phase coordinate is
    estimated by centred differences of the unmasked objective, which freezing
    must not change. With two channels per pulse the mask's rows 0 and 1 belong
    to pulse a and rows 2 and 3 to pulse b, so a split into alternate rows or
    swapped blocks zeroes the wrong coordinates. The partition identity, that
    the gradients under a mask and under its complement add up to the unmasked
    gradient, holds as well.
    """
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    phi_quad = np.array([[0.2, -0.3, 0.5], [-0.1, 0.4, 0.15], [0.35, -0.25, 0.05], [0.6, 0.1, -0.45]])
    spin_system = _two_channel_control_system()
    _, fidelity, gradient, _ = grape_coop(phi_quad, spin_system, n_outputs=GrapeOutputs.GRADIENT)

    # Centred differences of the cooperative objective, one coordinate at a time
    step_size = 1e-5
    fd_grad = np.zeros(phi_quad.shape)
    for row in range(phi_quad.shape[0]):
        for col in range(phi_quad.shape[1]):
            plus = phi_quad.copy()
            minus = phi_quad.copy()
            plus[row, col] += step_size
            minus[row, col] -= step_size
            _, fid_plus, _, _ = grape_coop(plus, spin_system, n_outputs=GrapeOutputs.GRADIENT)
            _, fid_minus, _, _ = grape_coop(minus, spin_system, n_outputs=GrapeOutputs.GRADIENT)
            fd_grad[row, col] = (fid_plus[0] - fid_minus[0]) / (2 * step_size)
    np.testing.assert_allclose(gradient[:, :, 0], fd_grad, rtol=0, atol=1e-7)
    assert np.all(np.abs(fd_grad) > 1e-4)

    # One frozen step on each row, a different step on every row of a block
    # fmt: off
    freeze = np.array([[True,  False, False],
                       [False, True,  False],
                       [False, False, True ],
                       [True,  True,  False]])
    # fmt: on
    masked = {}
    for name, mask in (('mask', freeze), ('complement', ~freeze)):
        spin_system['control']['freeze'] = mask
        _, masked_fidelity, masked_gradient, _ = grape_coop(phi_quad, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        np.testing.assert_array_equal(masked_fidelity, fidelity)
        np.testing.assert_array_equal(masked_gradient[:, :, 0][mask], 0)
        np.testing.assert_allclose(masked_gradient[:, :, 0][~mask], fd_grad[~mask], rtol=0, atol=1e-7)
        masked[name] = masked_gradient[:, :, 0]

    # A mask and its complement partition the unmasked gradient
    np.testing.assert_allclose(masked['mask'] + masked['complement'], gradient[:, :, 0], rtol=1e-12, atol=0)
