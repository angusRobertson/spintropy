"""The Cartesian freeze mask, its restore, and the phase Hessian.

Target: src/spintropy/kernel/optimcon/wrappers/grape_phase.py

`grape_phase` works in polar coordinates and delegates the physics to
`grape_xy`, which works in Cartesians. A `control.freeze` mask indexes control
CHANNELS, and each polar channel becomes TWO Cartesian channels, so the mask has
to be doubled row-wise before the inner call and put back afterwards. MATLAB
gets the second half for free -- `spin_system` is a struct with copy-on-write
value semantics, so the callee's edit is invisible to the caller. A Python dict
is a reference, so `grape_phase` doubles the mask, calls, and restores in a
`finally`, anchored `# DIV: c05a9f37e1b8d426af7031`.

`grape_xy` is faked here rather than simulated. What is under test is the mask
arithmetic and the restore around it; a real propagator would add minutes and
would not make the assertion sharper. The fake is bound onto the module that
DEFINES `grape_xy`, because `grape_phase`'s own `from spintropy import grape_xy`
resolves through `spintropy.__getattr__`, which caches nothing (see
`src/spintropy/_lazy.py`).

The phase Hessian is pinned two ways. Against an identity: with `grape_xy`
faked to return a chosen Cartesian gradient and Hessian, the phase Hessian must
be the chain rule `J' * H_xy * J + diag(-(x .* Dx + y .* Dy))`, where `J` is the
Jacobian of the Cartesian waveform with respect to the phases, both vectorised
column-major as MATLAB's `(:)` does. And against physics: on the two-track
Hilbert-space fixture of `test_dynamic_optimcon_remaining.m` at Spinach
`3ffb2a3b`, every column of the analytic Hessian must match centred finite
differences of the gradient. Both pin the row-side and column-side waveforms of
each cross-channel block, and the final `hess_reorder` into column-major order.

Coverage: SCOPE31-PARTIAL -- this pins the freeze translation, its emptiness
predicate and its restore, and the phase Hessian. The `_grumble` clauses are not
covered, and the gradient level is checked against finite differences of the
fidelity only in `src/spintropy/tests/kernel/test_dynamic_optimcon_remaining.py`.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import grape_phase, optimcon, pauli
from spintropy.kernel.optimcon.output_levels import GrapeOutputs

N_CHANNELS = 2
NSTEPS = 3

# fmt: off
FREEZE = np.array([[True,  False, True],
                   [False, True,  False]])

# Each polar channel becomes two Cartesian ones, so every row appears twice
FREEZE_XY = np.array([[True,  False, True],
                      [True,  False, True],
                      [False, True,  False],
                      [False, True,  False]])
# fmt: on


def _spin_system(freeze='unset'):
    """Smallest object `grape_phase`'s `_grumble` will accept.

    `freeze='unset'` leaves the key out altogether, which is the state a
    hand-built `control` dictionary is in and which `.get()` exists for.
    """
    control = {
        'ncontrols': 2 * N_CHANNELS,
        'amplitudes': np.ones((N_CHANNELS, NSTEPS)),
        'penalties': [],
        'integrator': 'rectangle',
        'pulse_nsteps': NSTEPS,
    }
    if not isinstance(freeze, str):
        control['freeze'] = freeze
    return {'control': control}


@pytest.fixture
def seen(monkeypatch):
    """Record `control['freeze']` as `grape_xy` sees it, per call."""
    from spintropy.kernel.optimcon.wrappers import grape_xy as module

    record: list = []

    def fake_grape_xy(waveform, spin_system, n_outputs=GrapeOutputs.FIDELITY):
        record.append(spin_system['control'].get('freeze'))
        return [{'forward': None}], np.array([0.5]), None, None

    monkeypatch.setattr(module, 'grape_xy', fake_grape_xy)
    return record


def _run(spin_system):
    phi_profile = np.zeros((N_CHANNELS, NSTEPS))
    return grape_phase(phi_profile, spin_system, n_outputs=GrapeOutputs.FIDELITY)


class TestTheFreezeMaskReachesGrapeXyDoubled:
    def test_each_polar_row_becomes_two_cartesian_rows(self, seen):
        _run(_spin_system(FREEZE))
        assert len(seen) == 1
        np.testing.assert_array_equal(seen[0], FREEZE_XY)

    def test_the_doubled_mask_is_boolean(self, seen):
        """`grape_xy` indexes with it, so an integer mask would select rows."""
        _run(_spin_system(FREEZE))
        assert seen[0].dtype == np.bool_

    def test_an_integer_mask_is_converted_rather_than_passed_through(self, seen):
        """A caller that wrote 1/0 gets the doubled BOOLEAN mask, not an int array.

        Measured: this is carried by the `.astype(bool)` on the `kron`, not by
        the `np.asarray(orig_freeze, dtype=bool)` above it -- removing that
        `dtype=bool` alone leaves all ten tests here green.
        """
        _run(_spin_system([[1, 0, 1], [0, 1, 0]]))
        assert seen[0].dtype == np.bool_
        np.testing.assert_array_equal(seen[0], FREEZE_XY)

    def test_an_undoubled_mask_would_be_visibly_different(self):
        """Guards the assertions above against a fixture that cannot tell."""
        assert FREEZE_XY.shape == (2 * N_CHANNELS, NSTEPS)
        assert FREEZE.shape != FREEZE_XY.shape


class TestTheEmptinessPredicate:
    def test_a_missing_freeze_key_leaves_the_field_absent(self, seen):
        """`.get()`, not `[...]`: the `.m` can rely on `optimcon.m` always writing it."""
        spin_system = _spin_system()
        _run(spin_system)
        assert seen[0] is None
        assert 'freeze' not in spin_system['control']

    def test_an_empty_freeze_is_passed_through_untouched(self, seen):
        """`np.size(...) > 0` is the second half of `~isempty`.

        Without it the empty mask would be kron'd to `(2, 0)` and handed on as
        a two-row mask over zero time points.
        """
        empty = np.array([], dtype=bool)
        spin_system = _spin_system(empty)
        _run(spin_system)
        assert seen[0] is empty
        assert seen[0].shape == (0,)

    def test_a_none_freeze_is_passed_through_untouched(self, seen):
        spin_system = _spin_system(None)
        _run(spin_system)
        assert seen[0] is None


class TestTheRestore:
    def test_the_caller_gets_its_own_mask_object_back(self, seen):
        """Identity, not equality: MATLAB's callee cannot mutate the caller's struct."""
        spin_system = _spin_system(FREEZE)
        _run(spin_system)
        assert spin_system['control']['freeze'] is FREEZE

    def test_the_mask_is_restored_when_grape_xy_raises(self, monkeypatch):
        """The restore is in a `finally`, so an exception must not leave it doubled."""
        from spintropy.kernel.optimcon.wrappers import grape_xy as module

        def exploding_grape_xy(waveform, spin_system, n_outputs=GrapeOutputs.FIDELITY):
            raise RuntimeError('boom')

        monkeypatch.setattr(module, 'grape_xy', exploding_grape_xy)
        spin_system = _spin_system(FREEZE)
        with pytest.raises(RuntimeError, match='boom'):
            _run(spin_system)
        assert spin_system['control']['freeze'] is FREEZE

    def test_the_mask_is_restored_on_the_bad_n_outputs_path(self, seen):
        """`n_outputs` is validated inside the `try`, after the mask was doubled."""
        spin_system = _spin_system(FREEZE)
        phi_profile = np.zeros((N_CHANNELS, NSTEPS))
        with pytest.raises(ValueError, match='n_outputs must be 2, 3, or 4.'):
            grape_phase(phi_profile, spin_system, n_outputs=99)
        assert spin_system['control']['freeze'] is FREEZE


# fmt: off
# The two-track fixture of Spinach at 3ffb2a3b: amplitudes and phases, one row per track
AMPLITUDES_TWO = np.array([[5.0, 6.0, 7.0],
                           [3.0, 4.0, 5.0]])
PHI_TWO = np.array([[ 0.2, -0.4,  0.7],
                    [-0.3,  0.5, -0.2]])
# fmt: on


def _hessian_system(amplitudes, npenterms):
    """Smallest `spin_system` the HESSIAN level accepts, with `npenterms` penalties."""

    n_channels, nsteps = amplitudes.shape
    control = {
        'ncontrols': 2 * n_channels,
        'amplitudes': amplitudes,
        'penalties': ['NS'] * npenterms,
        'integrator': 'rectangle',
        'pulse_nsteps': nsteps,
    }
    return {'control': control}


def _fake_cartesian(monkeypatch, grad_xy, hess_xy):
    """Make `grape_xy` hand back this Cartesian gradient and Hessian.

    Copies, because `grape_phase` reorders the Cartesian Hessian in place and the
    reference below must see the array as `grape_xy` returned it.
    """

    from spintropy.kernel.optimcon.wrappers import grape_xy as module

    def fake_grape_xy(waveform, spin_system, n_outputs=GrapeOutputs.FIDELITY):
        fidelity = np.zeros(grad_xy.shape[2])
        return [{'forward': None}], fidelity, grad_xy.copy(), hess_xy.copy()

    monkeypatch.setattr(module, 'grape_xy', fake_grape_xy)


def _chain_rule(amplitudes, phi_profile, grad_xy, hess_xy):
    """The phase Hessian by the chain rule, independently of `cartesian2polar`.

    `x = a cos(phi)` and `y = a sin(phi)` give `dx/dphi = -y`, `dy/dphi = x`,
    `d2x/dphi2 = -x` and `d2y/dphi2 = -y`, on the diagonal only. The Cartesian
    Hessian is indexed as MATLAB's `grape_xy` returns it, the column-major
    vectorisation of the `(2*n_channels, nsteps)` waveform (row `2c` is channel
    `c`'s X, row `2c+1` its Y). The answer is indexed as `phi_profile(:)`.
    """

    n_channels, nsteps = phi_profile.shape
    x = amplitudes * np.cos(phi_profile)
    y = amplitudes * np.sin(phi_profile)

    # Jacobian of the column-major Cartesian vector by the column-major phase vector
    J = np.zeros((2 * n_channels * nsteps, n_channels * nsteps))
    for c in range(n_channels):
        for t in range(nsteps):
            J[2 * c + 2 * n_channels * t, c + n_channels * t] = -y[c, t]
            J[2 * c + 1 + 2 * n_channels * t, c + n_channels * t] = x[c, t]

    # One slice per penalty term
    answer = np.zeros((phi_profile.size, phi_profile.size, grad_xy.shape[2]))
    for m in range(grad_xy.shape[2]):
        curvature = -(x * grad_xy[0::2, :, m] + y * grad_xy[1::2, :, m])
        answer[:, :, m] = J.T @ hess_xy[:, :, m] @ J + np.diag(curvature.ravel(order='F'))
    return answer


def _random_cartesian(n_channels, nsteps, npenterms, seed, symmetric=False):
    """A random Cartesian gradient and Hessian of the shapes `grape_xy` returns."""

    rng = np.random.default_rng(seed)
    nvars = 2 * n_channels * nsteps
    grad_xy = rng.standard_normal((2 * n_channels, nsteps, npenterms + 1))
    hess_xy = rng.standard_normal((nvars, nvars, npenterms + 1))
    if symmetric:
        hess_xy = hess_xy + hess_xy.transpose(1, 0, 2)
    return grad_xy, hess_xy


def _phase_hessian(amplitudes, phi_profile, npenterms):
    spin_system = _hessian_system(amplitudes, npenterms)
    _, _, _, hessian = grape_phase(phi_profile, spin_system, n_outputs=GrapeOutputs.HESSIAN)
    return hessian


class TestThePhaseHessianIsTheChainRule:
    """`J' * H_xy * J + diag(curvature)`, column-major, for any Cartesian input."""

    @pytest.mark.parametrize('n_channels', [1, 2, 3])
    def test_every_element_of_every_penalty_slice(self, monkeypatch, n_channels):
        """A non-symmetric Cartesian Hessian, so that `Dxy` and `Dyx` cannot be swapped."""

        rng = np.random.default_rng(55)
        nsteps = 4
        amplitudes = rng.uniform(0.5, 2.0, (n_channels, nsteps))
        phi_profile = rng.uniform(-np.pi, np.pi, (n_channels, nsteps))
        grad_xy, hess_xy = _random_cartesian(n_channels, nsteps, npenterms=1, seed=n_channels)
        _fake_cartesian(monkeypatch, grad_xy, hess_xy)

        hessian = _phase_hessian(amplitudes, phi_profile, npenterms=1)

        reference = _chain_rule(amplitudes, phi_profile, grad_xy, hess_xy)
        assert hessian.shape == (n_channels * nsteps, n_channels * nsteps, 2)
        np.testing.assert_allclose(hessian, reference, rtol=0, atol=1e-12)


class TestTheCrossChannelBlocks:
    """Block `(n,k)` takes its column side from track `k`."""

    def test_the_phase_hessian_is_symmetric_when_the_cartesian_one_is(self, monkeypatch):
        """Holds in any vectorisation order, so this isolates the block formula.

        With track `n`'s waveform on both sides, block `(0,1)` and block `(1,0)`
        are built from different tracks and cannot be each other's transpose.
        """

        grad_xy, hess_xy = _random_cartesian(2, 3, npenterms=0, seed=7, symmetric=True)
        _fake_cartesian(monkeypatch, grad_xy, hess_xy)

        hessian = _phase_hessian(AMPLITUDES_TWO, PHI_TWO, npenterms=0)[:, :, 0]

        np.testing.assert_allclose(hessian, hessian.T, rtol=0, atol=1e-12)

    def test_the_gradient_term_lands_on_the_diagonal_only(self, monkeypatch):
        """A zero Cartesian Hessian leaves only `d2x/dphi2` and `d2y/dphi2`.

        Those are nonzero for one phase acting on its own track, so the phase
        Hessian is diagonal. The `.m` adds the term `if n==k` and nowhere else.
        """

        grad_xy, _ = _random_cartesian(2, 3, npenterms=0, seed=8)
        hess_xy = np.zeros((12, 12, 1))
        _fake_cartesian(monkeypatch, grad_xy, hess_xy)

        hessian = _phase_hessian(AMPLITUDES_TWO, PHI_TWO, npenterms=0)[:, :, 0]

        x = AMPLITUDES_TWO * np.cos(PHI_TWO)
        y = AMPLITUDES_TWO * np.sin(PHI_TWO)
        curvature = -(x * grad_xy[0::2, :, 0] + y * grad_xy[1::2, :, 0])
        np.testing.assert_allclose(hessian, np.diag(curvature.ravel(order='F')), rtol=0, atol=1e-12)


class TestTheVectorisationOrder:
    """Rows and columns follow `phi_profile(:)`, track fastest."""

    def test_uncoupled_tracks_come_back_column_major(self, monkeypatch):
        """No cross-track coupling and no gradient, so only the ordering is at stake.

        Every cross-track block is then zero whichever waveform it is built
        from, so the answer differs from the time-fastest block layout by the
        final `hess_reorder` alone.
        """

        n_channels, nsteps = PHI_TWO.shape
        _, hess_xy = _random_cartesian(n_channels, nsteps, npenterms=0, seed=9, symmetric=True)
        track = np.arange(2 * n_channels * nsteps) % (2 * n_channels) // 2
        hess_xy[track[:, None] != track[None, :], 0] = 0.0
        grad_xy = np.zeros((2 * n_channels, nsteps, 1))
        _fake_cartesian(monkeypatch, grad_xy, hess_xy)

        hessian = _phase_hessian(AMPLITUDES_TWO, PHI_TWO, npenterms=0)

        reference = _chain_rule(AMPLITUDES_TWO, PHI_TWO, grad_xy, hess_xy)
        np.testing.assert_allclose(hessian, reference, rtol=0, atol=1e-12)

    def test_the_first_off_diagonal_element_couples_the_two_tracks(self, monkeypatch):
        """`hessian(2,1)` is `d2F / dphi(2,1) dphi(1,1)`, the second track at time 1.

        Built from the Cartesian element that couples the first track's Y to the
        second track's Y at time 1, times `x(1,1) * x(2,1)`; time-fastest order
        would put the first track at time 2 there instead.
        """

        n_channels, nsteps = PHI_TWO.shape
        nvars = 2 * n_channels * nsteps
        hess_xy = np.zeros((nvars, nvars, 1))
        hess_xy[1, 3, 0] = 1.0
        hess_xy[3, 1, 0] = 1.0
        grad_xy = np.zeros((2 * n_channels, nsteps, 1))
        _fake_cartesian(monkeypatch, grad_xy, hess_xy)

        hessian = _phase_hessian(AMPLITUDES_TWO, PHI_TWO, npenterms=0)[:, :, 0]

        x = AMPLITUDES_TWO * np.cos(PHI_TWO)
        expected = np.zeros((nsteps * n_channels, nsteps * n_channels))
        expected[1, 0] = expected[0, 1] = x[0, 0] * x[1, 0]
        np.testing.assert_allclose(hessian, expected, rtol=0, atol=1e-12)


def _two_track_system():
    """The two-track Hilbert-space control problem of Spinach at `3ffb2a3b`, one electron.

    `isotopes` and `channels`, which `optimcon()` requires, are written as the
    live one-track fixture in `test_dynamic_optimcon_remaining.m` writes them,
    and `parallel` is left out as that fixture leaves it out.
    """

    spin_system = {
        'sys': {'output': 'hush', 'enable': [], 'disable': [], 'scratch': 'tmp'},
        'tols': {'liouv_zero': 1e-14, 'small_matrix': 64, 'dense_matrix': 0.5, 'prop_chop': 1e-14},
        'bas': {'formalism': 'zeeman-hilb'},
        'comp': {'isotopes': ['E']},
    }
    S = pauli(2)
    control = {
        'isotopes': ['E'],
        'channels': np.array([1, 1, 1, 1]),
        'operators': [S['x'], S['y'], 0.4 * S['x'] + 0.2 * S['z'], 0.7 * S['y']],
        'rho_init': [S['x']],
        'rho_targ': [S['z']],
        'pwr_levels': 1,
        'pulse_dt': np.array([0.02, 0.03, 0.04]),
        'drifts': [[sps.csc_matrix((2, 2))]],
        'method': 'newton',
        'max_iter': 0,
        'penalties': ['none'],
        'p_weights': 0,
        'l_bound': -100,
        'u_bound': 100,
        'plotting': [],
        'amplitudes': AMPLITUDES_TWO.copy(),
    }
    return optimcon(spin_system, control)


def _finite_difference_hessian(phi_profile, spin_system, step_size):
    """Centred differences of the column-major gradient, one column per phase."""

    reference = np.zeros((phi_profile.size, phi_profile.size))
    for n in range(phi_profile.size):
        idx = np.unravel_index(n, phi_profile.shape, order='F')
        phi_plus = phi_profile.copy()
        phi_minus = phi_profile.copy()
        phi_plus[idx] = phi_plus[idx] + step_size
        phi_minus[idx] = phi_minus[idx] - step_size
        _, _, grad_plus, _ = grape_phase(phi_plus, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        _, _, grad_minus, _ = grape_phase(phi_minus, spin_system, n_outputs=GrapeOutputs.GRADIENT)
        reference[:, n] = (grad_plus[:, :, 0].ravel(order='F') - grad_minus[:, :, 0].ravel(order='F')) / (2 * step_size)
    return reference


class TestTheTwoTrackFixtureAgainstFiniteDifferences:
    """The finite-difference check of the phase Hessian from Spinach at `3ffb2a3b`, run on the real propagators."""

    @pytest.fixture(scope='class')
    def hessians(self):
        spin_system = _two_track_system()
        _, _, _, analytic = grape_phase(PHI_TWO.copy(), spin_system, n_outputs=GrapeOutputs.HESSIAN)
        numeric = _finite_difference_hessian(PHI_TWO, spin_system, step_size=1e-5)
        return analytic[:, :, 0], numeric

    def test_every_column_matches_centred_differences_of_the_gradient(self, hessians):
        """Spinach's check asserted `test_close(..., 1e-5, 1e-5)`; this is tighter than that."""

        analytic, numeric = hessians
        np.testing.assert_allclose(analytic, numeric, rtol=0, atol=1e-8)

    def test_the_analytic_hessian_is_symmetric(self, hessians):
        analytic, _ = hessians
        np.testing.assert_allclose(analytic, analytic.T, rtol=0, atol=1e-12)


# fmt: off
# MATLAB R2026a: the live grape_phase.m, with
# grape_xy shadowed by a fake returning the seed-2026 Cartesian derivatives
# drawn in the test below, read back from the .mat MATLAB saved. The indices
# are 0-based, so (1, 0, 0) is MATLAB's h(2,1,1).
MATLAB_HESSIAN_ELEMENTS = {
    (1, 0, 0): -10.96203447426216,
    (0, 3, 0): -10.150859731927422,
    (4, 1, 0):   6.9058579882183615,
    (5, 2, 1):  39.51617812811961,
    (2, 2, 1): -82.82191080322423,
}
# fmt: on


class TestAgainstMatlab:
    """The `.m` run on the same Cartesian derivatives, with no spin system built.

    The probe copied `grape_phase.m`, `hess_reorder.m`, `polar2cartesian.m` and
    `cartesian2polar.m` from the MATLAB Spinach source beside a `grape_xy.m` that
    loads the derivatives from disk, and called `grape_phase` with
    `AMPLITUDES_TWO`, `PHI_TWO`, one penalty and `pulse_nsteps=3`. Every element
    of both slices agreed with `grape_phase()` to 4.3e-14 (largest element 150).
    Five of MATLAB's elements are pinned below, at a relative tolerance of 1e-12.
    """

    def test_measured_elements_on_a_fixed_cartesian_input(self, monkeypatch):
        rng = np.random.default_rng(2026)
        grad_xy = rng.standard_normal((4, 3, 2))
        hess_xy = rng.standard_normal((12, 12, 2))
        _fake_cartesian(monkeypatch, grad_xy, hess_xy)

        hessian = _phase_hessian(AMPLITUDES_TWO, PHI_TWO, npenterms=1)

        for idx, value in MATLAB_HESSIAN_ELEMENTS.items():
            np.testing.assert_allclose(hessian[idx], value, rtol=1e-12, atol=0, err_msg=str(idx))
