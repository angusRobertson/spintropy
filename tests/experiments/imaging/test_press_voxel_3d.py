"""Tests for experiments/imaging/press_voxel_3d.py.

The Z slice-selection pulse runs for ``rf_dur_list{3}/2``, so that it matches
the Y pulse and the comment above it ("scaled down to 90 degrees"). The Z
rephasing gradient runs for ``sum(rf_dur_list{3})/4``, half of that pulse, as
in the Y pair.

The duration test replaces ``shaped_pulse_af`` by a recorder that returns the
state unchanged, and ``evolution`` by a recorder too; ``coherence``, ``state``
and ``fpl2phan`` run for real.

The grumbler follows press_voxel_3d.m's: ``rf_phi`` and ``max_rank`` entries are
MATLAB scalars, the ``rf_*_list`` entries MATLAB vectors (a number included),
and H, R, K and F may be polyadics, which is what ``imaging()`` passes whenever
``'polyadic'`` is enabled, as press_3d_example does. The end-to-end tests run
the sequence through ``imaging()`` on a small sample, with and without
``'polyadic'``, and the two operator representations must give the same
excitation profile.

Coverage: SCOPE31-PARTIAL -- the pulse and rephasing durations, the grumbler,
and one end-to-end run checked against its own inflated twin. The physics of
the three pulses is not checked against an independent reference here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic, imaging, relaxation, state
from spintropy.experiments.imaging import press_voxel_3d as module
from spintropy.tests.lib.test_spin_system import test_spin_system

NPTS = np.array([2, 2, 2])

# A small sample with three different extents, so that an axis slip shows
SAMPLE_NPTS = [12, 11, 10]

# The real shaped_pulse_af(), captured before any test patches the module
REAL_SHAPED_PULSE_AF = module.shaped_pulse_af


@pytest.fixture(scope='module')
def spin_system():
    """One proton in spherical-tensor Liouville space."""
    sys = {'magnet': 14.1, 'isotopes': ['1H']}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return test_spin_system(sys, inter, bas)


def test_press_voxel_3d_pulse_and_rephasing_durations(spin_system, monkeypatch):
    """The X, Y and Z pulses last d1, d2/2 and d3/2; the rephasing lasts sum/2, /4, /4."""
    spn_dim = spin_system['bas']['basis'].shape[0]
    dim = int(np.prod(NPTS)) * spn_dim
    zero = sps.csc_matrix((dim, dim), dtype=complex)
    G = [sps.diags(np.full(dim, float(n + 1)), 0, format='csc', dtype=complex) for n in range(3)]

    # Three distinct duration vectors, so that an index slip shows
    rf_dur_list = [np.array([1e-5, 2e-5]), np.array([3e-5, 4e-5]), np.array([5e-5, 6e-5])]
    parameters = {
        'spins': ['1H'],
        'npts': NPTS,
        'ss_grad_amp': np.array([1e-3, 2e-3, 3e-3]),
        'rf_frq_list': [np.array([0.0, 0.0])] * 3,
        'rf_amp_list': [np.array([1e3, 1e3])] * 3,
        'rf_dur_list': rf_dur_list,
        'rf_phi': [np.array(0.0)] * 3,
        'max_rank': [np.array(2)] * 3,
    }

    # Record the pulse and evolution durations, leaving the state untouched
    pulse_durations = []
    evolution_durations = []

    def pulse_recorder(spin_system, L, Lx, Ly, rho, rf_frq, rf_amp, rf_dur, rf_phi, max_rank, *args):
        pulse_durations.append(rf_dur)
        return rho, None, None

    def evolution_recorder(spin_system, L, coil, rho, timestep, nsteps, output, *args):
        evolution_durations.append(timestep)
        return rho

    monkeypatch.setattr(module, 'shaped_pulse_af', pulse_recorder)
    monkeypatch.setattr(module, 'evolution', evolution_recorder)
    phan = module.press_voxel_3d(spin_system, parameters, zero, zero, zero, G, zero)

    assert phan.shape == tuple(NPTS)
    assert len(pulse_durations) == 3
    np.testing.assert_array_equal(pulse_durations[0], rf_dur_list[0])
    np.testing.assert_array_equal(pulse_durations[1], rf_dur_list[1] / 2)
    np.testing.assert_array_equal(pulse_durations[2], rf_dur_list[2] / 2)
    assert evolution_durations == pytest.approx(
        [rf_dur_list[0].sum() / 2, rf_dur_list[1].sum() / 4, rf_dur_list[2].sum() / 4], rel=1e-14, abs=0
    )


def _example_parameters():
    """The pulse parameters, with the value types press_3d_example passes: lists of Python numbers."""
    return {
        'spins': ['1H'],
        'npts': list(SAMPLE_NPTS),
        'ss_grad_amp': [25e-3, 25e-3, 25e-3],
        'rf_phi': [np.pi / 2, np.pi / 2, np.pi / 2],
        'rf_frq_list': [-3e3, +3e3, -5e3],
        'rf_amp_list': [2 * np.pi * 5000, 2 * np.pi * 5000, 2 * np.pi * 5000],
        'rf_dur_list': [0.5e-4, 1.0e-4, 1.0e-4],
        'max_rank': [2, 2, 2],
    }


def _polyadic_operator():
    """A small Polyadic, opium(5) times a four-dimensional spin space operator."""
    return Polyadic([[Opium(5, 1), sps.csc_matrix(np.diag([1.0, 2.0, 3.0, 4.0]))]])


def _run_grumble(formalism='sphten-liouv', **overrides):
    """Call the grumbler on Polyadic operators and the example's parameters."""
    H, R, K, F, *G = [_polyadic_operator() for _ in range(7)]
    parameters = _example_parameters()
    parameters.update(overrides)
    module._grumble({'bas': {'formalism': formalism}}, parameters, H, R, K, G, F)


@pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv'])
def test_press_voxel_3d_grumble_accepts_the_example_value_types(formalism):
    """Polyadic H, R, K, F and lists of Python numbers pass, as they do in press_voxel_3d.m."""
    _run_grumble(formalism)


# Entries that MATLAB's isscalar, isvector and ischar accept
ACCEPTED = {
    'numpy_scalars': {'rf_phi': [np.float64(0.0), np.array(0.0), np.array([0.0])], 'max_rank': [np.int64(2)] * 3},
    'array_ranks': {'max_rank': [np.array(2), np.array([2]), np.array([[2]])]},
    'vectors': {
        'rf_frq_list': [np.array([1.0, 2.0]), np.array([[1.0], [2.0]]), np.array([[1.0, 2.0]])],
        'rf_amp_list': [np.array([1.0, 2.0])] * 3,
        'rf_dur_list': [np.array([1e-5, 2e-5])] * 3,
    },
    'two_spins': {'spins': ['1H', '13C']},
}


@pytest.mark.parametrize('case', sorted(ACCEPTED))
def test_press_voxel_3d_grumble_accepts_matlab_scalars_and_vectors(case):
    """A one-element array is a scalar, a row, a column or a number is a vector, and spins may be several."""
    _run_grumble(**ACCEPTED[case])


# Entries that press_voxel_3d.m refuses, and the message that names them
REFUSED = {
    'vector_phase': ({'rf_phi': [0.0, np.array([0.0, 1.0]), 0.0]}, 'rf_phi'),
    'complex_phase': ({'rf_phi': [0.0, 1j, 0.0]}, 'rf_phi'),
    'logical_phase': ({'rf_phi': [True, 0.0, 0.0]}, 'rf_phi'),
    'fractional_rank': ({'max_rank': [2, 1.5, 2]}, 'max_rank'),
    'zero_rank': ({'max_rank': [2, 2, 0]}, 'max_rank'),
    'matrix_frequencies': ({'rf_frq_list': [np.ones((2, 2)), 0.0, 0.0]}, 'rf_frq_list'),
    'negative_duration': ({'rf_dur_list': [0.5e-4, -1.0e-4, 1.0e-4]}, 'rf_dur_list'),
    'list_durations': ({'rf_dur_list': [[0.5e-4, 0.5e-4], 1.0e-4, 1.0e-4]}, 'rf_dur_list'),
    'no_spins': ({'spins': []}, 'spins'),
    'spin_not_a_string': ({'spins': ['1H', 3]}, 'spins'),
}


@pytest.mark.parametrize('case', sorted(REFUSED))
def test_press_voxel_3d_grumble_refusals(case):
    """Each clause still refuses what press_voxel_3d.m's refuses."""
    overrides, name = REFUSED[case]
    with pytest.raises(ValueError, match=rf"parameters\['{name}'\] must be"):
        _run_grumble(**overrides)


def test_press_voxel_3d_grumble_refuses_other_formalisms():
    """A Hilbert space formalism is refused with press_voxel_3d.m's message."""
    with pytest.raises(ValueError, match='only available in sphten-liouv and zeeman-liouv formalisms'):
        _run_grumble('zeeman-hilb')


@pytest.fixture(scope='module')
def excitation_profiles():
    """press_voxel_3d through imaging(), with polyadic operators and with inflated ones."""
    profiles = {}
    for label, enable in (('polyadic', ['polyadic']), ('inflated', [])):
        sys = {'magnet': 3.0, 'isotopes': ['1H'], 'enable': enable}
        inter = {'zeeman': {'scalar': [0.0]}}
        bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
        spin_system = test_spin_system(sys, inter, bas)
        parameters = _example_parameters()
        parameters['offset'] = 0
        parameters['dims'] = [0.03, 0.025, 0.027]
        parameters['deriv'] = ['period', 3]
        parameters['rlx_ph'] = [np.zeros(SAMPLE_NPTS)]
        parameters['rlx_op'] = [relaxation(spin_system)]
        parameters['rho0_ph'] = [np.ones(SAMPLE_NPTS)]
        parameters['rho0_st'] = [state(spin_system, 'Lz', 'all')]
        parameters['coil_ph'] = [np.ones(SAMPLE_NPTS)]
        parameters['coil_st'] = [state(spin_system, 'L+', 'all')]

        # Record the pulse operators each slice selection receives
        pulse_operators = []

        def pulse_recorder(spin_system, L, Lx, Ly, *args, **kwargs):
            pulse_operators.append((Lx, Ly))
            return REAL_SHAPED_PULSE_AF(spin_system, L, Lx, Ly, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(module, 'shaped_pulse_af', pulse_recorder)
            profiles[label] = imaging(spin_system, module.press_voxel_3d, parameters)
        profiles[label + '_pulse_operators'] = pulse_operators
    return profiles


def test_press_voxel_3d_pulse_operators_are_polyadic(excitation_profiles):
    """press_voxel_3d.m builds Lx and Ly as polyadics and never inflates them, with or without 'polyadic'."""
    for label in ('polyadic', 'inflated'):
        pulse_operators = excitation_profiles[label + '_pulse_operators']
        assert len(pulse_operators) == 3
        assert all(isinstance(operator, Polyadic) for pair in pulse_operators for operator in pair)


def test_press_voxel_3d_runs_end_to_end(excitation_profiles):
    """The example's value types and polyadic operators reach the end through the real pulse."""
    profile = excitation_profiles['polyadic']
    assert profile.shape == tuple(SAMPLE_NPTS)
    assert np.all(np.isfinite(profile))
    assert profile.max() > 0

    # The slice-selection gradients make the profile vary across the sample
    assert profile.max() - profile.min() > 1e-3 * profile.max()


def test_press_voxel_3d_polyadic_and_inflated_operators_agree(excitation_profiles):
    """The same sample gives the same profile whether imaging() inflates the operators or not.

    The two runs share the pulses but not the rephasing evolutions, which take
    the Krylov route for a polyadic generator and the propagator route for an
    inflated one.
    """
    scale = excitation_profiles['inflated'].max()
    assert scale > 0
    np.testing.assert_allclose(
        excitation_profiles['polyadic'], excitation_profiles['inflated'], rtol=0, atol=1e-6 * scale
    )


@pytest.fixture(scope='module')
def zeeman_liouv_profile():
    """press_voxel_3d through imaging() in zeeman-liouv, with polyadic operators and the example's value types."""
    sys = {'magnet': 3.0, 'isotopes': ['1H'], 'enable': ['polyadic']}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': 'zeeman-liouv', 'approximation': 'none'}
    spin_system = test_spin_system(sys, inter, bas)
    parameters = _example_parameters()
    parameters['offset'] = 0
    parameters['dims'] = [0.03, 0.025, 0.027]
    parameters['deriv'] = ['period', 3]
    parameters['rlx_ph'] = [np.zeros(SAMPLE_NPTS)]
    parameters['rlx_op'] = [relaxation(spin_system)]
    parameters['rho0_ph'] = [np.ones(SAMPLE_NPTS)]
    parameters['rho0_st'] = [state(spin_system, 'Lz', 'all')]
    parameters['coil_ph'] = [np.ones(SAMPLE_NPTS)]
    parameters['coil_st'] = [state(spin_system, 'L+', 'all')]
    return imaging(spin_system, module.press_voxel_3d, parameters)


@pytest.mark.parametrize('label', ['polyadic', 'inflated', 'zeeman-liouv'])
def test_press_voxel_3d_voxel_is_the_product_of_three_slice_profiles(label, request):
    """With a zero background a single spin's PRESS voxel is the product of three slice profiles.

    Every voxel evolves on its own, and each slice selection with its
    rephasing gradient sees only the offset along its own axis. The first
    coherence filter leaves the one single-quantum state, the second the one
    traceless zero-quantum state, Lz, because commutators never create the
    unit state, and the last the single-quantum state again. So the amplitude
    at (x, y, z) is a(x) b(y) d(z), and the profile, its absolute value, is a
    rank-one tensor whatever the three pulses are. Each factor must vary along
    its own axis, or a pulse ran under another axis's gradient.

    The sample has no offset, relaxation or diffusion, and carries the value
    types press_3d_example passes.
    """
    # Build only the run this case needs
    if label == 'zeeman-liouv':
        profile = request.getfixturevalue('zeeman_liouv_profile')
    else:
        profile = request.getfixturevalue('excitation_profiles')[label]
    assert profile.shape == tuple(SAMPLE_NPTS)

    # The three slice profiles through the brightest voxel
    normalised = profile / profile.max()
    x_peak, y_peak, z_peak = np.unravel_index(np.argmax(normalised), normalised.shape)
    profile_x = normalised[:, y_peak, z_peak]
    profile_y = normalised[x_peak, :, z_peak]
    profile_z = normalised[x_peak, y_peak, :]

    # Their outer product is the whole voxel profile
    expected = profile_x[:, None, None] * profile_y[None, :, None] * profile_z[None, None, :]
    np.testing.assert_allclose(normalised, expected, rtol=0, atol=1e-6)

    # Each slice selection shapes its own axis
    for slice_profile in (profile_x, profile_y, profile_z):
        assert slice_profile.max() - slice_profile.min() > 1e-2
