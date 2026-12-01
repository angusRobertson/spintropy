"""Tests for examples/nmr_solids/case_studies/cp_square_vs_ramp/cp_adiabatic_vs_optimcon.py.

cp_adiabatic_vs_optimcon.m assigns time_axis twice. The first,
time_axis=[0 cumsum(parameters.time_steps)], is the 1 ms axis of the tangent
ramp and of the first GRAPE pulse. The second, time_axis=[0 cumsum(control.pulse_dt)],
comes after the slice durations are halved, so it is the 0.5 ms axis of the
half-time GRAPE pulse, and it is the one the function holds at its end, where
the parity capture records it.

So the axis the example captures as time_axis must be the second. Capturing
the first would give a time_axis that runs to 1 ms where MATLAB's runs to
0.5 ms, every element after the first twice MATLAB's.

The example takes about three hours on one core, so nothing in it is
simulated or optimised here. powder(), drifts(), optimcon() and fmaxnewton()
are replaced by recorders: each powder() call returns a synthetic 501-point
trajectory of its own, and each optimisation returns a pulse of its own. The
spin system, its basis, and every operator and state are the real functions'.

Coverage: SCOPE31-PARTIAL -- the captured time axis and the rest of what the
example captures, the timing each simulation is handed, and the axes each
panel is drawn against. The simulations and the optimisations are covered
only by the corpus run.
"""

from __future__ import annotations

import copy

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import cp_contact_hard, grape_xy
from spintropy.examples.nmr_solids.case_studies.cp_square_vs_ramp import cp_adiabatic_vs_optimcon as module

# parameters.time_steps=2e-6*ones(1,500), and control.pulse_dt after it is halved
FULL_STEPS = 2e-6 * np.ones(500)
HALF_STEPS = FULL_STEPS / 2

# time_axis=[0 cumsum(parameters.time_steps)] and, later, time_axis=[0 cumsum(control.pulse_dt)]
FULL_AXIS = np.concatenate([[0.0], np.cumsum(FULL_STEPS)])
HALF_AXIS = np.concatenate([[0.0], np.cumsum(HALF_STEPS)])


def _tangent_ramps() -> tuple[np.ndarray, np.ndarray]:
    """ramp_up=tan(linspace(-1.4,1.4,500)), shifted to start at zero and scaled to end at one; and its reverse."""
    ramp_up = np.tan(np.linspace(-1.4, 1.4, 500))
    ramp_up = ramp_up - np.min(ramp_up)
    ramp_up = ramp_up / np.max(ramp_up)
    return ramp_up, ramp_up[::-1]


def _synthetic_trajectory(call_number: int) -> np.ndarray:
    """A 501-point complex trajectory that tells the three powder() calls apart."""
    return (call_number + 1) * np.linspace(0.0, 1.0, 501) * (1 - 0.5j)


def _synthetic_pulse(guess: np.ndarray, call_number: int) -> np.ndarray:
    """An 'optimised' pulse that tells the two fmaxnewton() calls apart."""
    return np.array(guess) / (call_number + 2)


@pytest.fixture(scope='module')
def example_run():
    """Run cp_adiabatic_vs_optimcon() once with the simulations and optimisations replaced by recorders."""
    record: dict = {'powder': [], 'drifts': [], 'optimcon': [], 'fmaxnewton': [], 'capture': {}}

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        record['powder'].append((pulse_sequence, dict(parameters), assumptions))
        return _synthetic_trajectory(len(record['powder']) - 1)

    def fake_drifts(spin_system, context, parameters, assumptions):
        record['drifts'].append(assumptions)
        return [[None]], 1

    def fake_optimcon(spin_system, control):
        record['optimcon'].append(copy.deepcopy({key: control[key] for key in ('pulse_dt', 'max_iter')}))
        return spin_system

    def fake_fmaxnewton(spin_system, cost_function, guess):
        record['fmaxnewton'].append((cost_function, np.array(guess)))
        return _synthetic_pulse(guess, len(record['fmaxnewton']) - 1), None

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'powder', fake_powder)
    patch.setattr(module, 'drifts', fake_drifts)
    patch.setattr(module, 'optimcon', fake_optimcon)
    patch.setattr(module, 'fmaxnewton', fake_fmaxnewton)
    patch.setattr(module, 'spinach_capture', lambda **outputs: record['capture'].update(outputs))
    patch.setattr(module.plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    try:
        module.cp_adiabatic_vs_optimcon()
        record['figures'] = len(plt.get_fignums())
        figure = plt.gcf()
        record['panels'] = [[np.array(line.get_xdata()) for line in axis.get_lines()] for axis in figure.axes]
    finally:
        plt.close('all')
        patch.undo()
    return record


def test_the_captured_time_axis_is_the_half_time_axis(example_run):
    """time_axis=[0 cumsum(control.pulse_dt)] is the last assignment, made after pulse_dt is halved."""
    time_axis = example_run['capture']['time_axis']

    assert time_axis.shape == (501,)
    np.testing.assert_allclose(time_axis, HALF_AXIS, rtol=1e-14, atol=0)
    np.testing.assert_allclose(time_axis[-1], 5e-4, rtol=1e-12)


def test_the_captured_time_axis_spans_the_half_time_simulation(example_run):
    """The axis is [0 cumsum(...)] of the slice durations the third simulation is handed."""
    _, half_time_parameters, _ = example_run['powder'][2]
    expected = np.concatenate([[0.0], np.cumsum(half_time_parameters['time_steps'])])

    np.testing.assert_allclose(example_run['capture']['time_axis'], expected, rtol=1e-14, atol=0)


def test_the_captured_time_axis_is_exactly_half_the_first_and_is_fid_cs_axis(example_run):
    """Halving every slice halves every partial sum, exactly in binary floating point.

    So twice the captured axis is the 1 ms axis the first panel is drawn
    against, element for element; and the captured axis is the very array the
    .m's last plot(time_axis,real(fid_c)) is drawn against.
    """
    time_axis = np.asarray(example_run['capture']['time_axis'])
    ramp_panel_axis = example_run['panels'][0][0]
    fid_c_axis = example_run['panels'][3][2]

    assert time_axis[0] == 0.0
    np.testing.assert_array_equal(2 * time_axis[1:], ramp_panel_axis)
    np.testing.assert_array_equal(time_axis, fid_c_axis)


def test_the_three_simulations_get_the_m_files_timing_and_waveforms(example_run):
    """Tangent ramp, then the GRAPE pulses at 2 us and 1 us slices, each through powder(@cp_contact_hard, 'nmr')."""
    ramp_up, ramp_down = _tangent_ramps()
    pulse_b = _synthetic_pulse(example_run['fmaxnewton'][0][1], 0)
    pulse_c = _synthetic_pulse(example_run['fmaxnewton'][1][1], 1)

    assert len(example_run['powder']) == 3
    for pulse_sequence, _, assumptions in example_run['powder']:
        assert pulse_sequence is cp_contact_hard
        assert assumptions == 'nmr'
    timings = [parameters['time_steps'] for _, parameters, _ in example_run['powder']]
    np.testing.assert_array_equal(timings[0], FULL_STEPS)
    np.testing.assert_array_equal(timings[1], FULL_STEPS)
    np.testing.assert_array_equal(timings[2], HALF_STEPS)
    waveforms = [parameters['irr_powers'] for _, parameters, _ in example_run['powder']]
    np.testing.assert_array_equal(waveforms[0], np.vstack([5e4 * ramp_down, 5e4 * ramp_up]))
    np.testing.assert_array_equal(waveforms[1], 5e4 * pulse_b)
    np.testing.assert_array_equal(waveforms[2], 5e4 * pulse_c)


def test_both_optimisations_start_from_the_ramp_with_their_own_slices(example_run):
    """guess=[ramp_down; ramp_up] for both fmaxnewton(@grape_xy) runs; pulse_dt halved for the second."""
    ramp_up, ramp_down = _tangent_ramps()

    assert example_run['drifts'] == ['qnmr']
    assert len(example_run['fmaxnewton']) == 2
    for cost_function, guess in example_run['fmaxnewton']:
        assert cost_function is grape_xy
        np.testing.assert_array_equal(guess, np.vstack([ramp_down, ramp_up]))
    assert [settings['max_iter'] for settings in example_run['optimcon']] == [30, 30]
    np.testing.assert_array_equal(example_run['optimcon'][0]['pulse_dt'], FULL_STEPS)
    np.testing.assert_array_equal(example_run['optimcon'][1]['pulse_dt'], HALF_STEPS)


def test_the_other_captured_keys_are_the_simulations_and_waveforms(example_run):
    """irr_powers_a/b/c and fid_a/b/c are the waveforms handed to, and the trajectories returned by, powder()."""
    capture = example_run['capture']
    waveforms = [parameters['irr_powers'] for _, parameters, _ in example_run['powder']]

    assert set(capture) == {'time_axis', 'irr_powers_a', 'fid_a', 'irr_powers_b', 'fid_b', 'irr_powers_c', 'fid_c'}
    for suffix, call_number in (('a', 0), ('b', 1), ('c', 2)):
        np.testing.assert_array_equal(capture[f'irr_powers_{suffix}'], waveforms[call_number])
        np.testing.assert_array_equal(capture[f'fid_{suffix}'], _synthetic_trajectory(call_number))


def test_each_panel_is_drawn_against_its_own_time_axis(example_run):
    """subplot 1 and 2 against the 1 ms axis, subplot 3 against the 0.5 ms one; subplot 4 holds one trajectory each."""
    assert example_run['figures'] == 1
    ramp_panel, same_time_panel, half_time_panel, trajectory_panel = example_run['panels']

    assert [len(ramp_panel), len(same_time_panel), len(half_time_panel)] == [2, 2, 2]
    for line_axis in ramp_panel + same_time_panel:
        np.testing.assert_allclose(line_axis, FULL_AXIS[1:], rtol=1e-14, atol=0)
    for line_axis in half_time_panel:
        np.testing.assert_allclose(line_axis, HALF_AXIS[1:], rtol=1e-14, atol=0)
    assert len(trajectory_panel) == 3
    np.testing.assert_allclose(trajectory_panel[0], FULL_AXIS, rtol=1e-14, atol=0)
    np.testing.assert_allclose(trajectory_panel[1], FULL_AXIS, rtol=1e-14, atol=0)
    np.testing.assert_allclose(trajectory_panel[2], HALF_AXIS, rtol=1e-14, atol=0)
