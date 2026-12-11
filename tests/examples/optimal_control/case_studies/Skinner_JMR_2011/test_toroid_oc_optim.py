"""Tests for examples/optimal_control/case_studies/Skinner_JMR_2011/toroid_oc_optim.py.

The example optimises an excitation pulse for a toroid probe (160 L-BFGS
iterations over 11 radii by 9 offsets), caps the waveform at 25 kHz at the
outer wall, and checks it beside the paper's hard pulse on a 51 by 51 grid.
That takes minutes, which is the example corpus's job. Here fmaxnewton() is
replaced by a stand-in that returns a fixed waveform, toroid_response_map()
by one that returns labelled responses on a two-panel figure, and
spinach_capture() by a recorder. The spin system and optimcon() are real, so
the control structure is checked by the function that will read it.

What each check fails on:

- **The ensemble is the paper's geometry.** The power levels are
  2*pi*25e3*6e-3/r over 11 radii from 1 to 6 mm, so 25 kHz at the wall and six
  times that at 1 mm; nine offsets span +/-1.5 kHz; 44 slices of 0.5
  microseconds; an SNSA penalty of weight 100; 160 L-BFGS iterations.
- **The guess is seeded and filled column by column**: two runs start from
  the same 2 by 44 array, the one a generator seeded with 1 gives.
- **The waveform is capped, never amplified**: divided by its peak when the
  peak is above the ceiling, left alone when it is below.
- **The shaped pulse and the hard pulse are simulated on the same 51 by 51
  grid**, the shaped one first, the hard one as a one-column waveform and the
  number 3.74e-6, as the .m passes them.
- **The hard pulse's figure is closed and its profile is drawn, dashed, into
  the shaped pulse's**, with the legend and the 0 to 1 range.
- **One capture, of the two declared outputs, both the hard pulse's.** The
  optimised waveform starts from a random guess that the two languages draw
  differently, so it is not declared.
"""

from __future__ import annotations

import ast
import inspect

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import grape_xy
from spintropy.examples.optimal_control.case_studies.Skinner_JMR_2011 import toroid_oc_optim as module

# The outputs the example declares for the parity comparison
DECLARED_KEYS = {'result_baseline_mag_x', 'result_baseline_detected'}

# A stand-in optimised waveform whose largest amplitude is 1.25 of the power level, in its seventh slice
PROFILE = np.vstack([np.linspace(-0.3, 0.3, 44), np.linspace(0.2, -0.2, 44)])
PROFILE[:, 6] = [0.75, 1.0]


def run_with(profile):
    """One run with the given stand-in waveform, recording what the example hands to each function."""
    record: dict = {'optimcon': [], 'fmaxnewton': [], 'maps': [], 'captures': [], 'shown': []}
    real_optimcon = module.optimcon

    def recording_optimcon(spin_system, control):
        record['optimcon'].append(dict(control))
        return real_optimcon(spin_system, control)

    def fake_fmaxnewton(spin_system, cost_function, guess):
        record['fmaxnewton'].append({'cost': cost_function, 'guess': np.array(guess), 'spin_system': spin_system})
        return profile.copy(), {}

    def fake_response_map(rf_hz, pulse_dt, offset_hz, radii_m):
        # The first call is the shaped pulse and the second the hard pulse; each gets values of its own
        call = len(record['maps'])
        fig = plt.figure()
        plt.subplot(1, 2, 1)
        plt.subplot(1, 2, 2)
        detected = np.full(np.size(offset_hz), 0.9 - 0.2 * call)
        plt.plot(offset_hz / 1e3, detected)
        response = {
            'radii_m': radii_m,
            'offset_hz': offset_hz,
            'mag_x': np.full((np.size(radii_m), np.size(offset_hz)), 1.0 + call),
            'detected': detected,
        }
        record['maps'].append(
            {
                'rf_hz': np.array(rf_hz),
                'pulse_dt': np.array(pulse_dt),
                'pulse_dt_given': pulse_dt,
                'offset_hz': np.array(offset_hz),
                'radii_m': np.array(radii_m),
                'fig': fig,
                'response': response,
            }
        )
        return response, fig

    def recorder(**outputs):
        record['captures'].append(dict(outputs))

    def recording_show(*args, **kwargs):
        # What the second panel of the shaped pulse's figure holds at the moment it is shown
        panel = record['maps'][0]['fig'].axes[1]
        record['shown'].append({'lines': len(panel.get_lines()), 'ylim': panel.get_ylim()})

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'optimcon', recording_optimcon)
        patcher.setattr(module, 'fmaxnewton', fake_fmaxnewton)
        patcher.setattr(module, 'toroid_response_map', fake_response_map)
        patcher.setattr(module, 'spinach_capture', recorder)
        patcher.setattr(plt, 'show', recording_show)
        record['result'], record['fig'] = module.toroid_oc_optim()
    return record


@pytest.fixture(scope='module')
def run():
    """One run with the stand-in waveform whose peak is above the ceiling."""
    record = run_with(PROFILE)
    yield record
    plt.close('all')


def test_the_ensemble_is_the_papers_geometry(run):
    """Inverse-radius power levels over 11 radii, nine offsets over +/-1.5 kHz, 44 slices of 0.5 microseconds."""
    (control,) = run['optimcon']
    radii_m = np.linspace(1e-3, 6e-3, 11)
    np.testing.assert_allclose(control['pwr_levels'], 2 * np.pi * 25e3 * 6e-3 / radii_m, rtol=1e-14, atol=0)

    # 25 kHz at the 6 mm wall and six times that at 1 mm
    assert control['pwr_levels'][-1] == pytest.approx(2 * np.pi * 25e3, rel=1e-14)
    assert control['pwr_levels'][0] == pytest.approx(6 * 2 * np.pi * 25e3, rel=1e-14)

    assert len(control['offsets']) == 1 and len(control['off_ops']) == 1
    np.testing.assert_allclose(control['offsets'][0], np.linspace(-1.5e3, 1.5e3, 9), rtol=0, atol=1e-9)
    np.testing.assert_array_equal(control['pulse_dt'], 0.5e-6 * np.ones(44))


def test_the_optimisation_is_set_up_as_the_m_sets_it(run):
    """One proton, two Cartesian controls on one channel, Lz to Lx, an SNSA penalty, 160 L-BFGS iterations."""
    (control,) = run['optimcon']
    assert control['isotopes'] == ['1H']
    assert control['channels'] == [1, 1]
    assert len(control['drifts']) == 1 and len(control['drifts'][0]) == 1
    assert len(control['operators']) == 2
    assert len(control['rho_init']) == 1 and len(control['rho_targ']) == 1
    assert control['penalties'] == ['SNSA']
    assert control['p_weights'] == 100
    assert control['method'] == 'lbfgs'
    assert control['max_iter'] == 160
    assert control['plotting'] == []

    # The initial and the target state are normalised and orthogonal: Lz and Lx
    rho_init, rho_targ = control['rho_init'][0].toarray(), control['rho_targ'][0].toarray()
    assert np.linalg.norm(rho_init) == pytest.approx(1.0, abs=1e-14)
    assert np.linalg.norm(rho_targ) == pytest.approx(1.0, abs=1e-14)
    assert abs((rho_targ.conj().T @ rho_init)[0, 0]) < 1e-14


def test_the_optimiser_is_handed_grape_xy_and_the_optimcon_spin_system(run):
    """fmaxnewton(spin_system, grape_xy, guess), with the control structure optimcon() built."""
    (call,) = run['fmaxnewton']
    assert call['cost'] is grape_xy
    assert call['spin_system']['control']['max_iter'] == 160


def test_the_guess_is_seeded_and_filled_column_by_column(run):
    """The first 88 normal deviates of a generator seeded with 1, laid down the columns, over ten."""
    guess = run['fmaxnewton'][0]['guess']
    assert guess.shape == (2, 44)
    deviates = np.random.RandomState(1).randn(88)
    np.testing.assert_array_equal(guess, deviates.reshape((2, 44), order='F') / 10)

    # Column-major: the second deviate is the second row of the first column
    assert guess[1, 0] == deviates[1] / 10


def test_two_runs_start_from_the_same_guess(run):
    """The seed is set after create(), which reseeds the generator, so every run draws the same guess."""
    again = run_with(PROFILE)
    np.testing.assert_array_equal(again['fmaxnewton'][0]['guess'], run['fmaxnewton'][0]['guess'])
    plt.close(again['fig'])


def test_a_waveform_above_the_ceiling_is_capped_at_25_khz(run):
    """Peak 1.25 of the power level: divided by 1.25, so the largest amplitude is 25 kHz at the wall."""
    result = run['result']
    np.testing.assert_allclose(result['rf_hz'], 25e3 * PROFILE / 1.25, rtol=1e-15, atol=0)
    assert result['peak_hz'] == pytest.approx(25e3, rel=1e-14)
    assert result['peak_hz'] == np.max(np.hypot(result['rf_hz'][0, :], result['rf_hz'][1, :]))


def test_a_waveform_below_the_ceiling_is_not_scaled_up():
    """Peak 0.5 of the power level: 12.5 kHz, left as it is."""
    record = run_with(0.4 * PROFILE)
    plt.close(record['fig'])
    np.testing.assert_allclose(record['result']['rf_hz'], 25e3 * 0.4 * PROFILE, rtol=1e-15, atol=0)
    assert record['result']['peak_hz'] == pytest.approx(12.5e3, rel=1e-14)


def test_the_shaped_pulse_then_the_hard_pulse_are_simulated_on_the_same_dense_grid(run):
    """Two response maps on 51 offsets by 51 radii: the capped waveform, then 25 kHz about y for 3.74 microseconds.

    toroid_oc_optim.m hands over the hard pulse as [0;25e3] and the number 3.74e-6, and so does the port.
    """
    shaped, hard = run['maps']
    for call in (shaped, hard):
        np.testing.assert_allclose(call['offset_hz'], np.linspace(-1.5e3, 1.5e3, 51), rtol=0, atol=1e-9)
        np.testing.assert_allclose(call['radii_m'], np.linspace(1e-3, 6e-3, 51), rtol=1e-14, atol=0)

    # The shaped pulse is the capped waveform on the optimisation's time grid
    np.testing.assert_array_equal(shaped['rf_hz'], run['result']['rf_hz'])
    np.testing.assert_array_equal(shaped['pulse_dt'], 0.5e-6 * np.ones(44))

    # The hard pulse is one column, nothing on x and 25 kHz on y, and one slice given as a number
    np.testing.assert_array_equal(hard['rf_hz'], np.array([[0.0], [25e3]]))
    assert type(hard['pulse_dt_given']) is float
    assert hard['pulse_dt_given'] == 3.74e-6


def test_the_result_holds_both_responses_the_waveform_and_the_ensemble(run):
    """The seven fields the .m's struct has."""
    result = run['result']
    assert set(result) == {'response', 'baseline', 'rf_hz', 'pulse_dt', 'radius_m', 'offset_hz', 'peak_hz'}
    assert result['response'] is run['maps'][0]['response']
    assert result['baseline'] is run['maps'][1]['response']
    np.testing.assert_array_equal(result['pulse_dt'], 0.5e-6 * np.ones(44))
    np.testing.assert_allclose(result['radius_m'], np.linspace(1e-3, 6e-3, 11), rtol=1e-14, atol=0)
    np.testing.assert_allclose(result['offset_hz'], np.linspace(-1.5e3, 1.5e3, 9), rtol=0, atol=1e-9)


def test_the_hard_pulses_figure_is_closed_and_the_shaped_pulses_is_returned(run):
    """close(baseline_fig), and fig is the first map's figure."""
    assert run['fig'] is run['maps'][0]['fig']
    assert not plt.fignum_exists(run['maps'][1]['fig'].number)


def test_the_hard_pulses_profile_is_drawn_dashed_into_the_second_panel(run):
    """The second panel gains the baseline's detected profile, the legend and the 0 to 1 range; no axes are added."""
    fig = run['fig']
    assert len(fig.axes) == 2
    shaped_line, hard_line = fig.axes[1].get_lines()
    np.testing.assert_array_equal(hard_line.get_xdata(), run['result']['baseline']['offset_hz'] / 1e3)
    np.testing.assert_array_equal(hard_line.get_ydata(), run['result']['baseline']['detected'])
    assert hard_line.get_linestyle() == '--'
    assert shaped_line.get_linestyle() == '-'
    assert [text.get_text() for text in fig.axes[1].get_legend().get_texts()] == ['Spinach OC', 'hard benchmark']
    assert fig.axes[1].get_ylim() == pytest.approx((0.0, 1.0))


def test_the_figure_is_shown_once_after_the_comparison_is_drawn(run):
    """plt.show() comes last: both lines and the range are there when it is called."""
    assert run['shown'] == [{'lines': 2, 'ylim': pytest.approx((0.0, 1.0))}]


def test_the_example_captures_once_the_two_declared_outputs(run):
    """One call, with the two names the parity comparison joins the two languages by."""
    assert len(run['captures']) == 1
    assert set(run['captures'][0]) == DECLARED_KEYS


def test_the_captured_outputs_are_the_hard_pulses(run):
    """The baseline's map and detected profile, not the shaped pulse's: numeric arrays, as the hook needs."""
    capture = run['captures'][0]
    assert capture['result_baseline_mag_x'] is run['maps'][1]['response']['mag_x']
    assert capture['result_baseline_detected'] is run['maps'][1]['response']['detected']
    for name, value in capture.items():
        assert np.asarray(value).dtype.kind in 'biufc', name


def test_the_file_runs_the_example_as_a_script():
    """No arguments are needed, so the file calls its function when run."""
    assert not inspect.signature(module.toroid_oc_optim).parameters
    tree = ast.parse(inspect.getsource(module))
    guards = [node for node in tree.body if isinstance(node, ast.If)]
    assert len(guards) == 1
    assert ast.unparse(guards[0].test) == "__name__ == '__main__'"
    assert ast.unparse(guards[0].body[0]) == 'toroid_oc_optim()'


def test_the_function_cites_the_source_paper():
    """One reference, the paper the header names: J. Magn. Reson. 209, 282-290 (2011)."""
    assert [key for key, _ in module.toroid_oc_optim.citation] == ['Skinner2011']
