"""Tests for examples/optimal_control/case_studies/Skinner_JMR_2011/toroid_response_map.py.

The function simulates a pulse in a toroid probe, where the RF field at a
radius r is the field at the 6 mm outer wall times 6e-3/r, over a grid of
radii and resonance offsets. It runs here with the paper's rectangular pulse,
25 kHz about y at the wall for 3.74 microseconds, given as toroid_oc_optim.m
gives it, a one-column waveform and the number 3.74e-6, and with parfor()
replaced by a stand-in that calls the same loop body in this process. The spin
system and the propagation are real.

A rectangular pulse has a closed form that does not come from the port: with
w1 = 2*pi*25e3*6e-3/r and an offset W, the x magnetisation after a time t is
(w1/w_eff)*sin(w_eff*t), w_eff = hypot(w1, W). One number is MATLAB's:
Spinach's toroid_response_map.m, run by MATLAB R2025b on 2026-11-27 on 51
radii from 1 to 6 mm, gave a detected signal of 0.7400711776234125 at zero
offset; the port agreed with that whole run to 6e-16.

What each check fails on:

- **mag_x is radii down and offsets across, and equals the closed form.** The
  grid is 4 by 3, so a transposed map is a shape error, not a silent swap.
- **detected is the trapezoid integral over the radii divided by their span.**
  The radii are unevenly spaced, so a plain mean differs.
- **The scale at each radius is 6e-3/r.**
- **A duration given as a number is one slice**: the number 3.74e-6 and the
  one-element array of it give the same bits.
- **The figure is returned, not shown**: a surface seen from MATLAB's
  view(35,25), its colour bar, and the detected profile between -1 and 1.
- **All four arguments are required**, and the file has no script entry point.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import ast
import inspect

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from spintropy.examples.optimal_control.case_studies.Skinner_JMR_2011 import toroid_response_map as module
from spintropy.examples.optimal_control.case_studies.Skinner_JMR_2011.toroid_offset_column import (
    toroid_offset_column,
)

# The paper's hard pulse at the outer radius, in Hz, and its duration, as toroid_oc_optim.m passes them
HARD_HZ = np.array([[0.0], [25e3]])
HARD_DT = 3.74e-6

# Four unevenly spaced radii and three offsets: a non-square grid
RADII_M = np.array([1e-3, 2.5e-3, 4e-3, 6e-3])
OFFSET_HZ = np.array([-1.5e3, 0.0, 40e3])


def closed_form(radii_m, offset_hz):
    """The x magnetisation after the hard pulse, radii down and offsets across."""
    w1 = 2 * np.pi * 25e3 * 6e-3 / radii_m[:, None]
    offset = 2 * np.pi * offset_hz[None, :]
    w_eff = np.hypot(w1, offset)
    return (w1 / w_eff) * np.sin(w_eff * HARD_DT)


def run_with(radii_m, offset_hz, pulse_dt=HARD_DT):
    """One run of the hard pulse, with every parfor() call recorded and plt.show() counted."""
    record: dict = {'parfor': [], 'shown': 0}

    def serial_parfor(body, items, broadcast=()):
        items = list(items)
        record['parfor'].append({'body': body, 'items': items, 'broadcast': broadcast})
        return [body(item, *broadcast) for item in items]

    def counting_show(*args, **kwargs):
        record['shown'] += 1

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'parfor', serial_parfor)
        patcher.setattr(plt, 'show', counting_show)
        record['response'], record['fig'] = module.toroid_response_map(HARD_HZ, pulse_dt, offset_hz, radii_m)
    return record


@pytest.fixture(scope='module')
def run():
    """The hard pulse on the 4 by 3 grid."""
    record = run_with(RADII_M, OFFSET_HZ)
    yield record
    plt.close('all')


def test_the_response_holds_the_grid_the_map_and_the_detected_profile(run):
    """The four fields the .m's struct has."""
    response = run['response']
    assert set(response) == {'radii_m', 'offset_hz', 'mag_x', 'detected'}
    np.testing.assert_array_equal(response['radii_m'], RADII_M)
    np.testing.assert_array_equal(response['offset_hz'], OFFSET_HZ)
    assert response['mag_x'].shape == (RADII_M.size, OFFSET_HZ.size)
    assert response['detected'].shape == (OFFSET_HZ.size,)


def test_the_map_is_the_closed_form_of_the_hard_pulse(run):
    """Radii down, offsets across, against the rotation formula."""
    np.testing.assert_allclose(run['response']['mag_x'], closed_form(RADII_M, OFFSET_HZ), rtol=0, atol=1e-10)


def test_detected_is_the_trapezoid_integral_over_the_radii_divided_by_their_span(run):
    """Written out for the uneven radii: sum of the mean of neighbouring rows times their spacing, over 5 mm."""
    mag_x = closed_form(RADII_M, OFFSET_HZ)
    integral = np.sum(0.5 * (mag_x[1:, :] + mag_x[:-1, :]) * np.diff(RADII_M)[:, None], axis=0)
    expected = integral / (RADII_M[-1] - RADII_M[0])
    np.testing.assert_allclose(run['response']['detected'], expected, rtol=0, atol=1e-10)

    # The plain mean over the radii is a different number, so the spacing is seen to matter
    assert not np.allclose(expected, np.mean(mag_x, axis=0), rtol=0, atol=1e-3)


def test_the_number_and_the_one_element_array_are_the_same_pulse(run):
    """3.74e-6 as a number, as the .m passes it, and as np.array([3.74e-6]): the same map and profile, bit for bit."""
    record = run_with(RADII_M, OFFSET_HZ, pulse_dt=np.array([HARD_DT]))
    plt.close(record['fig'])
    assert np.array_equal(record['response']['mag_x'], run['response']['mag_x'])
    assert np.array_equal(record['response']['detected'], run['response']['detected'])


def test_the_detected_signal_at_zero_offset_on_the_papers_radii_is_matlabs():
    """51 radii from 1 to 6 mm, zero offset: MATLAB's 0.7400711776234125."""
    record = run_with(np.linspace(1e-3, 6e-3, 51), np.array([0.0]))
    plt.close(record['fig'])
    assert record['response']['detected'][0] == pytest.approx(0.7400711776234125, abs=1e-10)


def test_the_loop_is_one_parfor_of_the_companion_body_over_the_offsets(run):
    """One loop over every offset index, with the inverse-radius scale in the broadcast."""
    assert len(run['parfor']) == 1
    loop = run['parfor'][0]
    assert loop['body'] is toroid_offset_column
    assert loop['items'] == list(range(OFFSET_HZ.size))

    # The radii are the fourth broadcast element, their RF scale the fifth and the waveform the sixth
    np.testing.assert_array_equal(loop['broadcast'][3], RADII_M)
    np.testing.assert_allclose(loop['broadcast'][4], 6e-3 / RADII_M, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(loop['broadcast'][5], HARD_HZ)


def test_the_figure_is_returned_and_not_shown(run):
    """The caller gets the figure, as the .m returns its handle, and goes on drawing into it."""
    assert isinstance(run['fig'], Figure)
    assert run['shown'] == 0
    assert plt.fignum_exists(run['fig'].number)


def test_the_figure_has_the_surface_its_colour_bar_and_the_profile(run):
    """Three axes: the three-dimensional surface, its colour bar, and the detected profile."""
    axes = run['fig'].axes
    assert len(axes) == 3
    panels = {panel.get_title(): panel for panel in axes if panel.get_title()}
    assert set(panels) == {'toroid radial response', 'radius-weighted signal'}

    # MATLAB's view(35,25): elevation 25, azimuth 35 measured from the negative y axis
    surface_panel = panels['toroid radial response']
    assert surface_panel.name == '3d'
    assert surface_panel.elev == pytest.approx(25)
    assert surface_panel.azim == pytest.approx(35 - 90)
    assert surface_panel.get_zlabel() == '$M_x$'

    # The profile is the detected signal against the offset in kHz, between -1 and 1
    profile_panel = panels['radius-weighted signal']
    (line,) = profile_panel.get_lines()
    np.testing.assert_array_equal(line.get_xdata(), OFFSET_HZ / 1e3)
    np.testing.assert_array_equal(line.get_ydata(), run['response']['detected'])
    assert line.get_linewidth() == pytest.approx(1.5)
    assert profile_panel.get_ylim() == pytest.approx((-1.0, 1.0))


def test_all_four_arguments_are_required():
    """A bare call is refused before anything runs, as MATLAB refuses it for want of input arguments."""
    signature = inspect.signature(module.toroid_response_map)
    assert list(signature.parameters) == ['rf_hz', 'pulse_dt', 'offset_hz', 'radii_m']
    assert all(parameter.default is inspect.Parameter.empty for parameter in signature.parameters.values())
    bare_call: Callable[..., Any] = module.toroid_response_map
    with pytest.raises(TypeError, match='rf_hz'):
        bare_call()


def test_the_file_has_no_script_entry_point():
    """A function that needs arguments cannot be run as a script, so the file does not offer to."""
    tree = ast.parse(inspect.getsource(module))
    assert not [node for node in tree.body if isinstance(node, ast.If)]


def test_the_function_cites_the_source_paper():
    """One reference, the paper the header names: J. Magn. Reson. 209, 282-290 (2011)."""
    assert [key for key, _ in module.toroid_response_map.citation] == ['Skinner2011']
