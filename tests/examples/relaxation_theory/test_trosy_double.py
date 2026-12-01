"""Tests for examples/relaxation_theory/trosy_double.py.

``trosy_double.m`` runs two simulations. The first spectrum is plotted into
``subplot(2,1,1)``; then ``inter.coordinates{1}=[]`` and
``inter.coordinates{2}=[]`` blank the two protons, the spin system is rebuilt
with ``create`` and ``basis``, and the acquisition, apodisation and Fourier
transform are repeated, with the result plotted into ``subplot(2,1,2)``. Both
panels take the x-label ``'$^{13}$C chemical shift, ppm'``. The instrumented
MATLAB copy captures ``spectrum`` after the second run, so the example captures
it there too: a capture after the first run would pair the with-proton-DD
spectrum with MATLAB's no-proton-DD spectrum under one parity key.

The example is in the seconds tier and runs here in full, once, with
``create``, ``plot_1d`` and ``spinach_capture`` wrapped to record what they are
handed and in which order.

MATLAB reference: the parity capture file for this example, captured by MATLAB
R2026a from a copy of ``trosy_double.m`` with
``spinach_capture('spectrum',spectrum)`` appended after the second run. The
real part of that spectrum has its four local maxima of prominence above 0.5
at MATLAB indices 3599, 3868, 4136 and 11488; the values below are read from
that file. The with-proton-DD spectrum has 7.316, 15.21 and 2.089 at the first
three of those points.

Coverage: SCOPE31-PARTIAL -- both simulations run, the second against MATLAB's
captured spectrum; the first (with-proton-DD) spectrum is checked only for
where it is plotted, because MATLAB's current capture does not hold it.
"""

from __future__ import annotations

import copy

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy.examples.relaxation_theory import trosy_double as module

MATLAB_PEAK_INDICES = [3598, 3867, 4135, 11487]
MATLAB_PEAK_HEIGHTS = [8.034851884750864, 15.84390628568563, 8.037933227973665, 1.0654589652956505]
MATLAB_SPECTRUM_NORM = 164.23316857312585

CARBON_AXIS_LABEL = '$^{13}$C chemical shift, ppm'


def _is_empty(coordinate) -> bool:
    """MATLAB's [] in a coordinates cell: None or a zero-size array."""
    return coordinate is None or np.asarray(coordinate).size == 0


def _same(a, b) -> bool:
    """Structural equality over the nested dict / list / array values an inter holds."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, type(a)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is b
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


@pytest.fixture(scope='module')
def example_run():
    """Run trosy_double() once; return the recorded events and the figures it left open."""
    events: list[tuple] = []
    real_create = module.create
    real_plot_1d = module.plot_1d

    def recording_create(sys, inter):
        events.append(('create', copy.deepcopy(sys), copy.deepcopy(inter)))
        return real_create(sys, inter)

    def recording_plot_1d(spin_system, spectrum, parameters, **kwargs):
        events.append(('plot_1d', plt.gca(), np.array(spectrum, copy=True)))
        return real_plot_1d(spin_system, spectrum, parameters, **kwargs)

    def recording_capture(**outputs):
        events.append(('capture', outputs))

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'create', recording_create)
    patch.setattr(module, 'plot_1d', recording_plot_1d)
    patch.setattr(module, 'spinach_capture', recording_capture)
    plt.close('all')
    try:
        module.trosy_double()
        figures = [plt.figure(n) for n in plt.get_fignums()]
        axes = [list(fig.axes) for fig in figures]
        labels = [[ax.get_xlabel() for ax in fig_axes] for fig_axes in axes]
        geometries = [[ax.get_subplotspec().get_geometry() for ax in fig_axes] for fig_axes in axes]
    finally:
        plt.close('all')
        patch.undo()
    return events, axes, labels, geometries


def _events_of(events, kind):
    """The recorded events of one kind, in the order they happened."""
    return [event for event in events if event[0] == kind]


def test_both_simulations_run_in_the_order_of_the_m(example_run):
    """trosy_double.m: create, plot, blank the protons, create, plot -- then the capture."""
    events, _, _, _ = example_run

    assert [event[0] for event in events] == ['create', 'plot_1d', 'create', 'plot_1d', 'capture']


def test_the_second_build_drops_only_the_two_proton_coordinates(example_run):
    """trosy_double.m: inter.coordinates{1}=[]; inter.coordinates{2}=[]; then create(sys,inter)."""
    events, _, _, _ = example_run
    creates = _events_of(events, 'create')
    assert len(creates) == 2
    (_, first_sys, first_inter), (_, second_sys, second_inter) = creates

    assert _same(first_sys, second_sys)
    assert first_sys['isotopes'] == ['1H', '1H', '19F', '13C']

    first_coords = first_inter['coordinates']
    second_coords = second_inter['coordinates']
    assert all(np.asarray(c).size == 3 for c in first_coords)
    assert _is_empty(second_coords[0])
    assert _is_empty(second_coords[1])
    assert np.array_equal(np.asarray(second_coords[2]), np.asarray(first_coords[2]))
    assert np.array_equal(np.asarray(second_coords[3]), np.asarray(first_coords[3]))

    rest = [key for key in first_inter if key != 'coordinates']
    assert _same({k: first_inter[k] for k in rest}, {k: second_inter[k] for k in rest})
    assert second_inter.keys() == first_inter.keys()


def test_the_captured_spectrum_is_matlabs_no_proton_dd_spectrum(example_run):
    """The capture follows the second run, as in the instrumented .m; values from MATLAB R2026a.

    rtol 1e-8: the measured agreement with this capture is 5.7e-10 at each of
    the four peaks, 2.6e-10 on the norm and 5.7e-10 over the whole spectrum
    relative to its maximum. The with-proton-DD spectrum misses it by 0.74 at
    the third peak.
    """
    events, _, _, _ = example_run
    captures = _events_of(events, 'capture')
    assert len(captures) == 1
    spectrum = np.asarray(captures[0][1]['spectrum']).ravel()

    assert spectrum.shape == (16384,)
    assert int(np.argmax(np.real(spectrum))) == MATLAB_PEAK_INDICES[1]
    np.testing.assert_allclose(np.real(spectrum[MATLAB_PEAK_INDICES]), MATLAB_PEAK_HEIGHTS, rtol=1e-8, atol=0)
    np.testing.assert_allclose(np.linalg.norm(spectrum), MATLAB_SPECTRUM_NORM, rtol=1e-8, atol=0)


def test_the_two_spectra_go_into_two_stacked_panels(example_run):
    """kfigure(); subplot(2,1,1); plot_1d(...); ... subplot(2,1,2); plot_1d(...); each with kxlabel."""
    events, axes, labels, geometries = example_run

    assert len(axes) == 1
    assert geometries == [[(2, 1, 0, 0), (2, 1, 1, 1)]]
    assert labels == [[CARBON_AXIS_LABEL, CARBON_AXIS_LABEL]]

    plots = _events_of(events, 'plot_1d')
    assert len(plots) == 2
    assert plots[0][1] is axes[0][0]
    assert plots[1][1] is axes[0][1]

    captured = np.asarray(_events_of(events, 'capture')[0][1]['spectrum']).ravel()
    assert np.array_equal(plots[1][2].ravel(), np.real(captured))
    assert not np.allclose(plots[0][2].ravel(), plots[1][2].ravel(), rtol=1e-3, atol=0)
