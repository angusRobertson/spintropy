"""Tests for examples/quantum_tech/diamond_defects/diamond_gev0_epr_xw.py.

diamond_gev0_epr_xw.m builds the neutral germanium-vacancy centre with
diamond_gev0(), sweeps the field twice over one spin system, at X band and
then at W band, and plots each spectrum against the field axis that fieldsweep
returns as its second output, par_x and then par_w. The two sweeps are nearly
all of the example's cost, so fieldsweep is replaced here by a recorder. It
writes the field axis of the window it is given into the caller's dictionary,
as Spintropy's fieldsweep does, and returns a complex spectrum of its own for
each band. diamond_gev0, create, basis and the plotting run for real.

What is checked is what the example decides for itself:

- the centre it asks diamond_gev0() for, the field it sets and the basis it
  asks for, which are the .m's;
- each sweep's parameters, which are the .m's, in the .m's order;
- what it captures for the parity comparison: each band's field axis and
  spectrum, under the names the MATLAB side gives par_x.b_axis, spec_x,
  par_w.b_axis and spec_w. The comparison pairs the two sides by name, so a
  name of the Python side's own, such as b_axis_x, holds a quantity MATLAB
  never records under it. The recorder's axes and spectra differ from band
  to band, so a par_x that aliased the live parameters dictionary would
  capture the W-band axis under par_x_b_axis and fail here.

Coverage: SCOPE31-PARTIAL -- what the example hands to diamond_gev0() and
fieldsweep(), and what it captures. The simulation itself is covered only by
the corpus run.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.examples.quantum_tech.diamond_defects import diamond_gev0_epr_xw as module

# diamond_gev0_epr_xw.m: the centre model parameters
CENTRE = {'orientation': '111', 'germanium': 'none'}

# diamond_gev0_epr_xw.m: the parameters both sweeps share
COMMON = {
    'spins': ['E3'],
    'grid': 'rep_2ang_100pts_sph',
    'fwhm': 1e-3,
    'int_tol': 1e-3,
    'tm_tol': 0.01,
    'npoints': 2048,
    'rspt_order': np.inf,
}

# diamond_gev0_epr_xw.m: each band's microwave frequency in Hz and field window in T, in the order it sweeps them
BANDS = [{'mw_freq': 9.5e9, 'window': [0.05, 0.45]}, {'mw_freq': 94e9, 'window': [3.25, 3.46]}]

# The names the MATLAB side captures par_x.b_axis, spec_x, par_w.b_axis and spec_w under
CAPTURE_NAMES = {'par_x_b_axis', 'spec_x', 'par_w_b_axis', 'spec_w'}


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def recorded():
    """Run the example once, with diamond_gev0, fieldsweep and spinach_capture recorded."""
    import matplotlib.pyplot as plt

    # What each recorder is handed, and the model builder the example would have called
    centres: list[dict] = []
    sweeps: list[dict] = []
    captures: list[dict] = []
    real_diamond_gev0 = module.diamond_gev0

    # Keep what the example asks diamond_gev0() for, then build the real spin system
    def recording_diamond_gev0(parameters):
        centres.append(dict(parameters))
        return real_diamond_gev0(parameters)

    # Keep what each sweep is handed, and hand back an axis and a spectrum in place of the simulation
    def recording_fieldsweep(spin_system, parameters):
        # Keep what this sweep was handed, before anything is written back
        handed = dict(parameters)

        # Hand the field axis back in the caller's dictionary, as Spintropy's fieldsweep does
        window = parameters['window']
        parameters['b_axis'] = np.linspace(window[0], window[1], parameters['npoints'])

        # A complex spectrum of this sweep's own, so that the two bands cannot be confused
        spectrum = (len(sweeps) + 1) * np.linspace(0.0, 1.0, parameters['npoints']) + 0j
        sweeps.append(
            {'spin_system': spin_system, 'handed': handed, 'b_axis': parameters['b_axis'], 'spectrum': spectrum}
        )
        return spectrum

    # Keep every capture call's outputs, by name
    def recording_capture(**outputs):
        captures.append(outputs)

    # Run the example once with the recorders in place, and close its figure whatever happens
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'diamond_gev0', recording_diamond_gev0)
        patch.setattr(module, 'fieldsweep', recording_fieldsweep)
        patch.setattr(module, 'spinach_capture', recording_capture, raising=False)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        try:
            module.diamond_gev0_epr_xw()
        finally:
            plt.close('all')

    return centres, sweeps, captures


def test_the_centre_and_the_spin_system_are_the_m_files(recorded):
    """diamond_gev0(gev0_params) once, then sys.magnet=1 and a zeeman-hilb basis with no approximation."""

    centres, sweeps, _ = recorded

    assert centres == [CENTRE]
    assert len(sweeps) == 2
    spin_system = sweeps[0]['spin_system']
    assert sweeps[1]['spin_system'] is spin_system
    assert spin_system['inter']['magnet'] == 1
    assert spin_system['bas']['formalism'] == 'zeeman-hilb'
    assert spin_system['bas']['approximation'] == 'none'


def test_each_band_is_swept_with_the_m_files_parameters(recorded):
    """Two sweeps, X band then W band, each with the .m's common parameters and its own band's."""

    _, sweeps, _ = recorded
    names = [*COMMON, 'mw_freq', 'window']

    handed = [{name: sweep['handed'][name] for name in names} for sweep in sweeps]
    assert handed == [{**COMMON, **band} for band in BANDS]


def test_one_capture_holds_the_names_the_matlab_side_records(recorded):
    """One call of spinach_capture, under the four names and no others."""

    _, _, captures = recorded

    assert len(captures) == 1
    assert set(captures[0]) == CAPTURE_NAMES


def test_each_band_captures_its_own_field_axis_and_spectrum(recorded):
    """par_x_b_axis and spec_x are the X-band sweep's, par_w_b_axis and spec_w the W-band sweep's."""

    _, sweeps, captures = recorded
    assert len(captures) == 1
    outputs = captures[0]
    x_band, w_band = sweeps

    np.testing.assert_array_equal(outputs['par_x_b_axis'], np.linspace(0.05, 0.45, 2048))
    np.testing.assert_array_equal(outputs['par_x_b_axis'], x_band['b_axis'])
    np.testing.assert_array_equal(outputs['spec_x'], x_band['spectrum'])
    np.testing.assert_array_equal(outputs['par_w_b_axis'], np.linspace(3.25, 3.46, 2048))
    np.testing.assert_array_equal(outputs['par_w_b_axis'], w_band['b_axis'])
    np.testing.assert_array_equal(outputs['spec_w'], w_band['spectrum'])


# diamond_gev0_epr_xw.m: the arguments of its two plot calls, in order, as the .m spells them
MATLAB_PLOTS = [('par_x.b_axis', 'spec_x'), ('par_w.b_axis', 'spec_w')]


@pytest.fixture(scope='module')
def plotted_and_captured():
    """Run the example once more, with fieldsweep stubbed and every plot call and capture recorded."""
    import matplotlib.pyplot as plt

    # What each plot call is handed, every capture call's outputs, and the sweeps made so far
    plots: list[tuple] = []
    captures: list[dict] = []
    sweep_count = [0]
    real_plot = plt.plot

    # Hand the field axis back in the caller's dictionary, and a spectrum of this sweep's own
    def stub_fieldsweep(spin_system, parameters):
        sweep_count[0] += 1
        window = parameters['window']
        parameters['b_axis'] = np.linspace(window[0], window[1], parameters['npoints'])
        return sweep_count[0] * np.linspace(1.0, 2.0, parameters['npoints']) + 0j

    # Keep the arguments of each plot call, then draw it
    def recording_plot(*args, **kwargs):
        plots.append(args)
        return real_plot(*args, **kwargs)

    # Keep every capture call's outputs, by name
    def recording_capture(**outputs):
        captures.append(outputs)

    # Run the example with the recorders in place, and close its figure whatever happens
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'fieldsweep', stub_fieldsweep)
        patch.setattr(module, 'spinach_capture', recording_capture, raising=False)
        patch.setattr(plt, 'plot', recording_plot)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        try:
            module.diamond_gev0_epr_xw()
        finally:
            plt.close('all')

    return plots, captures


def test_each_plotted_array_is_captured_under_its_m_file_name(plotted_and_captured):
    """Each .m plot argument, with '.' read as '_', names a captured array equal to what was plotted."""

    plots, captures = plotted_and_captured

    assert len(captures) == 1
    assert len(plots) == len(MATLAB_PLOTS)
    for (axis_name, spectrum_name), (axis_plotted, spectrum_plotted) in zip(MATLAB_PLOTS, plots):
        np.testing.assert_array_equal(captures[0][axis_name.replace('.', '_')], axis_plotted)
        np.testing.assert_array_equal(np.real(captures[0][spectrum_name]), np.real(spectrum_plotted))
