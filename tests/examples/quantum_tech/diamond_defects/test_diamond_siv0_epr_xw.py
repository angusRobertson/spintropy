"""Tests for examples/quantum_tech/diamond_defects/diamond_siv0_epr_xw.py.

diamond_siv0_epr_xw.m builds the neutral silicon-vacancy centre with
diamond_siv0(), sweeps the field twice over one spin system, at X band and
then at W band, and plots each spectrum against the field axis that fieldsweep
returns as its second output, par_x and then par_w. The two sweeps are nearly
all of the example's cost, so fieldsweep is replaced here by a recorder. It
writes the field axis of the window it is given into the caller's dictionary,
as Spintropy's fieldsweep does, and returns a complex spectrum of its own for
each band. diamond_siv0, create, basis and the plotting run for real.

What is checked is what the example decides for itself:

- the centre it asks diamond_siv0() for, the field it sets and the basis it
  asks for, which are the .m's;
- each sweep's parameters, which are the .m's, in the .m's order;
- what it captures for the parity comparison: each band's field axis and
  spectrum, under the names the MATLAB side gives par_x.b_axis, spec_x,
  par_w.b_axis and spec_w. The comparison pairs the two sides by name. The
  recorder's axes and spectra differ from band to band, so a par_x that
  aliased the live parameters dictionary would capture the W-band axis under
  par_x_b_axis and fail here.

Coverage: SCOPE31-PARTIAL -- what the example hands to diamond_siv0() and
fieldsweep(), and what it captures. The simulation itself is covered only by
the corpus run.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.examples.quantum_tech.diamond_defects import diamond_siv0_epr_xw as module

# diamond_siv0_epr_xw.m: the centre model parameters
CENTRE = {'orientation': '111', 'silicon': '29Si', 'n_13c': 0}

# diamond_siv0_epr_xw.m: the parameters both sweeps share
COMMON = {
    'spins': ['E3'],
    'grid': 'rep_2ang_100pts_sph',
    'fwhm': 0.001,
    'int_tol': 1e-4,
    'tm_tol': 0.001,
    'npoints': 2048,
    'rspt_order': np.inf,
}

# diamond_siv0_epr_xw.m: each band's microwave frequency in Hz and field window in T, in the order it sweeps them
BANDS = [{'mw_freq': 9.5e9, 'window': [0.1, 0.5]}, {'mw_freq': 94e9, 'window': [3.2, 3.5]}]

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
    """Run the example once, with diamond_siv0, fieldsweep and spinach_capture recorded."""
    import matplotlib.pyplot as plt

    # What each recorder is handed, and the model builder the example would have called
    centres: list[dict] = []
    sweeps: list[dict] = []
    captures: list[dict] = []
    real_diamond_siv0 = module.diamond_siv0

    # Keep what the example asks diamond_siv0() for, then build the real spin system
    def recording_diamond_siv0(parameters):
        centres.append(dict(parameters))
        return real_diamond_siv0(parameters)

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
        patch.setattr(module, 'diamond_siv0', recording_diamond_siv0)
        patch.setattr(module, 'fieldsweep', recording_fieldsweep)
        patch.setattr(module, 'spinach_capture', recording_capture, raising=False)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        try:
            module.diamond_siv0_epr_xw()
        finally:
            plt.close('all')

    return centres, sweeps, captures


def test_the_centre_and_the_spin_system_are_the_m_files(recorded):
    """diamond_siv0(siv0_params) once, then sys.magnet=1 and a zeeman-hilb basis with no approximation."""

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

    np.testing.assert_array_equal(outputs['par_x_b_axis'], np.linspace(0.1, 0.5, 2048))
    np.testing.assert_array_equal(outputs['par_x_b_axis'], x_band['b_axis'])
    np.testing.assert_array_equal(outputs['spec_x'], x_band['spectrum'])
    np.testing.assert_array_equal(outputs['par_w_b_axis'], np.linspace(3.2, 3.5, 2048))
    np.testing.assert_array_equal(outputs['par_w_b_axis'], w_band['b_axis'])
    np.testing.assert_array_equal(outputs['spec_w'], w_band['spectrum'])
