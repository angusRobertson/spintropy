"""Tests for examples/quantum_tech/diamond_defects/diamond_p1_13c_epr_xw.py.

diamond_p1_13c_epr_xw.m builds a twenty-spin P1 centre in 13C-enriched
diamond, removes thirteen weakly coupled 13C sites with kill_spin, sweeps the
field twice over what is left, at X band and then at W band, and plots each
spectrum against the field axis that fieldsweep returns as its second output,
par_x and then par_w. The two sweeps are nearly all of the example's cost, so
fieldsweep is replaced here by a recorder. It writes the field axis of the
window it is given into the caller's dictionary, as Spintropy's fieldsweep
does, and returns a spectrum of its own for each band. diamond_p1_13c, create,
kill_spin, basis and the plotting run for real.

What is checked is what the example decides for itself:

- the spins each sweep is handed. The .m kills spins [5 7:9 11:15 17:20],
  which leaves its spins 1, 2, 3, 4, 6, 10 and 16, labelled E, N_14N, G1_C1,
  G2_C3, G4_C5, G8_C2 and G14_C4 by diamond_p1_13c.m. The example's hit list
  counts from zero: kill_spin refuses a list left 1-based, whose 20 is past
  the last spin, and a list rebased twice keeps other sites;
- each sweep's microwave frequency, field window and point count, which are
  the .m's, in the .m's order;
- what it captures for the parity comparison: each band's field axis and
  spectrum, under the names the MATLAB side gives par_x.b_axis, spec_x,
  par_w.b_axis and spec_w. The comparison pairs the two sides by name, so a
  name of the Python side's own holds a quantity MATLAB never records under
  it. The recorder's axes and spectra differ from band to band, so a par_x
  that aliased the live parameters dictionary would capture the W-band axis
  under par_x_b_axis and fail here.

Coverage: SCOPE31-PARTIAL -- the spins kill_spin leaves, what the example
hands to fieldsweep(), and what it captures. The simulation itself is covered
only by the corpus run.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.examples.quantum_tech.diamond_defects import diamond_p1_13c_epr_xw as module

# diamond_p1_13c.m's labels of the spins diamond_p1_13c_epr_xw.m keeps: its spins 1, 2, 3, 4, 6, 10 and 16
KEPT_LABELS = ['E', 'N_14N', 'G1_C1', 'G2_C3', 'G4_C5', 'G8_C2', 'G14_C4']

# diamond_p1_13c_epr_xw.m: each band's microwave frequency in Hz and field window in T, in the order it sweeps them
BANDS = [(9.5e9, [0.31, 0.36]), (94e9, [3.33, 3.38])]

# diamond_p1_13c_epr_xw.m: the number of points on the field axis of both sweeps
NPOINTS = 1024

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
    """Run the example once, with fieldsweep and spinach_capture recorded."""
    import matplotlib.pyplot as plt

    sweeps: list[dict] = []
    captures: list[dict] = []

    def recording_fieldsweep(spin_system, parameters):
        # Hand the field axis back in the caller's dictionary, as Spintropy's fieldsweep does
        window = parameters['window']
        parameters['b_axis'] = np.linspace(window[0], window[1], parameters['npoints'])

        # A complex spectrum of this sweep's own, so that the two bands cannot be confused
        spectrum = (len(sweeps) + 1) * np.linspace(0.0, 1.0, parameters['npoints']) + 0j
        sweeps.append(
            {
                'labels': list(spin_system['comp']['labels']),
                'isotopes': list(spin_system['comp']['isotopes']),
                'mw_freq': parameters['mw_freq'],
                'window': list(window),
                'npoints': parameters['npoints'],
                'b_axis': parameters['b_axis'],
                'spectrum': spectrum,
            }
        )
        return spectrum

    # Keep every capture call's outputs, by name
    def recording_capture(**outputs):
        captures.append(outputs)

    # Run the example once with both recorders in place, and close its figure whatever happens
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'fieldsweep', recording_fieldsweep)
        patch.setattr(module, 'spinach_capture', recording_capture, raising=False)
        try:
            module.diamond_p1_13c_epr_xw()
        finally:
            plt.close('all')

    return sweeps, captures


def test_each_sweep_is_handed_the_seven_spins_the_m_file_keeps(recorded):
    """The electron, the 14N nucleus and the five 13C sites the .m keeps, in its order."""

    sweeps, _ = recorded

    assert [sweep['labels'] for sweep in sweeps] == [KEPT_LABELS, KEPT_LABELS]
    assert [sweep['isotopes'] for sweep in sweeps] == [['E', '14N'] + ['13C'] * 5] * 2


def test_each_band_is_swept_with_the_m_files_frequency_and_window(recorded):
    """Two sweeps, X band then W band, each on the .m's number of field points."""

    sweeps, _ = recorded

    assert [(sweep['mw_freq'], sweep['window']) for sweep in sweeps] == BANDS
    assert [sweep['npoints'] for sweep in sweeps] == [NPOINTS, NPOINTS]


def test_one_capture_holds_the_names_the_matlab_side_records(recorded):
    """One call of spinach_capture, under the four names and no others."""

    _, captures = recorded

    assert len(captures) == 1
    assert set(captures[0]) == CAPTURE_NAMES


def test_each_band_captures_its_own_field_axis_and_spectrum(recorded):
    """par_x_b_axis and spec_x are the X-band sweep's, par_w_b_axis and spec_w the W-band sweep's."""

    sweeps, captures = recorded
    assert len(captures) == 1
    outputs = captures[0]
    x_band, w_band = sweeps

    np.testing.assert_array_equal(outputs['par_x_b_axis'], x_band['b_axis'])
    np.testing.assert_array_equal(outputs['spec_x'], x_band['spectrum'])
    np.testing.assert_array_equal(outputs['par_w_b_axis'], w_band['b_axis'])
    np.testing.assert_array_equal(outputs['spec_w'], w_band['spectrum'])
