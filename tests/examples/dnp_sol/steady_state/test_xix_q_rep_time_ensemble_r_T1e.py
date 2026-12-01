"""Tests for examples/dnp_sol/steady_state/xix_q_rep_time_ensemble_r_T1e.py: the parity capture.

The results this example declares for the MATLAB parity comparison, ``rep_time`` and ``dnp``, are
computed by the helper ``xix_rep_time_ensemble_r``, which the entry point calls once per electron T1
in a plain loop, as the ``.m``'s main calls its local function of the same name. The Python helper
ends by returning them, so a capture call after that ``return`` would never run; instead the entry
point binds what each call returns, and records it once, after its loop. That is the last call's
values, the shortest T1e, which is what the generated MATLAB copy's hook keeps: its call sits at the
end of the MATLAB helper, which returns nothing, and its last call overwrites the others.

The example is far too slow for a unit test, so nothing here propagates: ``powder()`` is replaced
by a stub and ``spinach_capture()`` by a recorder, while ``create()``, ``basis()``, ``state()`` and
``gaussleg()`` run for real on the two-spin system. The stub's value encodes the curve, the
distance and the repetition time, so the captured ``dnp`` is checked against a distance average
computed here, independently of the example.

``TestTheCaptureFile`` runs the entry point once more, through the real ``spinach_capture()`` and its
writer, and reads back the file the parity harness reads. There the ``powder()`` stub depends only on
physical inputs, the swept T1e and the distance of the last ``create()`` input and the repetition
time the call's shot spacing implies, so the file is checked against values worked out by hand from
the ``.m``: its last T1e, its repetition-time axis, and a distance average that a Gauss-Legendre
identity gives without ``gaussleg()``.

Coverage: SCOPE31-PARTIAL -- the parity capture and the T1e sweep that drives it. No DNP physics
is computed; ``xixdnp_steady`` is never called.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.examples.dnp_sol.steady_state.xix_q_rep_time_ensemble_r_T1e as module
from spintropy import gaussleg

# The electron T1 values the entry point sweeps, seconds, in its order
SWEEP = [10e-3, 3.0e-3, 1.0e-3, 0.3e-3, 0.1e-3]

# The repetition times of every curve, seconds
REP_TIME = np.logspace(-5, -3, 30)

# The distance ensemble, and the normalised distance average of the stub's distance term
DISTANCES, WEIGHTS = gaussleg(3.5, 20, 3)
JACOBIAN = DISTANCES**2 * WEIGHTS
MEAN_DISTANCE_TERM = np.sum(0.25 * np.arange(1, len(DISTANCES) + 1) * JACOBIAN) / np.sum(JACOBIAN)

# Imaginary part the powder stub returns, so a dropped imaginary part cannot pass
IMAG = 1e3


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
    """One run of the entry point with powder() stubbed and spinach_capture() recorded."""
    import matplotlib.pyplot as plt

    seen: dict = {'rates': [], 'capture': []}
    real_create = module.create

    def recording_create(sys, inter):
        seen['rates'].append(inter['r1_rates'][0])
        return real_create(sys, inter)

    def stub_powder(spin_system, pulse_sequence, parameters, assumptions):
        curve, distance = divmod(len(seen['rates']) - 1, len(DISTANCES))
        repetition = parameters['shot_spacing'] + 2 * parameters['nloops'] * parameters['pulse_dur']
        return complex(1000.0 * (curve + 1) + 1e3 * repetition + 0.25 * (distance + 1), IMAG)

    def recording_capture(**outputs):
        seen['capture'].append({name: np.array(value) for name, value in outputs.items()})

    plt.close('all')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'create', recording_create)
        patch.setattr(module, 'powder', stub_powder)
        patch.setattr(module, 'spinach_capture', recording_capture, raising=False)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.xix_q_rep_time_ensemble_r_T1e()
        plt.close('all')
    return seen


class TestTheSweep:
    """The helper runs once per T1e, over the whole distance ensemble."""

    def test_each_curve_builds_one_spin_system_per_distance_at_its_t1e(self, recorded):
        expected = np.repeat(1 / np.array(SWEEP), len(DISTANCES))
        np.testing.assert_allclose(recorded['rates'], expected, rtol=1e-15, atol=0)


class TestTheCapture:
    """The entry point records the two declared keys once, after its loop: the last T1e's curve."""

    def test_the_entry_point_records_once(self, recorded):
        assert len(recorded['capture']) == 1

    def test_the_record_holds_exactly_the_declared_keys(self, recorded):
        assert set(recorded['capture'][0]) == {'rep_time', 'dnp'}

    def test_the_rep_time_is_the_curve_axis(self, recorded):
        np.testing.assert_allclose(recorded['capture'][0]['rep_time'], REP_TIME, rtol=0, atol=0)

    def test_the_dnp_is_the_distance_average_of_the_last_curve(self, recorded):
        dnp = recorded['capture'][0]['dnp']
        assert dnp.shape == (len(REP_TIME),)
        expected = 1000.0 * len(SWEEP) + 1e3 * REP_TIME + MEAN_DISTANCE_TERM
        np.testing.assert_allclose(np.real(dnp), expected, rtol=1e-13, atol=0)
        np.testing.assert_allclose(np.imag(dnp), IMAG, rtol=1e-13, atol=0)


# The file the real capture hook writes, against values worked out by hand from the .m

# The .m's main ends its T1e list with 0.1 ms, so that call's values are the ones both hooks keep, seconds
LAST_T1E = 0.1e-3

# The .m's rep_time=logspace(-5,-3,30): thirty points from 10 us to 1 ms, evenly spaced in log10, seconds
HAND_REP_TIME = 10.0 ** (-5 + 2 * np.arange(30) / 29)

# Gauss-Legendre quadrature with two or more nodes integrates r**3 exactly, so the r**2-weighted mean
# distance over the .m's window [3.5, 20] Angstrom is a ratio of two integrals, whatever the nodes
MEAN_DISTANCE = 3 * (20**4 - 3.5**4) / (4 * (20**3 - 3.5**3))

# The stub's real constant, which keeps every value far from zero, and its imaginary part
STUB_BASELINE = 1e4
STUB_IMAG = 1e3


@pytest.fixture(scope='module')
def written(tmp_path_factory):
    """What one run of the entry point writes through the real ``spinach_capture()`` and its writer.

    ``powder()`` is stubbed by a function of physical inputs alone, never of a call count:
    ``STUB_BASELINE + 1e3*log10(T1e) + rep_time_us*r + 1j*STUB_IMAG``, with the repetition time
    recovered from the shot spacing as the .m forms it, and T1e and the distance r read from the last
    ``create()`` input. Returns the stored arrays by name, or an empty dict if no file was written.
    """
    import matplotlib.pyplot as plt

    import spintropy.kernel.utilities.spinach_capture as hook

    destination = tmp_path_factory.mktemp('capture') / 'capture.npz'
    latest: dict = {}
    real_create = module.create

    def remembering_create(sys, inter):
        latest['t1e'] = 1 / inter['r1_rates'][0]
        latest['distance'] = float(inter['coordinates'][1][2])
        return real_create(sys, inter)

    def stub_powder(spin_system, pulse_sequence, parameters, assumptions):
        swept = 1e3 * np.log10(latest['t1e'])
        repetition_us = 1e6 * (parameters['shot_spacing'] + 2 * parameters['nloops'] * parameters['pulse_dur'])
        return STUB_BASELINE + swept + repetition_us * latest['distance'] + 1j * STUB_IMAG

    # Capture switched on into this run's own file, with an empty buffer and no exit flush armed
    plt.close('all')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('SPINTROPY_CAPTURE', str(destination))
        patch.setattr(hook, '_BUFFER', {})
        patch.setattr(hook, '_REGISTERED', True)
        patch.setattr(module, 'create', remembering_create)
        patch.setattr(module, 'powder', stub_powder)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.xix_q_rep_time_ensemble_r_T1e()

        # The buffer written out as the exit flush would write it
        hook._flush()
        plt.close('all')

    # Whatever the writer left, read back by name
    if not destination.is_file():
        return {}
    with np.load(destination) as stored:
        return {name: stored[name] for name in stored.files}


class TestTheCaptureFile:
    """The file the parity harness reads holds the .m's last T1e curve, under the generated MATLAB copy's keys.

    The MATLAB hook keeps its helper's last call, so whatever the example's loop does, the file must
    hold the curve for the .m's last T1e. Every expected value comes from the .m alone: that T1e, the
    repetition-time axis, and the distance average by the Gauss-Legendre identity above.
    """

    def test_the_file_holds_the_two_keys_and_names_this_example(self, written):
        assert written, 'the entry point wrote no capture file'
        assert set(written) == {'spintropy_provenance', 'rep_time', 'dnp'}
        assert 'xix_q_rep_time_ensemble_r_T1e.py' in str(written['spintropy_provenance'])

    def test_the_rep_time_is_the_m_s_axis(self, written):
        np.testing.assert_allclose(written['rep_time'], HAND_REP_TIME, rtol=1e-14, atol=0)

    def test_the_dnp_is_the_last_t1e_s_complex_distance_average(self, written):
        dnp = np.squeeze(written['dnp'])
        swept = 1e3 * np.log10(LAST_T1E)
        expected = STUB_BASELINE + swept + 1e6 * HAND_REP_TIME * MEAN_DISTANCE + 1j * STUB_IMAG
        assert dnp.shape == HAND_REP_TIME.shape
        np.testing.assert_allclose(dnp, expected, rtol=1e-12, atol=0)
