"""Tests for examples/dnp_sol/steady_state/xix_q_field_profile_ensemble_r_T1n.py: the parity capture.

The results this example declares for the MATLAB parity comparison, ``offsets`` and ``dnp``, exist
only inside the helper ``_xix_field_profile_ensemble_r``, which the entry point calls once per
nuclear T1 in a plain loop, as the ``.m``'s main calls its local function
``xix_field_profile_ensemble_r``. The entry point binds neither, so the capture call sits at the
end of the helper, where the generated MATLAB copy puts its own, and each language's hook keeps the
values of the last call, the shortest T1n.

The example is far too slow for a unit test, so nothing here propagates: ``powder()`` is replaced
by a stub and ``spinach_capture()`` by a recorder, while ``create()``, ``basis()``, ``state()`` and
``gaussleg()`` run for real on the two-spin system. The stub's value encodes the curve, the
distance and the offset, so the captured ``dnp`` is checked against a distance average computed
here, independently of the example.

``TestTheCaptureFile`` runs the entry point once more, through the real ``spinach_capture()`` and its
writer, and reads back the file the parity harness reads. There the ``powder()`` stub depends only on
physical inputs, the swept T1n and the distance of the last ``create()`` input and the call's
offsets, so the file is checked against values worked out by hand from the ``.m``: its last T1n, its
offset axis, and a distance average that a Gauss-Legendre identity gives without ``gaussleg()``.

Coverage: SCOPE31-PARTIAL -- the parity capture and the T1n sweep that drives it. No DNP physics
is computed; ``xixdnp_steady`` is never called.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.examples.dnp_sol.steady_state.xix_q_field_profile_ensemble_r_T1n as module
from spintropy import gaussleg

# The nuclear T1 values the entry point sweeps, seconds, in its order
SWEEP = [50.0, 5.0, 0.5, 0.05, 0.005]

# The microwave resonance offsets of every field profile, Hz
OFFSETS = np.linspace(-100e6, 100e6, 201)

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
        seen['rates'].append(inter['r1_rates'][1])
        return real_create(sys, inter)

    def stub_powder(spin_system, pulse_sequence, parameters, assumptions):
        curve, distance = divmod(len(seen['rates']) - 1, len(DISTANCES))
        offsets_mhz = np.asarray(parameters['el_offs']) / 1e6
        return 1000.0 * (curve + 1) + offsets_mhz + 0.25 * (distance + 1) + 1j * IMAG

    def recording_capture(**outputs):
        seen['capture'].append({name: np.array(value) for name, value in outputs.items()})

    plt.close('all')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'create', recording_create)
        patch.setattr(module, 'powder', stub_powder)
        patch.setattr(module, 'spinach_capture', recording_capture, raising=False)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.xix_q_field_profile_ensemble_r_T1n()
        plt.close('all')
    return seen


class TestTheSweep:
    """The helper runs once per T1n, over the whole distance ensemble."""

    def test_each_curve_builds_one_spin_system_per_distance_at_its_t1n(self, recorded):
        expected = np.repeat(1 / np.array(SWEEP), len(DISTANCES))
        np.testing.assert_allclose(recorded['rates'], expected, rtol=1e-15, atol=0)


class TestTheCapture:
    """The helper records the two declared keys once per T1n, so the last record is the last T1n's."""

    def test_the_helper_records_once_per_t1n(self, recorded):
        assert len(recorded['capture']) == len(SWEEP)

    def test_each_record_holds_exactly_the_declared_keys(self, recorded):
        for record in recorded['capture']:
            assert set(record) == {'offsets', 'dnp'}

    @pytest.mark.parametrize('curve', range(len(SWEEP)))
    def test_the_offsets_are_the_profile_axis(self, recorded, curve):
        np.testing.assert_allclose(recorded['capture'][curve]['offsets'], OFFSETS, rtol=0, atol=0)

    @pytest.mark.parametrize('curve', range(len(SWEEP)))
    def test_the_dnp_is_the_distance_average_of_its_curve(self, recorded, curve):
        dnp = recorded['capture'][curve]['dnp']
        assert dnp.shape == (len(OFFSETS),)
        expected = 1000.0 * (curve + 1) + OFFSETS / 1e6 + MEAN_DISTANCE_TERM
        np.testing.assert_allclose(np.real(dnp), expected, rtol=1e-13, atol=0)
        np.testing.assert_allclose(np.imag(dnp), IMAG, rtol=1e-13, atol=0)


# The file the real capture hook writes, against values worked out by hand from the .m

# The .m's main ends its T1n list with 5 ms, so that call's values are the ones both hooks keep, seconds
LAST_T1N = 0.005

# The .m's offsets=linspace(-100e6,100e6,201): a 1 MHz step from -100 MHz to 100 MHz, Hz
HAND_OFFSETS = 1e6 * np.arange(-100, 101)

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
    ``STUB_BASELINE + 1e3*log10(T1n) + offset_MHz*r + 1j*STUB_IMAG``, with T1n and the distance r
    read from the last ``create()`` input. Returns the stored arrays by name, or an empty dict if no
    file was written.
    """
    import matplotlib.pyplot as plt

    import spintropy.kernel.utilities.spinach_capture as hook

    destination = tmp_path_factory.mktemp('capture') / 'capture.npz'
    latest: dict = {}
    real_create = module.create

    def remembering_create(sys, inter):
        latest['t1n'] = 1 / inter['r1_rates'][1]
        latest['distance'] = float(inter['coordinates'][1][2])
        return real_create(sys, inter)

    def stub_powder(spin_system, pulse_sequence, parameters, assumptions):
        swept = 1e3 * np.log10(latest['t1n'])
        offsets_mhz = np.asarray(parameters['el_offs']) / 1e6
        return STUB_BASELINE + swept + offsets_mhz * latest['distance'] + 1j * STUB_IMAG

    # Capture switched on into this run's own file, with an empty buffer and no exit flush armed
    plt.close('all')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('SPINTROPY_CAPTURE', str(destination))
        patch.setattr(hook, '_BUFFER', {})
        patch.setattr(hook, '_REGISTERED', True)
        patch.setattr(module, 'create', remembering_create)
        patch.setattr(module, 'powder', stub_powder)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.xix_q_field_profile_ensemble_r_T1n()

        # The buffer written out as the exit flush would write it
        hook._flush()
        plt.close('all')

    # Whatever the writer left, read back by name
    if not destination.is_file():
        return {}
    with np.load(destination) as stored:
        return {name: stored[name] for name in stored.files}


class TestTheCaptureFile:
    """The file the parity harness reads holds the .m's last T1n curve, under the generated MATLAB copy's keys.

    The hook keeps the last call's values, as MATLAB's does, so whatever the example's loop does, the
    file must hold the call for the .m's last T1n. Every expected value comes from the .m alone: that
    T1n, the offset axis, and the distance average by the Gauss-Legendre identity above.
    """

    def test_the_file_holds_the_two_keys_and_names_this_example(self, written):
        assert written, 'the entry point wrote no capture file'
        assert set(written) == {'spintropy_provenance', 'offsets', 'dnp'}
        assert 'xix_q_field_profile_ensemble_r_T1n.py' in str(written['spintropy_provenance'])

    def test_the_offsets_are_the_m_s_axis(self, written):
        np.testing.assert_allclose(written['offsets'], HAND_OFFSETS, rtol=0, atol=1e-6)

    def test_the_dnp_is_the_last_t1n_s_complex_distance_average(self, written):
        dnp = np.squeeze(written['dnp'])
        swept = 1e3 * np.log10(LAST_T1N)
        expected = STUB_BASELINE + swept + (HAND_OFFSETS / 1e6) * MEAN_DISTANCE + 1j * STUB_IMAG
        assert dnp.shape == HAND_OFFSETS.shape
        np.testing.assert_allclose(dnp, expected, rtol=1e-12, atol=0)
