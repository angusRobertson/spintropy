"""Tests for examples/dnp_sol/steady_state/xix_q_con_time_ensemble_r_T2n.py: the parity capture.

The results this example declares for the MATLAB parity comparison, ``contact_times`` and ``dnp``,
exist only inside the helper ``_xix_contact_curve_ensemble_r``, which the entry point calls once per
nuclear T2 in a plain loop, as the ``.m``'s main calls its local function
``xix_contact_curve_ensemble_r``. The entry point binds neither, so the capture call sits at the end
of the helper, where the generated MATLAB copy puts its own, and each language's hook keeps the
values of the last call, the shortest T2n.

The example is far too slow for a unit test, so nothing here propagates: ``powder()`` is replaced by a stub and
``spinach_capture()`` by a recorder, while ``create()``, ``basis()``, ``state()`` and
``gaussleg()`` run for real on the two-spin system. The stub's value encodes the curve, the
distance and the loop count, so the captured ``dnp`` is checked against a distance average
computed here, independently of the example.

``TestTheCaptureFile`` runs the entry point once more, through the real ``spinach_capture()`` and its
writer, and reads back the file the parity harness reads. There the ``powder()`` stub depends only on
physical inputs, the swept T2n and the distance of the last ``create()`` input and the call's loop
count, so the file is checked against values worked out by hand from the ``.m``: its last T2n, its
contact-time axis, and a distance average that a Gauss-Legendre identity gives without ``gaussleg()``.

Coverage: SCOPE31-PARTIAL -- the parity capture and the T2n sweep that drives it. No DNP physics
is computed; ``xixdnp_steady`` is never called.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.examples.dnp_sol.steady_state.xix_q_con_time_ensemble_r_T2n as module
from spintropy import gaussleg

# The nuclear T2 values the entry point sweeps, seconds, in its order
SWEEP = [2000e-6, 200e-6, 20e-6, 2e-6, 0.2e-6]

# The XiX loop counts of every contact curve, and the contact time each gives
LOOP_COUNTS = np.arange(1, 65)
CONTACT_TIMES = 2 * 48e-9 * LOOP_COUNTS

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
        seen['rates'].append(inter['r2_rates'][1])
        return real_create(sys, inter)

    def stub_powder(spin_system, pulse_sequence, parameters, assumptions):
        curve, distance = divmod(len(seen['rates']) - 1, len(DISTANCES))
        return complex(1000.0 * (curve + 1) + parameters['nloops'] + 0.25 * (distance + 1), IMAG)

    def recording_capture(**outputs):
        seen['capture'].append({name: np.array(value) for name, value in outputs.items()})

    plt.close('all')
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'create', recording_create)
        patch.setattr(module, 'powder', stub_powder)
        patch.setattr(module, 'spinach_capture', recording_capture, raising=False)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.xix_q_con_time_ensemble_r_T2n()
        plt.close('all')
    return seen


class TestTheSweep:
    """The helper runs once per T2n, over the whole distance ensemble."""

    def test_each_curve_builds_one_spin_system_per_distance_at_its_t2n(self, recorded):
        expected = np.repeat(1 / np.array(SWEEP), len(DISTANCES))
        np.testing.assert_allclose(recorded['rates'], expected, rtol=1e-15, atol=0)


class TestTheCapture:
    """The helper records the two declared keys once per T2n, so the last record is the last T2n's."""

    def test_the_helper_records_once_per_t2n(self, recorded):
        assert len(recorded['capture']) == len(SWEEP)

    def test_each_record_holds_exactly_the_declared_keys(self, recorded):
        for record in recorded['capture']:
            assert set(record) == {'contact_times', 'dnp'}

    @pytest.mark.parametrize('curve', range(len(SWEEP)))
    def test_the_contact_times_are_the_curve_axis(self, recorded, curve):
        np.testing.assert_allclose(recorded['capture'][curve]['contact_times'], CONTACT_TIMES, rtol=1e-15, atol=0)

    @pytest.mark.parametrize('curve', range(len(SWEEP)))
    def test_the_dnp_is_the_distance_average_of_its_curve(self, recorded, curve):
        dnp = recorded['capture'][curve]['dnp']
        assert dnp.shape == (len(LOOP_COUNTS),)
        expected = 1000.0 * (curve + 1) + LOOP_COUNTS + MEAN_DISTANCE_TERM
        np.testing.assert_allclose(np.real(dnp), expected, rtol=1e-13, atol=0)
        np.testing.assert_allclose(np.imag(dnp), IMAG, rtol=1e-13, atol=0)


# The file the real capture hook writes, against values worked out by hand from the .m

# The .m's main ends its T2n list with 0.2 us, so that call's values are the ones both hooks keep, seconds
LAST_T2N = 0.2e-6

# The .m's contact_times=2*parameters.pulse_dur*loop_counts, with pulse_dur=48e-9 and loop_counts=1:64
HAND_LOOP_COUNTS = np.arange(1, 65)
HAND_CONTACT_TIMES = 96e-9 * HAND_LOOP_COUNTS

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
    ``STUB_BASELINE + 1e3*log10(T2n) + nloops*r + 1j*STUB_IMAG``, with T2n and the distance r read
    from the last ``create()`` input. Returns the stored arrays by name, or an empty dict if no file
    was written.
    """
    import matplotlib.pyplot as plt

    import spintropy.kernel.utilities.spinach_capture as hook

    destination = tmp_path_factory.mktemp('capture') / 'capture.npz'
    latest: dict = {}
    real_create = module.create

    def remembering_create(sys, inter):
        latest['t2n'] = 1 / inter['r2_rates'][1]
        latest['distance'] = float(inter['coordinates'][1][2])
        return real_create(sys, inter)

    def stub_powder(spin_system, pulse_sequence, parameters, assumptions):
        swept = 1e3 * np.log10(latest['t2n'])
        return STUB_BASELINE + swept + parameters['nloops'] * latest['distance'] + 1j * STUB_IMAG

    # Capture switched on into this run's own file, with an empty buffer and no exit flush armed
    plt.close('all')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('SPINTROPY_CAPTURE', str(destination))
        patch.setattr(hook, '_BUFFER', {})
        patch.setattr(hook, '_REGISTERED', True)
        patch.setattr(module, 'create', remembering_create)
        patch.setattr(module, 'powder', stub_powder)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.xix_q_con_time_ensemble_r_T2n()

        # The buffer written out as the exit flush would write it
        hook._flush()
        plt.close('all')

    # Whatever the writer left, read back by name
    if not destination.is_file():
        return {}
    with np.load(destination) as stored:
        return {name: stored[name] for name in stored.files}


class TestTheCaptureFile:
    """The file the parity harness reads holds the .m's last T2n curve, under the generated MATLAB copy's keys.

    The hook keeps the last call's values, as MATLAB's does, so whatever the example's loop does, the
    file must hold the call for the .m's last T2n. Every expected value comes from the .m alone: that
    T2n, the contact-time axis, and the distance average by the Gauss-Legendre identity above.
    """

    def test_the_file_holds_the_two_keys_and_names_this_example(self, written):
        assert written, 'the entry point wrote no capture file'
        assert set(written) == {'spintropy_provenance', 'contact_times', 'dnp'}
        assert 'xix_q_con_time_ensemble_r_T2n.py' in str(written['spintropy_provenance'])

    def test_the_contact_times_are_the_m_s_axis(self, written):
        np.testing.assert_allclose(written['contact_times'], HAND_CONTACT_TIMES, rtol=1e-15, atol=0)

    def test_the_dnp_is_the_last_t2n_s_complex_distance_average(self, written):
        dnp = np.squeeze(written['dnp'])
        swept = 1e3 * np.log10(LAST_T2N)
        expected = STUB_BASELINE + swept + HAND_LOOP_COUNTS * MEAN_DISTANCE + 1j * STUB_IMAG
        assert dnp.shape == HAND_LOOP_COUNTS.shape
        np.testing.assert_allclose(dnp, expected, rtol=1e-12, atol=0)


@pytest.fixture
def figure(monkeypatch):
    """The figure the entry point draws, with each curve's helper replaced by a line of small values."""
    import matplotlib.pyplot as plt

    # Every curve is a line over the contact times 0.096 to 6.144 microseconds, below 2e-4 at its start
    def stub_curve(*sweep_arguments):
        plt.plot(1e6 * CONTACT_TIMES, np.linspace(1e-5, 1e-3, len(CONTACT_TIMES)))

    plt.close('all')
    monkeypatch.setattr(module, '_xix_contact_curve_ensemble_r', stub_curve)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    module.xix_q_con_time_ensemble_r_T2n()
    yield plt.gcf()
    plt.close('all')


class TestTheFigure:
    """The current .m's figure: tight x axis, y from 0 to 14e-4, the infinity label and the T2n legend."""

    def test_the_x_axis_is_tight_over_the_data(self, figure):
        low, high = figure.axes[0].get_xlim()
        assert low == pytest.approx(0.096)
        assert high == pytest.approx(6.144)

    def test_the_y_axis_runs_from_zero_to_14e_minus_4(self, figure):
        assert figure.axes[0].get_ylim() == pytest.approx((0, 14e-4))

    def test_the_axis_labels_are_the_ms(self, figure):
        axes = figure.axes[0]
        assert axes.get_xlabel() == r'XiX contact time ($\mu$s)'
        assert axes.get_ylabel() == r'$\langle I_Z \rangle _{\infty}$'

    def test_the_legend_names_each_t2n(self, figure):
        texts = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
        assert texts == [rf'$T_{{2n}}$ = {value} $\mu$s' for value in ['2000', '200', '20', '2', '0.2']]
