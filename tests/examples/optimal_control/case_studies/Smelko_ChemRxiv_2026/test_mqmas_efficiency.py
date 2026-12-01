"""Tests for examples/optimal_control/case_studies/Smelko_ChemRxiv_2026/mqmas_efficiency.py.

The example runs the z-filtered 27Al MQMAS sequence over a 12800-member
powder and rotor phase ensemble, once with hard pulses and once with the
optimal control waveforms, and prints the two efficiencies and their ratio.
That takes minutes on many cores, which is the example corpus's job. Here the
drift ensemble is replaced by a stand-in of four members, parfor() by a
stand-in that returns fixed signals for each of the two passes, and
spinach_capture() by a recorder. The spin system, the hard pulse slicing and
the waveform files are real.

What each check fails on:

- **One capture, of the two declared outputs.** An example without the call
  records nothing, and one whose keys differ from the declared ones leaves the
  two languages captured under different names.
- **efficiency is abs(mean(signals)) of each pass, hard pulses first**, as
  efficiency(s) is after the .m's loop over sequences={hard_pulses,oc_pulses}:
  two real numbers, each the modulus of the mean of the signals parfor()
  returned in its pass, and the first pass is the one whose first pulse is the
  100 kHz hard pulse.
- **mq_order is the coherence order the .m sets**, 5.
- **Every output is a numeric array**, which is what the hook can archive.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.io import loadmat

from spintropy.demodata import demodata_path
from spintropy.examples.optimal_control.case_studies.Smelko_ChemRxiv_2026 import mqmas_efficiency as module
from spintropy.examples.optimal_control.case_studies.Smelko_ChemRxiv_2026.mqmas_ct_signal import mqmas_ct_signal

# The outputs the example declares for the parity comparison
DECLARED_KEYS = {'efficiency', 'mq_order'}

# How many members the stand-in drift ensemble has
ENSEMBLE_SIZE = 4

# The signals the stand-in parfor() returns, hard pulse pass first, then optimal control
SIGNALS = (
    np.array([0.011 + 0.002j, 0.009 - 0.001j, 0.012 + 0.0j, 0.010 + 0.003j]),
    np.array([0.25 - 0.02j, 0.27 + 0.01j, 0.26 + 0.0j, 0.24 - 0.03j]),
)

# The hard excitation pulse's amplitude, 100 kHz in angular units
HARD_EXCITATION = 2 * np.pi * 100e3


@pytest.fixture(scope='module')
def run():
    """One run with stand-in drifts and parfor(), recording every parfor() and spinach_capture() call."""
    record: dict = {'parfor': [], 'captures': []}

    def fake_mas_drifts(spin_system, parameters):
        return [('drift', member) for member in range(ENSEMBLE_SIZE)]

    def fake_parfor(body, items, broadcast=()):
        record['parfor'].append({'body': body, 'items': list(items), 'broadcast': broadcast})
        return list(SIGNALS[len(record['parfor']) - 1])

    def recorder(**outputs):
        record['captures'].append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'mas_drifts', fake_mas_drifts)
        patcher.setattr(module, 'parfor', fake_parfor)
        patcher.setattr(module, 'spinach_capture', recorder, raising=False)
        module.mqmas_efficiency()
    return record


def test_the_example_captures_once(run):
    """One call, after the report."""
    assert len(run['captures']) == 1


def test_the_capture_holds_the_declared_outputs(run):
    """The two names the parity comparison joins the two languages by."""
    assert set(run['captures'][0]) == DECLARED_KEYS


def test_every_output_is_a_numeric_array(run):
    """No container the hook would refuse."""
    for name, value in run['captures'][0].items():
        assert np.asarray(value).dtype.kind in 'biufc', name


def test_the_two_passes_are_hard_pulses_then_optimal_control(run):
    """Each pass is one parfor() of the companion body over the ensemble, the hard pulses first."""
    passes = run['parfor']
    assert len(passes) == 2
    for record in passes:
        assert record['body'] is mqmas_ct_signal
        assert record['items'] == list(range(ENSEMBLE_SIZE))

    # The pulses are the second element of the broadcast, each an (amplitudes, durations) pair
    hard_amplitudes = np.asarray(passes[0]['broadcast'][1][0][0])
    np.testing.assert_array_equal(hard_amplitudes[0], np.full(hard_amplitudes.shape[1], HARD_EXCITATION))
    np.testing.assert_array_equal(hard_amplitudes[1], np.zeros(hard_amplitudes.shape[1]))
    excitation = loadmat(demodata_path('mat', 'Smelko_ChemRxiv_2026', 'mq_exc_5q.mat'))['pulse']
    np.testing.assert_array_equal(passes[1]['broadcast'][1][0][0], excitation)


def test_efficiency_is_the_modulus_of_each_pass_mean_signal(run):
    """efficiency(s)=abs(mean(signals)), for s=1 the hard pulses and s=2 optimal control."""
    efficiency = np.asarray(run['captures'][0]['efficiency'])
    expected = np.array([abs(np.mean(SIGNALS[0])), abs(np.mean(SIGNALS[1]))])
    assert efficiency.shape == (2,)
    assert efficiency.dtype.kind == 'f'
    np.testing.assert_allclose(efficiency, expected, rtol=1e-15, atol=0)


def test_mq_order_is_the_five_quantum_order_the_m_sets(run):
    """mq_order=5, the literal at the top of the .m."""
    assert run['captures'][0]['mq_order'] == 5
