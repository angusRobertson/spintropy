"""Contract tests for examples/.../Smelko_ChemRxiv_2026/mqmas_ct_signal.py.

This module exists because a `parfor` body cannot live inside an example --
a runner may exec an example into a bare dict that never enters sys.modules, so
a def in it has no importable qualified name and pickle cannot find it -- so
the first property asserted is not what the body computes but that the body
and everything `mqmas_efficiency` broadcasts to it survive the transport
`parfor` needs.

The rest pin the three things a transcription of `mqmas_efficiency.m`'s parfor
body can get wrong while still running to completion and returning a plausible
number:

- the MIDPOINT RULE. The `.m` reads the drift at `current_time + dt/2`, the
  centre of the slice, and `mas_drifts` puts its rotor phases at tick
  midpoints to match. Reading the leading edge instead is a half-tick phase
  error on every slice of every member, and no shape or type would change.

- WHICH TICK, after the `+1` is removed. The `.m`'s tick index is 1-based.

- WHERE THE FILTERS GO. The `.m` filters after the first and second pulses
  and not after the third. Both filters are what make this a z-filtered MQMAS
  rather than a three-pulse sequence, and a misplaced one still returns a
  number.

The drift Hamiltonians here are deliberately artificial -- tick `k` is `k` times
the identity -- so that a spy on `step()` can read the tick index straight out
of the generator it was handed. The physics is constrained elsewhere: the two
full `mqmas_efficiency` runs reproduce all six of upstream's published numbers.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from spintropy.examples.optimal_control.case_studies.Smelko_ChemRxiv_2026 import mqmas_ct_signal as module
from spintropy.examples.optimal_control.case_studies.Smelko_ChemRxiv_2026.mqmas_ct_signal import mqmas_ct_signal

TICK_DT = 0.5e-6
N_TICKS = 16


def labelled_drifts(n_ticks=N_TICKS):
    """One ensemble member whose tick k is k times the identity."""

    return [[float(k) * np.eye(6, dtype=complex) for k in range(n_ticks)]]


def pulse(durations, amplitudes=None):
    """A (amplitudes, durations) pair at mqmas_efficiency's own spelling."""

    durations = np.asarray(durations, dtype=float)
    if amplitudes is None:
        amplitudes = np.zeros((2, durations.size))
    return (np.asarray(amplitudes, dtype=float), durations)


@pytest.fixture
def recorded_steps(monkeypatch):
    """Replace step() with a recorder that leaves the state alone."""

    seen: list = []

    def spy(spin_system, L, rho, time_step):
        seen.append({'L': np.asarray(L), 'dt': float(time_step)})
        return rho

    monkeypatch.setattr(module, 'step', spy)
    return seen


@pytest.fixture
def recorded_filters(monkeypatch):
    """Replace coherence() with a recorder that leaves the state alone."""

    seen: list = []

    def spy(spin_system, rho, spec):
        seen.append(spec)
        return rho

    monkeypatch.setattr(module, 'coherence', spy)
    return seen


def test_the_body_survives_the_transport_a_worker_needs():
    """parfor() refuses a body it cannot pickle, and fails inside a worker."""

    revived = pickle.loads(pickle.dumps(mqmas_ct_signal))

    assert revived is mqmas_ct_signal
    assert revived.__module__ == module.__name__


def test_everything_the_call_site_broadcasts_is_picklable():
    """parfor() pickles the broadcast tuple once per worker; a lambda in it
    would work serially and die in parallel."""

    broadcast: tuple = (labelled_drifts(), [pulse([TICK_DT])] * 3, np.eye(6), 1.0, 2.0, {'sys': {}}, TICK_DT, 5)

    assert pickle.loads(pickle.dumps(broadcast)) is not None


def test_one_step_is_taken_for_every_slice_of_every_pulse(recorded_steps, recorded_filters):
    """Three pulses of 2, 3 and 4 slices is nine steps, in order."""

    pulses = [pulse([TICK_DT] * 2), pulse([TICK_DT] * 3), pulse([TICK_DT] * 4)]
    mqmas_ct_signal(0, labelled_drifts(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    assert len(recorded_steps) == 9
    assert [record['dt'] for record in recorded_steps] == [TICK_DT] * 9


def test_the_drift_is_read_at_the_slice_midpoint_not_its_leading_edge(recorded_steps, recorded_filters):
    """The .m's tick is floor((current_time + dt/2)/tick_dt).

    Equal slices cannot tell the two rules apart -- whole-tick slices starting
    at zero give 0, 1, 2 either way. A half-tick slice followed by two whole
    ones does: the slices span [0, 0.5], [0.5, 1.5] and [1.5, 2.5] ticks, so
    the midpoints are at 0.25, 1.0 and 2.0 and the leading edges at 0, 0.5 and
    1.5. The midpoint rule reads ticks 0, 1, 2; the leading edge reads 0, 0, 1.
    """

    pulses = [pulse([TICK_DT / 2, TICK_DT, TICK_DT]), pulse([]), pulse([])]
    mqmas_ct_signal(0, labelled_drifts(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    ticks = [int(round(record['L'][0, 0].real)) for record in recorded_steps]

    assert ticks == [0, 1, 2]


def test_the_tick_index_is_rebased_off_the_ms_one_based_plus_one(recorded_steps, recorded_filters):
    """A whole-tick slice starting at zero must read tick 0, not tick 1."""

    pulses = [pulse([TICK_DT] * 3), pulse([]), pulse([])]
    mqmas_ct_signal(0, labelled_drifts(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    ticks = [int(round(record['L'][0, 0].real)) for record in recorded_steps]

    assert ticks == [0, 1, 2]


def test_time_accumulates_across_the_three_pulses(recorded_steps, recorded_filters):
    """current_time is not reset between pulses: the .m runs one clock."""

    pulses = [pulse([TICK_DT] * 2), pulse([TICK_DT] * 2), pulse([TICK_DT] * 2)]
    mqmas_ct_signal(0, labelled_drifts(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    ticks = [int(round(record['L'][0, 0].real)) for record in recorded_steps]

    assert ticks == [0, 1, 2, 3, 4, 5]


def test_the_control_operators_enter_scaled_by_the_two_waveform_rows(recorded_steps, recorded_filters):
    """The .m adds pulses{k}{1}(1,m)*Lx and pulses{k}{1}(2,m)*Ly."""

    Lx = np.full((6, 6), 10.0, dtype=complex)
    Ly = np.full((6, 6), 100.0, dtype=complex)
    pulses = [pulse([TICK_DT], amplitudes=[[3.0], [5.0]]), pulse([]), pulse([])]
    mqmas_ct_signal(0, labelled_drifts(), pulses, np.eye(6, dtype=complex), Lx, Ly, {}, TICK_DT, 5)

    # tick 0 contributes 0 on the diagonal, so the off-diagonal is the controls
    assert recorded_steps[0]['L'][0, 1] == pytest.approx(3.0 * 10.0 + 5.0 * 100.0)


def test_the_two_filters_land_after_the_first_and_second_pulses_only(recorded_steps, recorded_filters):
    """The .m's filters: +MQ/-MQ after the excitation, zero quantum after the
    conversion, and nothing after the selective pulse."""

    pulses = [pulse([TICK_DT]), pulse([TICK_DT]), pulse([TICK_DT])]
    mqmas_ct_signal(0, labelled_drifts(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    assert recorded_filters == [[['27Al', [5, -5]]], [['27Al', 0]]]


def test_the_multiple_quantum_order_reaches_the_first_filter(recorded_steps, recorded_filters):
    """mq_order is 3 or 5 and selects which coherence survives the z filter."""

    pulses = [pulse([TICK_DT]), pulse([TICK_DT]), pulse([TICK_DT])]
    mqmas_ct_signal(0, labelled_drifts(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 3)

    assert recorded_filters[0] == [['27Al', [3, -3]]]


def test_the_member_index_selects_its_own_drift_stack(recorded_steps, recorded_filters):
    """drifts is a broadcast variable and n is the loop item, as in the .m."""

    ensemble = [
        [np.zeros((6, 6), dtype=complex)],
        [np.full((6, 6), 7.0, dtype=complex)],
    ]
    pulses = [pulse([TICK_DT]), pulse([]), pulse([])]
    mqmas_ct_signal(1, ensemble, pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    assert recorded_steps[0]['L'][0, 0] == pytest.approx(7.0)


def test_the_returned_signal_is_the_central_transition_element(monkeypatch):
    """The .m returns signals(n)=rho(3,4), which is rho[2,3]."""

    final = np.arange(36, dtype=complex).reshape(6, 6)
    monkeypatch.setattr(module, 'step', lambda spin_system, L, rho, time_step: final)
    monkeypatch.setattr(module, 'coherence', lambda spin_system, rho, spec: rho)

    pulses = [pulse([TICK_DT]), pulse([]), pulse([])]
    signal = mqmas_ct_signal(0, labelled_drifts(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    assert signal == final[2, 3]


def test_a_sparse_final_state_still_yields_a_scalar(monkeypatch):
    """step() returns what it was handed for a sparse rho, and a sparse
    rho[2,3] is a 1x1 matrix rather than a number."""

    import scipy.sparse as sps

    final = sps.csr_matrix(np.arange(36, dtype=complex).reshape(6, 6))
    monkeypatch.setattr(module, 'step', lambda spin_system, L, rho, time_step: final)
    monkeypatch.setattr(module, 'coherence', lambda spin_system, rho, spec: rho)

    pulses = [pulse([TICK_DT]), pulse([]), pulse([])]
    signal = mqmas_ct_signal(0, labelled_drifts(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    assert np.isscalar(signal) or np.ndim(signal) == 0
    assert signal == pytest.approx(15.0)


def test_the_body_does_not_mutate_the_broadcast_it_was_given(recorded_steps, recorded_filters):
    """parfor()'s contract: the parallel path sees a copy that is kept and
    reused, so a body that mutates its broadcast corrupts every later item."""

    ensemble = labelled_drifts()
    before = [H.copy() for H in ensemble[0]]
    pulses = [pulse([TICK_DT] * 2), pulse([TICK_DT]), pulse([TICK_DT])]
    rho_init = np.eye(6, dtype=complex)

    mqmas_ct_signal(0, ensemble, pulses, rho_init, 0.0, 0.0, {}, TICK_DT, 5)

    assert all(np.array_equal(a, b) for a, b in zip(ensemble[0], before))
    assert np.array_equal(rho_init, np.eye(6, dtype=complex))
