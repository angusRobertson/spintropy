"""Contract tests for examples/.../Smelko_ChemRxiv_2026/mqmas_ct_signal.py.

This module exists because a `parfor` body cannot live inside an example --
a runner may exec an example into a bare dict that never enters sys.modules, so
a def in it has no importable qualified name and pickle cannot find it -- so
the first property asserted is not what the body computes but that the body
survives the transport `parfor` needs. What the call site hands `parfor` beside
it, the items and the broadcast, is pickled in the example's own test file,
which is where the call is recorded.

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
of the generator it was handed. The last section runs the body with the real
`step()` and `coherence()` on one small member and compares the signal with a
value computed from eigendecompositions and index masks.
"""

from __future__ import annotations

import inspect
import pickle

import numpy as np
import pytest

from spintropy import assume, basis, create, operator, state
from spintropy.examples.optimal_control.case_studies.Smelko_ChemRxiv_2026 import mqmas_ct_signal as module
from spintropy.examples.optimal_control.case_studies.Smelko_ChemRxiv_2026.mqmas_ct_signal import mqmas_ct_signal

TICK_DT = 0.5e-6
N_TICKS = 16


def labelled_member(n_ticks=N_TICKS):
    """One ensemble member's drift list, whose tick k is k times the identity."""

    return [float(k) * np.eye(6, dtype=complex) for k in range(n_ticks)]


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


def test_one_step_is_taken_for_every_slice_of_every_pulse(recorded_steps, recorded_filters):
    """Three pulses of 2, 3 and 4 slices is nine steps, in order."""

    pulses = [pulse([TICK_DT] * 2), pulse([TICK_DT] * 3), pulse([TICK_DT] * 4)]
    mqmas_ct_signal(labelled_member(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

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
    mqmas_ct_signal(labelled_member(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    ticks = [int(round(record['L'][0, 0].real)) for record in recorded_steps]

    assert ticks == [0, 1, 2]


def test_the_tick_index_is_rebased_off_the_ms_one_based_plus_one(recorded_steps, recorded_filters):
    """A whole-tick slice starting at zero must read tick 0, not tick 1."""

    pulses = [pulse([TICK_DT] * 3), pulse([]), pulse([])]
    mqmas_ct_signal(labelled_member(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    ticks = [int(round(record['L'][0, 0].real)) for record in recorded_steps]

    assert ticks == [0, 1, 2]


def test_time_accumulates_across_the_three_pulses(recorded_steps, recorded_filters):
    """current_time is not reset between pulses: the .m runs one clock."""

    pulses = [pulse([TICK_DT] * 2), pulse([TICK_DT] * 2), pulse([TICK_DT] * 2)]
    mqmas_ct_signal(labelled_member(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    ticks = [int(round(record['L'][0, 0].real)) for record in recorded_steps]

    assert ticks == [0, 1, 2, 3, 4, 5]


def test_the_control_operators_enter_scaled_by_the_two_waveform_rows(recorded_steps, recorded_filters):
    """The .m adds pulses{k}{1}(1,m)*Lx and pulses{k}{1}(2,m)*Ly."""

    Lx = np.full((6, 6), 10.0, dtype=complex)
    Ly = np.full((6, 6), 100.0, dtype=complex)
    pulses = [pulse([TICK_DT], amplitudes=[[3.0], [5.0]]), pulse([]), pulse([])]
    mqmas_ct_signal(labelled_member(), pulses, np.eye(6, dtype=complex), Lx, Ly, {}, TICK_DT, 5)

    # tick 0 contributes 0 on the diagonal, so the off-diagonal is the controls
    assert recorded_steps[0]['L'][0, 1] == pytest.approx(3.0 * 10.0 + 5.0 * 100.0)


def test_the_two_filters_land_after_the_first_and_second_pulses_only(recorded_steps, recorded_filters):
    """The .m's filters: +MQ/-MQ after the excitation, zero quantum after the
    conversion, and nothing after the selective pulse."""

    pulses = [pulse([TICK_DT]), pulse([TICK_DT]), pulse([TICK_DT])]
    mqmas_ct_signal(labelled_member(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    assert recorded_filters == [[['27Al', [5, -5]]], [['27Al', 0]]]


def test_the_multiple_quantum_order_reaches_the_first_filter(recorded_steps, recorded_filters):
    """mq_order is 3 or 5 and selects which coherence survives the z filter."""

    pulses = [pulse([TICK_DT]), pulse([TICK_DT]), pulse([TICK_DT])]
    mqmas_ct_signal(labelled_member(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 3)

    assert recorded_filters[0] == [['27Al', [3, -3]]]


def test_the_item_is_one_members_drift_list_and_every_step_reads_it(recorded_steps, recorded_filters):
    """The loop item is the member's own list of tick Hamiltonians, the .m's drifts{n}: the body takes it first and
    reads nothing else for the drift, so no ensemble and no member number comes with it."""

    member = [np.full((6, 6), 7.0, dtype=complex), np.full((6, 6), 9.0, dtype=complex)]
    pulses = [pulse([TICK_DT, TICK_DT]), pulse([]), pulse([])]
    mqmas_ct_signal(member, pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    # With zero controls the generator of each step is the member's own tick matrix
    assert [record['L'][0, 0] for record in recorded_steps] == [7.0, 9.0]
    assert list(inspect.signature(mqmas_ct_signal).parameters) == [
        'member_drifts',
        'pulses',
        'rho_init',
        'Lx',
        'Ly',
        'spin_system',
        'tick_dt',
        'mq_order',
    ]


def test_the_returned_signal_is_the_central_transition_element(monkeypatch):
    """The .m returns signals(n)=rho(3,4), which is rho[2,3]."""

    final = np.arange(36, dtype=complex).reshape(6, 6)
    monkeypatch.setattr(module, 'step', lambda spin_system, L, rho, time_step: final)
    monkeypatch.setattr(module, 'coherence', lambda spin_system, rho, spec: rho)

    pulses = [pulse([TICK_DT]), pulse([]), pulse([])]
    signal = mqmas_ct_signal(labelled_member(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    assert signal == final[2, 3]


def test_a_sparse_final_state_still_yields_a_scalar(monkeypatch):
    """step() returns what it was handed for a sparse rho, and a sparse
    rho[2,3] is a 1x1 matrix rather than a number."""

    import scipy.sparse as sps

    final = sps.csr_matrix(np.arange(36, dtype=complex).reshape(6, 6))
    monkeypatch.setattr(module, 'step', lambda spin_system, L, rho, time_step: final)
    monkeypatch.setattr(module, 'coherence', lambda spin_system, rho, spec: rho)

    pulses = [pulse([TICK_DT]), pulse([]), pulse([])]
    signal = mqmas_ct_signal(labelled_member(), pulses, np.eye(6, dtype=complex), 0.0, 0.0, {}, TICK_DT, 5)

    assert np.isscalar(signal) or np.ndim(signal) == 0
    assert signal == pytest.approx(15.0)


def test_the_body_does_not_mutate_the_item_or_the_broadcast_it_was_given(recorded_steps, recorded_filters):
    """parfor()'s contract: the parallel path sees copies, and the broadcast's is kept and reused, so a body that
    mutates either makes the two paths differ. The controls are dense and every amplitude is nonzero, so a body that
    adds the controls into the item's tick matrices, or stores the sum back into the item's list, changes the item."""

    # The item, the objects it lists and a copy of their values
    member = labelled_member()
    listed = list(member)
    before = [H.copy() for H in member]

    # Dense controls and four slices, each with both waveform rows nonzero
    Lx = np.full((6, 6), 10.0, dtype=complex)
    Ly = np.full((6, 6), 100.0, dtype=complex)
    pulses = [
        pulse([TICK_DT] * 2, amplitudes=[[3.0, 4.0], [5.0, 6.0]]),
        pulse([TICK_DT], amplitudes=[[7.0], [8.0]]),
        pulse([TICK_DT], amplitudes=[[9.0], [11.0]]),
    ]
    waveforms_before = [(amplitudes.copy(), durations.copy()) for amplitudes, durations in pulses]
    rho_init = np.eye(6, dtype=complex)

    mqmas_ct_signal(member, pulses, rho_init, Lx, Ly, {}, TICK_DT, 5)

    # Every step was handed its tick plus the controls, so the controls were there to be written back
    off_diagonals = [record['L'][0, 1] for record in recorded_steps]
    assert off_diagonals == [3.0 * 10 + 5.0 * 100, 4.0 * 10 + 6.0 * 100, 7.0 * 10 + 8.0 * 100, 9.0 * 10 + 11.0 * 100]

    # The item lists the same objects, and they hold the same values
    assert len(member) == len(listed)
    assert all(now is then for now, then in zip(member, listed, strict=True))
    assert all(np.array_equal(now, then) for now, then in zip(member, before, strict=True))

    # The broadcast: the waveforms, the initial state and the two control operators
    for (amplitudes, durations), (amplitudes_before, durations_before) in zip(pulses, waveforms_before, strict=True):
        assert np.array_equal(amplitudes, amplitudes_before)
        assert np.array_equal(durations, durations_before)
    assert np.array_equal(rho_init, np.eye(6, dtype=complex))
    assert np.array_equal(Lx, np.full((6, 6), 10.0, dtype=complex))
    assert np.array_equal(Ly, np.full((6, 6), 100.0, dtype=complex))


# --------------------------------------------------------------------------
# One member's signal with the real step() and coherence(), against a value computed without the body's loops
# --------------------------------------------------------------------------


def _aluminium_system():
    """One 27Al in the Zeeman basis of Hilbert space, as mqmas_efficiency builds it, with no interaction."""

    spin_system = create({'magnet': 9.4, 'isotopes': ['27Al'], 'output': 'hush'}, {'zeeman': {'scalar': [0.0]}})
    spin_system = basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})
    return assume(spin_system, 'labframe')


def _hermitian(generator, scale):
    """A dense 6 x 6 Hermitian matrix of the given size, in rad/s."""

    matrix = generator.standard_normal((6, 6)) + 1j * generator.standard_normal((6, 6))
    return scale * (matrix + matrix.conj().T) / 2


def _rotate(hamiltonian, rho, duration):
    """exp(-1i*H*t)*rho*exp(+1i*H*t) from the eigendecomposition of a Hermitian H."""

    energies, vectors = np.linalg.eigh(hamiltonian)
    propagator = (vectors * np.exp(-1j * energies * duration)) @ vectors.conj().T
    return propagator @ rho @ propagator.conj().T


def _keep_orders(rho, orders):
    """Zero every element of a spin-5/2 density matrix whose coherence order, column minus row, is not listed."""

    rows, columns = np.indices(rho.shape)
    return np.where(np.isin(columns - rows, orders), rho, 0)


@pytest.mark.parametrize('mq_order', [3, 5])
def test_one_members_signal_is_the_filtered_product_of_its_slice_propagators(mq_order):
    """Three pulses of unequal slices over a member whose every tick differs: each slice rotates the state under its
    midpoint tick plus the controls, the +MQ/-MQ filter follows the first pulse and the population filter the
    second, and the signal is element (3,4) of the .m, rho[2, 3]."""

    # A member of eight distinct ticks, and three pulses that between them read six of them
    generator = np.random.default_rng(20261208)
    spin_system = _aluminium_system()
    member = [_hermitian(generator, 2 * np.pi * 40e3) for _ in range(8)]
    pulses = [
        pulse([0.75 * TICK_DT, TICK_DT, TICK_DT], amplitudes=2 * np.pi * 90e3 * generator.standard_normal((2, 3))),
        pulse([TICK_DT, 0.25 * TICK_DT], amplitudes=2 * np.pi * 90e3 * generator.standard_normal((2, 2))),
        pulse([TICK_DT, 1.5 * TICK_DT], amplitudes=2 * np.pi * 9e3 * generator.standard_normal((2, 2))),
    ]
    Lx, Ly = operator(spin_system, 'Lx', '27Al'), operator(spin_system, 'Ly', '27Al')
    rho_init = state(spin_system, 'Lz', '27Al')
    signal = mqmas_ct_signal(member, pulses, rho_init, Lx, Ly, spin_system, TICK_DT, mq_order)

    # The midpoint ticks, worked out by hand from the slice edges in units of one tick:
    # 0, 0.75, 1.75, 2.75, then 2.75, 3.75, 4, then 4, 5, 6.5; no midpoint is within a tenth of a tick of a tick edge
    midpoint_ticks = [[0, 1, 2], [3, 3], [4, 5]]
    filters = [[+mq_order, -mq_order], [0], None]
    rho = rho_init.toarray()
    for (amplitudes, durations), ticks, orders in zip(pulses, midpoint_ticks, filters, strict=True):
        for column, tick in enumerate(ticks):
            hamiltonian = member[tick] + amplitudes[0, column] * Lx.toarray() + amplitudes[1, column] * Ly.toarray()
            rho = _rotate(hamiltonian, rho, durations[column])
        if orders is not None:
            rho = _keep_orders(rho, orders)

    # The reference is not trivially zero, and the body agrees with it
    assert abs(rho[2, 3]) > 1e-6
    np.testing.assert_allclose(signal, rho[2, 3], rtol=1e-9, atol=1e-13)
