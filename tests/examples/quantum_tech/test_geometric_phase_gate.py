"""Tests for examples/quantum_tech/geometric_phase_gate.py.

geometric_phase_gate.m builds three ion qubits and the three axial modes of
their chain, hands its gate sequence to device() in the frame of the force
drive, checks the answer it gets back three ways (the spectator ion, the
closure of the stretch-mode loop, the parity contrast), draws two panels, and
ends. The spin system and the initial state are nearly all of the example's
cost, so create, basis, state and device are replaced here by recorders, and
device hands back an answer of the test's own, with four distinct arrays that
pass the three checks. The plotting runs for real.

What is checked is what the example decides for itself:

- the sequence parameters it hands to device(), which are the .m's;
- what it captures for the parity comparison: the time axis it plots, and the
  four fields of device()'s answer, under the names the MATLAB side gives
  time_axis, answer.sigma_x, answer.stretch_pop, answer.phases and
  answer.parity. The comparison pairs the two sides by name, so each name must
  hold its own field: the four fields differ here, and a call that swapped two
  of them fails;
- that nothing is captured when a check fails, since on both sides the call
  comes after the checks, which stop the example.

Coverage: SCOPE31-PARTIAL -- what the example hands to device() and what it
captures. The simulation itself is covered only by the corpus run.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.examples.quantum_tech import geometric_phase_gate as module

# geometric_phase_gate.m: the stretch mode frequency and the force drive detuning from it, in Hz
STRETCH_FRQ = 6.1e6
DELTA = 26e3

# geometric_phase_gate.m: the trajectory length, and the initial state's level names and particles
NPOINTS = 1561
RHO0_NAMES = ('ZL1', 'ZL1', 'ZL1', 'BL1', 'BL1', 'BL1')
RHO0_PARTICLES = (0, 1, 2, 3, 4, 5)

# The names the MATLAB side captures time_axis and the four fields of answer under
CAPTURE_NAMES = {'time_axis', 'answer_sigma_x', 'answer_stretch_pop', 'answer_phases', 'answer_parity'}


def passing_answer() -> dict:
    """An answer with four distinct arrays, shaped as the example's, that passes its three checks."""
    # The spectator ion's row ends where it starts, the stretch mode ends empty, and the parity swings from -1 to 1
    sweep = np.linspace(0.0, np.pi, NPOINTS)
    phases = np.linspace(0.0, 2 * np.pi, 101)
    return {
        'sigma_x': np.vstack([np.cos(sweep), np.full(NPOINTS, -1.0), np.sin(sweep)]),
        'stretch_pop': 0.5 * np.sin(sweep) ** 2,
        'phases': phases,
        'parity': np.cos(2 * phases),
    }


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


def run_example(answer: dict, devices: list[dict], captures: list[dict], record_capture: bool = True) -> None:
    """Run the example once with device() handing back `answer`, appending what device() and the capture are handed.

    With record_capture False, the example's own spinach_capture runs in place of the recorder.
    """
    import matplotlib.pyplot as plt

    # A spin system that is only a label: nothing the recorders below hand back is ever computed with
    def recording_create(sys, inter):
        return {'sys': sys, 'inter': inter}

    def recording_basis(spin_system, bas):
        return spin_system

    # A state that records what it was asked for
    def recording_state(spin_system, names, particles):
        return ('state', tuple(names), tuple(particles))

    # Keep what device() is handed, and hand back the test's answer in place of the simulation
    def recording_device(spin_system, pulse_sequence, parameters, assumptions):
        devices.append(
            {
                'spin_system': spin_system,
                'pulse_sequence': pulse_sequence,
                'parameters': dict(parameters),
                'assumptions': assumptions,
            }
        )
        return answer

    # Keep every capture call's outputs, by name
    def recording_capture(**outputs):
        captures.append(outputs)

    # Run the example with the recorders in place, and close its figure whatever happens
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'create', recording_create)
        patch.setattr(module, 'basis', recording_basis)
        patch.setattr(module, 'state', recording_state)
        patch.setattr(module, 'device', recording_device)
        if record_capture:
            patch.setattr(module, 'spinach_capture', recording_capture, raising=False)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        try:
            module.geometric_phase_gate()
        finally:
            plt.close('all')


@pytest.fixture(scope='module')
def recorded():
    """One run of the example on a passing answer: the answer, what device() was handed, and every capture."""
    answer = passing_answer()
    devices: list[dict] = []
    captures: list[dict] = []
    run_example(answer, devices, captures)
    return answer, devices, captures


def test_device_is_handed_the_m_files_sequence_parameters(recorded):
    """One device() call, with the .m's gate sequence, initial state, mode offsets, trajectory and gate time."""

    _, devices, _ = recorded

    assert len(devices) == 1
    handed = devices[0]
    assert handed['pulse_sequence'] is module._gate_sequence
    assert handed['assumptions'] == 'spin-phonon'
    parameters = handed['parameters']
    assert parameters['rho0'] == ('state', RHO0_NAMES, RHO0_PARTICLES)
    np.testing.assert_array_equal(parameters['mode_offset'], np.full(3, STRETCH_FRQ + DELTA))
    assert parameters['npoints'] == NPOINTS
    assert parameters['gate_time'] == 1 / DELTA


def test_one_capture_holds_the_names_the_matlab_side_records(recorded):
    """One call of spinach_capture, under the five names and no others."""

    _, _, captures = recorded

    assert len(captures) == 1
    assert set(captures[0]) == CAPTURE_NAMES


def test_each_name_captures_the_quantity_it_names(recorded):
    """Each answer_<field> is that field of device()'s answer, and time_axis is the plotted axis in microseconds."""

    answer, _, captures = recorded
    assert len(captures) == 1
    outputs = captures[0]

    # The four fields, each under its own name
    for field in ('sigma_x', 'stretch_pop', 'phases', 'parity'):
        assert outputs[f'answer_{field}'] is answer[field], f'answer_{field} does not hold answer.{field}'

    # The gate time 1/delta in microseconds, sampled at the trajectory's points, from 0 to 1e6/26e3
    time_axis = outputs['time_axis']
    assert time_axis.shape == (NPOINTS,)
    assert time_axis[0] == 0.0
    np.testing.assert_allclose(time_axis[-1], 1e6 / DELTA, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(np.diff(time_axis), 1e6 / DELTA / (NPOINTS - 1), rtol=1e-9, atol=0.0)


def test_a_failed_check_stops_the_example_before_the_capture():
    """A parity contrast of one half fails the third check, which raises before anything is captured."""

    answer = passing_answer()
    answer['parity'] = 0.5 * answer['parity']
    devices: list[dict] = []
    captures: list[dict] = []

    with pytest.raises(RuntimeError, match='parity contrast is not consistent with a pi/2 geometric phase'):
        run_example(answer, devices, captures)
    assert len(devices) == 1
    assert captures == []


def test_the_real_capture_writes_the_matlab_sides_keys_as_real_arrays(tmp_path, monkeypatch):
    """Through the real spinach_capture and its writer, the file holds the five keys, as plain real arrays.

    The values are worked out by hand from the .m, not from the example: time_axis is
    1e6*linspace(0,1/26e3,1561), so its step is 1e6/(26e3*1560) microseconds, and each
    field keeps the shape the MATLAB side writes (sigma_x three rows, one per ion).
    """
    import importlib

    capture_module = importlib.import_module('spintropy.kernel.utilities.spinach_capture')

    # Switch capture on into this test's own file, with an empty buffer and no exit flush armed
    destination = tmp_path / 'geometric_phase_gate.npz'
    monkeypatch.setenv('SPINTROPY_CAPTURE', str(destination))
    monkeypatch.setattr(capture_module, '_BUFFER', {})
    monkeypatch.setattr(capture_module, '_REGISTERED', True)

    # Run the example with its own capture call, then write the buffer as the exit flush would
    answer = passing_answer()
    run_example(answer, [], [], record_capture=False)
    capture_module._flush()
    assert destination.is_file(), 'the example captured nothing'

    # Read the file back, setting the writer's own provenance record aside
    with np.load(destination) as stored:
        written = {name: stored[name] for name in stored.files}
    provenance = str(written.pop('spintropy_provenance'))
    assert 'geometric_phase_gate.py' in provenance
    assert set(written) == CAPTURE_NAMES

    # Every key is a plain real float array, as MATLAB's real(...) and linspace give
    for name, value in written.items():
        assert value.dtype == np.float64, f'{name} is {value.dtype}'

    # The four fields in MATLAB's shapes, holding device()'s values
    assert written['answer_sigma_x'].shape == (3, NPOINTS)
    assert written['answer_stretch_pop'].shape == (NPOINTS,)
    assert written['answer_phases'].shape == (101,)
    assert written['answer_parity'].shape == (101,)
    for field in ('sigma_x', 'stretch_pop', 'phases', 'parity'):
        np.testing.assert_array_equal(written[f'answer_{field}'], answer[field])

    # The time axis, from the hand-worked step of 1e6/(26e3*1560) microseconds
    time_step = 1e6 / (26e3 * 1560)
    assert written['time_axis'].shape == (NPOINTS,)
    np.testing.assert_allclose(
        written['time_axis'][[0, 1, 780, 1560]], time_step * np.array([0, 1, 780, 1560]), rtol=1e-12, atol=1e-15
    )
