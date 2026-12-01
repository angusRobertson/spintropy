"""Contract test for examples/fundamentals/derivative_tests/dirdiff_4_trap.py.

The example compares GRAPE's analytical phase gradient with a centred finite
difference of its fidelity. A centred stencil's truncation error goes as h^2 and
its round-off as eps/h, so its error is smallest at h = eps^(1/3).

The spin system and GRAPE are replaced by a stand-in objective, half the squared
norm of the phases, whose gradient is the phases themselves. A centred difference
of a quadratic has no truncation error, so the example's own checks pass when its
quotient divides by the step it took. A recorder keeps every phase profile the
example passes, so the step is read from what the example did.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.examples.fundamentals.derivative_tests import dirdiff_4_trap as example_module


def test_every_perturbation_steps_by_the_centred_stencil_increment(monkeypatch):
    """Each of the three elements moves forwards and backwards by eps^(1/3), in each formalism."""

    # Stand in for the spin system and the housekeeping
    monkeypatch.setattr(example_module, 'dirdiff_test_system', lambda formalism: (None, 0, 0, 0, 0, 0, 0))
    monkeypatch.setattr(example_module, 'optimcon', lambda spin_system, control: spin_system)

    # Stand in for GRAPE, recording every phase profile it receives
    waveforms = []

    def quadratic_objective(waveform, spin_system, n_outputs=None):
        waveforms.append(waveform.copy())
        return {}, np.array([np.sum(waveform**2) / 2]), waveform[:, :, np.newaxis], None

    monkeypatch.setattr(example_module, 'grape_phase', quadratic_objective)

    # A fixed draw, since the example's guess is random
    np.random.seed(20261104)
    example_module.dirdiff_4_trap()

    # One analytical call, then three pairs of finite-difference calls, per formalism
    increment = np.finfo(float).eps ** (1 / 3)
    assert len(waveforms) == 3 * 7
    for formalism_idx in range(3):
        guess, *perturbed = waveforms[7 * formalism_idx : 7 * formalism_idx + 7]
        for wave_forw, wave_back in zip(perturbed[0::2], perturbed[1::2], strict=True):
            step_forw = wave_forw - guess
            step_back = wave_back - guess
            assert np.count_nonzero(step_forw) == 1
            assert np.count_nonzero(step_back) == 1
            assert step_forw[step_forw != 0][0] == pytest.approx(increment, rel=1e-8)
            assert step_back[step_back != 0][0] == pytest.approx(-increment, rel=1e-8)


def test_the_real_gradient_agrees_at_the_floor_of_the_centred_increment(monkeypatch):
    """On a draw that a step of sqrt(eps) fails, real GRAPE passes and agrees far below eps/h = 1.5e-8."""

    # Record what the real GRAPE receives and returns
    calls = []
    real_grape_phase = example_module.grape_phase

    def recording_grape_phase(waveform, spin_system, **options):
        outputs = real_grape_phase(waveform, spin_system, **options)
        calls.append((waveform.copy(), outputs))
        return outputs

    monkeypatch.setattr(example_module, 'grape_phase', recording_grape_phase)

    # A step of sqrt(eps) raises one of the example's own edge failures on this draw
    np.random.seed(20261106)
    example_module.dirdiff_4_trap()

    # One analytical call and three pairs of finite-difference calls per formalism
    assert len(calls) == 3 * 7
    absolute_errors = []
    for formalism_idx in range(3):
        (guess, analytical), *perturbed = calls[7 * formalism_idx : 7 * formalism_idx + 7]
        gradient = np.squeeze(analytical[2][:, :, 0])
        for (wave_forw, outputs_forw), (wave_back, outputs_back) in zip(perturbed[0::2], perturbed[1::2], strict=True):
            element = np.flatnonzero(wave_forw - guess)[0]
            span = wave_forw.flat[element] - wave_back.flat[element]
            numerical = (outputs_forw[1][0] - outputs_back[1][0]) / span
            absolute_errors.append(abs(gradient.flat[element] - numerical))

    # Round-off at eps^(1/3) leaves about 2e-11 here, and at sqrt(eps) about 4e-9
    assert max(absolute_errors) < 2e-10
