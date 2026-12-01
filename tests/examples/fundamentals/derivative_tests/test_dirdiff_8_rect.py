"""Contract test for examples/fundamentals/derivative_tests/dirdiff_8_rect.py.

The example compares GRAPE's analytical phase Hessian columns with centred finite
differences of its gradient. A centred stencil's truncation error goes as h^2 and
its round-off as eps/h, so its error is smallest at h = eps^(1/3).

The spin system and GRAPE are replaced by a stand-in objective, half the squared
norm of the phases, whose gradient is the phases and whose Hessian is the unit
matrix. A centred difference of a linear gradient has no truncation error, so the
example's own checks pass when its quotient divides by the step it took. A
recorder keeps every phase profile the example passes, so the step is read from
what the example did.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.examples.fundamentals.derivative_tests import dirdiff_8_rect as example_module


def test_every_perturbation_steps_by_the_centred_stencil_increment(monkeypatch):
    """Each of the three elements moves forwards and backwards by eps^(1/3), in each formalism."""

    # Stand in for the spin system and the housekeeping
    monkeypatch.setattr(example_module, 'dirdiff_test_system', lambda formalism: (None, 0, 0, 0, 0, 0, 0))
    monkeypatch.setattr(example_module, 'optimcon', lambda spin_system, control: spin_system)

    # Stand in for GRAPE, recording every phase profile it receives
    waveforms = []

    def quadratic_objective(waveform, spin_system, n_outputs=None):
        waveforms.append(waveform.copy())
        return {}, None, waveform[:, :, np.newaxis], np.eye(waveform.size)[:, :, np.newaxis]

    monkeypatch.setattr(example_module, 'grape_phase', quadratic_objective)

    # A fixed draw, since the example's guess is random
    np.random.seed(20261104)
    example_module.dirdiff_8_rect()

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
