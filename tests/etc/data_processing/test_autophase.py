"""Tests for etc/data_processing/autophase.py: the optimiser's gradient and tolerances, and one MATLAB case.

The Chebyshev phase corrector minimises the imaginary 4-norm less the real 4-norm. The reference minimiser takes
central finite differences and tolerances of 1e-12 on the function, the gradient and the step.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize

from spintropy import autophase
from spintropy.etc.data_processing import autophase as autophase_module


def phased_test_spectrum() -> np.ndarray:
    """Three complex Lorentzians on 256 points with a quadratic Chebyshev phase error."""

    axis = np.linspace(-1, 1, 256)
    lines = 1 / (0.02 + 1j * (axis - 0.3)) + 0.7 / (0.03 + 1j * (axis + 0.4)) + 0.5 / (0.015 + 1j * (axis - 0.05))
    return lines * np.exp(1j * (0.6 + 0.3 * axis - 0.2 * (2 * axis**2 - 1)))


def test_the_optimiser_takes_a_three_point_gradient_and_the_reference_tolerances(monkeypatch):
    """BFGS is called with jac='3-point' and gradient and step tolerances of 1e-12."""

    seen = {}
    real_minimize = optimize.minimize

    def spying_minimize(*args, **kwargs):
        seen.update(kwargs)
        return real_minimize(*args, **kwargs)

    monkeypatch.setattr(autophase_module, 'minimize', spying_minimize)

    autophase(phased_test_spectrum(), np.array([0.5, 0.0, 0.0]))

    assert seen['method'] == 'BFGS'
    assert seen['jac'] == '3-point'
    assert seen['options']['gtol'] == 1e-12
    assert seen['options']['xrtol'] == 1e-12
    assert seen['options']['maxiter'] >= 100000


def test_the_phased_spectrum_meets_what_matlab_found():
    """On the Lorentzian test case, fminunc (R2025b) found these coefficients and norms.

    MATLAB's answer was 1.30291502686, 0.845995603879 and 2.70041142629, with an imaginary 2-norm of
    108.897254972 and a real 2-norm of 144.053905276.
    """

    phased, coefficients = autophase(phased_test_spectrum(), np.array([0.5, 0.0, 0.0]))

    np.testing.assert_allclose(coefficients, [1.30291502686, 0.845995603879, 2.70041142629], rtol=1e-6)
    assert np.linalg.norm(phased.imag) == pytest.approx(108.897254972, rel=1e-8)
    assert np.linalg.norm(phased.real) == pytest.approx(144.053905276, rel=1e-8)


def test_a_spectrum_with_no_spread_is_refused():
    """A constant spectrum has a zero standard deviation and is refused."""

    with pytest.raises(ValueError, match='non-zero standard deviation'):
        autophase(np.ones(8, dtype=complex), np.array([0.0, 0.0]))


def test_a_one_point_spectrum_is_refused_not_returned_as_nan():
    """MATLAB's std of one element is 0, so the zero-spread clause refuses it; the sample std here is NaN."""

    with pytest.raises(ValueError, match='non-zero standard deviation'):
        autophase(np.array([1 + 2j]), np.array([0.0, 0.0]))
