"""Tests for chi_eff: what it asks of the optimiser, and that it fits a known tensor."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

chi_eff_module = importlib.import_module('spintropy.experiments.pseudocon.chi_eff')

#: A fixed map from the five free tensor elements to eight PCS values.
PCS_MAP = np.random.default_rng(20261104).normal(size=(8, 5))

#: The tensor the fit should recover: symmetric and traceless, so all of it is rank two.
TRUE_CHI = np.array([[0.3, 0.05, -0.02], [0.05, -0.1, 0.04], [-0.02, 0.04, -0.2]])


def _linear_kpcs(source_cube, chi_mat, ranges, nxyz, method):
    """A stand-in for kpcs whose answer is linear in the tensor, so the fit is a known quadratic."""

    # The five free elements, in the order chi_eff.m packs them
    free = np.array([chi_mat[0, 0], chi_mat[1, 1], chi_mat[0, 1], chi_mat[0, 2], chi_mat[1, 2]])
    return PCS_MAP @ free, None


def _arguments() -> tuple:
    """A density, its ranges, eight nuclei, and the PCS values of TRUE_CHI."""

    # Only their shapes matter to the stand-in
    expt_pcs = _linear_kpcs(None, TRUE_CHI, None, None, 'fft')[0]
    return np.ones((4, 4, 4)), np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]), np.ones((8, 3)), expt_pcs


def test_fminunc_maps_to_bfgs_on_central_differences_with_no_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """chi_eff.m asks for central differences and infinite iterations and evaluations."""

    # Record what reaches the optimiser, and let it run
    monkeypatch.setattr(chi_eff_module, 'kpcs', _linear_kpcs)
    seen = {}
    real_minimize = chi_eff_module.minimize

    def spy(fun, x0, **kwargs):
        seen.update(kwargs)
        seen['x0'] = x0
        return real_minimize(fun, x0, **kwargs)

    monkeypatch.setattr(chi_eff_module, 'minimize', spy)
    chi_eff_module.chi_eff(*_arguments())

    # The options are the ones ilpcs and ippcs carry
    assert seen['method'] == 'BFGS'
    assert seen['jac'] == '3-point'
    assert seen['options']['maxiter'] == np.inf
    assert seen['options']['norm'] == np.inf
    np.testing.assert_array_equal(seen['x0'], [0.10, 0.10, 0.01, 0.01, 0.01])


def test_the_fit_recovers_a_known_tensor_and_its_pcs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-in makes the error a quadratic, so the minimiser is TRUE_CHI."""

    # The whole function, with only kpcs replaced
    monkeypatch.setattr(chi_eff_module, 'kpcs', _linear_kpcs)
    source_cube, ranges, nxyz, expt_pcs = _arguments()
    chi, pred_pcs = chi_eff_module.chi_eff(source_cube, ranges, nxyz, expt_pcs)

    # A traceless symmetric tensor is all rank two, so the isolation leaves it alone
    np.testing.assert_allclose(chi, TRUE_CHI, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(pred_pcs, expt_pcs, rtol=0.0, atol=1e-4)
