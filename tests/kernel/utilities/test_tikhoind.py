"""Tests for kernel/utilities/tikhoind.py: the solution, and the two gates on its signals.

The minimiser of norm(K*x-y)**2 + lam*norm(D*x)**2 satisfies the normal equations, an identity that holds
independently of how the solution was computed. The two signals are gated in the MATLAB original on the number of
outputs asked for, so a caller that wants only the solution does not pay for them; a gate saves work and changes no
value.

Coverage: SCOPE31-PARTIAL - this pins the solution, both signals, both gates and the validation of the gate flags.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import spintropy.kernel.utilities.tikhoind as tikhoind_module
from spintropy import tikhoind


def _problem() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """A small complex non-square problem, its regulariser and its parameter."""
    generator = np.random.default_rng(20261106)
    K = generator.normal(size=(7, 4)) + 1j * generator.normal(size=(7, 4))
    D = generator.normal(size=(5, 4))
    y = generator.normal(size=(7, 1)) + 1j * generator.normal(size=(7, 1))
    return K, D, y, 0.3


def _spy_on_norm(monkeypatch) -> list:
    """Count the calls to the matrix norm, the only work each signal does beyond the solve."""
    calls: list = []
    real_norm = np.linalg.norm

    def counting_norm(*args, **kwargs):
        calls.append(args)
        return real_norm(*args, **kwargs)

    monkeypatch.setattr(tikhoind_module.np.linalg, 'norm', counting_norm)
    return calls


class TestTheAnswer:
    """The normal equations and the definitions of the two signals."""

    def test_the_solution_satisfies_the_normal_equations(self):
        K, D, y, lam = _problem()
        x, _, _ = tikhoind(K, D, y, lam)
        residual = K.conj().T @ (K @ x - y) + lam * D.conj().T @ (D @ x)
        np.testing.assert_allclose(residual, np.zeros_like(residual), rtol=0, atol=1e-13)

    def test_the_two_signals_are_the_two_squared_norms(self):
        K, D, y, lam = _problem()
        x, err, reg = tikhoind(K, D, y, lam)
        assert err == pytest.approx(np.sum(np.abs(K @ x - y) ** 2), rel=1e-13)
        assert reg == pytest.approx(np.sum(np.abs(D @ x) ** 2), rel=1e-13)


class TestTheGates:
    """As the .m's `if nargout>1` and `if nargout>2`: what was not asked for is not computed."""

    def test_the_default_computes_both_signals(self, monkeypatch):
        calls = _spy_on_norm(monkeypatch)
        _, err, reg = tikhoind(*_problem())
        assert len(calls) == 2
        assert err is not None and reg is not None

    def test_neither_signal_when_neither_is_asked_for(self, monkeypatch):
        calls = _spy_on_norm(monkeypatch)
        _, err, reg = tikhoind(*_problem(), compute_err=False, compute_reg=False)
        assert calls == []
        assert err is None and reg is None

    def test_the_error_alone(self, monkeypatch):
        K, D, y, lam = _problem()
        calls = _spy_on_norm(monkeypatch)
        _, err, reg = tikhoind(K, D, y, lam, compute_reg=False)
        assert len(calls) == 1
        assert err is not None and reg is None

    def test_the_regularisation_signal_alone(self, monkeypatch):
        K, D, y, lam = _problem()
        calls = _spy_on_norm(monkeypatch)
        _, err, reg = tikhoind(K, D, y, lam, compute_err=False)
        assert len(calls) == 1
        assert err is None and reg is not None

    def test_a_gate_changes_no_value(self):
        problem = _problem()
        x_all, err_all, reg_all = tikhoind(*problem)
        x_none, _, _ = tikhoind(*problem, compute_err=False, compute_reg=False)
        _, err_only, _ = tikhoind(*problem, compute_reg=False)
        _, _, reg_only = tikhoind(*problem, compute_err=False)
        assert x_none.tobytes() == x_all.tobytes()
        assert err_only == err_all
        assert reg_only == reg_all

    @pytest.mark.parametrize('flag', ['compute_err', 'compute_reg'])
    def test_a_flag_must_be_true_or_false(self, flag):
        # Routed through a loosely typed alias, so that the deliberate error is met at runtime
        call: Callable[..., Any] = tikhoind
        with pytest.raises(ValueError, match='compute_err and compute_reg must be True or False.'):
            call(*_problem(), **{flag: 1})

    def test_the_flags_are_keywords(self):
        # Routed through a loosely typed alias, so that the deliberate error is met at runtime
        call: Callable[..., Any] = tikhoind
        with pytest.raises(TypeError):
            call(*_problem(), False)


class TestWhatMatlabReturns:
    """tikhoind.m's own numbers, printed by R2025b at one output and at three."""

    REGULARISER = np.eye(2)
    PARAMETER = 0.5

    # K, y, then x, err and reg as the .m gave them; x was the same at nargout 1 and at nargout 3
    CASES = [
        (
            np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]]),
            np.array([[1.0], [2.0], [3.0]]),
            np.array([[1.1764705882352939], [1.0588235294117649]]),
            0.62975778546712791,
            2.5051903114186844,
        ),
        (
            np.array([[1 + 1j, 0], [0, 2j], [1, 1 - 1j]]),
            np.array([[1], [2j], [3]]),
            np.array([[0.77108433734939752 - 0.12048192771084341j], [0.93975903614457823 + 0.36144578313253012j]]),
            2.3210915952968501,
            1.6228770503701557,
        ),
    ]

    @pytest.mark.parametrize('K, y, x_matlab, err_matlab, reg_matlab', CASES)
    def test_the_default_gives_all_three(self, K, y, x_matlab, err_matlab, reg_matlab):
        x, err, reg = tikhoind(K, self.REGULARISER, y, self.PARAMETER)
        np.testing.assert_allclose(x, x_matlab, rtol=1e-14)
        assert err == pytest.approx(err_matlab, rel=1e-13)
        assert reg == pytest.approx(reg_matlab, rel=1e-13)

    @pytest.mark.parametrize('K, y, x_matlab, err_matlab, reg_matlab', CASES)
    def test_each_gate_closes_only_its_own_signal(self, K, y, x_matlab, err_matlab, reg_matlab):
        x, err, reg = tikhoind(K, self.REGULARISER, y, self.PARAMETER, compute_reg=False)
        np.testing.assert_allclose(x, x_matlab, rtol=1e-14)
        assert err == pytest.approx(err_matlab, rel=1e-13)
        assert reg is None
        x, err, reg = tikhoind(K, self.REGULARISER, y, self.PARAMETER, compute_err=False)
        np.testing.assert_allclose(x, x_matlab, rtol=1e-14)
        assert err is None
        assert reg == pytest.approx(reg_matlab, rel=1e-13)
