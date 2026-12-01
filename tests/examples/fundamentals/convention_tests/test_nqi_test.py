"""Tests for examples/fundamentals/convention_tests/nqi_test.py, the reverse decomposition test for spin 1.

Target: src/spintropy/examples/fundamentals/convention_tests/nqi_test.py

The example draws a random Hamiltonian and passes on a residual near machine
precision. To reach its threshold the tests below shift the decomposition by a
known amount, so the residual is that shift: Lz of spin 1 has unit spectral norm.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.examples.fundamentals.convention_tests.nqi_test as module
from spintropy import ham2nqi, remtrace

SEED = 20261105


def _test_hamiltonian():
    """The Hamiltonian the example draws after this module's seed."""

    np.random.seed(SEED)
    H_T = np.random.randn(3, 3) + 1j * np.random.randn(3, 3)
    H_T = H_T + H_T.conj().T
    return remtrace(H_T)


def _run_with_shift(monkeypatch, shift):
    """The example, with `shift` added to the Lz coefficient that the decomposition hands back."""

    def shifted_ham2nqi(H):
        omega, Q = ham2nqi(H)
        return omega + np.array([0.0, 0.0, shift]), Q

    monkeypatch.setattr(module, 'ham2nqi', shifted_ham2nqi)
    np.random.seed(SEED)
    module.nqi_test()


def _relative_threshold():
    """`1e-6*norm(H_T+H_S,2)` for a small residual, where `H_S` is `H_T`."""

    return 1e-6 * np.linalg.norm(2 * _test_hamiltonian(), 2)


class TestTheThreshold:
    """`nqi_test.m` compares `norm(H_T-H_S,2)` with `1e-6*norm(H_T+H_S,2)`, relative to the Hamiltonian's size."""

    def test_the_seeded_hamiltonian_separates_the_two_thresholds(self):
        """The premise of the next test: an absolute 1e-6 and the relative threshold are apart on this draw."""
        assert _relative_threshold() > 3e-6

    def test_a_residual_under_the_relative_threshold_passes(self, monkeypatch, capsys):
        """This residual is above 1e-6, which an absolute threshold would refuse."""
        _run_with_shift(monkeypatch, 2e-6)
        assert 'Quadrupolar reconstruction test PASSED.' in capsys.readouterr().out

    def test_a_residual_over_the_relative_threshold_fails(self, monkeypatch):
        with pytest.raises(RuntimeError, match='Quadrupolar reconstruction test FAILED.'):
            _run_with_shift(monkeypatch, 3 * _relative_threshold())


class TestTheExample:
    def test_it_passes_on_a_random_hamiltonian(self, capsys):
        np.random.seed(SEED)
        module.nqi_test()
        assert 'Quadrupolar reconstruction test PASSED.' in capsys.readouterr().out
