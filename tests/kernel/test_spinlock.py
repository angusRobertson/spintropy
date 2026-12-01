"""Tests for kernel/spinlock.py.

`spinlock.m` refuses an Lx or Ly for which MATLAB's `ishermitian` is false,
an exact test of the stored entries that needs no dense copy. This file pins
`spinlock()` to that check:

  * an asymmetry of one part in 1e12 is refused, which a tolerance-based
    comparison would accept;
  * a sparse Lx and Ly pass the check as they are stored, with no call
    to `toarray`;
  * the rest of the contract: direction, squareness, matching dimension and
    the rows of rho.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.spinlock as spinlock_module
from _device_standin import DeviceArray, install_device_backend
from spintropy import spinlock


def _pauli_pair():
    """Hermitian Lx and Ly of a spin-1/2 as dense arrays."""
    Lx = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=complex)
    Ly = np.array([[0.0, -0.5j], [0.5j, 0.0]])
    return Lx, Ly


@pytest.fixture
def recorded_steps(monkeypatch):
    """Replace the body's `step` and `homospoil` so only the check runs."""
    calls = []

    def recording_step(spin_system, gen, rho, angle):
        calls.append(angle)
        return rho

    monkeypatch.setattr(spinlock_module, 'step', recording_step)
    monkeypatch.setattr(spinlock_module, 'homospoil', lambda spin_system, rho, mode: rho)
    return calls


def test_a_hermitian_dense_pair_is_accepted(recorded_steps):
    Lx, Ly = _pauli_pair()
    rho = np.ones((2, 1), dtype=complex)
    assert spinlock({}, Lx, Ly, rho, 'X') is rho
    assert recorded_steps == [np.pi / 2, -np.pi / 2]


@pytest.mark.parametrize('which', ['Lx', 'Ly'])
def test_an_asymmetry_of_one_part_in_1e12_is_refused(which, recorded_steps):
    Lx, Ly = _pauli_pair()
    target = Lx if which == 'Lx' else Ly
    target[0, 1] *= 1 + 1e-12
    with pytest.raises(ValueError, match='Lx and Ly must be Hermitian square matrices'):
        spinlock({}, Lx, Ly, np.ones((2, 1), dtype=complex), 'Y')
    assert recorded_steps == []


def test_a_sparse_pair_is_accepted_without_densifying(monkeypatch, recorded_steps):
    Lx, Ly = _pauli_pair()
    Lx_sparse, Ly_sparse = sps.csc_matrix(Lx), sps.csc_matrix(Ly)

    def forbidden(self, *args, **kwargs):
        raise AssertionError('the check densified a sparse operand')

    monkeypatch.setattr(sps.csc_matrix, 'toarray', forbidden)
    rho = np.ones((2, 1), dtype=complex)
    assert spinlock({}, Lx_sparse, Ly_sparse, rho, 'Y') is rho


def test_a_sparse_asymmetry_of_one_part_in_1e12_is_refused(recorded_steps):
    Lx, Ly = _pauli_pair()
    Ly[1, 0] *= 1 + 1e-12
    with pytest.raises(ValueError, match='Lx and Ly must be Hermitian square matrices'):
        spinlock({}, sps.csc_matrix(Lx), sps.csc_matrix(Ly), np.ones((2, 1), dtype=complex), 'X')


def test_the_other_refusals_are_kept(recorded_steps):
    Lx, Ly = _pauli_pair()
    rho = np.ones((2, 1), dtype=complex)
    with pytest.raises(ValueError, match="direction argument can be 'X' or 'Y'"):
        spinlock({}, Lx, Ly, rho, 'Z')
    with pytest.raises(ValueError, match='must be square matrices'):
        spinlock({}, np.ones((2, 3)), Ly, rho, 'X')
    with pytest.raises(ValueError, match='same dimension'):
        spinlock({}, Lx, np.eye(3), rho, 'X')
    with pytest.raises(ValueError, match='same number of rows'):
        spinlock({}, Lx, Ly, np.ones((3, 1), dtype=complex), 'X')


def test_a_device_state_passes_the_check(monkeypatch, recorded_steps):
    """`spinlock.m` checks rho with isnumeric, which a gpuArray satisfies, so `step()`'s device state is admitted; a
    device state of the wrong size is still refused."""
    install_device_backend(monkeypatch)
    Lx, Ly = _pauli_pair()
    rho = DeviceArray(np.ones((2, 1), dtype=complex))
    assert spinlock({}, Lx, Ly, rho, 'X') is rho
    assert recorded_steps == [np.pi / 2, -np.pi / 2]
    with pytest.raises(ValueError, match='same number of rows'):
        spinlock({}, Lx, Ly, DeviceArray(np.ones((3, 1), dtype=complex)), 'X')
