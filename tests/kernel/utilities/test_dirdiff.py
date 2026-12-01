"""Tests for kernel/utilities/dirdiff.py.

dirdiff.m builds an N by N block matrix, with N a double, so N=2 and N=3 are
the ordinary calls there. dirdiff()'s validation accepts an integer-valued float
for N, and the body must then give what the integer gives.

Two things are checked. The result for a float N is the result for the integer,
block for block. And the integer results are right on their own: the zeroth block
is the propagator, and the first block is the central finite difference of the
propagator along the direction, which holds whatever dirdiff() does with N.

Coverage: N as an integer, a float, a numpy float and a numpy integer, with one
direction and with a list of directions, the arguments left as the caller wrote
them, and the rejection of a fractional N.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.linalg import expm

from spintropy import dirdiff, propagator
from spintropy.tests.lib.test_spin_system import test_spin_system


def _spin_system():
    """A quiet Liouville space spin system, which supplies propagator()'s settings."""
    sys = {'magnet': 14.1, 'isotopes': ['1H']}
    inter = {'zeeman': {'scalar': [0.0]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return test_spin_system(sys, inter, bas)


def _hermitian(rng, scale):
    """A random Hermitian 5 by 5 matrix."""
    matrix = rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5))
    return scale * (matrix + matrix.conj().T) / 2


def _blocks(result):
    """The derivative blocks as dense arrays."""
    return [block.toarray() if sps.issparse(block) else np.asarray(block) for block in result]


@pytest.mark.parametrize('n_blocks', [2.0, np.float64(2.0), np.int64(2)])
def test_an_integer_valued_n_gives_the_integer_blocks_for_one_direction(n_blocks):
    """dirdiff(..., 2.0) returns D0 and D1 exactly as dirdiff(..., 2) does."""
    spin_system = _spin_system()
    rng = np.random.default_rng(3)
    hamiltonian, direction = _hermitian(rng, 1.0), _hermitian(rng, 0.1)
    expected = _blocks(dirdiff(spin_system, hamiltonian, direction, 1, 2))
    result = _blocks(dirdiff(spin_system, hamiltonian, direction, 1, n_blocks))
    assert len(result) == len(expected) == 2
    for block, expected_block in zip(result, expected):
        assert np.array_equal(block, expected_block)


@pytest.mark.parametrize('n_blocks', [3.0, np.float64(3.0)])
def test_an_integer_valued_n_gives_the_integer_blocks_for_a_list_of_directions(n_blocks):
    """dirdiff(..., [A, B], 3.0) returns D0, D1 and D2 exactly as dirdiff(..., [A, B], 3) does."""
    spin_system = _spin_system()
    rng = np.random.default_rng(4)
    hamiltonian = _hermitian(rng, 1.0)
    directions = [_hermitian(rng, 0.1), _hermitian(rng, 0.1)]
    expected = _blocks(dirdiff(spin_system, hamiltonian, directions, 1, 3))
    result = _blocks(dirdiff(spin_system, hamiltonian, directions, 1, n_blocks))
    assert len(result) == len(expected) == 3
    for block, expected_block in zip(result, expected):
        assert np.array_equal(block, expected_block)


def test_a_float_n_is_correct_against_the_propagator_and_a_finite_difference():
    """D0 is exp(-iHT) and D1 is the central difference of it along A, found with N=2.0."""
    spin_system = _spin_system()
    rng = np.random.default_rng(7)
    hamiltonian, direction = _hermitian(rng, 1.0), _hermitian(rng, 0.1)
    step = np.finfo(float).eps ** (1 / 3)
    result = _blocks(dirdiff(spin_system, hamiltonian, direction, 1, 2.0))
    numerical = (
        propagator(spin_system, hamiltonian + step * direction, 1)
        - propagator(spin_system, hamiltonian - step * direction, 1)
    ) / (2 * step)
    assert np.linalg.norm(result[0] - expm(-1j * hamiltonian)) < 1e-10
    assert np.linalg.norm(result[1] - numerical) / np.linalg.norm(numerical) < 1e-5


def test_the_arguments_the_caller_holds_are_not_modified():
    """The Hamiltonian and the list of directions are used by value, and a float N stays a float for the caller."""
    spin_system = _spin_system()
    rng = np.random.default_rng(9)
    hamiltonian = _hermitian(rng, 1.0)
    directions = [_hermitian(rng, 0.1), _hermitian(rng, 0.1)]
    hamiltonian_before = hamiltonian.copy()
    directions_before = [direction.copy() for direction in directions]
    n_blocks = 3.0
    dirdiff(spin_system, hamiltonian, directions, 1, n_blocks)
    assert isinstance(n_blocks, float) and n_blocks == 3.0
    assert np.array_equal(hamiltonian, hamiltonian_before)
    assert all(np.array_equal(a, b) for a, b in zip(directions, directions_before))


@pytest.mark.parametrize('n_blocks', [1, 2.5])
def test_a_bad_n_is_rejected(n_blocks):
    """N below two, or fractional, raises as before."""
    spin_system = _spin_system()
    matrix = np.eye(5)
    with pytest.raises(ValueError, match='N must be a real integer greater than 1.'):
        dirdiff(spin_system, matrix, matrix, 1, n_blocks)
