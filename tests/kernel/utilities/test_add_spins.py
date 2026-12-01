"""Tests for kernel/utilities/add_spins.py, the reduction of a direct product of two su(2) irreps.

Target: src/spintropy/kernel/utilities/add_spins.py

The addition of two angular momenta is fixed by Clebsch and Gordan: the total spin runs
from |a-b| to a+b in steps of one, each once, and the projectors reduce the direct product
to the irreducible representations. These hold whatever the eigensolver returns.

The reference answers were measured in MATLAB R2025b.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import add_spins, pauli

SPINS = [0.5, 1, 1.5, 2, 2.5, 3, 3.5]
PAIRS = [(spin_a, spin_b) for spin_a in SPINS for spin_b in SPINS if spin_b >= spin_a]

# A general eigensolver leaves a degenerate eigenspace without an orthonormal basis at these
DEGENERATE_FAILURES = [(0.5, 3.5), (1, 2), (1, 2.5), (1.5, 2), (2, 2), (3, 3), (3.5, 3.5)]


def _generators(spin_a, spin_b):
    """The direct product generators, built here, so that the checks below do not read the function's own."""

    operators_a = pauli(int(2 * spin_a + 1))
    operators_b = pauli(int(2 * spin_b + 1))
    return {
        axis: (sps.kron(operators_a['u'], operators_b[axis]) + sps.kron(operators_a[axis], operators_b['u'])).toarray()
        for axis in 'xyz'
    }


class TestTheReduction:
    """What a reduction is, whichever basis of a degenerate eigenspace the eigensolver hands over."""

    @pytest.mark.parametrize('spin_a, spin_b', PAIRS)
    def test_the_multiplicities_are_clebsch_gordan(self, spin_a, spin_b):
        mult, _ = add_spins(spin_a, spin_b)
        assert mult == list(range(int(2 * abs(spin_a - spin_b) + 1), int(2 * (spin_a + spin_b) + 2), 2))

    @pytest.mark.parametrize('spin_a, spin_b', PAIRS)
    def test_every_block_is_orthonormal_and_the_blocks_are_complete(self, spin_a, spin_b):
        _, proj = add_spins(spin_a, spin_b)
        stacked = np.hstack(proj)
        np.testing.assert_allclose(stacked.conj().T @ stacked, np.eye(stacked.shape[0]), rtol=0, atol=1e-13)

    @pytest.mark.parametrize('spin_a, spin_b', PAIRS)
    def test_every_block_carries_the_canonical_irrep(self, spin_a, spin_b):
        generators = _generators(spin_a, spin_b)
        mult, proj = add_spins(spin_a, spin_b)
        for block_mult, block in zip(mult, proj):
            canonical = pauli(block_mult)
            for axis in 'xyz':
                np.testing.assert_allclose(
                    block.conj().T @ generators[axis] @ block, canonical[axis].toarray(), rtol=0, atol=1e-12
                )

    @pytest.mark.parametrize('spin_a, spin_b', DEGENERATE_FAILURES)
    def test_a_degenerate_eigenspace_gets_an_orthonormal_basis(self, spin_a, spin_b):
        """These raised `irrep canonicalisation failed.` under a general eigensolver; the Hermitian one does not."""
        mult, proj = add_spins(spin_a, spin_b)
        assert [block.shape[1] for block in proj] == mult


class TestTheOutputOrder:
    def test_one_half_and_one_half_are_matlabs_projectors(self):
        """The input the callers use: the singlet first, the triplet running down from m = +1."""
        mult, proj = add_spins(0.5, 0.5)
        assert mult == [1, 3]
        root = 0.70710678118654746
        np.testing.assert_allclose(proj[0], [[0], [-root], [root], [0]], rtol=0, atol=1e-15)
        np.testing.assert_allclose(proj[1], [[1, 0, 0], [0, root, 0], [0, root, 0], [0, 0, 1]], rtol=0, atol=1e-15)

    def test_one_and_two_are_matlabs_multiplicities(self):
        assert add_spins(1, 2)[0] == [3, 5, 7]

    def test_a_real_operator_set_gives_no_complex_warning(self):
        """The Hermitian eigenvalues are real, so rounding them to integers discards nothing."""
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            add_spins(0.5, 0.5)


class TestTheGrumble:
    @pytest.mark.parametrize(
        'spin_a, spin_b, message',
        [
            pytest.param(0.25, 1, 'spin_a', id='quarter spin a'),
            pytest.param(0, 1, 'spin_a', id='zero spin a'),
            pytest.param('1', 1, 'spin_a', id='text spin a'),
            pytest.param(1, 0.3, 'spin_b', id='fractional spin b'),
            pytest.param(1, [1], 'spin_b', id='list spin b'),
        ],
    )
    def test_a_bad_spin_is_refused(self, spin_a, spin_b, message):
        with pytest.raises(ValueError, match=message):
            add_spins(spin_a, spin_b)


# Written beside the tests above when the supported versions were walked; they hold on any eigensolver
_PAIRS = pytest.mark.parametrize('spin_a, spin_b', [(0.5, 0.5), (0.5, 1), (1, 1), (1.5, 0.5), (2.5, 1)])


def _dimension(spin) -> int:
    return int(2 * spin + 1)


def _total_spin_operators(spin_a, spin_b) -> dict:
    """The direct product generators, built here independently of the function."""

    ops_a, ops_b = pauli(_dimension(spin_a)), pauli(_dimension(spin_b))
    return {
        axis: (sps.kron(ops_a['u'], ops_b[axis]) + sps.kron(ops_a[axis], ops_b['u'])).toarray()
        for axis in ('x', 'y', 'z')
    }


@_PAIRS
def test_the_multiplicities_are_clebsch_and_gordan_s(spin_a, spin_b):
    mult, _ = add_spins(spin_a, spin_b)
    low, high = abs(spin_a - spin_b), spin_a + spin_b
    expected = [int(2 * (low + k) + 1) for k in range(int(high - low) + 1)]
    assert sorted(mult) == expected


@_PAIRS
def test_the_projectors_are_orthonormal_and_complete(spin_a, spin_b):
    _, proj = add_spins(spin_a, spin_b)
    stacked = np.hstack(proj)
    size = _dimension(spin_a) * _dimension(spin_b)
    assert stacked.shape == (size, size)
    np.testing.assert_allclose(stacked.conj().T @ stacked, np.eye(size), rtol=0, atol=1e-10)


@_PAIRS
def test_each_projector_reduces_the_generators_to_its_irreducible_representation(spin_a, spin_b):
    mult, proj = add_spins(spin_a, spin_b)
    total = _total_spin_operators(spin_a, spin_b)
    for size, projector in zip(mult, proj):
        irreducible = pauli(size)
        for axis in ('x', 'y', 'z'):
            reduced = projector.conj().T @ total[axis] @ projector
            np.testing.assert_allclose(reduced, irreducible[axis].toarray(), rtol=0, atol=1e-7)
