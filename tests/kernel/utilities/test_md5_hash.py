"""Tests for src/spintropy/kernel/utilities/md5_hash.py.

The hash names cache records, so what matters is when two inputs get the same one. A sparse matrix
gets it from what it holds, whatever scipy has cached on the object.

Coverage: FULL for the branches this module implements.
"""

from __future__ import annotations

import hashlib
import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import md5_hash


def _generator() -> sps.csc_matrix:
    """A sparse matrix as a simulation builds one: scipy may cache flags on it from the start."""
    return sps.spdiags(np.arange(1, 21) / 20, 1, 20, 20, format='csc')


def test_the_hash_is_a_32_digit_hexadecimal_string():
    answer = md5_hash(np.eye(2))
    assert isinstance(answer, str)
    assert len(answer) == 32
    int(answer, 16)


def test_a_copy_of_a_sparse_matrix_has_its_hash():
    matrix = _generator()
    assert md5_hash(matrix.copy()) == md5_hash(matrix)


def test_reading_a_sparse_matrix_does_not_change_its_hash():
    """`has_canonical_format` caches its answer on the matrix, and cheap_norm asks it on every call."""

    matrix = _generator()
    before = md5_hash(matrix)
    assert matrix.has_canonical_format
    assert md5_hash(matrix) == before


@pytest.mark.parametrize(
    'wrap',
    [lambda m: [m, 0.13], lambda m: (m, 'a'), lambda m: {'L': m}, lambda m: [{'L': (m,)}]],
    ids=['list', 'tuple', 'dictionary', 'nested'],
)
def test_a_sparse_matrix_inside_a_container_is_hashed_by_what_it_holds(wrap):
    matrix = _generator()
    copied = matrix.copy()
    assert matrix.has_canonical_format
    assert md5_hash(wrap(copied)) == md5_hash(wrap(matrix))


def test_a_matrix_built_from_a_dense_one_has_the_hash_of_its_copy():
    """Scipy assigns the attributes of the two in different orders."""
    matrix = sps.csc_matrix(np.eye(3))
    assert md5_hash(matrix.copy()) == md5_hash(matrix)


@pytest.mark.parametrize('form', ['csr', 'csc', 'coo', 'dia', 'lil', 'dok', 'bsr'])
def test_every_sparse_format_is_hashed_by_what_it_holds(form):
    matrix = sps.csc_matrix(np.diag([1.0, 2.0, 3.0])).asformat(form)
    other = sps.csc_matrix(np.diag([1.0, 2.0, 4.0])).asformat(form)
    assert md5_hash(matrix.copy()) == md5_hash(matrix)
    assert md5_hash(other) != md5_hash(matrix)


def test_what_a_matrix_keeps_for_display_or_has_cached_does_not_count():
    matrix = _generator()
    before = md5_hash(matrix)
    matrix.maxprint = 7
    assert md5_hash(matrix) == before

    triplets = sps.coo_matrix(([1.0, 2.0], ([0, 1], [0, 1])), shape=(2, 2))
    before = md5_hash(triplets)
    triplets.sum_duplicates()
    assert md5_hash(triplets) == before


def test_different_sparse_matrices_have_different_hashes():
    matrix = _generator()
    other_value = matrix.copy()
    other_value.data[0] = 7.0
    assert md5_hash(other_value) != md5_hash(matrix)
    assert md5_hash(matrix.tocsr()) != md5_hash(matrix)
    assert md5_hash(sps.csc_matrix((3, 4))) != md5_hash(sps.csc_matrix((4, 3)))


def test_identical_sparse_and_full_matrices_have_different_hashes():
    """As the header of md5_hash.m says of MATLAB's."""
    assert md5_hash(sps.eye(2, format='csc')) != md5_hash(np.eye(2))


@pytest.mark.parametrize(
    'item',
    [np.eye(2), 'text', b'bytes', 0.13, [1, 'a', 2.5], (1, 2), {'key': np.arange(3)}, ['1H', '13C'], None],
    ids=['array', 'text', 'bytes', 'number', 'list', 'tuple', 'dictionary', 'isotopes', 'none'],
)
def test_anything_else_hashes_its_own_pickle(item):
    """What holds no sparse matrix keeps the hash it always had, which the integrity checks rely on."""
    assert md5_hash(item) == hashlib.md5(pickle.dumps(item)).hexdigest()


def test_a_container_held_twice_keeps_the_hash_it_always_had():
    """A pickle says that the two are one object, so a walk that rebuilt them would change it."""
    shared = [1]
    item = [shared, shared]
    assert md5_hash(item) == hashlib.md5(pickle.dumps(item)).hexdigest()
