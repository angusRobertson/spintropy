"""
Tests for isnumeric.

The answers are MATLAB's, measured in R2025b for the value each spelling stands
for. Python's bool is a subclass of int, which is what this function is for.

Target: src/spintropy/matlab/isnumeric.py
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import isnumeric


@pytest.mark.parametrize(
    'value',
    [
        1,
        10**30,
        1.5,
        1 + 2j,
        np.float64(1.0),
        np.int8(1),
        np.float32(1.0),
        np.array(1.0),
        np.eye(2),
        np.zeros((0, 3)),
        [],
        [True, 1],
        [1, 2, 3],
        (1.0, 2.0),
        sps.csr_matrix(np.eye(2)),
        sps.csr_array(np.eye(2)),
    ],
    ids=[
        'int',
        'very-large-int',
        'float',
        'complex',
        'numpy-double',
        'numpy-int8',
        'numpy-single',
        'zero-dimensional',
        'matrix',
        'empty-0x3',
        'empty-list',
        'bool-beside-number',
        'list',
        'tuple',
        'sparse-matrix',
        'sparse-array',
    ],
)
def test_what_matlab_calls_numeric(value):
    assert isnumeric(value) is True


@pytest.mark.parametrize(
    'value',
    [
        True,
        False,
        np.True_,
        np.array([True, False]),
        [True, False],
        sps.csr_matrix([[True]]),
        'a',
        ['a', 'b'],
        None,
        {'a': 1},
        np.sin,
        [[1, 2], [3]],
        np.array([1, 'a'], dtype=object),
    ],
    ids=[
        'true',
        'false',
        'numpy-bool',
        'bool-array',
        'bool-list',
        'bool-sparse',
        'text',
        'list-of-text',
        'none',
        'dictionary',
        'function',
        'ragged',
        'object-array',
    ],
)
def test_what_matlab_does_not_call_numeric(value):
    assert isnumeric(value) is False


@pytest.mark.parametrize('value', [np.eye(2), [1, 2], True])
def test_the_argument_is_left_unchanged(value):
    before = np.array(value, copy=True)
    isnumeric(value)
    np.testing.assert_array_equal(value, before)
