"""Tests for kernel/overloads/cell/complex.py.

Target: src/spintropy/kernel/overloads/cell/complex.py

`@cell/complex.m` calls `complex(A{n})` on each element, and an element that is
itself a cell dispatches back to `@cell/complex`. MATLAB R2025b, one probe:

    complex({{eye(2)}})          -> {{complex(eye(2))}}, the inner matrix not real
    complex({{eye(2),{3}},4})    -> every leaf not real, values unchanged
    complex({speye(2)})          -> {sparse, not real}

A list sent to the builtin `complex()` would raise TypeError.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.overloads.cell.complex import make_complex


def test_a_nested_list_is_cast_through_its_own_call():
    """`complex({{eye(2)}})`: the shape of the cell survives, and the leaf is complex."""

    answer = make_complex([[np.eye(2)]])
    assert isinstance(answer, list) and isinstance(answer[0], list)
    assert len(answer) == 1 and len(answer[0]) == 1
    assert answer[0][0].dtype == complex
    assert np.array_equal(answer[0][0], np.eye(2))


def test_every_depth_is_cast():
    """`complex({{eye(2),{3}},4})`: all three leaves are complex, with their values."""

    answer = make_complex([[np.eye(2), [3]], 4])
    assert answer[0][0].dtype == complex
    assert isinstance(answer[0][1][0], complex) and answer[0][1][0] == 3
    assert isinstance(answer[1], complex) and answer[1] == 4


def test_a_nested_sparse_element_stays_sparse():
    """The sparse arm is reached under a nested list as well."""

    answer = make_complex([[sps.eye(2, format='csr')]])
    assert sps.issparse(answer[0][0])
    assert answer[0][0].dtype == complex
    assert np.array_equal(answer[0][0].toarray(), np.eye(2))


def test_a_flat_list_is_what_it_was():
    """Working inputs: an ndarray, a sparse matrix, a number and an empty list."""

    answer = make_complex([np.eye(2), sps.eye(2, format='csr'), 3.0])
    assert answer[0].dtype == complex and np.array_equal(answer[0], np.eye(2))
    assert sps.issparse(answer[1]) and answer[1].dtype == complex
    assert isinstance(answer[2], complex) and answer[2] == 3
    assert make_complex([]) == []
