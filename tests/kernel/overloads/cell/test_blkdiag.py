"""Tests for kernel/overloads/cell/blkdiag.py.

Target: src/spintropy/kernel/overloads/cell/blkdiag.py

`@cell/blkdiag.m` takes `size(A)` and `size(B)`, and `size({})` is `[0 0]`, so
an empty cell contributes a 0x0 block. MATLAB R2025b, one probe:

    blkdiag({},{M})          -> {M}
    blkdiag({M},{})          -> {M}
    blkdiag({},{})           -> a 0x0 cell
    blkdiag(cell(1,0),{M})   -> {[];M}, a 2x1 cell
    blkdiag({M},{M})         -> {M,[];[],M}

A column count read as `len(a[0])` would raise IndexError on `[]`.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.overloads.cell.blkdiag import blkdiag

M = np.array([[1.0, 2.0], [3.0, 4.0]])


def test_an_empty_left_cell_leaves_the_right_block():
    """`blkdiag({},{M})` is `{M}`."""

    answer = blkdiag([], [[M]])
    assert len(answer) == 1 and len(answer[0]) == 1
    assert answer[0][0] is M


def test_an_empty_right_cell_leaves_the_left_block():
    """`blkdiag({M},{})` is `{M}`."""

    answer = blkdiag([[M]], [])
    assert len(answer) == 1 and len(answer[0]) == 1
    assert answer[0][0] is M


def test_two_empty_cells_give_an_empty_cell():
    """`blkdiag({},{})` is a 0x0 cell."""

    assert blkdiag([], []) == []


def test_a_one_by_zero_cell_still_adds_a_row():
    """A working input: `blkdiag(cell(1,0),{M})` is the 2x1 cell `{[];M}`, not `{M}`."""

    answer = blkdiag([[]], [[M]])
    assert len(answer) == 2
    assert answer[0] == [None]
    assert len(answer[1]) == 1 and answer[1][0] is M


def test_two_full_cells_fill_the_diagonal_blocks():
    """A working input: the off-diagonal blocks are empty."""

    other = np.eye(2)
    answer = blkdiag([[M]], [[other]])
    assert answer[0][0] is M and answer[1][1] is other
    assert answer[0][1] is None and answer[1][0] is None


def test_rectangular_cells_keep_their_block_shapes():
    """A working input: a 1x2 cell and a 2x1 cell make a 3x3 cell."""

    answer = blkdiag([[1, 2]], [[3], [4]])
    assert answer == [[1, 2, None], [None, None, 3], [None, None, 4]]


@pytest.mark.parametrize('a, b', [(M, [[M]]), ([[M]], M), ([M], [[M]])])
def test_what_is_not_a_cell_is_still_refused(a, b):
    """The grumble's two checks stand, for a non-list and for a non-2D list."""

    with pytest.raises(ValueError):
        blkdiag(a, b)
