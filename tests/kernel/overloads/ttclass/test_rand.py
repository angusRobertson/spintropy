"""Tests for kernel/overloads/ttclass/rand.py, pinning the one-core boundary
ranks.

The `.m` wraps its three statements -- first core `rand(1,sz,sz,ttrank)`,
middle loop `for k=2:d-1`, last core `rand(ttrank,sz,sz,1)` -- in
`if d==1 ... else ... end`. Spinach states the defect the branch prevents:
*"For d==1 the first-core assignment 1 x m x n x ttrank was
immediately overwritten by the last-core assignment ttrank x m x n x 1, leaving
a single core with an invalid left bond rank whenever ttrank>1. A one-core train
has no interior bonds, so both boundary ranks must be 1."*

Two questions:

**A one-core train gets boundary ranks of 1 at both ends.** Structurally
invalid output is silent here rather than loud -- `subsref.py` slices
`cores[0][:, i, j, :]` and then takes `x[0, 0]`, quietly discarding
`ttrank - 1` rows -- so nothing downstream raises for us to notice.

**The d > 1 path is the three statements as they stand.** The mirrored
oracle, `tests/kernel/test_dynamic_overload_ttclass_suite.m`, only ever passes a
d == 2 train, so it cannot tell a correct d > 1 path from a wrong one.

Against MATLAB only shapes and ranks are asserted. The core *values* come from
`np.random.rand`, which has no counterpart to MATLAB's `rng(20240512)`; that
divergence is recorded against the mirrored suite. The
values are compared only within numpy, under one seed: an integer-valued float
rank must draw what the integer draws.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.rand import rand
from spintropy.kernel.overloads.ttclass.ranks import ranks

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]])


@pytest.mark.parametrize('ttrank', [1, 2, 5])
def test_a_one_core_train_has_unit_boundary_ranks(ttrank):
    """`if d==1, tt.cores{1,1}=rand(1,sz(1,1),sz(1,2),1); end`."""
    out = rand(TtClass(1.0, [[A]], 0.0), ttrank)
    assert out.cores[0][0].shape == (1, 2, 2, 1)
    assert ranks(out).ravel().tolist() == [1, 1]


def test_the_one_core_left_rank_ignores_ttrank():
    """The mutation pin: the unguarded statements return `(ttrank, m, n, 1)` here."""
    out = rand(TtClass(1.0, [[A]], 0.0), 4)
    assert out.cores[0][0].shape[0] == 1
    assert out.cores[0][0].shape[3] == 1


def test_a_one_core_train_keeps_its_mode_sizes():
    """Only the bond ranks were at issue; the physical indices come from sizes()."""
    out = rand(TtClass(1.0, [[B]], 0.0), 3)
    assert out.cores[0][0].shape == (1, 2, 3, 1)


@pytest.mark.parametrize('ttrank', [1, 2, 3])
def test_the_multi_core_path_is_unchanged(ttrank):
    """`else` keeps 1-ttrank at the head, ttrank-ttrank inside, ttrank-1 at the tail."""
    out = rand(TtClass(1.0, [[A], [A], [A]], 0.0), ttrank)
    assert [c[0].shape for c in out.cores] == [
        (1, 2, 2, ttrank),
        (ttrank, 2, 2, ttrank),
        (ttrank, 2, 2, 1),
    ]
    assert ranks(out).ravel().tolist() == [1, ttrank, ttrank, 1]


def test_a_two_core_train_matches_the_mirrored_oracle():
    """`test_dynamic_overload_ttclass_suite.m` asserts ranks == [1;2;1]."""
    out = rand(TtClass(1.0, [[A], [A]], 0.0), 2)
    assert ranks(out).ravel().tolist() == [1, 2, 1]


def test_coefficient_and_tolerance_are_reset():
    """`tt.coeff=1; tt.tolerance=0;` follows the branch and was not touched."""
    out = rand(TtClass(3.0, [[A]], 0.5), 2)
    assert out.coeff[0] == 1
    assert out.tolerance[0] == 0


@pytest.mark.parametrize('ttrank', [0, -1, 2.5])
def test_grumble_rejects_a_bad_rank(ttrank):
    """`ttrank must be a positive real integer.`"""
    with pytest.raises(ValueError, match='ttrank must be a positive real integer.'):
        rand(TtClass(1.0, [[A]], 0.0), ttrank)


@pytest.mark.parametrize('ttrank', [2.0, np.float64(2.0), np.int64(2)])
@pytest.mark.parametrize('cores', [[[A], [A]], [[A], [A], [A]]])
def test_an_integer_valued_rank_gives_the_integer_train(cores, ttrank):
    """With the generator seeded alike, rand(tt, 2.0) returns core for core the train rand(tt, 2) returns."""
    np.random.seed(20240512)
    expected = rand(TtClass(1.0, cores, 0.0), 2)
    np.random.seed(20240512)
    out = rand(TtClass(1.0, cores, 0.0), ttrank)
    assert ranks(out).ravel().tolist() == ranks(expected).ravel().tolist()
    assert len(out.cores) == len(expected.cores)
    for core, expected_core in zip(out.cores, expected.cores):
        assert core[0].shape == expected_core[0].shape
        assert np.array_equal(core[0], expected_core[0])


def test_a_float_rank_on_a_two_core_train_gives_ranks_one_two_one():
    """rand(tt, 2) in MATLAB returns a two-core train with ranks [1;2;1], and 2.0 is the same call there."""
    out = rand(TtClass([1.0], [[A], [B.T @ B]], [0.0]), 2.0)
    assert ranks(out).ravel().tolist() == [1, 2, 1]


def test_the_rank_the_caller_holds_is_not_modified():
    """A float rank is converted in the function's own scope."""
    ttrank = np.float64(3.0)
    rand(TtClass(1.0, [[A], [A]], 0.0), ttrank)
    assert isinstance(ttrank, np.float64) and ttrank == 3.0
