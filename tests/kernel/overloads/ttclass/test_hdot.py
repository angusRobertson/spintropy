"""Tests for kernel/overloads/ttclass/hdot.py.

Target: src/spintropy/kernel/overloads/ttclass/hdot.py

`@ttclass/hdot.m` reshapes `core_b` with `ranks_a(k,na)`. Reading
`ranks_a[k, nb]`, a's table at b's train counter, would raise IndexError when b
has more trains than a and ValueError when a's trains differ in interior rank;
with two equal ranks that reshape is the right one, so it never gives a wrong
number.
MATLAB R2025b, one probe, with the fixtures below:

    hdot(T,T+U)             -> -72
    hdot(T+U,T)             -> -72
    ranks(pack(T2+U2)+T2)   -> [1 1;2 1;1 1]
    hdot(mixed,T2)          -> 14682
    hdot(T2,mixed)          -> 14682
    hdot(mixed,mixed)       -> 29052
    hdot(Z,mixed)           -> 6651-7012i

Each equals `sum(sum(conj(full(a)).*full(b)))` in the same run, which is the
independent check, because the dense inner product passes through no rank table.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.full import full
from spintropy.kernel.overloads.ttclass.hdot import hdot
from spintropy.kernel.overloads.ttclass.pack import pack
from spintropy.kernel.overloads.ttclass.ranks import ranks

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[0.0, 5.0], [6.0, 1.0]])
C = np.array([[1.0, 1.0], [0.0, 2.0]])
D = np.array([[2.0, 0.0], [1.0, 3.0]])


def _dense_inner(a, b):
    """The Frobenius inner product of what the two trains represent."""

    return np.sum(np.conj(full(a)) * full(b))


def _one_core():
    """The two one-core trains of the probe."""

    return TtClass([2.0], [[A]], [0.0]), TtClass([-3.0], [[B]], [0.0])


def _two_core():
    """A two-core train, and a buffer of two trains with interior ranks 2 and 1."""

    T2 = TtClass([2.0], [[A], [B]], [0.0])
    U2 = TtClass([-1.0], [[C], [D]], [0.0])
    return T2, pack(T2 + U2) + T2


def test_b_with_more_trains_than_a():
    """`hdot(T,T+U)`: an index at b's counter would run off the end of a's table."""

    T, U = _one_core()
    assert hdot(T, T + U) == pytest.approx(-72.0, abs=1e-12)


def test_the_fixture_has_the_ranks_of_the_failing_case():
    """The trains of `mixed` differ at the interior bond, as in MATLAB's table."""

    _, mixed = _two_core()
    assert ranks(mixed).tolist() == [[1, 1], [2, 1], [1, 1]]


def test_a_with_different_interior_ranks():
    """`hdot(mixed,T2)`: a reshape at b's counter would ask for a's rank at the wrong train."""

    T2, mixed = _two_core()
    assert hdot(mixed, T2) == pytest.approx(14682.0, rel=1e-12)
    assert hdot(mixed, T2) == pytest.approx(_dense_inner(mixed, T2), rel=1e-12)


def test_both_with_different_interior_ranks():
    """`hdot(mixed,mixed)`, the sum over four pairs of trains."""

    _, mixed = _two_core()
    assert hdot(mixed, mixed) == pytest.approx(29052.0, rel=1e-12)
    assert hdot(mixed, mixed) == pytest.approx(_dense_inner(mixed, mixed), rel=1e-12)


def test_a_complex_left_train_is_conjugated():
    """`hdot(Z,mixed)`, coefficient and core both complex."""

    _, mixed = _two_core()
    Z = TtClass([1 + 2j], [[np.array([[1.0, 2.0j], [-3.0j, 4.0]])], [B]], [0.0])
    assert hdot(Z, mixed) == pytest.approx(6651.0 - 7012.0j, rel=1e-12)
    assert hdot(Z, mixed) == pytest.approx(_dense_inner(Z, mixed), rel=1e-12)


def test_a_with_one_train_and_b_with_different_interior_ranks():
    """`hdot(T2,mixed)`: b has more trains than a, across a bond of rank 2."""

    T2, mixed = _two_core()
    assert hdot(T2, mixed) == pytest.approx(14682.0, rel=1e-12)
    assert hdot(T2, mixed) == pytest.approx(_dense_inner(T2, mixed), rel=1e-12)


def test_trains_that_never_told_the_two_ranks_apart_are_what_they_were():
    """Working inputs: `hdot(T+U,T)`, where nb is always 0 and every rank is 1, and one train on each side."""

    T, U = _one_core()
    assert hdot(T + U, T) == pytest.approx(-72.0, abs=1e-12)
    assert hdot(T, T) == pytest.approx(4.0 * 30.0, abs=1e-12)
    T2, _ = _two_core()
    assert hdot(T2, T2) == pytest.approx(_dense_inner(T2, T2), rel=1e-12)


def test_the_grumble_still_refuses():
    """A non-train and a different core count."""

    T, _ = _one_core()
    T2, _ = _two_core()
    with pytest.raises(ValueError, match='both arguments should be tensor trains'):
        hdot(T, A)
    with pytest.raises(ValueError, match='the number of cores in the arguments must be the same'):
        hdot(T, T2)
