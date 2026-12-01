"""Tests for kernel/overloads/ttclass/isreal.py: what it answers on what `pack` and
`shrink` hand it.

The predicate reads the coefficient by value and each core by its storage class,
so its verdict on a packed train is decided by what `pack` stores. The expected
verdicts on the packed, shrunk and multiplied trains were measured in MATLAB on
the same inputs.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.clearcoeff import clearcoeff
from spintropy.kernel.overloads.ttclass.isreal import isreal
from spintropy.kernel.overloads.ttclass.kron import kron
from spintropy.kernel.overloads.ttclass.mtimes import mtimes
from spintropy.kernel.overloads.ttclass.pack import pack
from spintropy.kernel.overloads.ttclass.shrink import shrink
from spintropy.kernel.overloads.ttclass.unit_like import unit_like

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[0.0, 1.0], [1.0, 0.0]])


def _one_site_sum():
    """`ttclass(2,{A},0)+ttclass(-3,{B},0)`."""
    return TtClass([2.0], [[A]], [0.0]) + TtClass([-3.0], [[B]], [0.0])


def _two_site_buffer():
    """`ttclass([1 -2],{A,B;B,A},[0 0])`."""
    return TtClass([1.0, -2.0], [[A, B], [B, A]], [0.0, 0.0])


def test_a_real_train_is_real():
    """The constructor keeps a real train's storage."""
    assert isreal(_two_site_buffer()) is True


def test_a_complex_coefficient_is_not_real():
    """`answer=all(isreal(tt.coeff))` comes first."""
    assert isreal(TtClass([1j], [[A]], [0.0])) is False


def test_a_complex_core_is_not_real():
    """The core test decides when the coefficients are real."""
    assert isreal(TtClass([1.0], [[1j * A]], [0.0])) is False


def test_anything_but_a_train_is_refused():
    """`error('input is not a ttclass.')`."""
    with pytest.raises(ValueError, match='input is not a TtClass'):
        isreal(A)


def test_a_packed_real_one_site_sum_is_real():
    """`isreal(pack(T+U))`, true in MATLAB."""
    assert isreal(pack(_one_site_sum())) is True


def test_a_packed_real_two_site_buffer_is_real():
    """`isreal(pack(V))`, true in MATLAB."""
    assert isreal(pack(_two_site_buffer())) is True


def test_a_shrunk_real_one_site_sum_is_real():
    """`isreal(shrink(T+U))`, true in MATLAB."""
    assert isreal(shrink(_one_site_sum())) is True


def test_a_shrunk_real_two_site_buffer_is_real():
    """`isreal(shrink(V))`, true in MATLAB."""
    assert isreal(shrink(_two_site_buffer())) is True


def test_a_shrunk_sum_with_unit_like_is_real():
    """`isreal(shrink(V+0.5*unit_like(V)))`, true in MATLAB, though `unit_like` stores `1+0j`."""
    train = _two_site_buffer()
    assert isreal(shrink(train + 0.5 * unit_like(train))) is True


def test_a_product_of_real_buffers_is_real():
    """`isreal(V*V)`, true in MATLAB: the summands go through `pack` inside `shrink`."""
    train = _two_site_buffer()
    assert isreal(mtimes(train, train)) is True


def test_a_packed_train_with_a_complex_coefficient_is_not_real():
    """`isreal(pack(ttclass([1i -2],{A,B;B,A},[0 0])))`, false in MATLAB."""
    assert isreal(pack(TtClass([1j, -2.0], [[A, B], [B, A]], [0.0, 0.0]))) is False


def test_a_packed_train_with_a_complex_core_is_not_real():
    """`isreal(pack(ttclass([1 -2],{1i*A,B;B,A},[0 0])))`, false in MATLAB."""
    assert isreal(pack(TtClass([1.0, -2.0], [[1j * A, B], [B, A]], [0.0, 0.0]))) is False


def test_a_kronecker_product_of_real_buffers_is_real():
    """`isreal(kron(V,V))`, true in MATLAB: `kron` packs both operands first."""
    train = _two_site_buffer()
    assert isreal(kron(train, train)) is True


def test_a_shrunk_real_buffer_with_a_tolerance_is_real():
    """`isreal(shrink(ttclass([1 -2],{A,B;B,A},[1e-3 1e-3])))`, true in MATLAB: the truncating path."""
    assert isreal(shrink(TtClass([1.0, -2.0], [[A, B], [B, A]], [1e-3, 1e-3]))) is True


def test_a_shrunk_buffer_with_a_complex_coefficient_is_not_real():
    """`isreal(shrink(ttclass([1i -2],{A,B;B,A},[0 0])))`, false in MATLAB: a real second core does not hide it."""
    assert isreal(shrink(TtClass([1j, -2.0], [[A, B], [B, A]], [0.0, 0.0]))) is False


def test_a_real_buffer_times_a_complex_buffer_is_not_real():
    """`isreal(V*W)`, false in MATLAB, with `W=ttclass([1i -2],{A,B;B,A},[0 0])`."""
    other = TtClass([1j, -2.0], [[A, B], [B, A]], [0.0, 0.0])
    assert isreal(mtimes(_two_site_buffer(), other)) is False


def test_the_coefficient_of_a_real_single_train_product_leaves_the_cores_real():
    """`isreal(clearcoeff(T*T))`, true in MATLAB, with `T=ttclass(1,{A;B},0)`."""
    train = TtClass([1.0], [[A], [B]], [0.0])
    assert isreal(clearcoeff(mtimes(train, train))) is True


def test_the_coefficient_of_a_packed_real_buffer_leaves_the_cores_real():
    """`isreal(clearcoeff(pack(V)))`, true in MATLAB."""
    assert isreal(clearcoeff(pack(_two_site_buffer()))) is True


def test_the_coefficient_of_a_shrunk_real_buffer_leaves_the_cores_real():
    """`isreal(clearcoeff(shrink(V)))`, true in MATLAB."""
    assert isreal(clearcoeff(shrink(_two_site_buffer()))) is True


def test_a_packed_coefficient_is_stored_real():
    """`pack.m` writes `ttout.coeff=1`, so `pack(V).coeff` is real in MATLAB."""
    assert not np.iscomplexobj(pack(_two_site_buffer()).coeff)


def test_the_coefficient_of_a_product_of_complex_buffers_is_stored_real():
    """A product of several trains ends in `shrink`, and so in `pack`: `(M*M).coeff` is real in MATLAB."""
    factor_a = np.array([[1.0, 2.0], [3.0, 4.0]])
    factor_b = np.array([[0.0, 1.0], [1.0, 0.0]])
    buffer = TtClass([1j, 1.0], [[factor_a, factor_b], [factor_b, factor_a]], [0.0, 0.0])
    assert not np.iscomplexobj(mtimes(buffer, buffer).coeff)
