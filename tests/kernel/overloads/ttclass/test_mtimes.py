"""Tests for kernel/overloads/ttclass/mtimes.py, pinning the non-negative
tolerance of both scalar branches.

Right scalar: `c=a; c.coeff=b*c.coeff; c.tolerance=abs(b)*c.tolerance;`. Left
scalar: the same, with `abs(a)`. Spinach's reason: *"a negative or complex
factor violated the non-negative real tolerance invariant and could corrupt
later truncation decisions"*. The tt*tt branch's
`a.tolerance(na)/abs(a.coeff(na))` has its `abs()` too.

Why the exposure is maximal rather than exotic: `TtClass.__neg__` is
`mtimes(-1, self)`, so every negation of a tensor train goes through the
right-hand line above.

Three things are separated deliberately:

**The tolerance takes the magnitude.** Scalar on either side, negative and
complex.

**The coefficient does NOT.** `c.coeff=b*c.coeff` keeps the sign, and the
temptation on reading the tolerance line is to make the two agree. `-1 * tt`
must still have a negative coefficient, or the arithmetic is wrong.

**The dtype stays real.** Without `abs()` a complex scalar turns
`c.tolerance` from a float64 array into a complex128 one, because `mtimes`
assigns straight to the attribute and never re-enters the constructor that
would have caught it.

**`truncate` takes the coefficient magnitude too.** `truncate.m` reads
`eps=tt.tolerance(1,1)/abs(tt.coeff(1,1));`. Divided by the signed
coefficient, a train with a negative coefficient and a non-zero tolerance
would be refused by `frob_chop`, whether that coefficient came from the
constructor or from `-1 * tt`. The last two tests below pin that both calls
succeed with the right value.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.full import full
from spintropy.kernel.overloads.ttclass.mtimes import mtimes
from spintropy.kernel.overloads.ttclass.pack import pack
from spintropy.kernel.overloads.ttclass.shrink import shrink

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[0.0, 1.0], [1.0, 0.0]])

TOL = 0.5


def _train(coeff=1.0, tolerance=TOL):
    """A two-core train with the given coefficient and tolerance."""
    return TtClass(coeff, [[A], [B]], tolerance)


@pytest.mark.parametrize('scalar', [-1, -2.5, 1j, -1j, 3 - 4j, 2.0])
def test_the_right_scalar_branch_scales_the_tolerance_by_the_magnitude(scalar):
    """`c=a; c.coeff=b*c.coeff; c.tolerance=abs(b)*c.tolerance;`."""
    out = mtimes(_train(), scalar)
    assert out.tolerance[0] == pytest.approx(abs(scalar) * TOL)
    assert out.tolerance[0] >= 0


@pytest.mark.parametrize('scalar', [-1, -2.5, 1j, -1j, 3 - 4j, 2.0])
def test_the_left_scalar_branch_scales_the_tolerance_by_the_magnitude(scalar):
    """`c=b; c.coeff=a*c.coeff; c.tolerance=abs(a)*c.tolerance;`."""
    out = mtimes(scalar, _train())
    assert out.tolerance[0] == pytest.approx(abs(scalar) * TOL)
    assert out.tolerance[0] >= 0


@pytest.mark.parametrize('scalar', [-1, -2.5, -1j])
def test_the_pre_change_expression_would_have_gone_negative_or_complex(scalar):
    """The mutation pin, stated as the difference between the two expressions."""
    out = mtimes(scalar, _train())
    pre_change = scalar * TOL
    assert not np.isclose(complex(pre_change), complex(out.tolerance[0]))
    assert out.tolerance[0] == pytest.approx(abs(pre_change))


@pytest.mark.parametrize('scalar', [-1, -2.5, 1j, 3 - 4j])
def test_the_coefficient_keeps_the_signed_scalar(scalar):
    """`c.coeff=b*c.coeff` was NOT given an abs(); only the tolerance was."""
    assert mtimes(_train(2.0), scalar).coeff[0] == pytest.approx(scalar * 2.0)
    assert mtimes(scalar, _train(2.0)).coeff[0] == pytest.approx(scalar * 2.0)


def test_a_complex_scalar_leaves_the_tolerance_real_dtyped():
    """The tolerance array must not become complex128 behind the constructor's back."""
    for out in (mtimes(1j, _train()), mtimes(_train(), 1j)):
        assert not np.iscomplexobj(out.tolerance)


def test_negation_no_longer_produces_a_negative_tolerance():
    """`TtClass.__neg__` is `mtimes(-1, self)` -- the hottest caller of the fixed line."""
    out = -_train()
    assert out.tolerance[0] == pytest.approx(TOL)
    assert out.coeff[0] == pytest.approx(-1.0)


def test_a_zero_tolerance_is_unaffected_either_way():
    """The common case: every tolerance-writing site in the package writes exactly 0."""
    assert mtimes(-1, _train(tolerance=0.0)).tolerance[0] == 0
    assert mtimes(_train(tolerance=0.0), -1).tolerance[0] == 0


def test_the_operands_are_not_mutated():
    """Both scalar branches deep-copy first."""
    tt = _train(2.0)
    mtimes(-3, tt)
    mtimes(tt, -3)
    assert tt.coeff[0] == pytest.approx(2.0)
    assert tt.tolerance[0] == pytest.approx(TOL)


def test_a_raw_constructed_negative_coefficient_now_reaches_truncate():
    """A raw-constructed negative coefficient beside a tolerance reaches `truncate`.

    `TtClass(-2.0, cores, 0.5)` stores `coeff -2` beside `tolerance +0.5`
    whichever spelling `mtimes` uses. `shrink` is reached from the tt*tt branch
    rather than from the scalar branches, so this goes through a train-train
    product, which multiplies core by core: `A @ A` and `B @ B`. A `truncate`
    that divided the tolerance by the signed coefficient would give `frob_chop`
    a negative `eps` to refuse.
    """
    out = mtimes(_train(-2.0, TOL), _train(1.0, 0.0))
    assert np.allclose(full(out), -2.0 * np.kron(A @ A, B @ B))


def test_negating_a_train_with_a_tolerance_keeps_shrink_in_reach():
    """A negated train with a tolerance reaches `truncate`.

    `-1 * tt` gives `(coeff -1, tolerance +TOL)`. With `eps = tolerance/coeff`
    that pair would make `truncate`'s `eps` negative and `frob_chop` would refuse
    it; `truncate` divides by `abs(coeff)`. `pack` does
    not launder the sign on the way -- its `N == 1` fast path returns a deep copy
    untouched -- so `shrink` sees exactly the pair written here.

    The first assertion is the mutation pin for the scalar branch's `abs()`: with
    it removed from `mtimes.py` the tolerance reads `-TOL` and it fails.
    """
    negated = mtimes(-1, _train(1.0, TOL))
    assert negated.tolerance[0] == pytest.approx(TOL)
    assert negated.coeff[0] == pytest.approx(-1.0)
    assert np.allclose(full(shrink(negated)), -np.kron(A, B))


def _two_site_buffer(coeff=(1.0, -2.0)):
    """The two-train, two-core buffer `ttclass([1 -2],{A,B;B,A},[0 0])`."""
    return TtClass(list(coeff), [[A, B], [B, A]], [0.0, 0.0])


def test_a_real_train_times_a_real_matrix_is_real():
    """MATLAB, measured: `ttclass(2,{A},0)*[1;1]` is `[6;14]` with `isreal` true."""
    out = mtimes(TtClass([2.0], [[A]], [0.0]), np.array([[1.0], [1.0]]))
    assert np.isrealobj(out)
    assert np.array_equal(out, [[6.0], [14.0]])


def test_a_real_buffer_times_a_real_vector_is_real():
    """MATLAB, measured: `V*(1:4)'` is `[-12;-43;12;-7]` with `isreal` true."""
    out = mtimes(_two_site_buffer(), np.array([1.0, 2.0, 3.0, 4.0]))
    assert np.isrealobj(out)
    assert np.array_equal(out, [[-12.0], [-43.0], [12.0], [-7.0]])


def test_a_real_train_times_a_complex_matrix_keeps_its_imaginary_part():
    """MATLAB, measured: `ttclass(2,{A},0)*[1i;1]` is `[4+2i;8+6i]`."""
    out = mtimes(TtClass([2.0], [[A]], [0.0]), np.array([[1j], [1.0]]))
    assert np.iscomplexobj(out)
    assert np.array_equal(out, [[4 + 2j], [8 + 6j]])


def test_a_complex_train_times_a_real_matrix_keeps_its_imaginary_part():
    """The promotion also comes from the train's side, coefficient or core."""
    vector = np.array([[1.0], [1.0]])
    by_coefficient = mtimes(TtClass([2j], [[A]], [0.0]), vector)
    by_core = mtimes(TtClass([2.0], [[1j * A]], [0.0]), vector)
    assert np.array_equal(by_coefficient, [[6j], [14j]])
    assert np.array_equal(by_core, [[6j], [14j]])


def test_imaginary_parts_that_cancel_leave_a_real_matrix():
    """MATLAB, measured: `ttclass([1i -1i],{A,A},[0 0])*[1;1]` has `isreal` true."""
    out = mtimes(TtClass([1j, -1j], [[A, A]], [0.0, 0.0]), np.array([[1.0], [1.0]]))
    assert np.isrealobj(out)
    assert np.array_equal(out, [[0.0], [0.0]])


def test_a_product_of_real_buffers_has_real_cores_and_opens_to_the_product():
    """MATLAB, measured: `isreal(V*V)` is true."""
    train = _two_site_buffer()
    out = mtimes(train, train)
    assert all(np.isrealobj(out.cores[k][0]) for k in range(out.ncores))
    assert np.isrealobj(full(out))
    dense = full(train)
    assert np.allclose(full(out), dense @ dense, rtol=1e-12, atol=1e-12)


def test_a_product_of_complex_coefficients_keeps_their_imaginary_parts():
    """A complex coefficient reaches the packed product's first core, and is not dropped."""
    train = _two_site_buffer((1j, -2.0))
    out = mtimes(train, train)
    assert np.iscomplexobj(full(out))
    dense = full(train)
    assert np.allclose(full(out), dense @ dense, rtol=1e-12, atol=1e-12)


def _one_train(coeff):
    """`ttclass(coeff,{A;B},0)`."""
    return TtClass([coeff], [[A], [B]], [0.0])


def _opened_product(left, right):
    """The product of two opened trains, which the opened answer must equal."""
    return full(left) @ full(right)


@pytest.mark.parametrize(
    ('left_coeff', 'right_coeff'),
    [(1.0, 1.0), (1j, -1j)],
    ids=['real_by_real', 'imaginary_parts_that_cancel'],
)
def test_a_product_with_a_real_answer_has_a_real_coefficient(left_coeff, right_coeff):
    """MATLAB, measured: the coefficient of `T*T` and of `Z*W` is real and reads 41.4246."""
    left, right = _one_train(left_coeff), _one_train(right_coeff)
    out = mtimes(left, right)
    assert np.isrealobj(out.coeff)
    assert out.coeff[0] == pytest.approx(41.4246, rel=1e-5)
    assert np.allclose(full(out), _opened_product(left, right), rtol=1e-12, atol=1e-12)


def test_a_product_of_packed_trains_has_a_real_coefficient():
    """MATLAB, measured: the coefficient of `pack(V)*pack(V)` is real, with one train."""
    train = pack(_two_site_buffer())
    out = mtimes(train, train)
    assert np.isrealobj(out.coeff)
    assert out.coeff.size == 1
    dense = full(train)
    assert np.allclose(full(out), dense @ dense, rtol=1e-12, atol=1e-12)


def test_a_product_with_an_imaginary_answer_keeps_its_imaginary_coefficient():
    """MATLAB, measured: the coefficient of `Z*T` is purely imaginary and reads 41.4246i."""
    left, right = _one_train(1j), _one_train(1.0)
    out = mtimes(left, right)
    assert np.iscomplexobj(out.coeff)
    assert out.coeff[0].imag == pytest.approx(41.4246, rel=1e-5)
    assert out.coeff[0].real == 0.0
    assert np.allclose(full(out), _opened_product(left, right), rtol=1e-12, atol=1e-12)


RECTANGULAR_G = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
RECTANGULAR_H = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
SIX_BY_TWO = np.arange(1.0, 13.0).reshape(6, 2)


def test_a_real_buffer_of_rectangular_factors_gives_the_measured_real_columns():
    """MATLAB, measured on this input, and the Kronecker sum written out: two columns, real."""
    g, h = RECTANGULAR_G, RECTANGULAR_H
    out = mtimes(TtClass([1.0, -1.0], [[g, h.T], [h, g.T]], [0.0, 0.0]), SIX_BY_TWO)
    assert np.isrealobj(out)
    assert np.array_equal(out, [[-28, -32], [-40, -48], [-26, -32], [-3, 2], [-5, -4], [46, 58]])
    assert np.array_equal(out, (np.kron(g, h) - np.kron(h.T, g.T)) @ SIX_BY_TWO)


def test_a_complex_buffer_of_rectangular_factors_gives_the_measured_complex_columns():
    """MATLAB, measured on this input, and the Kronecker sum written out: the imaginary part survives."""
    g, h = RECTANGULAR_G, RECTANGULAR_H
    out = mtimes(TtClass([1.0, 1j], [[g, g], [h, h]], [0.0, 0.0]), SIX_BY_TWO)
    assert np.iscomplexobj(out)
    real_part = [[38, 44], [50, 56], [88, 100], [83, 98], [113, 128], [196, 226]]
    assert np.array_equal(out, (1 + 1j) * np.array(real_part))
    assert np.array_equal(out, (1 + 1j) * np.kron(g, h) @ SIX_BY_TWO)


def test_only_an_exactly_zero_imaginary_part_narrows():
    """MATLAB, for `ttclass(1+1e-30i,{A},0)*[1;1]`: `isreal` false, imaginary part 3e-30."""
    out = mtimes(TtClass([1 + 1e-30j], [[A]], [0.0]), np.array([[1.0], [1.0]]))
    assert np.iscomplexobj(out)
    assert out[0, 0].imag == pytest.approx(3e-30, rel=1e-12)
