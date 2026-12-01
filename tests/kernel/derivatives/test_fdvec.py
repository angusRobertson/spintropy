"""Tests for fdvec: sided edge stencils, centred interior, and the grumble.

The sharp test here is the SIGN OF THE RIGHT EDGE. `fdvec.m` computes the
right-hand edge points by reversing the left-hand sided stencil, and reversing a
finite-difference stencil multiplies an order-p derivative by (-1)^p, so the
right edge carries that factor:

    dx(end-n+1)=((-1)^order)*w(end,end:-1:1)*x((end-npoints+1):end);

A hardcoded negation in its place is correct only for odd `order` and has the
wrong sign for every even one.

The assertions lean on a property that makes them exact rather than approximate:
a finite-difference stencil of `npoints` points is exact for polynomials of
degree < npoints, at the edges as well as in the middle. So the order-2
derivative of t**2 is 2.0 everywhere including the last two points, where a
hardcoded negation returns -2.0, and `test_even_order_right_edge_is_not_negated`
fails by exactly that sign.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.derivatives.fdvec import fdvec

STEP = 0.1
GRID = np.arange(0.0, 1.0 + STEP / 2, STEP)


class TestTheSignOfTheSidedStencils:
    """Reversing the stencil scales an order-p derivative by (-1)^p."""

    def test_even_order_right_edge_is_not_negated(self):
        """d2/dt2 of t**2 is +2 everywhere; a hardcoded negation gives -2 at the edge."""
        second = fdvec(GRID**2, 5, 2) / STEP**2
        assert np.allclose(second, 2.0)
        # the two right-edge points are the ones the sided stencil writes
        assert second[-1] == pytest.approx(2.0)
        assert second[-2] == pytest.approx(2.0)

    def test_odd_order_right_edge_is_still_negated(self):
        """(-1)^1 == -1, so order 1 keeps its negation."""
        first = fdvec(GRID**2, 5, 1) / STEP
        assert np.allclose(first, 2.0 * GRID)

    def test_order_three_is_exact_on_a_cubic(self):
        """(-1)^3 == -1: the odd branch, on a stencil wide enough to carry it."""
        third = fdvec(GRID**3, 7, 3) / STEP**3
        assert np.allclose(third, 6.0)

    def test_order_four_is_exact_on_a_quartic(self):
        """The second even order, so the factor is exercised at (-1)^4 == +1."""
        fourth = fdvec(GRID**4, 7, 4) / STEP**4
        assert np.allclose(fourth, 24.0)


class TestTheStencilIsExactOnLowOrderPolynomials:
    """Exactness for degree < npoints is what makes the assertions above tight."""

    def test_the_derivative_of_a_constant_is_zero(self):
        assert np.allclose(fdvec(np.ones_like(GRID), 5, 1), 0.0)

    def test_the_second_derivative_of_a_line_is_zero(self):
        assert np.allclose(fdvec(3.0 * GRID + 1.0, 5, 2), 0.0)


class TestTheShapeIsPreserved:
    """`dx=zeros(size(x))` in the .m: the answer wears the input's shape."""

    def test_a_row_stays_a_row(self):
        assert fdvec(GRID, 5, 1).shape == GRID.shape

    def test_the_length_is_unchanged(self):
        assert len(fdvec(GRID, 5, 2)) == len(GRID)


# fdvec(exp(1i*(0:9)'),5,n) from kernel/derivatives/fdvec.m, MATLAB
# R2026a, printed with fprintf('%.17g')
# fmt: off
MATLAB_FIRST = np.array([
     0.1697373095292958   + 1.015352293328013j,
    -0.88394622981590842  + 0.5290934409263478j,
    -0.88239289990708902  - 0.40383377655635883j,
    -0.13694451284390358  - 0.96070034313315344j,
     0.73441002777598874  - 0.63430344472995315j,
     0.93055137576400615  + 0.27526911551775812j,
     0.27114808033213572  + 0.93176052042700919j,
    -0.63754750969366114  + 0.73159559988946377j,
    -1.0234393472900565   - 0.11778246412579428j,
    -0.26379264983005696  - 0.99507008381738404j,
])
MATLAB_SECOND = np.array([
    -1.6985565997112961   - 0.0067186384694401247j,
    -0.46743779184865164  - 0.83769605063803698j,
     0.41191713879674918  - 0.90005536863152558j,
     0.97993025734249384  - 0.13968567063806014j,
     0.64700001646746907  + 0.74911038874656233j,
    -0.28077905575429807  + 0.94917781141715285j,
    -0.95041115899452189  + 0.27657553162856119j,
    -0.74623962570080404  - 0.6503090164459161j,
     0.080666690219907605 - 0.9558899767190121j,
     1.544837444411985    - 0.70612812779857637j,
])
# fmt: on
PHASE = np.exp(1j * np.arange(10.0))


class TestComplexInputKeepsItsImaginaryPart:
    """`dx=zeros(size(x))` in the .m turns complex on the first complex assignment.

    MATLAB returns the complex derivative of a complex vector; a real cast of the
    input returns fdvec(real(x)) instead, losing the whole imaginary part.
    """

    @pytest.mark.filterwarnings('error::numpy.exceptions.ComplexWarning')
    def test_first_derivative_matches_matlab(self):
        dx = fdvec(PHASE, 5, 1)
        assert np.iscomplexobj(dx)
        np.testing.assert_allclose(dx, MATLAB_FIRST, rtol=1e-12, atol=1e-14)

    @pytest.mark.filterwarnings('error::numpy.exceptions.ComplexWarning')
    def test_second_derivative_matches_matlab(self):
        dx = fdvec(PHASE, 5, 2)
        assert np.iscomplexobj(dx)
        np.testing.assert_allclose(dx, MATLAB_SECOND, rtol=1e-12, atol=1e-14)

    @pytest.mark.filterwarnings('error::numpy.exceptions.ComplexWarning')
    def test_the_derivative_is_linear_over_real_and_imaginary_parts(self):
        """The weights are real, so fdvec(x) == fdvec(real x) + 1i*fdvec(imag x)."""
        dx = fdvec(PHASE, 5, 1)
        expected = fdvec(PHASE.real, 5, 1) + 1j * fdvec(PHASE.imag, 5, 1)
        np.testing.assert_allclose(dx, expected, rtol=1e-12, atol=1e-14)
        assert np.max(np.abs(dx.imag)) > 0.9

    def test_a_list_holding_complex_values_is_differentiated(self):
        """_grumble admits a list of complex numbers, so the body must not refuse it."""
        dx = fdvec(list(PHASE), 5, 1)
        np.testing.assert_allclose(dx, MATLAB_FIRST, rtol=1e-12, atol=1e-14)


class TestRealInputStaysReal:
    """Real and integer input still yields a real double-precision derivative."""

    def test_float_input_gives_float64(self):
        assert fdvec(GRID**2, 5, 1).dtype == np.float64

    def test_integer_input_is_promoted_not_truncated(self):
        """An integer vector must not give an integer answer: d/dn of n**2 is 2n."""
        n = np.arange(11)
        dx = fdvec(n**2, 5, 1)
        assert dx.dtype == np.float64
        np.testing.assert_allclose(dx, 2.0 * n, rtol=1e-12, atol=1e-12)


class TestTheGrumbleFires:
    """Message strings are the .m's grumble() strings."""

    def test_a_matrix_is_refused(self):
        with pytest.raises(ValueError, match='x argument must be a vector'):
            fdvec(np.ones((4, 4)), 5, 1)

    def test_an_even_stencil_is_refused(self):
        with pytest.raises(ValueError, match='number of stencil points must be odd'):
            fdvec(GRID, 4, 1)

    def test_a_zero_order_is_refused(self):
        with pytest.raises(ValueError, match='must be positive integers'):
            fdvec(GRID, 5, 0)

    def test_an_order_at_the_stencil_size_is_refused(self):
        with pytest.raises(ValueError, match='order must be smaller than the stencil size'):
            fdvec(GRID, 5, 5)

    def test_a_short_vector_is_refused(self):
        with pytest.raises(ValueError, match='more than three elements'):
            fdvec(np.array([1.0, 2.0]), 5, 1)


class TestWholeNumberFloatsAreSizes:
    """A MATLAB number literal is a double: `fdvec(x, 5.0, 1)` is `fdvec(x, 5, 1)`; the body loops with them as ints."""

    def test_a_float_stencil_size_differentiates_a_ramp_exactly(self):
        np.testing.assert_allclose(fdvec(np.arange(10.0), 5.0, 1), np.ones(10), rtol=0, atol=1e-12)

    def test_a_float_stencil_size_equals_the_integer_one(self):
        np.testing.assert_array_equal(fdvec(GRID**3, 7.0, 3), fdvec(GRID**3, 7, 3))

    def test_a_float_order_equals_the_integer_one(self):
        np.testing.assert_array_equal(fdvec(GRID**3, 7, 3.0), fdvec(GRID**3, 7, 3))

    def test_both_floats_on_a_complex_vector(self):
        np.testing.assert_array_equal(fdvec(PHASE, 5.0, 2.0), fdvec(PHASE, 5, 2))

    def test_numpy_integers_and_zero_dimensional_arrays_still_work(self):
        want = fdvec(GRID**3, 7, 3)
        np.testing.assert_array_equal(fdvec(GRID**3, np.int64(7), np.array(3)), want)
        np.testing.assert_array_equal(fdvec(GRID**3, np.float64(7.0), np.array(3.0)), want)
