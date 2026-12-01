"""Tests for src/spintropy/kernel/eigenfields/cubic_roots.py

The full analytic oracle lives upstream in tests/kernel/test_dynamic_cubic_mex_suite.m
and is ported into src/spintropy/tests/. What is checked here is the
contract: the four early returns, the merge rule, the clamp, and every refusal
in the grumble. One of upstream's twelve assertions cannot pass against code
that follows the .m.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import cubic_roots

ROOT_TOL = float(np.sqrt(np.finfo(float).eps))


def test_three_distinct_roots_in_the_unit_interval():
    """x*(x-1/2)*(x-1) has all three of its roots in [0,1], endpoints included."""
    roots = cubic_roots([1, -1.5, 0.5, 0], ROOT_TOL)
    assert np.allclose(roots, [0.0, 0.5, 1.0], atol=1e-12, rtol=0)


def test_roots_come_back_sorted():
    """The output is ascending regardless of the order the solver found them in."""
    roots = cubic_roots(np.poly([0.8, 0.2, 0.5]), ROOT_TOL)
    assert np.all(np.diff(roots) > 0)


def test_roots_outside_the_unit_interval_are_dropped():
    """(x-2)*(x-3)*(x-0.25) keeps only the root that lies inside [0,1]."""
    roots = cubic_roots(np.poly([2.0, 3.0, 0.25]), ROOT_TOL)
    assert np.allclose(roots, [0.25], atol=1e-10, rtol=0)


def test_complex_roots_are_dropped():
    """(x-0.5)*(x^2+1) has one real root and two imaginary ones."""
    roots = cubic_roots([1.0, -0.5, 1.0, -0.5], ROOT_TOL)
    assert np.allclose(roots, [0.5], atol=1e-10, rtol=0)


def test_coincident_roots_are_merged_to_one():
    """x*(x-0.7)^2 returns the endpoint and a single merged double root."""
    roots = cubic_roots([1, -1.4, 0.49, 0], ROOT_TOL)
    assert np.allclose(roots, [0.0, 0.7], atol=1e-9, rtol=0)


def test_a_single_root_survives_the_merge_mask():
    """np.diff of a one-element array is empty; the mask must still keep it."""
    roots = cubic_roots([0, 0, 2, -1], ROOT_TOL)
    assert roots.shape == (1,)
    assert np.allclose(roots, [0.5], atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    'coeffs, why',
    [
        ([0, 0, 0, 0], 'poly_scale is zero: the identically zero polynomial'),
        ([0, 0, 0, 1], 'the leading-zero drop leaves a constant, whose root set is empty'),
        ([1e-300, 1e-300, 1e-300, 1e-300], 'x^3+x^2+x+1 has one root at -1 and two imaginary ones'),
    ],
)
def test_the_empty_returns(coeffs, why):
    """Three distinct paths reach an empty result.

    None of them is the 'every coefficient is below root_tol' return: the
    coefficients are normalised by their own largest magnitude on the line
    above, so the largest is afterwards exactly 1.0 and that path needs
    root_tol >= 1. It is covered separately below.
    """
    assert cubic_roots(coeffs, 0.5).size == 0, why


def test_leading_zeros_reduce_the_degree():
    """A zero cubic coefficient must fall through to the quadratic branch."""
    assert np.allclose(cubic_roots([0, 1, -1, 0], ROOT_TOL), [0.0, 1.0], atol=1e-12, rtol=0)


@pytest.mark.parametrize('scale', [1e300, 1e-300, 1.0])
def test_normalisation_survives_extreme_coefficient_scale(scale):
    """Coefficients are normalised before filtering, so scale cannot overflow it."""
    roots = cubic_roots([scale, -1.5 * scale, 0.5 * scale, 0.0], ROOT_TOL)
    assert np.allclose(roots, [0.0, 0.5, 1.0], atol=1e-12, rtol=0)


def test_roots_are_clamped_into_the_unit_interval():
    """A root a hair outside [0,1] is admitted by root_tol, then clamped onto it."""
    roots = cubic_roots(np.poly([-1e-10, 0.5, 1 + 1e-10]), ROOT_TOL)
    assert np.all(roots >= 0.0)
    assert np.all(roots <= 1.0)


@pytest.mark.parametrize(
    'coeffs',
    [
        [1, 2, 3],
        [1, 2, 3, 4, 5],
        [1, 2, 3, np.inf],
        [1, 2, 3, np.nan],
        np.array([1, 2, 3, 4], dtype=complex),
        ['a', 'b', 'c', 'd'],
    ],
)
def test_grumble_rejects_bad_coefficients(coeffs):
    """MATLAB's isreal is a property of the type, so a complex dtype is refused."""
    with pytest.raises(ValueError, match='poly_coeffs'):
        cubic_roots(coeffs, ROOT_TOL)


@pytest.mark.parametrize('bad_tol', [0.0, -1.0, np.inf, np.nan, 'x', None, True, [1e-8, 1e-8]])
def test_grumble_rejects_bad_tolerance(bad_tol):
    """isnumeric(true) is false in MATLAB, so a logical is not a tolerance."""
    with pytest.raises(ValueError, match='root_tol'):
        cubic_roots([1, -1.5, 0.5, 0], bad_tol)


@pytest.mark.parametrize('ok_tol', [[1e-8], np.array(1e-8), np.array([[1e-8]]), np.float64(1e-8)])
def test_grumble_accepts_anything_matlab_calls_a_scalar(ok_tol):
    """isscalar is numel(x)==1, so a 1x1 array is as good as a bare number.

    A 1x1 must also be coerced before it reaches the body: broadcasting a
    (1,1) tolerance against the root vector builds a 2-D mask.
    """
    assert cubic_roots([1, -1.5, 0.5, 0], ok_tol).size == 3


def test_a_tolerance_of_one_calls_every_coefficient_noise():
    """root_tol is compared against NORMALISED coefficients, all of which are <= 1."""
    assert cubic_roots([1, -1.5, 0.5, 0], 1).size == 0


def test_coefficients_are_flattened_column_major():
    """MATLAB's (:) is column-major; numel is 4 so a 2x2 is admissible."""
    column_major = cubic_roots(np.array([[1.0, 0.5], [-1.5, 0.0]]), ROOT_TOL)
    assert np.allclose(column_major, cubic_roots([1, -1.5, 0.5, 0], ROOT_TOL))


def test_grumble_runs_before_anything_is_dereferenced():
    """TRAP 3: the check must not sit below the first use of its argument."""
    with pytest.raises(ValueError, match='poly_coeffs'):
        cubic_roots([], ROOT_TOL)
