"""Tests for kernel/line_shapes/lorentzcon.py.

Target: src/spintropy/kernel/line_shapes/lorentzcon.py

Two properties of the `.m` are pinned here.

**The three vertex-similarity comparisons are inclusive**, `<=` rather than
`<`. For `offs=[0 0 0]` the similarity tolerance `sqrt(eps)*norm(offs)` is
zero, so strict comparisons would miss every degenerate-vertex branch, and the
general triangle formula would run with zero denominators and return NaN.

Two things are proved about it and they are separate questions. **The
degeneracy is handled, and the handling is confined to it.** The all-zero
triple is the only input a strict comparison breaks -- for `offs=[a,a,a]` with
`a != 0` the tolerance `sqrt(eps)*|a|*sqrt(3)` is strictly positive and the
strict form takes the right branch too. Both halves are asserted, so an edit
that widened the tolerance would show up. **The algebra of all four branches is
right**, checked against a numerically integrated convolution built here from
the function's own definition rather than from the code under test.

**A two-element `offs` returns a Lorentzian convolved with a boxcar.** The
first branch tests `offs(end)-offs(1)`, so that a two-element `offs` whose
ends coincide still collapses to a plain Lorentzian, and integer arguments are
converted the way the MEX converts them. The boxcar branch gets the same
independent numerical oracle as the triangles.

Two tests, `test_three_equal_offsets_give_what_the_reference_printed` and
`test_a_triangle_gives_what_the_reference_printed`, compare with values a MATLAB
run of the reference printed; the others check against oracles built here.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.line_shapes.lorentzcon import lorentzcon

# A test grid that stays well inside the integration window used below
X = np.array([-2.0, -0.5, 0.0, 0.7, 1.5, 3.0])


def _lorentzian(offs, ampl, fwhm, x):
    """The `.m`'s scalar-offset branch, written out independently."""

    gam = fwhm / 2.0
    return (ampl / (np.pi * gam)) / (1 + ((x - offs) / gam) ** 2)


def _convolution_oracle(kernel, offs, ampl, fwhm, x):
    """Unit-area boxcar or triangle on `offs`, convolved with a Lorentzian.

    This is what the function is documented to compute, integrated on a grid
    instead of in closed form. It shares no expression with the module.
    """

    gam = fwhm / 2.0
    t = np.linspace(-60.0, 60.0, 240001)
    dt = t[1] - t[0]

    o = np.sort(np.asarray(offs, dtype=float))
    shape = np.zeros_like(t)
    if kernel == 'boxcar':
        shape[(t >= o[0]) & (t <= o[1])] = 1.0 / (o[1] - o[0])
    else:
        height = 2.0 / (o[2] - o[0])
        rise = (t >= o[0]) & (t <= o[1])
        fall = (t > o[1]) & (t <= o[2])
        if o[1] > o[0]:
            shape[rise] = height * (t[rise] - o[0]) / (o[1] - o[0])
        if o[2] > o[1]:
            shape[fall] = height * (o[2] - t[fall]) / (o[2] - o[1])

    lor = (ampl / (np.pi * gam)) / (1 + ((x[:, None] - t[None, :]) / gam) ** 2)
    return (lor * shape[None, :]).sum(axis=1) * dt


# --------------------------------------------------------------------------
# The three inclusive vertex-similarity comparisons
# --------------------------------------------------------------------------


def test_three_zero_offsets_give_a_lorentzian_rather_than_nan():
    """The case the inclusive comparisons exist for: `sim_tol` is exactly 0.0 for `[0,0,0]`.

    With strict comparisons every `0.0 < 0.0` would be False, control would
    fall through to the general-triangle branch, and `d01 = d02 = d12 = 0.0`
    would make each of its five terms `inf * 0.0`, so every value would be NaN.
    """

    y = lorentzcon(np.zeros(3), 1.0, 1.0, X)
    assert np.all(np.isfinite(y))
    assert np.allclose(y, _lorentzian(0.0, 1.0, 1.0, X), rtol=0.0, atol=1e-14)


def test_three_zero_offsets_agree_with_the_scalar_offset_call():
    """A degenerate triangle is a delta, so the two calls are the same curve."""

    assert np.allclose(
        lorentzcon(np.zeros(3), 2.5, 0.75, X),
        lorentzcon(0.0, 2.5, 0.75, X),
        rtol=0.0,
        atol=1e-14,
    )


@pytest.mark.parametrize('a', [-3.25, -1e-9, 1e-9, 0.4, 7.0])
def test_three_identical_nonzero_offsets_were_never_broken(a):
    """The other half: this is what makes `[0,0,0]` the only case.

    `sim_tol = sqrt(eps)*|a|*sqrt(3)` is strictly positive here, so
    `offs(3)-offs(1) = 0` satisfies the strict comparison too. Asserting it
    keeps the `<=` honest -- handling `[0,0,0]` by widening the tolerance
    instead would move these numbers.
    """

    y = lorentzcon(np.full(3, a), 1.0, 1.0, X)
    assert np.allclose(y, _lorentzian(a, 1.0, 1.0, X), rtol=0.0, atol=1e-14)


def test_a_genuine_triangle_still_takes_the_general_branch():
    """`<=` must not swallow a non-degenerate triple: the answer would be wrong."""

    offs = np.array([-1.0, 0.0, 2.0])
    y = lorentzcon(offs, 1.0, 0.4, X)
    assert not np.allclose(y, _lorentzian(np.mean(offs), 1.0, 0.4, X), rtol=0.0, atol=1e-6)


# --------------------------------------------------------------------------
# The two-element boxcar mode
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('offs', 'atol'),
    [
        (np.array([-1.0, 2.0]), 1e-4),
        (np.array([-1.0, 0.0]), 1e-3),
    ],
)
def test_the_boxcar_branch_matches_the_numerical_convolution(offs, atol):
    """The tolerance is the integration grid's, not the formula's.

    Measured on the 240001-point window: `[-1, 2]` agrees to
    1.9e-5 and `[-1, 0]` to 4.1e-4, the difference being the boxcar edge,
    which the grid can only place to within one step.
    """

    got = lorentzcon(offs, 1.0, 0.4, X)
    want = _convolution_oracle('boxcar', offs, 1.0, 0.4, X)
    assert np.allclose(got, want, rtol=0.0, atol=atol)


def test_the_boxcar_branch_does_not_depend_on_the_order_of_the_two_offsets():
    """The `.m` sorts the offsets, so a descending pair is the same boxcar."""

    assert np.array_equal(
        lorentzcon(np.array([2.0, -1.0]), 1.0, 0.4, X),
        lorentzcon(np.array([-1.0, 2.0]), 1.0, 0.4, X),
    )


def test_the_boxcar_is_not_the_lorentzian_at_its_midpoint():
    """A boxcar of width 3 against a 0.4-wide Lorentzian is a plateau, not a peak.

    Over the test grid the two curves differ by at most
    0.4911, at `x = 0.70`, where the Lorentzian centred on 0.5 is 0.7958 and
    the boxcar convolution is 0.3047.
    """

    got = lorentzcon(np.array([-1.0, 2.0]), 1.0, 0.4, X)
    assert not np.allclose(got, _lorentzian(0.5, 1.0, 0.4, X), rtol=0.0, atol=1e-3)


@pytest.mark.parametrize('a', [0.0, -3.25, 1e-9, 7.0])
def test_two_coincident_offsets_collapse_to_a_lorentzian(a):
    """The first branch tests `offs(end)-offs(1)`, which is `offs(2)-offs(1)` for a pair.

    With `offs(3)-offs(1)` the two-element call would index past the end of
    the vector, so this is the assertion that pins the `end`: the result is
    identical to the scalar call to the last bit, for every `a` above.
    """

    assert np.array_equal(
        lorentzcon(np.full(2, a), 1.0, 1.0, X),
        lorentzcon(a, 1.0, 1.0, X),
    )


# --------------------------------------------------------------------------
# The MEX numeric conversions
# --------------------------------------------------------------------------


def test_integer_arguments_give_the_same_answer_as_their_doubles():
    """`offs=double(offs)`, `ampl=double(ampl)`, `fwhm=double(fwhm)`, `x` if integer."""

    got = lorentzcon(np.array([0, 2]), 1, 2, np.array([0, 1, 2]))
    want = lorentzcon(np.array([0.0, 2.0]), 1.0, 2.0, np.array([0.0, 1.0, 2.0]))
    assert got.dtype == np.float64
    assert np.array_equal(got, want)


# --------------------------------------------------------------------------
# All four remaining branches against an independent numerical convolution
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('offs', 'atol'),
    [
        # General triangle
        (np.array([-1.0, 0.0, 2.0]), 1e-6),
        # Vertices 1 and 2 identical
        (np.array([-1.0, -1.0, 2.0]), 1e-4),
        # Vertices 2 and 3 identical
        (np.array([-1.0, 2.0, 2.0]), 1e-4),
    ],
)
def test_each_triangle_branch_matches_the_numerical_convolution(offs, atol):
    """The tolerances are the integration grid's, not the formula's.

    Measured on the 240001-point window: the general triangle
    agrees to 3.2e-8 and the two right-angle cases to 3.7e-5, the difference
    being the kink the grid cannot resolve exactly. Peak height is 0.4916.
    """

    got = lorentzcon(offs, 1.0, 0.4, X)
    want = _convolution_oracle('triangle', offs, 1.0, 0.4, X)
    assert np.allclose(got, want, rtol=0.0, atol=atol)


def test_the_amplitude_is_the_integral_of_the_curve():
    """`ampl` scales the whole line shape, degenerate or not."""

    x = np.linspace(-400.0, 400.0, 800001)
    for offs in (np.zeros(3), np.array([-1.0, 0.0, 2.0]), np.array([-1.0, -1.0, 2.0]), np.array([-1.0, 2.0])):
        area = np.trapezoid(lorentzcon(offs, 3.0, 0.4, x), x)
        assert abs(area - 3.0) < 2e-3


# --------------------------------------------------------------------------
# The grumble
# --------------------------------------------------------------------------


def test_a_four_element_offset_vector_is_refused():
    """`ismember(numel(offs),[1 2 3])`: four elements are one too many."""

    with pytest.raises(ValueError, match='one, two, or three elements'):
        lorentzcon(np.array([0.0, 1.0, 2.0, 3.0]), 1.0, 1.0, X)


def test_a_non_finite_offset_is_refused():
    with pytest.raises(ValueError, match='one, two, or three elements'):
        lorentzcon(np.array([0.0, np.nan, 1.0]), 1.0, 1.0, X)


def test_a_non_positive_width_is_refused():
    with pytest.raises(ValueError, match='fwhm'):
        lorentzcon(0.0, 1.0, 0.0, X)


def test_a_non_finite_width_is_refused():
    """The `.m`'s `(~isfinite(fwhm))` clause, with the `.m`'s message.

    A sign test alone would let both through: `fwhm=inf` would give an
    all-zero line shape and `fwhm=nan` all-NaN, because `nan <= 0` is False.
    """

    for bad in (np.inf, np.nan):
        with pytest.raises(ValueError, match='fwhm must be a finite positive real number.'):
            lorentzcon(np.array([-1.0, 2.0]), 1.0, bad, X)


def test_three_equal_offsets_give_what_the_reference_printed():
    """A real run of the reference on `lorentzcon([0 0 0],1,1,[0 0.5 1])`, which only `<=` can reach."""

    expected = np.array([0.63661977236758138, 0.31830988618379069, 0.12732395447351627])
    np.testing.assert_allclose(lorentzcon(np.zeros(3), 1.0, 1.0, np.array([0.0, 0.5, 1.0])), expected, rtol=1e-14)


def test_a_triangle_gives_what_the_reference_printed():
    """A real run of the reference on `lorentzcon([-1 0 2],3,1.5,[-1 0 0.5 3])`."""

    expected = np.array([0.40822287542155511, 0.86817119219984429, 0.86046739631115909, 0.11010024381707986])
    computed = lorentzcon(np.array([-1.0, 0.0, 2.0]), 3.0, 1.5, np.array([-1.0, 0.0, 0.5, 3.0]))
    np.testing.assert_allclose(computed, expected, rtol=1e-13)


def test_a_one_by_one_amplitude_is_reduced_to_a_scalar():
    """A (1, 1) amplitude broadcasts as a number: the result keeps the shape of x, not (1, n)."""

    computed = lorentzcon(0.0, np.array([[1.0]]), 2.0, np.array([0.0, 1.0]))
    assert computed.shape == (2,)
    np.testing.assert_array_equal(computed, lorentzcon(0.0, 1.0, 2.0, np.array([0.0, 1.0])))


def test_a_single_precision_grid_returns_double_where_the_reference_keeps_single():
    """The recorded gap: the reference returned class single for this input, and `lorentzcon` promotes to float64."""

    computed = lorentzcon(0.0, 1.0, 2.0, np.array([0.0, 1.0], dtype=np.float32))
    assert computed.dtype == np.float64
