"""Tests for kernel/grids/one_vcell_solidangle.py, and for the quadrant
its accumulator keeps.

The Van Oosterom-Strackee accumulator stores `atan2(num, denom)` for each
fan triangle and sums directly, rather than storing the tangent and taking
`atan` at the end. `denom` is `1 + a.b + b.c + c.a` for the fan triangle
and goes negative exactly when that triangle subtends more than `pi`
steradians, at which point `atan` returns the wrong branch and the answer
is short by `2*pi`.

Spinach's own grid geometry test cannot see this. It uses a regular
tetrahedron, whose centre-guided fan gives `denom = 4/3`, and every
practical grid gives `denom` near `4`: no fan triangle in any Fibonacci,
random, tetrahedral or octahedral grid up to n = 2000 has `denom < 0`. So
the test below constructs the case deliberately and judges it against
Girard's theorem rather than against the function's own output.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import one_vcell_solidangle

# Tilts that all drive the Van Oosterom-Strackee denominator negative. The
# sweep is deliberate: at tilt 0.25 the function and Girard's theorem happen to
# agree to the last bit, and an assertion written as exact equality there
# passes on that coincidence alone.
_WIDE_TILTS = (0.05, 0.10, 0.20, 0.25, 0.251, 0.26, 0.30)


def _girard(v: np.ndarray) -> float:
    """Solid angle of a spherical triangle by spherical excess.

    Independent of the code under test: the sum of the three interior
    angles minus pi.
    """

    def interior(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        tq = q - np.dot(p, q) * p
        tr = r - np.dot(p, r) * p
        tq = tq / np.linalg.norm(tq)
        tr = tr / np.linalg.norm(tr)
        return float(np.arccos(np.clip(np.dot(tq, tr), -1.0, 1.0)))

    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    return interior(a, b, c) + interior(b, c, a) + interior(c, a, b) - np.pi


def _wide_triangle(tilt: float = 0.25) -> np.ndarray:
    """Three unit vectors 120 degrees apart, lifted off the equator.

    The spherical triangle through them contains the north pole and
    subtends more than pi steradians, which is what drives `denom`
    negative.
    """
    theta = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    v = np.vstack([np.cos(theta) * np.cos(tilt), np.sin(theta) * np.cos(tilt), np.full(3, np.sin(tilt))])
    return v / np.linalg.norm(v, axis=0)


@pytest.mark.parametrize('tilt', _WIDE_TILTS)
def test_negative_denominator_is_reachable(tilt):
    """The regime that needs atan2 exists: every fixture drives the denominator negative."""
    v = _wide_triangle(tilt)
    denom = 1.0 + np.sum(np.sum(v * v[:, [1, 2, 0]], axis=0))
    assert denom < 0.0, 'fixture must drive the Van Oosterom-Strackee denominator negative'


@pytest.mark.parametrize('tilt', _WIDE_TILTS)
def test_wide_triangle_matches_girard(tilt):
    """With the quadrant kept, a fan triangle above pi sr is right.

    Judged against an independent oracle to an absolute tolerance, not
    by float equality: the function sums `arctan2` of a determinant and
    `_girard` sums `arccos` of projected dot products, so the two agree
    to 0-3 ulp depending on the tilt and bit equality at any one tilt is
    a coincidence rather than a property. The defect this pins is
    `2*pi` wide, twelve orders of magnitude above the tolerance.
    """
    v = _wide_triangle(tilt)
    assert np.isclose(one_vcell_solidangle(v), _girard(v), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize('tilt', _WIDE_TILTS)
def test_wide_triangle_would_be_short_by_two_pi_without_atan2(tilt):
    """Pins the size and sign of the defect, not merely its absence.

    This recomputes the tangent-then-`arctan` form inline. If someone reverts
    `one_vcell_solidangle.py` to `num/denom` plus a trailing `arctan`,
    `test_wide_triangle_matches_girard` fails and this test says by how
    much and why.
    """
    v = _wide_triangle(tilt)
    num = np.linalg.det(v)
    denom = 1.0 + np.sum(np.sum(v * v[:, [1, 2, 0]], axis=0))
    old_form = 2.0 * np.arctan(num / denom)
    assert np.isclose(_girard(v) - old_form, 2.0 * np.pi, rtol=0.0, atol=1e-12)


def test_tetrahedron_cell_unaffected():
    """Where `denom > 0`, atan2 and an arctan of the quotient agree, so this cell cannot tell them apart.

    The regular tetrahedron's centre-guided fan gives `denom = 4/3`, and
    each of its four Voronoi cells is exactly `pi` steradians.
    """
    xyz = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float).T
    xyz = xyz / np.linalg.norm(xyz, axis=0)
    # The three Voronoi corners of the cell around xyz[:, 0]
    corners = -xyz[:, [1, 2, 3]]
    T = np.column_stack([xyz[:, 0], corners[:, 0], corners[:, 1]])
    denom = 1.0 + np.sum(np.sum(T * T[:, [1, 2, 0]], axis=0))
    assert np.isclose(denom, 4.0 / 3.0)
    assert np.isclose(one_vcell_solidangle(corners, xyz[:, 0]), np.pi, rtol=0.0, atol=1e-12)


def test_returns_a_scalar_on_both_branches():
    """Fixed arity: one value, whether or not a centre is supplied."""
    v = _wide_triangle()
    centre = np.array([0.0, 0.0, 1.0])
    assert np.isscalar(one_vcell_solidangle(v)) or np.ndim(one_vcell_solidangle(v)) == 0
    assert np.ndim(one_vcell_solidangle(v, centre)) == 0


@pytest.mark.parametrize(
    'vertices',
    [np.zeros((3, 0)), np.array([[1.0], [0.0], [0.0]]), np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])],
    ids=['no-vertex', 'one-vertex', 'two-vertices'],
)
def test_fewer_than_three_vertices_without_a_centre_have_no_area(vertices):
    """The reference's fan loop runs zero times and its empty sum is 0, printed for each of the three in a real run."""
    assert one_vcell_solidangle(vertices) == 0.0


@pytest.mark.parametrize(
    'vertex',
    [np.array([[1.0], [0.0], [0.0]]), np.sqrt(np.array([[1.0], [1.0], [1.0]]) / 3.0)],
    ids=['perpendicular', 'oblique'],
)
def test_one_vertex_with_a_centre_has_no_area(vertex):
    """The reference closes the polygon on itself and its determinant vanishes: it printed 0 for both of these."""
    assert one_vcell_solidangle(vertex, np.array([0.0, 0.0, 1.0])) == 0.0


def test_no_vertex_with_a_centre_returns_zero_where_the_reference_raises():
    """The recorded divergence: on a 3 x 0 array `v(:,end+1)=v(:,1)` raises an index error; here the result is 0."""
    assert one_vcell_solidangle(np.zeros((3, 0)), np.array([0.0, 0.0, 1.0])) == 0.0
