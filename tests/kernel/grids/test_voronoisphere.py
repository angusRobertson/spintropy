"""Tests for kernel/grids/voronoisphere.py, an exact hull-dual construction.

`voronoisphere` takes no `res` argument, `polygons` carries the cell
corner vertices rather than a resampled arc, and `grumble` carries four
checks on the points.

Three things need proving and they are separate questions:

**The signature has no `res`.** A caller that passes a second positional
argument must fail.

**The construction produces the right geometry.** The regular tetrahedron
of Spinach's own grid geometry test is the oracle for that, and it is
exact rather than approximate here.

**The four guards fire.** The coincident-point guard is load-bearing in
Python, because `scipy.spatial.ConvexHull` does not refuse that input - it
is asserted below to be accepted by Qhull, which is precisely why the guard
cannot be skipped as redundant.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.spatial import ConvexHull

import spintropy.kernel.grids.voronoisphere as voronoisphere_module
from spintropy import voronoisphere


def _tetrahedron() -> np.ndarray:
    xyz = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float).T
    return xyz / np.linalg.norm(xyz, axis=0)


def _fibonacci(n: int) -> np.ndarray:
    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    theta = np.arccos(z)
    phi = np.pi * (1.0 + 5.0**0.5) * k
    return np.vstack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), z])


def test_signature_takes_the_points_and_a_keyword_gate():
    """The `.m`'s signature has no `res`, and neither does this one. `nargout>=4` is a keyword flag."""
    parameters = inspect.signature(voronoisphere).parameters
    assert list(parameters) == ['xyz', 'compute_sangles']
    assert parameters['compute_sangles'].kind is inspect.Parameter.KEYWORD_ONLY
    # Routed through a loosely typed alias so that the deliberate arity
    # error is checked at runtime without tripping the mypy gate.
    call: Callable[..., Any] = voronoisphere
    with pytest.raises(TypeError):
        call(_tetrahedron(), np.pi / 3)


def test_tetrahedron_cells():
    """The assertions of Spinach's own grid geometry test, at its tolerance and tighter."""
    vertices, indices, polygons, sangles = voronoisphere(_tetrahedron())
    assert np.all(sangles > 0)
    assert np.isclose(np.sum(sangles), 4.0 * np.pi, rtol=0.0, atol=1e-12)
    assert np.allclose(sangles, np.pi, rtol=0.0, atol=1e-12)
    assert vertices.shape == (3, 4)
    assert len(indices) == 4 and len(polygons) == 4


def test_polygons_are_the_cell_corners():
    """The `.m` sets `polygons{n}=vertices(:,indices{n})`.

    A discretised arc would carry many points per edge, so a corner
    count is what distinguishes the two contracts.
    """
    vertices, indices, polygons, _ = voronoisphere(_fibonacci(40))
    for n in range(40):
        assert polygons[n].shape[1] == len(indices[n])
        assert np.array_equal(polygons[n], vertices[:, indices[n]])


def test_solid_angles_partition_the_sphere():
    """Every cell positive and the total exactly 4*pi, on a real grid."""
    _, _, _, sangles = voronoisphere(_fibonacci(200))
    assert np.all(sangles > 0)
    assert np.isclose(np.sum(sangles), 4.0 * np.pi, rtol=0.0, atol=1e-12)


def test_grumble_shape_and_count():
    with pytest.raises(ValueError, match=r'xyz must be a \[3 x N\] array of real numbers\.'):
        voronoisphere(np.ones((4, 5)))
    with pytest.raises(ValueError, match='a minimum of four points is needed.'):
        voronoisphere(_tetrahedron()[:, :3])


def test_grumble_non_finite():
    """The `.m`'s non-finite guard."""
    for bad in (np.nan, np.inf):
        xyz = _tetrahedron()
        xyz[0, 0] = bad
        with pytest.raises(ValueError, match='xyz must not contain NaN or Inf elements.'):
            voronoisphere(xyz)


def test_grumble_zero_length_vector():
    """The `.m`'s zero-length guard; normalising would give NaN."""
    xyz = np.hstack([_tetrahedron(), np.zeros((3, 1))])
    with pytest.raises(ValueError, match='xyz must not contain zero-length vectors.'):
        voronoisphere(xyz)


def test_grumble_coincident_points_is_load_bearing():
    """The `.m`'s coincident-points guard, and Qhull will not do it for us.

    The first assertion is the reason the guard cannot be dropped as
    redundant: scipy accepts the duplicated point set and silently
    returns a hull that mentions only four of the five points, leaving
    the duplicate with an empty incidence list.
    """
    xyz = np.hstack([_tetrahedron(), _tetrahedron()[:, :1]])
    assert ConvexHull(xyz.T).simplices.shape[0] == 4
    with pytest.raises(ValueError, match='coincident points detected on the unit sphere.'):
        voronoisphere(xyz)


def test_grumble_single_great_circle():
    """The `.m`'s single-great-circle guard."""
    theta = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    xyz = np.vstack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    with pytest.raises(ValueError, match='the points must not all lie on a single great circle.'):
        voronoisphere(xyz)


class TestTheSolidAngleGate:
    """As the .m's `if nargout>=4`: a caller that wants the cells alone computes no solid angles."""

    @pytest.fixture
    def solidangle_calls(self, monkeypatch) -> list:
        calls: list = []
        real_solidangle = voronoisphere_module.vcell_solidangle

        def counting_solidangle(*args):
            calls.append(args)
            return real_solidangle(*args)

        monkeypatch.setattr(voronoisphere_module, 'vcell_solidangle', counting_solidangle)
        return calls

    def test_the_default_computes_the_solid_angles(self, solidangle_calls):
        *_, sangles = voronoisphere(_tetrahedron())
        assert len(solidangle_calls) == 1
        assert sangles is not None

    def test_the_cells_alone_compute_none(self, solidangle_calls):
        *_, sangles = voronoisphere(_tetrahedron(), compute_sangles=False)
        assert solidangle_calls == []
        assert sangles is None

    def test_the_gate_changes_no_value(self):
        vertices_gated, indices_gated, polygons_gated, _ = voronoisphere(_fibonacci(40), compute_sangles=False)
        vertices_full, indices_full, polygons_full, sangles_full = voronoisphere(_fibonacci(40))
        assert vertices_gated.tobytes() == vertices_full.tobytes()
        assert len(indices_gated) == len(indices_full) == len(polygons_gated) == len(polygons_full) == 40
        for gated, full in zip(indices_gated + polygons_gated, indices_full + polygons_full):
            assert gated.tobytes() == full.tobytes()
        assert sangles_full.sum() == pytest.approx(4.0 * np.pi, rel=1e-12)

    def test_the_flag_must_be_true_or_false(self):
        # Routed through a loosely typed alias, so that the deliberate error is met at runtime
        call: Callable[..., Any] = voronoisphere
        with pytest.raises(ValueError, match='compute_sangles must be True or False.'):
            call(_tetrahedron(), compute_sangles=1)


class TestTheRegularOctahedron:
    """Six cells of a regular octahedron share the sphere equally: 4*pi/6 each, on 8 vertices.

    R2025b printed the same for `voronoisphere.m`, the cells the same at three outputs and at four.
    """

    POINTS = np.array(
        [[1.0, -1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, -1.0]]
    )

    def test_the_default_gives_equal_solid_angles(self):
        vertices, indices, polygons, sangles = voronoisphere(self.POINTS)
        assert vertices.shape == (3, 8)
        assert len(indices) == len(polygons) == 6
        np.testing.assert_allclose(sangles, 2.0943951023931957 * np.ones(6), rtol=1e-14)

    def test_the_closed_gate_leaves_the_cells_and_never_reaches_the_solid_angles(self, monkeypatch):
        def refuse_to_compute(*args):
            raise AssertionError('the closed gate must not reach vcell_solidangle')

        vertices_full, indices_full, polygons_full, _ = voronoisphere(self.POINTS)
        monkeypatch.setattr(voronoisphere_module, 'vcell_solidangle', refuse_to_compute)
        vertices, indices, polygons, sangles = voronoisphere(self.POINTS, compute_sangles=False)
        assert sangles is None
        np.testing.assert_array_equal(vertices, vertices_full)
        for gated, full in zip(indices + polygons, indices_full + polygons_full):
            np.testing.assert_array_equal(gated, full)
