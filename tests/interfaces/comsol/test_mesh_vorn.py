"""Tests for interfaces/comsol/mesh_vorn.py: the guard against unbounded Voronoi cells.

mesh_vorn refuses active mesh vertices whose Voronoi cell is unbounded, and
its grumble requires `mesh.idx.active` rather than just `mesh.idx`.

`scipy.spatial.Voronoi` marks an unbounded region with `-1`, and that is the
sentinel the guard tests. The guard matters because `-1` is a legal numpy
index that wraps to the last Voronoi vertex: without the guard the area loop
returns a finite, plausible, meaningless weight instead of raising, and the
first test below proves it.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import Voronoi

from spintropy import mesh_vorn

# A 3x3 lattice: only the centre point, index 4, has a bounded Voronoi cell
_XS, _YS = np.meshgrid(np.arange(3.0), np.arange(3.0))
_X, _Y = _XS.ravel(), _YS.ravel()


def _mesh(active) -> dict:
    return {'x': _X.copy(), 'y': _Y.copy(), 'idx': {'active': np.asarray(active)}}


def test_scipy_marks_unbounded_cells_with_minus_one():
    """The premise of mesh_vorn's `-1` sentinel, asserted rather than assumed.

    Also shows the silent failure the guard prevents: `-1` indexes the
    last Voronoi vertex without complaint.
    """
    vor = Voronoi(np.column_stack([_X, _Y]))
    regions = [vor.regions[vor.point_region[i]] for i in range(len(_X))]
    assert -1 in regions[1], 'point 1 must have an unbounded cell for this fixture to bite'
    assert -1 not in regions[4], 'point 4 is the only bounded cell'
    assert 1 in regions[4], "MATLAB's sentinel 1 is an ordinary vertex index here"

    # numpy wraps -1 rather than raising, which is the whole problem: the
    # sentinel slot silently takes the LAST Voronoi vertex, so the shoelace
    # loop in mesh_vorn returns a finite, plausible, meaningless area
    region = regions[1]
    wrapped = vor.vertices[np.asarray(region), :]
    assert np.all(np.isfinite(wrapped)), 'numpy must not be relied on to reject the -1 sentinel'
    assert np.array_equal(wrapped[region.index(-1)], vor.vertices[len(vor.vertices) - 1])
    x, y = wrapped[:, 0], wrapped[:, 1]
    bogus_area = 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    assert np.isfinite(bogus_area) and bogus_area > 0.0


def test_bounded_active_set_is_accepted():
    """The guard must not fire on a legitimate mesh."""
    out = mesh_vorn(_mesh([4]))
    assert out['vor']['ncells'] == 1
    assert np.isclose(out['vor']['weights'][0], 1.0)
    assert out['vor']['max_cell_size'] == 4


def test_unbounded_active_cells_are_refused():
    """Active vertices with unbounded cells are refused, with the offenders named."""
    with pytest.raises(ValueError) as excinfo:
        mesh_vorn(_mesh([1, 4, 7]))
    message = str(excinfo.value)
    assert message == 'vertices 1 7 have unbounded Voronoi cells and must be inactivated.'


def test_the_guard_names_every_offender_and_only_offenders():
    """The reported list is the fix the message asks the user to apply."""
    with pytest.raises(ValueError) as excinfo:
        mesh_vorn(_mesh([0, 1, 2, 3, 4, 5, 6, 7, 8]))
    body = str(excinfo.value)
    named = [int(tok) for tok in body.removeprefix('vertices ').split(' have ')[0].split()]
    assert named == [0, 1, 2, 3, 5, 6, 7, 8]
    # and inactivating exactly those, as instructed, makes the call succeed
    out = mesh_vorn(_mesh([4]))
    assert np.isclose(out['vor']['weights'][0], 1.0)


def test_grumble_requires_the_active_index():
    """grumble refuses a mesh without `idx.active`, not only one without `idx`."""
    expected = 'active vertex index is missing from mesh structure.'
    with pytest.raises(ValueError, match=expected):
        mesh_vorn({'x': _X.copy(), 'y': _Y.copy()})
    with pytest.raises(ValueError, match=expected):
        mesh_vorn({'x': _X.copy(), 'y': _Y.copy(), 'idx': {}})
