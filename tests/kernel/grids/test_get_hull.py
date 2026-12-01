"""Parity tests for kernel/grids/get_hull.py against a MATLAB golden.

Two separate questions, and they have opposite answers.

**The triangles agree, and the index base deliberately does not.**
`convhull` returns 1-based vertex indices; `scipy.spatial.ConvexHull`
returns 0-based ones, and `get_hull` keeps 0-based because its callers index
Python arrays with them. On the 26-point golden there are 48 triangles on both
sides, and the two sets of triples are **identical** once MATLAB's are shifted
down by one, so the only difference is the base.

**The edge list holds every edge twice.** The edge block of `get_hull.m`
builds the edges from all three corner pairs, symmetrises them, and drops
self-edges:

    edges=unique([hull(:,1) hull(:,2); hull(:,2) hull(:,3);
                  hull(:,3) hull(:,1)],'rows');
    edges=unique([edges; edges(:,[2 1])],'rows');
    edges(edges(:,1)==edges(:,2),:)=[];

The symmetrise step means every edge appears **twice**, once in each
direction: MATLAB returns 144 rows for a hull with 72 distinct edges.

The three-pair form is load-bearing and must not be trimmed back to two.
Taking only the (1,2) and (2,3) pairs drops every edge that is the (3,1)
pair of both its triangles: on this golden, two pairs give **118** rows
against 144, because some edges appear in neither slot under scipy's
ordering. All three pairs are orientation-independent and reproduce MATLAB
row for row.

**The edge list is optional.** `get_hull` takes `compute_edges: bool = False`,
because the pair-building block is most of the call and few callers use the
second output, a deliberate divergence, `DIV: a7c41f9e05b3d268ce4b17`. The
golden comparisons below all run with the flag on and are unweakened by it;
the `TestTheComputeEdgesFlag` class below is what pins the flag itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from _reference import load_reference
from spintropy.kernel.grids import get_hull as get_hull_module
from spintropy.kernel.grids.get_hull import get_hull


@pytest.fixture(scope='module')
def ref():
    return load_reference('convention_reference')['get_hull']


@pytest.fixture(scope='module')
def angles(ref):
    return np.asarray(ref['theta'], dtype=float), np.asarray(ref['phi'], dtype=float)


@pytest.fixture(scope='module')
def computed(angles):
    """Everything the golden pins needs the edges, so this fixture asks."""
    theta, phi = angles
    return get_hull(theta, phi, compute_edges=True)


class _IterationCounter:
    """Wraps the simplex array and records every pass the edge block makes
    over it, so 'the block did not run' is counted rather than timed."""

    def __init__(self, rows):
        self._rows = rows
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        return iter(self._rows)


class _CountingConvexHull:
    """Stands in for `scipy.spatial.ConvexHull` and hands back the counter."""

    def __init__(self, real):
        self._real = real
        self.simplices = None

    def __call__(self, points):
        self.simplices = _IterationCounter(self._real(points).simplices)
        return self


@pytest.fixture
def hull_counter(monkeypatch):
    """`_lazy.py` deliberately does not cache, so patching the module
    attribute is enough and nothing holds a second binding to the real class."""
    counter = _CountingConvexHull(get_hull_module.ConvexHull)
    monkeypatch.setattr(get_hull_module, 'ConvexHull', counter)
    return counter


class TestTheComputeEdgesFlag:
    """`DIV: a7c41f9e05b3d268ce4b17`. The `.m` has no gate here to mirror."""

    def test_the_default_returns_two_values_with_none_in_the_declined_slot(self, angles):
        """Fixed arity on every path, never a bare array."""
        theta, phi = angles
        result = get_hull(theta, phi)
        assert isinstance(result, tuple)
        assert len(result) == 2
        hull, edges = result
        assert isinstance(hull, np.ndarray)
        assert edges is None

    def test_the_default_equals_an_explicit_false(self, angles):
        theta, phi = angles
        _, implicit = get_hull(theta, phi)
        _, explicit = get_hull(theta, phi, compute_edges=False)
        assert implicit is None
        assert explicit is None

    def test_the_hull_is_identical_whether_or_not_the_edges_are_built(self, angles):
        theta, phi = angles
        hull_off, _ = get_hull(theta, phi)
        hull_on, _ = get_hull(theta, phi, compute_edges=True)
        assert np.array_equal(hull_off, hull_on)

    def test_the_enabled_path_still_matches_the_matlab_golden(self, ref, angles):
        """The value the flag must not have moved: MATLAB's 144 rows."""
        theta, phi = angles
        _, edges = get_hull(theta, phi, compute_edges=True)
        assert np.array_equal(edges, np.asarray(ref['edges'], dtype=int) - 1)

    def test_the_pair_building_block_does_not_run_by_default(self, angles, hull_counter):
        theta, phi = angles
        _, edges = get_hull(theta, phi)
        assert edges is None
        assert hull_counter.simplices.iterations == 0

    def test_the_pair_building_block_runs_exactly_once_when_asked(self, angles, hull_counter):
        """The counter is a real stand-in, so this also proves the patch bites."""
        theta, phi = angles
        _, edges = get_hull(theta, phi, compute_edges=True)
        assert edges is not None
        assert hull_counter.simplices.iterations == 1


class TestTheEdgeList:
    """The edge block of `get_hull.m`."""

    def test_it_matches_matlab_row_for_row(self, ref, computed):
        _, edges = computed
        want = np.asarray(ref['edges'], dtype=int) - 1
        assert edges.shape == want.shape
        assert np.array_equal(edges, want)

    def test_every_edge_appears_in_both_directions(self, ref, computed):
        """Every edge in both directions: 144 rows, 72 distinct edges."""
        _, edges = computed
        assert edges.shape[0] == ref['n_edges'] == 144
        undirected = {tuple(sorted(row)) for row in edges}
        assert len(undirected) == 72
        assert edges.shape[0] == 2 * len(undirected)
        forward = {(int(a), int(b)) for a, b in edges}
        assert forward == {(b, a) for a, b in forward}

    def test_there_are_no_self_edges(self, computed):
        _, edges = computed
        assert not np.any(edges[:, 0] == edges[:, 1])

    def test_the_rows_are_sorted_lexicographically(self, computed):
        """`unique(...,'rows')` sorts, and downstream diffs rely on it."""
        _, edges = computed
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        assert np.array_equal(edges, edges[order])

    def test_a_closed_hull_has_three_n_minus_six_edges(self, ref, computed):
        """Independent of the golden: Euler's formula for a triangulated
        sphere. 26 vertices, 48 faces, 72 edges."""
        hull, edges = computed
        nverts = len(ref['theta'])
        assert hull.shape[0] == 2 * nverts - 4
        assert len({tuple(sorted(row)) for row in edges}) == 3 * nverts - 6


class TestTheTriangles:
    """`convhull(x,y,z)` vs `ConvexHull(points).simplices`."""

    def test_the_triangle_sets_are_identical_up_to_the_index_base(self, ref, computed):
        hull, _ = computed
        want = np.asarray(ref['hull'], dtype=int) - 1
        assert hull.shape == want.shape
        assert {tuple(sorted(row)) for row in hull} == {tuple(sorted(row)) for row in want}

    def test_the_indices_are_zero_based_on_purpose(self, ref, computed):
        """A deliberate divergence: callers index Python arrays with these."""
        hull, edges = computed
        nverts = len(ref['theta'])
        assert hull.min() == 0
        assert hull.max() == nverts - 1
        assert edges.min() == 0
        assert edges.max() == nverts - 1
        assert np.asarray(ref['hull'], dtype=int).min() == 1

    def test_every_vertex_is_on_the_hull(self, ref, computed):
        """The inputs are points on a sphere, so all 26 must be corners --
        which is what makes the counts above deterministic."""
        hull, _ = computed
        assert set(hull.ravel().tolist()) == set(range(len(ref['theta'])))
