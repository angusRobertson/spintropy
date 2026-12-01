"""
Voronoi tessellation of the unit sphere around the specified po-
ints, computed as the exact geometric dual of the Delaunay tri-
angulation returned by the convex hull. Syntax:

     vertices, indices, polygons, sangles = voronoisphere(xyz, compute_sangles=True)

Parameters:

    xyz             - (3, n) array, coordinates of n distinct vectors
                      in R^3; these will be normalised

    compute_sangles - keyword, whether to compute the solid angles,
                      True by default

Outputs:

    vertices - (3, m) array, coordinates of the vertices of the
               Voronoi tessellation

    indices  - list of length n, j-th element contains the in-
               dices of the Voronoi cell vertices that correspond
               to xyz[:, j]. Vertices are oriented counterclockwise
               when looking from outside.

    polygons - list of length n, j-th element contains the coor-
               dinates of the vertices of the j-th Voronoi cell,
               in the same counterclockwise order

    sangles  - (n,) array, solid angles of each Voronoi cell, None
               when compute_sangles is False

Note: every Voronoi vertex is the circumcentre of a Delaunay tri-
      angle, placed on the side of the triangle plane that the
      convex hull property guarantees to be empty; every Voronoi
      cell is geodesically convex and therefore star-shaped around
      its generator point, which makes the angular sort used here
      an exact construction rather than a heuristic.

Translated from voronoisphere.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=voronoisphere.m

"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, KDTree

from spintropy import vcell_solidangle


def voronoisphere(
    xyz: np.ndarray,
    *,
    compute_sangles: bool = True,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray | None]:
    """Voronoi tessellation of the unit sphere, computed as the exact
    geometric dual of the Delaunay triangulation returned by the
    convex hull.

    Parameters
    ----------
    xyz : numpy.ndarray
        (3, n) array of coordinates of n distinct vectors in R^3.
        These will be normalised to unit length.

    compute_sangles : bool
        Whether to compute the solid angles.

    Returns
    -------
    vertices : numpy.ndarray
        (3, m) array of Voronoi vertex coordinates.

    indices : list of numpy.ndarray
        Each element contains the indices of the Voronoi cell
        vertices for one generator point, counterclockwise when
        looking from outside.

    polygons : list of numpy.ndarray
        Each element contains the (3, p) coordinates of the
        vertices of one Voronoi cell, in the same order.

    sangles : numpy.ndarray or None
        (n,) array of solid angles of each Voronoi cell, None when
        compute_sangles is False.
    """

    # Check consistency
    _grumble(xyz, compute_sangles)

    # Normalise the points
    xyz = xyz / np.sqrt(np.sum(xyz**2, axis=0))
    npts = xyz.shape[1]

    # Delaunay triangles of a spherical point set are convex hull facets
    triangles = ConvexHull(xyz.T).simplices
    ntrian = triangles.shape[0]

    # Refuse point sets whose hull is not a closed surface
    edges = np.sort(np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    _, edge_ids = np.unique(edges, axis=0, return_inverse=True)
    if not np.all(np.bincount(np.ravel(edge_ids)) == 2):
        raise ValueError('the point set does not triangulate into a closed surface.')

    # Voronoi vertices are triangle circumcentres on the empty side
    normals = np.cross(
        xyz[:, triangles[:, 1]] - xyz[:, triangles[:, 0]],
        xyz[:, triangles[:, 2]] - xyz[:, triangles[:, 0]],
        axis=0,
    )
    vertices = normals / np.sqrt(np.sum(normals**2, axis=0))
    reference = xyz[:, triangles[:, 0]] - np.mean(xyz, axis=1, keepdims=True)
    empty_side = np.sign(np.sum(vertices * reference, axis=0))
    vertices = vertices * empty_side

    # List the triangles incident at each point
    incidence: list[list[int]] = [[] for _ in range(npts)]
    for corner in range(3):
        for k in range(ntrian):
            incidence[triangles[k, corner]].append(k)

    # Build each cell by angular sorting around its generator
    indices: list[np.ndarray] = []
    polygons: list[np.ndarray] = []
    for n in range(npts):
        # Right-handed tangent frame at the generator
        pivot = np.zeros(3)
        pivot[np.argmin(np.abs(xyz[:, n]))] = 1.0
        tang_a = np.cross(xyz[:, n], pivot)
        tang_a = tang_a / np.linalg.norm(tang_a)
        tang_b = np.cross(xyz[:, n], tang_a)

        # Sort the cell vertices counterclockwise from outside
        cell_ids = np.asarray(incidence[n], dtype=int)
        cell_verts = vertices[:, cell_ids]
        ccw_order = np.argsort(np.arctan2(tang_b @ cell_verts, tang_a @ cell_verts), kind='stable')
        indices.append(cell_ids[ccw_order])
        polygons.append(vertices[:, indices[n]])

    # Return solid angles if needed
    sangles = vcell_solidangle(vertices, indices, xyz) if compute_sangles else None

    return vertices, indices, polygons, sangles


def _grumble(xyz: np.ndarray, compute_sangles: bool) -> None:
    """Consistency enforcement for voronoisphere."""
    if not isinstance(compute_sangles, bool):
        raise ValueError('compute_sangles must be True or False.')
    if not isinstance(xyz, np.ndarray) or not np.isreal(xyz).all() or xyz.shape[0] != 3:
        raise ValueError('xyz must be a [3 x N] array of real numbers.')
    if np.any(~np.isfinite(xyz)):
        raise ValueError('xyz must not contain NaN or Inf elements.')
    if xyz.shape[1] < 4:
        raise ValueError('a minimum of four points is needed.')
    if np.any(np.sum(xyz**2, axis=0) == 0):
        raise ValueError('xyz must not contain zero-length vectors.')
    xyz = xyz / np.sqrt(np.sum(xyz**2, axis=0))
    if KDTree(xyz.T).query_pairs(1e-9, output_type='ndarray').size > 0:
        raise ValueError('coincident points detected on the unit sphere.')
    if np.min(np.linalg.svd(xyz, compute_uv=False)) < 1e-12 * xyz.shape[1]:
        raise ValueError('the points must not all lie on a single great circle.')
