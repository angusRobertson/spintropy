"""
Generates a convex hull of a two-angle grid for 2D
surface plotting. Syntax:

      hull, edges = get_hull(theta_angles, phi_angles, compute_edges)

Parameters:

  theta_angles - a column vector of theta angles,
                 polar coordinates, ISO convention,
                 radians

  phi_angles   - a column vector of phi angles,
                 polar coordinates, ISO convention,
                 radians

  compute_edges - when True, the directed edge list is
                 built and returned; when False (the
                 default) the second output is None and
                 the pair-building block is skipped.

Outputs:

  hull         - a matrix of point indices of
                 dimension Nx3, where N is the
                 number of triangular facets

  edges        - a matrix of point indices of
                 dimension Nx2, where N is the
                 number of grid edges, or None when
                 compute_edges is False

Translated from get_hull.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=get_hull.m

"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull


def get_hull(
    theta_angles: np.ndarray, phi_angles: np.ndarray, compute_edges: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    """Convex hull of a two-angle grid for 2D surface plotting.

    Parameters
    ----------
    theta_angles : numpy.ndarray
        Column vector of theta angles (polar, ISO, radians).

    phi_angles : numpy.ndarray
        Column vector of phi angles (polar, ISO, radians).

    compute_edges : bool, optional
        Build the directed edge list as well as the hull. It costs about
        two and a half times the hull itself -- roughly 70% of the whole
        call -- and one call site in four wants it, so it is off by
        default.

    Returns
    -------
    hull : numpy.ndarray
        Matrix of point indices, shape (N, 3), where N is the
        number of triangular facets.

    edges : numpy.ndarray or None
        Matrix of point indices, shape (M, 2), where M is the
        number of grid edges. None when compute_edges is False.
    """

    # Check consistency
    _grumble(theta_angles, phi_angles)

    # Ensure 1D arrays
    theta_angles = np.asarray(theta_angles, dtype=float).ravel()
    phi_angles = np.asarray(phi_angles, dtype=float).ravel()

    # Get Cartesian coordinates
    x = np.sin(theta_angles) * np.cos(phi_angles)
    y = np.sin(theta_angles) * np.sin(phi_angles)
    z = np.cos(theta_angles)

    # Get the convex hull
    points = np.column_stack([x, y, z])
    ch = ConvexHull(points)
    hull = ch.simplices

    # Get the edges, in both directions
    # DIV: a7c41f9e05b3d268ce4b17
    edges = None
    if compute_edges:
        pairs = set()
        for triangle in hull:
            for corner in range(3):
                pairs.add((int(triangle[corner]), int(triangle[(corner + 1) % 3])))
        pairs |= {(right, left) for left, right in pairs}

        # Remove self-edges and sort the rows lexicographically
        edges = np.array(sorted(pair for pair in pairs if pair[0] != pair[1]), dtype=int)

    return hull, edges


def _grumble(theta_angles: np.ndarray, phi_angles: np.ndarray) -> None:
    """Consistency enforcement for get_hull inputs."""
    theta_angles = np.asarray(theta_angles)
    phi_angles = np.asarray(phi_angles)
    if (
        not np.isrealobj(theta_angles)
        or not np.all(np.isfinite(theta_angles))
        or theta_angles.ndim > 1
        and theta_angles.shape[1] != 1
    ):
        raise ValueError('theta_angles must be a column vector of real numbers.')
    if (
        not np.isrealobj(phi_angles)
        or not np.all(np.isfinite(phi_angles))
        or phi_angles.ndim > 1
        and phi_angles.shape[1] != 1
    ):
        raise ValueError('phi_angles must be a column vector of real numbers.')
    if theta_angles.size != phi_angles.size:
        raise ValueError('the number of elements in theta_angles and phi_angles must be the same.')
