"""
Generates a balanced polar grid in which the density of
points does not increase towards the centre. Syntax:

    phi, r, L = grid_polar(ncircles, rmax, compute_laplacian)

Parameters:

    ncircles - number of radial circles
               in the grid, an integer

    rmax     - maximum radius that the
               grid must reach

    compute_laplacian - when True (the default), the
               Laplacian is triangulated and assembled;
               when False the third output is None and
               the whole block is skipped.

Outputs:

    phi      - a column vector of polar
               phi angles, radians

    r        - a column vector of radii

    L        - sparse Laplacian operator
               acting on functions defined
               as vector of values in the
               same order as the grid, or
               None when compute_laplacian
               is False

Translated from grid_polar.m

MATLAB implementation author(s):

    c.brett@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=grid_polar.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.spatial import Delaunay


def grid_polar(
    ncircles: int | float | np.integer | np.floating | np.ndarray,
    rmax: int | float | np.integer | np.floating | np.ndarray,
    compute_laplacian: bool = True,
) -> tuple[np.ndarray, np.ndarray, sps.csc_matrix | None]:
    """Balanced polar grid and the discrete Laplacian defined on it.

    Parameters
    ----------
    ncircles : int
        Number of radial circles in the grid, an integer greater than
        one. A size-one array is accepted.

    rmax : float
        Maximum radius that the grid must reach, a positive real number.

    compute_laplacian : bool, optional
        Triangulate the grid and assemble the Laplacian. Default True,
        because every call site in the tree wants it. Declining it skips
        a dense npoints x npoints allocation and an O(N^3) spectral norm.

    Returns
    -------
    phi : numpy.ndarray
        Polar phi angles of the grid points in radians, shape (npoints,)
        where npoints is 3*(ncircles-1)**2 + 2*(ncircles-1) + 1.

    r : numpy.ndarray
        Radii of the grid points, shape (npoints,).

    L : scipy.sparse.csc_matrix or None
        Sparse Laplacian operator acting on functions defined as a vector
        of values in the same order as the grid, shape (npoints, npoints).
        None when compute_laplacian is False.
    """

    # Check consistency, then take the circle count and the radius as plain
    # scalars so that a size-one array never reaches the array builders
    _grumble(ncircles, rmax)
    ncircles = int(np.asarray(ncircles).item())
    rmax = float(np.asarray(rmax).item())

    # Get the radius grid
    radii = np.linspace(0.0, rmax, ncircles)

    # Preallocate output arrays
    npoints = 3 * (ncircles - 1) ** 2 + 2 * (ncircles - 1) + 1
    phi = np.zeros(npoints)
    r = np.zeros(npoints)

    # Build grid circles
    for n in range(1, radii.size):
        # Generate the circle
        phi_current = np.linspace(0.0, 2.0 * np.pi, 6 * n)[:-1]
        r_current = (radii[n] * np.ones(6 * n))[:-1]

        # Update the output array
        phi[(3 * (n - 1) ** 2 + 2 * (n - 1) + 1) : (3 * n**2 + 2 * n + 1)] = phi_current
        r[(3 * (n - 1) ** 2 + 2 * (n - 1) + 1) : (3 * n**2 + 2 * n + 1)] = r_current

    # Build the Laplacian
    # DIV: 7bb51d1354ac71ae8dd439
    L = None
    if compute_laplacian:
        # Make the grid cartesian
        x = r * np.cos(phi)
        y = r * np.sin(phi)

        # Run the triangulation
        # DIV: e3daf57b28eff8c43a208c
        tri = Delaunay(np.column_stack([x, y])).simplices

        # Populate the Laplacian
        # DIV: 9e53a4550ea022da8d4441
        L = np.zeros((r.size, r.size))
        for n in range(tri.shape[0]):
            vtx_a = tri[n, 0]
            vtx_b = tri[n, 1]
            vtx_c = tri[n, 2]
            L[vtx_a, vtx_b] = 1.0 / np.linalg.norm([x[vtx_a] - x[vtx_b], y[vtx_a] - y[vtx_b]]) ** 2
            L[vtx_a, vtx_c] = 1.0 / np.linalg.norm([x[vtx_a] - x[vtx_c], y[vtx_a] - y[vtx_c]]) ** 2
            L[vtx_b, vtx_c] = 1.0 / np.linalg.norm([x[vtx_b] - x[vtx_c], y[vtx_b] - y[vtx_c]]) ** 2

        # Do the miscellaneous cosmetics
        L = L + L.T
        L = L - np.diag(np.sum(L, axis=0))
        L = -L / np.linalg.norm(L, 2)
        L = sps.csc_matrix(L)

    return phi, r, L


def _grumble(
    ncircles: int | float | np.integer | np.floating | np.ndarray,
    rmax: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for grid_polar inputs.

    Parameters
    ----------
    ncircles : int
        Must be a real integer greater than one.

    rmax : float
        Must be a positive real number.
    """

    # ncircles must be a real numeric scalar, a size-one array included
    if not isinstance(ncircles, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('ncircles must be a positive real integer greater than one.')
    ncircles_array = np.asarray(ncircles)
    if not _is_real_numeric(ncircles_array) or ncircles_array.size != 1:
        raise ValueError('ncircles must be a positive real integer greater than one.')

    # ncircles must be a whole number of at least two circles, and a
    # non-finite circle count fails
    ncircles_value = ncircles_array.ravel()[0]
    if not np.isfinite(ncircles_value) or ncircles_value != int(ncircles_value) or ncircles_value < 2:
        raise ValueError('ncircles must be a positive real integer greater than one.')

    # rmax must be a real numeric scalar, a size-one array included
    if not isinstance(rmax, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('rmax must be a positive real number.')
    rmax_array = np.asarray(rmax)
    if not _is_real_numeric(rmax_array) or rmax_array.size != 1:
        raise ValueError('rmax must be a positive real number.')

    # rmax must be positive
    # DIV: bcb396d04b2cb13de56e1d
    if rmax_array.ravel()[0] <= 0:
        raise ValueError('rmax must be a positive real number.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even when every imaginary part is zero, and a
    boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
