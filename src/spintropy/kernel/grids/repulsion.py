"""
Generates repulsion grids on a unit hypersphere. See the paper by
Bak and Nielsen (http://dx.doi.org/10.1006/jmre.1996.1087) to get
further information on the algorithm involved. Syntax:

   alphas, betas, gammas, weights = repulsion(npoints, ndims, niter)

Parameters:

    npoints - number of points in the resulting spherical grid

      ndims - hypersphere dimension: 2 returns a single-angle
              (beta) grid, 3 returns a two-angle grid (alpha,
              beta), 4 returns a three-angle (alpha, beta, gam-
              ma) spherical grid

      niter - number of repulsion iterations (simple clipped
              gradient descent at the moment)

Outputs:

     alphas - alpha Euler angles of the grid, in radians,
              zeros for two-angle grids

      betas - beta Euler angles of the grid, in radians

     gammas - gamma Euler angles of the grid, in radians,
              zeros for single-angle grids

    weights - point weights of the grid

Note: uniform weights are assigned at the moment, use the supp-
      lied shrewd function to generate optimal weights.

Translated from repulsion.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    fmentink@magnet.fsu.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=repulsion.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, kfigure, kgrid, num2str, qter2euler


@add_citation('Bak1997', 'REPULSION powder averaging')
def repulsion(
    npoints: int,
    ndims: int,
    niter: int,
    plot: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generates repulsion grids on a unit hypersphere.

    Parameters
    ----------
    npoints : int
        Number of points in the resulting spherical grid.

    ndims : int
        Hypersphere dimension: 2, 3, or 4.

    niter : int
        Number of repulsion iterations.

    plot : bool, optional
        If True and ndims==3, plot the grid. Default False.

    Returns
    -------
    alphas : numpy.ndarray
        (npoints,) array of alpha Euler angles (radians).

    betas : numpy.ndarray
        (npoints,) array of beta Euler angles (radians).

    gammas : numpy.ndarray
        (npoints,) array of gamma Euler angles (radians).

    weights : numpy.ndarray
        (npoints,) array of point weights (uniform).
    """

    # Check consistency
    _grumble(npoints, ndims, niter)

    # Generate guess points
    R = np.random.rand(ndims, npoints) - 0.5

    # Start the repulsion loop
    for m in range(niter):
        # Compute distance vector array of shape (ndims, npoints, npoints), where
        # dist_vecs[d, i, j] = R[d, j] - R[d, i] points from i to j
        Rd = R[:, :, np.newaxis]
        dist_vecs = Rd.transpose(0, 2, 1) - Rd

        # Normalise distance vectors
        dist_norms = np.sqrt(np.sum(dist_vecs**2, axis=0, keepdims=True))
        # Avoid division by zero for self-interactions
        dist_norms[dist_norms == 0] = 1.0
        dist_vecs = dist_vecs / dist_norms

        # Eliminate self-interactions
        dist_vecs[~np.isfinite(dist_vecs)] = 0.0

        # Get scalar products: (1, npoints, npoints)
        scalar_prods = (R.T @ R).reshape(1, npoints, npoints)

        # Get tangent forces, of shape (ndims, npoints)
        F = np.sum(dist_vecs * scalar_prods, axis=2)

        # Move under tangent forces
        R_new = R - ndims * F / npoints

        # Reproject onto unit sphere
        R_new = R_new / np.sqrt(np.sum(R_new**2, axis=0, keepdims=True))

        # Report the difference
        max_diff = np.max(np.sqrt(np.sum((R - R_new) ** 2, axis=1)))
        print(f'Iteration {m + 1}, maximum point displacement: {num2str(max_diff)}')

        # Close the loop
        R = R_new

    # Get points
    if ndims == 2:
        # In 2D case return polar angles
        phi = np.arctan2(R[1, :], R[0, :])
        betas = phi
        alphas = np.zeros_like(betas)
        gammas = np.zeros_like(betas)

    elif ndims == 3:
        # In 3D case return spherical angles
        phi = np.arctan2(R[1, :], R[0, :])
        theta = np.arctan2(R[2, :], np.sqrt(R[0, :] ** 2 + R[1, :] ** 2))
        betas = theta + np.pi / 2.0
        gammas = phi
        alphas = np.zeros_like(gammas)

        # Display the grid
        if plot:
            fig = kfigure()
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(np.cos(gammas) * np.sin(betas), np.sin(gammas) * np.sin(betas), np.cos(betas), c='r', s=3)

            # Axes of equal length, ending on the data with no margin
            ax.set_box_aspect([1, 1, 1])
            ax.set_xlim(*ax.xy_dataLim.intervalx, view_margin=0)
            ax.set_ylim(*ax.xy_dataLim.intervaly, view_margin=0)
            ax.set_zlim(*ax.zz_dataLim.intervalx, view_margin=0)
            kgrid(ax)

            # The default three-dimensional view, seen orthographically
            ax.view_init(elev=30, azim=-127.5)
            ax.set_proj_type('ortho')

    elif ndims == 4:
        # In 4D case return Euler angles
        qter = {'u': R[0, :], 'i': R[1, :], 'j': R[2, :], 'k': R[3, :]}
        alphas, betas, gammas = qter2euler(qter)

    # Get weights
    weights = np.ones(npoints) / npoints

    return alphas, betas, gammas, weights


def _grumble(npoints: int, ndims: int, niter: int) -> None:
    """Consistency enforcement for repulsion."""
    if not isinstance(npoints, (int, np.integer)) or npoints < 1:
        raise ValueError('npoints must be a positive integer.')
    if not isinstance(niter, (int, np.integer)) or niter < 1:
        raise ValueError('niter must be a positive integer.')
    if not isinstance(ndims, (int, np.integer)) or ndims not in (2, 3, 4):
        raise ValueError('ndims must be 2, 3 or 4.')
