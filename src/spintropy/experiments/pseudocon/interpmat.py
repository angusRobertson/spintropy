"""
Returns a matrix that acts on a stretched pseudocontact shift density cube
and projects out the values of the PCS at the Cartesian coordinates given.
Tricubic interpolation is used. Syntax:

    P = interpmat(cube_dims, ranges, xyz)

Parameters:

    cube_dims - pseudocontact shift cube grid sizes, a vector of
                three integers ordered as [X Y Z]

    ranges    - cartesian axis extents for the pseudocontact shift
                cube as [xmin xmax ymin ymax zmin zmax] in Angstroms.

    xyz       - nuclear coordinates as [x y z] with multiple rows) at
                which PCS is to be evaluated, in Angstroms.

Output:

    P         - matrix projecting out PCS values at the specified
                nuclear positions from the stretched PCS cube.

Note: this function is a part of the PCS inverse problem solver module; it
      should not normally be called directly by the user.

Translated from interpmat.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=interpmat.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import fdweights, parfor


def _stencil(frac_coord: int | float | np.integer | np.floating, dim: int | np.integer) -> np.ndarray:
    """Four-point interpolation stencil around a fractional grid coordinate."""

    # Index of the grid node at or below the point
    node = int(np.ceil(frac_coord))

    # One node below the point and two above it, clamped to the cube
    return np.array(
        [
            min(max(0, node - 2), dim - 4),
            min(max(1, node - 1), dim - 3),
            min(max(2, node - 0), dim - 2),
            min(max(3, node + 1), dim - 1),
        ]
    )


def _interpmat_algorithm(n, xyz, cube_dims, x_grid, y_grid, z_grid, xmin, ymin, zmin, x_gi, y_gi, z_gi):
    """One nuclear position."""

    # Move into fractional coordinates
    x = (xyz[n, 0] - xmin) / x_gi
    y = (xyz[n, 1] - ymin) / y_gi
    z = (xyz[n, 2] - zmin) / z_gi

    # Decide stencil points
    x_stencil = _stencil(x, cube_dims[0])
    y_stencil = _stencil(y, cube_dims[1])
    z_stencil = _stencil(z, cube_dims[2])

    # Extract subgrid values
    x_subgrid = x_grid[x_stencil]
    y_subgrid = y_grid[y_stencil]
    z_subgrid = z_grid[z_stencil]

    # Compute interpolation vectors
    x_intvec = fdweights(xyz[n, 0], x_subgrid, 0).ravel()
    y_intvec = fdweights(xyz[n, 1], y_subgrid, 0).ravel()
    z_intvec = fdweights(xyz[n, 2], z_subgrid, 0).ravel()

    # Take the Kronecker product of the three interpolation vectors
    kron_vals = (z_intvec[:, None, None] * (y_intvec[None, :, None] * x_intvec[None, None, :])).ravel()

    # Column each product lands on in the stretched cube, x varying fastest
    kron_cols = (
        z_stencil[:, None, None] * cube_dims[0] * cube_dims[1]
        + y_stencil[None, :, None] * cube_dims[0]
        + x_stencil[None, None, :]
    ).ravel()

    # Store non-zeroes
    stored_idx = np.nonzero(kron_vals)[0]
    cols = kron_cols[stored_idx]
    vals = kron_vals[stored_idx]
    rows = n * np.ones(len(cols), dtype=int)
    return rows, cols, vals


def interpmat(cube_dims: np.ndarray | list, ranges: np.ndarray, xyz: np.ndarray) -> sps.csr_matrix:
    """Builds the interpolation matrix for PCS cube sampling.

    Parameters
    ----------
    cube_dims : array_like
        Three-element array of grid sizes [nx, ny, nz].
    ranges : np.ndarray
        Six-element array [xmin, xmax, ymin, ymax, zmin, zmax].
    xyz : np.ndarray
        Nuclear coordinates as Nx3 array, in Angstroms.

    Returns
    -------
    P : sps.csr_matrix
        Sparse interpolation matrix.
    """

    # Check consistency
    _grumble(cube_dims, ranges, xyz)

    cube_dims = np.asarray(cube_dims, dtype=int)

    # Extract the bounds
    xmin, xmax = ranges[0], ranges[1]
    ymin, ymax = ranges[2], ranges[3]
    zmin, zmax = ranges[4], ranges[5]

    # Compute grids
    x_grid = np.linspace(xmin, xmax, cube_dims[0])
    y_grid = np.linspace(ymin, ymax, cube_dims[1])
    z_grid = np.linspace(zmin, zmax, cube_dims[2])

    # Compute grid intervals
    x_gi = (xmax - xmin) / (cube_dims[0] - 1)
    y_gi = (ymax - ymin) / (cube_dims[1] - 1)
    z_gi = (zmax - zmin) / (cube_dims[2] - 1)

    # Count the nuclear positions
    n_atoms = xyz.shape[0]

    # Loop over points
    results = parfor(
        _interpmat_algorithm,
        range(n_atoms),
        (xyz, cube_dims, x_grid, y_grid, z_grid, xmin, ymin, zmin, x_gi, y_gi, z_gi),
    )

    # Merge cells
    rows = np.concatenate([result[0] for result in results])
    cols = np.concatenate([result[1] for result in results])
    vals = np.concatenate([result[2] for result in results])

    # Form the matrix
    P = sps.csr_matrix((vals, (rows, cols)), shape=(n_atoms, int(np.prod(cube_dims))))

    return P


def _grumble(cube_dims: np.ndarray | list, ranges: np.ndarray, xyz: np.ndarray) -> None:
    """Consistency enforcement for interpmat."""
    cube_dims = np.asarray(cube_dims)
    if (not np.isrealobj(cube_dims)) or (cube_dims.size != 3) or np.any(cube_dims % 1 != 0):
        raise ValueError('cube_dims must contain three positive integer elements.')
    if np.any(cube_dims < 4):
        raise ValueError('too few points in the cube.')
    if (not np.isrealobj(xyz)) or (xyz.ndim != 2) or (xyz.shape[1] != 3):
        raise ValueError('xyz must be an Nx3 array of atomic coordinates.')
    ranges = np.asarray(ranges).ravel()
    if (not np.isrealobj(ranges)) or (ranges.size != 6):
        raise ValueError('ranges must be a real vector with six elements.')
    if (ranges[0] >= ranges[1]) or (ranges[2] >= ranges[3]) or (ranges[4] >= ranges[5]):
        raise ValueError('ranges array should have xmin<xmax, ymin<ymax and zmin<zmax.')
    if (
        np.any(xyz[:, 0] < ranges[0])
        or np.any(xyz[:, 0] > ranges[1])
        or np.any(xyz[:, 1] < ranges[2])
        or np.any(xyz[:, 1] > ranges[3])
        or np.any(xyz[:, 2] < ranges[4])
        or np.any(xyz[:, 2] > ranges[5])
    ):
        raise ValueError('extrapolation is not supported.')
