"""
Probability density estimation for a three-dimensional Cartesian
point cloud on a user-specified regular grid. Syntax:

    density = xyz2pd(coords, x_range, y_range, z_range,
                     x_npts, y_npts, z_npts)

Parameters:

    coords  - an N-by-3 array of Cartesian coordinates

    x_range - a two-element vector [xmin xmax] specifying the
              Cartesian grid extent along the x axis

    y_range - a two-element vector [ymin ymax] specifying the
              Cartesian grid extent along the y axis

    z_range - a two-element vector [zmin zmax] specifying the
              Cartesian grid extent along the z axis

    x_npts  - the number of grid points along the x axis

    y_npts  - the number of grid points along the y axis

    z_npts  - the number of grid points along the z axis

Outputs:

    density - a three-dimensional array containing the num-
              ber of points falling into each grid cell

Translated from xyz2pd.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=xyz2pd.m

"""

from __future__ import annotations

import numpy as np

from spintropy import mlinspace


def xyz2pd(
    coords: np.ndarray | list,
    x_range: np.ndarray | list,
    y_range: np.ndarray | list,
    z_range: np.ndarray | list,
    x_npts: int | float | np.integer | np.floating | np.ndarray,
    y_npts: int | float | np.integer | np.floating | np.ndarray,
    z_npts: int | float | np.integer | np.floating | np.ndarray,
) -> np.ndarray:
    """Probability density of a Cartesian point cloud on a regular grid.

    Parameters
    ----------
    coords : numpy.ndarray
        Real finite array of shape (N, 3) holding Cartesian coordinates.
    x_range, y_range, z_range : numpy.ndarray
        Two-element real finite vectors giving the grid extent along each
        axis, first element strictly below the second.
    x_npts, y_npts, z_npts : int
        Number of grid cells along each axis, each at least two. A size-one
        array is accepted too.

    Returns
    -------
    numpy.ndarray
        Array of shape (x_npts, y_npts, z_npts) holding the number of points
        falling into each grid cell, in double precision.
    """

    # Check consistency
    _grumble(coords, x_range, y_range, z_range, x_npts, y_npts, z_npts)

    # Take the arguments in the shapes the rest of the function expects, so
    # that a size-one array never reaches an axis length
    coords = np.asarray(coords)
    x_range = np.asarray(x_range, dtype=float).ravel(order='F')
    y_range = np.asarray(y_range, dtype=float).ravel(order='F')
    z_range = np.asarray(z_range, dtype=float).ravel(order='F')
    x_npts = int(np.asarray(x_npts).ravel(order='F')[0])
    y_npts = int(np.asarray(y_npts).ravel(order='F')[0])
    z_npts = int(np.asarray(z_npts).ravel(order='F')[0])

    # Compute grid cell edges
    # DIV: a505da03fe1ae3f6c726f3
    x_edges = mlinspace(x_range[0], x_range[1], x_npts + 1)
    y_edges = mlinspace(y_range[0], y_range[1], y_npts + 1)
    z_edges = mlinspace(z_range[0], z_range[1], z_npts + 1)

    # Assign each point to its grid cell
    # DIV: 364c7e95f8eb0be5c5315a
    cell_idx_x = _discretize(coords[:, 0], x_edges)
    cell_idx_y = _discretize(coords[:, 1], y_edges)
    cell_idx_z = _discretize(coords[:, 2], z_edges)

    # Discard points outside the grid
    valid_mask = (~np.isnan(cell_idx_x)) & (~np.isnan(cell_idx_y)) & (~np.isnan(cell_idx_z))
    cell_idx_x = cell_idx_x[valid_mask]
    cell_idx_y = cell_idx_y[valid_mask]
    cell_idx_z = cell_idx_z[valid_mask]

    # Assign a one-based linear index to each cell, in column-major order
    # DIV: c80e3031f410f87744a962
    linear_index = (
        cell_idx_x.astype(np.intp)
        + (cell_idx_y.astype(np.intp) - 1) * x_npts
        + (cell_idx_z.astype(np.intp) - 1) * x_npts * y_npts
    )

    # Count the number of points falling into each cell
    # DIV: b34ea8378ac1d4a174c7d0
    density = np.bincount(linear_index - 1, minlength=x_npts * y_npts * z_npts).astype(float)

    # Reshape to create a three-dimensional density
    density = np.reshape(density, (x_npts, y_npts, z_npts), order='F')

    return density


def _discretize(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin numbers of a set of values, in MATLAB's discretize convention.

    Parameters
    ----------
    values : numpy.ndarray
        Values to be placed into bins.
    edges : numpy.ndarray
        Monotonically increasing bin edges, one more than the bin count.

    Returns
    -------
    numpy.ndarray
        Float array of one-based bin numbers, NaN wherever the value lies
        outside the outermost edges or is itself NaN.
    """

    # There is one fewer bin than there are edges
    n_bins = edges.size - 1

    # digitize gives 0 below the first edge and edges.size at or above the last
    bin_idx = np.digitize(values, edges).astype(float)

    # MATLAB closes the last bin on the right, so the top edge belongs to it
    bin_idx[values == edges[-1]] = float(n_bins)

    # Points outside the grid, and NaN, are left unassigned
    bin_idx[(bin_idx < 1.0) | (bin_idx > n_bins)] = np.nan

    return bin_idx


def _grumble(
    coords: np.ndarray | list,
    x_range: np.ndarray | list,
    y_range: np.ndarray | list,
    z_range: np.ndarray | list,
    x_npts: int | float | np.integer | np.floating | np.ndarray,
    y_npts: int | float | np.integer | np.floating | np.ndarray,
    z_npts: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for xyz2pd inputs.

    Parameters
    ----------
    coords : numpy.ndarray
        Must be a real finite numeric matrix with three columns.
    x_range, y_range, z_range : numpy.ndarray
        Must be two-element real finite ascending vectors.
    x_npts, y_npts, z_npts : int
        Must be real integers greater than one.
    """

    # A list is admitted as the array a caller wrote, and its dtype is tested below
    if not isinstance(coords, (np.ndarray, list)):
        raise ValueError('coords must be a real finite matrix with three columns.')

    # The dtype is tested before the values, because isfinite has no meaning
    # on a non-numeric dtype
    # DIV: af3a6e1191aefb7bf2ead6
    coords_array = np.asarray(coords)
    if (
        not _is_real_numeric(coords_array)
        or coords_array.ndim != 2
        or coords_array.shape[1] != 3
        or not bool(np.all(np.isfinite(coords_array)))
    ):
        raise ValueError('coords must be a real finite matrix with three columns.')

    # An empty cloud reaches this only with three columns intact, because the
    # column count is checked first
    if coords_array.size == 0:
        raise ValueError('coords must contain at least one point.')

    # Each axis extent must be a finite ascending pair
    _grumble_range('x_range', x_range)
    _grumble_range('y_range', y_range)
    _grumble_range('z_range', z_range)

    # Each axis must be divided into at least two cells
    _grumble_npts('x_npts', x_npts)
    _grumble_npts('y_npts', y_npts)
    _grumble_npts('z_npts', z_npts)


def _grumble_range(name: str, value: np.ndarray | list) -> None:
    """Consistency enforcement for one axis extent.

    Parameters
    ----------
    name : str
        Argument name, quoted verbatim in the error message.
    value : numpy.ndarray
        Must be a two-element real finite vector in ascending order.
    """

    # The message is Spinach's, character for character, and numbers the two elements from one
    message = f'{name} must be a two-element real vector with {name}(1)<{name}(2).'

    # A list is admitted as the array a caller wrote
    if not isinstance(value, (np.ndarray, list)):
        raise ValueError(message)

    # The extent must hold two finite numbers of a real numeric dtype
    array = np.asarray(value)
    if not _is_real_numeric(array) or array.size != 2 or not bool(np.all(np.isfinite(array))):
        raise ValueError(message)

    # The two elements are taken in column-major order
    pair = array.ravel(order='F')
    if pair[0] >= pair[1]:
        raise ValueError(message)


def _grumble_npts(name: str, value: int | float | np.integer | np.floating | np.ndarray) -> None:
    """Consistency enforcement for one axis cell count.

    Parameters
    ----------
    name : str
        Argument name, quoted verbatim in the error message.
    value : int
        Must be a real integer greater than one.
    """

    # The message is Spinach's, character for character
    message = f'{name} must be a real integer greater than 1.'

    # A size-one array counts as a scalar
    if not isinstance(value, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError(message)
    array = np.asarray(value)
    if not _is_real_numeric(array) or array.size != 1:
        raise ValueError(message)

    # The count must be a finite whole number, at least two
    # DIV: d119e6416d098f7a1a2e48
    number = float(array.ravel(order='F')[0])
    if not np.isfinite(number) or number != int(number) or number < 2:
        raise ValueError(message)


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    A complex dtype is refused even where every imaginary part is zero, and
    a logical array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
