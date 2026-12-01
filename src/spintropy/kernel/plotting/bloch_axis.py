"""
Reconstructs the instantaneous Bloch equation rotation
axis of from a 3D magnetisation trajectory. Syntax:

    ax, ay, az = bloch_axis(x, y, z)

Parameters:

    x, y, z    - row vectors of equal length con-
                 taining the trajectory

Output:

    ax, ay, az - row vectors of equal length con-
                 taining the instantaneous axis

Translated from bloch_axis.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=bloch_axis.m

"""

from __future__ import annotations

import numpy as np

from spintropy import fdvec


def bloch_axis(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Instantaneous Bloch equation rotation axis of a 3D magnetisation trajectory.

    Parameters
    ----------
    x, y, z : numpy.ndarray
        Vectors of equal length and shape holding the Cartesian components
        of the magnetisation trajectory, sampled on a uniform grid.

    Returns
    -------
    ax, ay, az : numpy.ndarray
        Vectors of the same length and shape as the inputs, holding the
        Cartesian components of the instantaneous rotation axis.
    """

    # Check consistency
    _grumble(x, y, z)

    # Get first and second derivatives
    dx_dt = fdvec(x, 5, 1)
    d2x_dt2 = fdvec(x, 5, 2)
    dy_dt = fdvec(y, 5, 1)
    d2y_dt2 = fdvec(y, 5, 2)
    dz_dt = fdvec(z, 5, 1)
    d2z_dt2 = fdvec(z, 5, 2)

    # Get instantaneous rotation axis
    ax = dy_dt * d2z_dt2 - dz_dt * d2y_dt2
    ay = dz_dt * d2x_dt2 - dx_dt * d2z_dt2
    az = dx_dt * d2y_dt2 - dy_dt * d2x_dt2

    return ax, ay, az


def _grumble(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> None:
    """Consistency enforcement for bloch_axis inputs."""

    # The x trajectory must be a finite real numeric array of at most two dimensions
    if not _is_finite_real_matrix(x):
        raise ValueError('x must be a finite real matrix.')

    # The y trajectory must satisfy the same conditions
    if not _is_finite_real_matrix(y):
        raise ValueError('y must be a finite real matrix.')

    # The z trajectory must satisfy the same conditions
    if not _is_finite_real_matrix(z):
        raise ValueError('z must be a finite real matrix.')

    # Compare the shapes as wholes, not the element counts
    if (np.shape(x) != np.shape(y)) or (np.shape(x) != np.shape(z)):
        raise ValueError('x, y, and z must have the same dimensions.')


def _is_finite_real_matrix(value: object) -> bool:
    """True for a finite real numeric array of at most two dimensions.

    An empty array passes, since it holds no element that is not finite.
    """

    # A trajectory is an array, never a list or a scalar
    # DIV: dfd85d18c9c79d65199548
    if not isinstance(value, np.ndarray):
        return False

    # The dtype must be real and numeric, whatever the values
    if not _is_real_numeric(value):
        return False

    # Reject three dimensions and above
    if value.ndim > 2:
        return False

    # Reject Inf and NaN wherever they occur
    return bool(np.all(np.isfinite(value)))


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    The test reads the dtype, so a complex array whose imaginary parts are
    all zero is not real, and a boolean array is not numeric.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
