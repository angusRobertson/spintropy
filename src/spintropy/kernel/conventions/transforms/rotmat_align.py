"""
Rotation matrix aligning one vector with another
vector. Syntax:

    rot_mat = rotmat_align(v_from, v_to)

Parameters:

    v_from   - three-element real vector to rotate

    v_to     - three-element real vector to align to

Outputs:

    rot_mat  - 3x3 rotation matrix that satisfies
               rot_mat @ (v_from/norm(v_from,2)) = v_to/norm(v_to,2)

Note: aligning one vector with another leaves one rotational degree of
      freedom around the aligned direction. If the resulting matrix is
      converted to ZYZ Euler angles, this freedom appears as a non-uni-
      que third Euler angle (the twist around the aligned axis). This
      implementation fixes that freedom by returning the minimum-
      angle alignment without any additional twist around the aligned
      direction. In the anti-parallel case the axis is non-unique, and
      the first null-space basis vector orthogonal to v_from is used.

Translated from rotmat_align.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rotmat_align.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla


def rotmat_align(v_from: list | tuple | np.ndarray, v_to: list | tuple | np.ndarray) -> np.ndarray:
    """Rotation matrix aligning one vector with another vector.

    Parameters
    ----------
    v_from : numpy.ndarray
        Three-element real finite vector to rotate. It is normalised inside
        the function and need not arrive as a unit vector.
    v_to : numpy.ndarray
        Three-element real finite vector to align to, normalised here too.

    Returns
    -------
    rot_mat : numpy.ndarray
        3x3 rotation matrix carrying the normalised v_from onto the
        normalised v_to by the shortest path, with no twist about the
        aligned direction.
    """

    # Check consistency
    _grumble(v_from, v_to)

    # Normalise the input vectors
    v_from = _as_flat_vector(v_from)
    v_from = v_from / np.linalg.norm(v_from)
    v_to = _as_flat_vector(v_to)
    v_to = v_to / np.linalg.norm(v_to)

    # Set the collinearity tolerance
    align_tol = 1e-12

    # Compute the alignment axis and the alignment angle cosine
    rot_axis = np.cross(v_from, v_to)
    axis_norm = float(np.linalg.norm(rot_axis))
    cos_ang = float(np.dot(v_from, v_to))

    # Handle parallel and anti-parallel vectors
    if axis_norm < align_tol:
        if cos_ang > 0:
            # Return identity when no rotation is needed
            return np.eye(3)
        else:
            # Choose an arbitrary axis orthogonal to the input vector
            # DIV: 99b7c4ddd4ade214e126ed
            null_basis = sla.null_space(np.reshape(v_from, (1, 3)), lapack_driver='gesvd')
            rot_axis = null_basis[:, 0]
            axis_norm = float(np.linalg.norm(rot_axis))

            # Set the anti-parallel rotation angle parameters
            sin_ang = 0.0
            cos_ang = -1.0
    else:
        # Use the axis norm as the sine of the rotation angle
        sin_ang = axis_norm

    # Normalise the rotation axis
    rot_axis = rot_axis / axis_norm

    # Build the cross-product matrix of the rotation axis
    # fmt: off
    skew_mat = np.array([[0.0,          -rot_axis[2],  rot_axis[1]],
                         [rot_axis[2],   0.0,         -rot_axis[0]],
                         [-rot_axis[1],  rot_axis[0],  0.0        ]])
    # fmt: on

    # Build the rotation matrix using Rodrigues formula
    rot_mat = np.eye(3) + sin_ang * skew_mat + (1 - cos_ang) * (skew_mat @ skew_mat)

    return rot_mat


def _grumble(v_from: list | tuple | np.ndarray, v_to: list | tuple | np.ndarray) -> None:
    """Consistency enforcement for rotmat_align inputs.

    Parameters
    ----------
    v_from : numpy.ndarray
        Must be a real finite numeric vector with three elements, and must
        not be a zero vector.
    v_to : numpy.ndarray
        Must be a real finite numeric vector with three elements, and must
        not be a zero vector.
    """

    # Test the shape of both vectors before the length of either, so that a
    # zero-length v_from is reported only once v_to has passed
    # KEEP: 81b01c0007b75e95e1aed1
    if not _is_real_finite_three_vector(v_from):
        raise ValueError('v_from must be a real finite vector with three elements.')
    if not _is_real_finite_three_vector(v_to):
        raise ValueError('v_to must be a real finite vector with three elements.')

    # Neither vector may be shorter than the double precision epsilon
    if np.linalg.norm(_as_flat_vector(v_from)) < np.finfo(float).eps:
        raise ValueError('v_from must not be a zero vector.')
    if np.linalg.norm(_as_flat_vector(v_to)) < np.finfo(float).eps:
        raise ValueError('v_to must not be a zero vector.')


def _as_flat_vector(value: list | tuple | np.ndarray) -> np.ndarray:
    """A vector as a flat float array, flattened column-major.

    The values are known to be real, finite and numeric.

    Parameters
    ----------
    value : numpy.ndarray
        Quantity that has already passed ``_is_real_finite_three_vector``.
    """

    return np.reshape(np.asarray(value, dtype=float), -1, order='F')


def _is_real_finite_three_vector(value: list | tuple | np.ndarray) -> bool:
    """True for a real numeric vector of three finite elements.

    A vector here is an array of at most one dimension, or a two-dimensional
    array with a singleton dimension.

    Parameters
    ----------
    value : numpy.ndarray
        Quantity offered as one of the two direction vectors.
    """

    if not isinstance(value, (list, tuple, np.ndarray)):
        return False
    array = np.asarray(value)
    if not _is_real_numeric(array):
        return False
    if (array.ndim > 2) or ((array.ndim == 2) and (1 not in array.shape)):
        return False
    if array.size != 3:
        return False
    return bool(np.all(np.isfinite(array.reshape(-1, order='F'))))


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    Numeric and real are properties of the dtype, so a boolean array is not
    numeric and complex(4,0) is not real.

    Parameters
    ----------
    array : numpy.ndarray
        Array whose dtype is under test.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
