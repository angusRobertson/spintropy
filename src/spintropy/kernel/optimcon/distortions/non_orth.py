"""
Non-orthogonal channel distortion model. Treats odd rows of
multi-row waveform arrays as in-phase channels, and even rows
as out-of-phase channels. The in-phase channel is kept fixed;
the out-of-phase channel is tilted so that its true angle to
the in-phase channel is user-specified. Syntax:

    w, J = non_orth(w, xy_ang)

Parameters:

    w        - waveform, one time slice per column, and
               rows arranged as XYXY... with respect to
               in-phase and quadrature parts on each
               control channel

    xy_ang   - true angle, in degrees, between the instru-
               ment output directions of each X,Y control
               pair; may be a scalar or one value per pair,
               with 90 degrees corresponding to no distortion

Outputs:

    w        - distorted waveform, same dimension as the
               input waveform

    J        - Jacobian matrix with respect to vectorisa-
               tions of the output and the input arrays

Translated from non_orth.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=non_orth.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.optimcon.output_levels import DistortionOutputs


def non_orth(
    w: np.ndarray,
    xy_ang: int | float | np.integer | np.floating | np.ndarray,
    n_outputs: DistortionOutputs = DistortionOutputs.WAVEFORM,
) -> tuple[np.ndarray, sps.spmatrix | None]:
    """Tilt the out-of-phase channel of each X,Y control pair.

    Parameters
    ----------
    w : np.ndarray
        Waveform array of shape (nrows, ncols), one time slice per column,
        with an even number of rows arranged as XYXY... over the channels.
    xy_ang : int, float or np.ndarray
        True angle in degrees between the instrument output directions of
        each X,Y control pair, either a scalar or one value per pair.
    n_outputs : DistortionOutputs
        WAVEFORM for the waveform alone, JACOBIAN to have the Jacobian
        computed as well.

    Returns
    -------
    w : np.ndarray
        Distorted waveform, same dimension as the input waveform.
    J : scipy.sparse.csc_matrix or None
        Jacobian with respect to the column-major vectorisations of the
        output and the input arrays, None when n_outputs is WAVEFORM.
    """

    # Check consistency
    _grumble(w, xy_ang)

    # Count waveform dimensions
    # DIV: 1c47d4b750a38e20692e4e
    nrows, ncols = w.shape
    nchannels = nrows // 2

    # Flatten the angle specification column-major
    xy_ang = np.asarray(xy_ang, dtype=float).ravel(order='F')

    # Expand a scalar angle specification
    if xy_ang.size == 1:
        xy_ang = xy_ang.item() * np.ones(nchannels)

    # Preallocate the output waveform
    # DIV: f5244deb77d0f14482d8af
    w_dist = np.zeros_like(w)

    # Preallocate the channel mixing matrix triplets
    if n_outputs > 1:
        row_idx = np.zeros(3 * nchannels, dtype=int)
        col_idx = np.zeros(3 * nchannels, dtype=int)
        mat_val = np.zeros(3 * nchannels)

    # Loop over control channel pairs
    for n in range(nchannels):
        # Get the row numbers
        x_row = 2 * n
        y_row = 2 * n + 1

        # Get the trigonometric factors
        # DIV: 7b58d7ac2ba5ade203f214
        cos_ang = float(_cosd(xy_ang[n]))
        sin_ang = float(_sind(xy_ang[n]))

        # Apply the non-orthogonal channel tilt
        w_dist[x_row, :] = w[x_row, :] + cos_ang * w[y_row, :]
        w_dist[y_row, :] = sin_ang * w[y_row, :]

        # Store the Jacobian block triplets
        if n_outputs > 1:
            elem_idx = 3 * n
            row_idx[elem_idx : (elem_idx + 3)] = [x_row, x_row, y_row]
            col_idx[elem_idx : (elem_idx + 3)] = [x_row, y_row, y_row]
            mat_val[elem_idx : (elem_idx + 3)] = [1.0, cos_ang, sin_ang]

    # Return distorted waveform
    w = w_dist

    # Assemble the Jacobian only when the caller asked for it
    J: sps.spmatrix | None = None
    if n_outputs >= 2:
        # Build the channel mixing matrix, dropping explicitly stored zeros
        # DIV: 249918ad695c16ca65eb97
        chan_mat = sps.csc_matrix((mat_val, (row_idx, col_idx)), shape=(nrows, nrows))
        chan_mat.eliminate_zeros()

        # Build the vectorised Jacobian
        J = sps.kron(sps.eye(ncols, format='csc'), chan_mat, format='csc')

    return w, J


def _cosd(angle: int | float | np.integer | np.floating | np.ndarray) -> np.ndarray:
    """Cosine of an argument given in degrees, mirroring MATLAB's cosd.

    MATLAB documents cosd(n*90) as exactly zero for odd integer n, where
    cos(n*pi/2) returns a value of order eps. That exactness is load-bearing
    here because 90 degrees is the no-distortion case named in the header.
    """

    # Take the cosine of the angle converted to radians
    angle = np.asarray(angle, dtype=float)
    result = np.cos(np.deg2rad(angle))

    # Locate the odd integer multiples of 90 degrees, leaving non-finite angles out
    finite = np.isfinite(angle)
    quadrants = np.where(finite, angle / 90.0, 0.0)
    rounded = np.round(quadrants)
    is_odd_quadrant = finite & (quadrants == rounded) & (np.mod(rounded, 2.0) == 1.0)

    # Force the documented exact zeros
    return np.where(is_odd_quadrant, 0.0, result)


def _sind(angle: int | float | np.integer | np.floating | np.ndarray) -> np.ndarray:
    """Sine of an argument given in degrees, mirroring MATLAB's sind.

    MATLAB documents sind(n*180) as exactly zero for integer n, where
    sin(n*pi) returns a value of order eps.
    """

    # Take the sine of the angle converted to radians
    angle = np.asarray(angle, dtype=float)
    result = np.sin(np.deg2rad(angle))

    # Locate the integer multiples of 180 degrees, leaving non-finite angles out
    finite = np.isfinite(angle)
    half_turns = np.where(finite, angle / 180.0, 0.0)
    is_half_turn = finite & (half_turns == np.round(half_turns))

    # Force the documented exact zeros
    return np.where(is_half_turn, 0.0, result)


def _grumble(w: np.ndarray, xy_ang: int | float | np.integer | np.floating | np.ndarray) -> None:
    """Consistency enforcement for non_orth inputs.

    Parameters
    ----------
    w : np.ndarray
        Must be a real numeric array with an even number of rows.
    xy_ang : int, float or np.ndarray
        Must be real and numeric, and either a scalar or one value per
        X,Y control pair, with every angle strictly between 0 and 180.
    """

    # w must be a number or an array; the dtype test below refuses a bool
    if not isinstance(w, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('w must be an array of real numbers.')

    # w must be real as well, realness being a property of the dtype
    waveform = np.asarray(w)
    if not np.issubdtype(waveform.dtype, np.number) or not np.isrealobj(waveform):
        raise ValueError('w must be an array of real numbers.')

    # A scalar and a one-dimensional array count as one row
    # DIV: 1c47d4b750a38e20692e4e
    nrows = np.atleast_2d(waveform).shape[0]

    # The control channels come in X,Y pairs, so the row count must be even
    if nrows % 2 != 0:
        raise ValueError('the number of rows in w must be even.')

    # xy_ang must be a number or an array; the dtype test below refuses a bool
    if not isinstance(xy_ang, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('xy_ang must be a real scalar, or have one element per X,Y control pair.')

    # xy_ang must be real, non-empty, and sized as a scalar or one value per pair
    angles = np.asarray(xy_ang)
    if (
        not np.issubdtype(angles.dtype, np.number)
        or not np.isrealobj(angles)
        or angles.size == 0
        or (angles.size != 1 and angles.size != nrows // 2)
    ):
        raise ValueError('xy_ang must be a real scalar, or have one element per X,Y control pair.')

    # The tilt angles must be finite and strictly inside the open interval (0,180)
    if not np.all(np.isfinite(angles)) or np.any(angles <= 0) or np.any(angles >= 180):
        raise ValueError('xy_ang must contain angles strictly between 0 and 180 degrees.')
