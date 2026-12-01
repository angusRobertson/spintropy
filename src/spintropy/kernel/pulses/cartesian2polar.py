"""
Converts the [RF_x, RF_y] representation of a pulse waveform and the
derivatives of any function with respect to those RF values into the
[RF_amplitude, RF_phase] representation and the derivatives of the
function with respect to amplitudes and phases. Syntax:

    r, p, Dr, Dp, Drr, Drp, Dpr, Dpp = cartesian2polar(x, y, Dx, Dy, Dxx, Dxy, Dyx, Dyy)

Parameters:

    x    - vector of waveform amplitudes along X

    y    - vector of waveform amplitudes along Y

    Dx   - optional vector of derivatives of a scalar function
           with respect to the waveform amplitudes along X

    Dy   - optional vector of derivatives of a scalar function
           with respect to the waveform amplitudes along Y

    Dxx  - optional matrix of second derivatives of a scalar function
           with respect to the waveform amplitudes along X

    Dxy  - optional matrix of second derivatives of a scalar function
           with respect to the waveform amplitudes along X and Y

    Dyx  - optional matrix of second derivatives of a scalar function
           with respect to the waveform amplitudes along Y and X

    Dyy  - optional matrix of second derivatives of a scalar function
           with respect to the waveform amplitudes along Y

Outputs:

    r    - vector of waveform amplitudes

    p    - vector of waveform phases

    Dr   - vector of derivatives of the function with respect
           to the waveform amplitudes.

    Dp   - vector of derivatives of the function with respect
           to the waveform phases.

    Drr  - matrix of second derivatives of the function with respect
           to the waveform amplitudes.

    Drp  - matrix of second derivatives of the function with respect
           to the waveform amplitudes and phases.

    Dpr  - matrix of second derivatives of the function with respect
           to the waveform phases and amplitudes.

    Dpp  - matrix of second derivatives of the function with respect
           to the waveform phases.

All eight outputs are always returned: Dr and Dp are None unless Dx
and Dy are given, and Drr, Drp, Dpr and Dpp are None unless Dx, Dy,
Dxx, Dxy, Dyx and Dyy are all given.

Note: when second derivatives are requested, x, y, Dx, and Dy
      must be row vectors (one-dimensional arrays).

Translated from cartesian2polar.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    david.goodwin@inano.au.dk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cartesian2polar.m

"""

from __future__ import annotations

import numpy as np


def cartesian2polar(
    x: np.ndarray,
    y: np.ndarray,
    Dx: np.ndarray | None = None,
    Dy: np.ndarray | None = None,
    Dxx: np.ndarray | None = None,
    Dxy: np.ndarray | None = None,
    Dyx: np.ndarray | None = None,
    Dyy: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Convert Cartesian [x, y] pulse waveform to polar [r, p] representation,
    optionally transforming first and second derivatives.

    Parameters
    ----------
    x : np.ndarray
        Vector of waveform amplitudes along X.
    y : np.ndarray
        Vector of waveform amplitudes along Y.
    Dx : np.ndarray or None
        Optional first derivative w.r.t. x.
    Dy : np.ndarray or None
        Optional first derivative w.r.t. y.
    Dxx : np.ndarray or None
        Optional second derivative w.r.t. x, x.
    Dxy : np.ndarray or None
        Optional second derivative w.r.t. x, y.
    Dyx : np.ndarray or None
        Optional second derivative w.r.t. y, x.
    Dyy : np.ndarray or None
        Optional second derivative w.r.t. y, y.

    Returns
    -------
    r : np.ndarray
        Vector of waveform amplitudes.
    p : np.ndarray
        Vector of waveform phases.
    Dr : np.ndarray or None
        Derivatives w.r.t. amplitude; None unless Dx and Dy were given.
    Dp : np.ndarray or None
        Derivatives w.r.t. phase; None unless Dx and Dy were given.
    Drr : np.ndarray or None
        Second derivatives w.r.t. amplitude, amplitude; None unless all four
        second derivatives were given.
    Drp : np.ndarray or None
        Second derivatives w.r.t. amplitude, phase; None unless all four
        second derivatives were given.
    Dpr : np.ndarray or None
        Second derivatives w.r.t. phase, amplitude; None unless all four
        second derivatives were given.
    Dpp : np.ndarray or None
        Second derivatives w.r.t. phase, phase; None unless all four second
        derivatives were given.

    Notes
    -----
    When second derivatives are requested, x, y, Dx, and Dy must be row
    vectors, spelled here as one-dimensional arrays.
    """

    # Eight slots on every path; the ones the input level cannot fill stay None
    # DIV: a627fd67d61c42e593f911
    Dr: np.ndarray | None = None
    Dp: np.ndarray | None = None
    Drr: np.ndarray | None = None
    Drp: np.ndarray | None = None
    Dpr: np.ndarray | None = None
    Dpp: np.ndarray | None = None

    # Determine the derivative level requested
    # DIV: b1c9922715eebe7e2334da
    has_first = (Dx is not None) and (Dy is not None)
    has_second = has_first and (Dxx is not None) and (Dxy is not None) and (Dyx is not None) and (Dyy is not None)

    # Check consistency
    if has_second:
        _grumble(x, y, Dx, Dy, Dxx, Dxy, Dyx, Dyy)
    elif has_first:
        _grumble(x, y, Dx, Dy)
    else:
        _grumble(x, y)

    # Transform coordinates
    r = np.sqrt(x**2 + y**2)
    p = np.arctan2(y, x)

    # Transform first derivatives
    if has_first:
        # Radius
        Dr = np.cos(p) * Dx + np.sin(p) * Dy

        # Phase
        Dp = -y * Dx + x * Dy

    # Transform second derivatives
    if has_second:
        # Radius, radius
        Drr = (
            np.outer(np.cos(p), np.cos(p)) * Dxx
            + np.outer(np.sin(p), np.sin(p)) * Dyy
            + np.outer(np.sin(p), np.cos(p)) * Dyx
            + np.outer(np.cos(p), np.sin(p)) * Dxy
        )

        # Radius, phase
        Drp = (
            -np.diag(np.sin(p) * Dx)
            + np.diag(np.cos(p) * Dy)
            - np.outer(np.cos(p), y) * Dxx
            + np.outer(np.sin(p), x) * Dyy
            - np.outer(np.sin(p), y) * Dyx
            + np.outer(np.cos(p), x) * Dxy
        )

        # Phase, radius
        Dpr = (
            -np.diag(np.sin(p) * Dx)
            + np.diag(np.cos(p) * Dy)
            - np.outer(y, np.cos(p)) * Dxx
            + np.outer(x, np.sin(p)) * Dyy
            + np.outer(x, np.cos(p)) * Dyx
            - np.outer(y, np.sin(p)) * Dxy
        )

        # Phase, phase
        Dpp = (
            -np.diag(x * Dx)
            - np.diag(y * Dy)
            + np.outer(y, y) * Dxx
            + np.outer(x, x) * Dyy
            - np.outer(x, y) * Dyx
            - np.outer(y, x) * Dxy
        )

    # Fixed arity, whatever the input level was
    return r, p, Dr, Dp, Drr, Drp, Dpr, Dpp


def _grumble(
    x: np.ndarray,
    y: np.ndarray,
    Dx: np.ndarray | None = None,
    Dy: np.ndarray | None = None,
    Dxx: np.ndarray | None = None,
    Dxy: np.ndarray | None = None,
    Dyx: np.ndarray | None = None,
    Dyy: np.ndarray | None = None,
) -> None:
    """Consistency enforcement for cartesian2polar inputs."""

    # x must be a real numeric vector
    if not isinstance(x, np.ndarray) or not np.isrealobj(x):
        raise ValueError('x parameter must be a vector of real numbers.')

    # y must be a real numeric vector
    if not isinstance(y, np.ndarray) or not np.isrealobj(y):
        raise ValueError('y parameter must be a vector of real numbers.')

    # x and y must have the same shape
    if x.shape != y.shape:
        raise ValueError('x and y vectors must have the same dimension.')

    if Dx is not None and Dy is not None:
        # Dx must be real numeric
        if not isinstance(Dx, np.ndarray) or not np.isrealobj(Dx):
            raise ValueError('df_dx parameter must be a vector of real numbers.')

        # Dy must be real numeric
        if not isinstance(Dy, np.ndarray) or not np.isrealobj(Dy):
            raise ValueError('df_dy parameter must be a vector of real numbers.')

        # All vectors must have the same shape
        if not (x.shape == y.shape == Dx.shape == Dy.shape):
            raise ValueError('all input vectors must have the same dimension.')

    if Dxx is not None and Dxy is not None and Dyx is not None and Dyy is not None:
        # Dxx must be real numeric
        if not isinstance(Dxx, np.ndarray) or not np.isrealobj(Dxx):
            raise ValueError('d2f_dx2 parameter must be a matrix of real numbers.')

        # Dyy must be real numeric
        if not isinstance(Dyy, np.ndarray) or not np.isrealobj(Dyy):
            raise ValueError('d2f_dy2 parameter must be a matrix of real numbers.')

        # Dxy must be real numeric
        if not isinstance(Dxy, np.ndarray) or not np.isrealobj(Dxy):
            raise ValueError('ddf_dxdy parameter must be a matrix of real numbers.')

        # Dyx must be real numeric
        if not isinstance(Dyx, np.ndarray) or not np.isrealobj(Dyx):
            raise ValueError('ddf_dxdy parameter must be a matrix of real numbers.')

        # x, y, df_dx and df_dy must be row vectors
        # DIV: e40aad69151bbfd19d1d4d
        if x.ndim != 1 or y.ndim != 1 or Dx.ndim != 1 or Dy.ndim != 1:
            raise ValueError('x, y, df_dx, and df_dy must be row vectors.')

        # All matrices must be square and the same size
        n = Dx.size
        if (
            Dxx.shape[1] != n
            or Dxx.shape[0] != Dxx.shape[1]
            or Dxx.shape != Dyy.shape
            or Dyy.shape != Dxy.shape
            or Dxy.shape != Dyx.shape
        ):
            raise ValueError('all input matrices must have the same, square dimensions.')
