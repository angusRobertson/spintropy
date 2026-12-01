"""
Converts [RF_amplitude, RF_phase] representation of a pulse waveform and
the derivatives of any function with respect to those amplitudes and pha-
ses into the [RF_x, RF_y] representation and the derivatives of the func-
tion with respect to those X and Y RF values. Syntax:

    x, y, Dx, Dy, Dxx, Dxy, Dyx, Dyy = polar2cartesian(r, p, Dr, Dp, Drr, Drp, Dpr, Dpp)

Parameters:

    r    - vector of waveform amplitudes

    p    - vector of waveform phases

    Dr   - optional vector of derivatives of some scalar function
           with respect to the waveform amplitudes.

    Dp   - optional vector of derivatives of some scalar function
           with respect to the waveform phases.

    Drr  - matrix of second derivatives of the function with respect
           to the waveform amplitudes.

    Drp  - matrix of second derivatives of the function with respect
           to the waveform amplitudes and phases.

    Dpr  - matrix of second derivatives of the function with respect
           to the waveform phases and amplitudes.

    Dpp  - matrix of second derivatives of the function with respect
           to the waveform phases.

Outputs:

    x    - vector of waveform amplitudes along X

    y    - vector of waveform amplitudes along Y

    Dx   - vector of derivatives of the function with respect to
           the waveform amplitudes along X

    Dy   - vector of derivatives of the function with respect to
           the waveform amplitudes along Y

    Dxx  - optional matrix of second derivatives of a scalar function
           with respect to the waveform amplitudes along X

    Dxy  - optional matrix of second derivatives of a scalar function
           with respect to the waveform amplitudes along X and Y

    Dyx  - optional matrix of second derivatives of a scalar function
           with respect to the waveform amplitudes along Y and X

    Dyy  - optional matrix of second derivatives of a scalar function
           with respect to the waveform amplitudes along Y

All eight outputs are always returned: Dx and Dy are None unless Dr
and Dp are given, and Dxx, Dxy, Dyx and Dyy are None unless Dr, Dp,
Drr, Drp, Dpr and Dpp are all given.

Translated from polar2cartesian.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    david.goodwin@inano.au.dk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polar2cartesian.m

"""

from __future__ import annotations

import numpy as np


def polar2cartesian(
    r: np.ndarray,
    p: np.ndarray,
    Dr: np.ndarray | None = None,
    Dp: np.ndarray | None = None,
    Drr: np.ndarray | None = None,
    Drp: np.ndarray | None = None,
    Dpr: np.ndarray | None = None,
    Dpp: np.ndarray | None = None,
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
    """Convert polar [r, p] pulse waveform to Cartesian [x, y] representation,
    optionally transforming first and second derivatives.

    Parameters
    ----------
    r : np.ndarray
        Vector of waveform amplitudes (non-negative).
    p : np.ndarray
        Vector of waveform phases (radians).
    Dr : np.ndarray or None
        Optional first derivative w.r.t. amplitude.
    Dp : np.ndarray or None
        Optional first derivative w.r.t. phase.
    Drr : np.ndarray or None
        Optional second derivative w.r.t. amplitude, amplitude.
    Drp : np.ndarray or None
        Optional second derivative w.r.t. amplitude, phase.
    Dpr : np.ndarray or None
        Optional second derivative w.r.t. phase, amplitude.
    Dpp : np.ndarray or None
        Optional second derivative w.r.t. phase, phase.

    Returns
    -------
    x : np.ndarray
        Vector of waveform amplitudes along X.
    y : np.ndarray
        Vector of waveform amplitudes along Y.
    Dx : np.ndarray or None
        Derivatives w.r.t. x; None unless Dr and Dp were given.
    Dy : np.ndarray or None
        Derivatives w.r.t. y; None unless Dr and Dp were given.
    Dxx : np.ndarray or None
        Second derivatives w.r.t. x, x; None unless all four second
        derivatives were given.
    Dxy : np.ndarray or None
        Second derivatives w.r.t. x, y; None unless all four second
        derivatives were given.
    Dyx : np.ndarray or None
        Second derivatives w.r.t. y, x; None unless all four second
        derivatives were given.
    Dyy : np.ndarray or None
        Second derivatives w.r.t. y, y; None unless all four second
        derivatives were given.
    """

    # Eight slots on every path; the ones the input level cannot fill stay None
    # DIV: cc0a1162bd6dbfdd94a169
    Dx: np.ndarray | None = None
    Dy: np.ndarray | None = None
    Dxx: np.ndarray | None = None
    Dxy: np.ndarray | None = None
    Dyx: np.ndarray | None = None
    Dyy: np.ndarray | None = None

    # Wrap phase to [-pi, pi]
    # DIV: 6f3ab117af7ad564f9605f
    p = (p + np.pi) % (2 * np.pi) - np.pi

    # Determine the derivative level requested
    # DIV: e50c19b29aea0c5390fe1c
    has_first = (Dr is not None) and (Dp is not None)
    has_second = has_first and (Drr is not None) and (Drp is not None) and (Dpr is not None) and (Dpp is not None)

    # Check consistency
    if has_second:
        _grumble(r, p, Dr, Dp, Drr, Drp, Dpr, Dpp)
    elif has_first:
        _grumble(r, p, Dr, Dp)
    else:
        _grumble(r, p)

    # Transform coordinates
    x = r * np.cos(p)
    y = r * np.sin(p)

    # Transform first derivatives
    if has_first:
        Dx = Dr * np.cos(p) - Dp * np.sin(p) / r
        Dy = Dr * np.sin(p) + Dp * np.cos(p) / r

    # Transform second derivatives
    if has_second:
        Dxx = (
            np.diag((np.sin(p) ** 2 / r) * Dr)
            + np.diag((np.sin(2 * p) / r**2) * Dp)
            + np.outer(np.cos(p), np.cos(p)) * Drr
            + np.outer(np.sin(p) / r, np.sin(p) / r) * Dpp
            - np.outer(np.cos(p), np.sin(p) / r) * Dpr
            - np.outer(np.sin(p) / r, np.cos(p)) * Drp
        )

        Dxy = (
            -np.diag((np.sin(2 * p) / (2 * r)) * Dr)
            + np.diag(((1 - 2 * np.cos(p) ** 2) / r**2) * Dp)
            + np.outer(np.sin(p), np.cos(p)) * Drr
            - np.outer(np.cos(p) / r, np.sin(p) / r) * Dpp
            - np.outer(np.sin(p), np.sin(p) / r) * Dpr
            + np.outer(np.cos(p) / r, np.cos(p)) * Drp
        )

        Dyx = (
            -np.diag((np.sin(2 * p) / (2 * r)) * Dr)
            - np.diag(((1 - 2 * np.sin(p) ** 2) / r**2) * Dp)
            + np.outer(np.cos(p), np.sin(p)) * Drr
            - np.outer(np.sin(p) / r, np.cos(p) / r) * Dpp
            + np.outer(np.cos(p), np.cos(p) / r) * Dpr
            - np.outer(np.sin(p) / r, np.sin(p)) * Drp
        )

        Dyy = (
            np.diag((np.cos(p) ** 2 / r) * Dr)
            - np.diag((np.sin(2 * p) / r**2) * Dp)
            + np.outer(np.sin(p), np.sin(p)) * Drr
            + np.outer(np.cos(p) / r, np.cos(p) / r) * Dpp
            + np.outer(np.sin(p), np.cos(p) / r) * Dpr
            + np.outer(np.cos(p) / r, np.sin(p)) * Drp
        )

    # Fixed arity, whatever the input level was
    return x, y, Dx, Dy, Dxx, Dxy, Dyx, Dyy


def _grumble(
    r: np.ndarray,
    p: np.ndarray,
    Dr: np.ndarray | None = None,
    Dp: np.ndarray | None = None,
    Drr: np.ndarray | None = None,
    Drp: np.ndarray | None = None,
    Dpr: np.ndarray | None = None,
    Dpp: np.ndarray | None = None,
) -> None:
    """Consistency enforcement for polar2cartesian inputs."""

    # The derivative rungs of the ladder, which divide by r
    # DIV: 84fd6e0a5b3c1927ae4d70
    derivs_requested = (Dr is not None) and (Dp is not None)

    # r must be a vector of non-negative real numbers, and strictly
    # positive ones when derivatives are requested
    r_is_real_numeric = isinstance(r, np.ndarray) and np.isrealobj(r)
    if derivs_requested:
        if not r_is_real_numeric or not np.all(r > 0):
            raise ValueError(
                'amplitude parameter must be a vector of positive real numbers when derivatives are requested.'
            )
    elif not r_is_real_numeric or not np.all(r >= 0):
        raise ValueError('amplitude parameter must be a vector of non-negative real numbers.')

    # p must be a vector of real numbers
    if not isinstance(p, np.ndarray) or not np.isrealobj(p):
        raise ValueError('phase parameter must be a vector of real numbers.')

    # r and p must have the same shape
    if r.shape != p.shape:
        raise ValueError('amplitude and phase vectors must have the same dimension.')

    if Dr is not None and Dp is not None:
        # Dr must be real numeric
        if not isinstance(Dr, np.ndarray) or not np.isrealobj(Dr):
            raise ValueError('df_dA parameter must be a vector of real numbers.')

        # Dp must be real numeric
        if not isinstance(Dp, np.ndarray) or not np.isrealobj(Dp):
            raise ValueError('df_dphi parameter must be a vector of real numbers.')

        # All vectors must have the same shape
        if not (r.shape == p.shape == Dr.shape == Dp.shape):
            raise ValueError('all input vectors must have the same dimension.')

    if Drr is not None and Drp is not None and Dpr is not None and Dpp is not None:
        # Drr must be real numeric
        if not isinstance(Drr, np.ndarray) or not np.isrealobj(Drr):
            raise ValueError('d2f_dA2 parameter must be a matrix of real numbers.')

        # Dpp must be real numeric
        if not isinstance(Dpp, np.ndarray) or not np.isrealobj(Dpp):
            raise ValueError('d2f_dphi2 parameter must be a matrix of real numbers.')

        # Drp must be real numeric
        if not isinstance(Drp, np.ndarray) or not np.isrealobj(Drp):
            raise ValueError('ddf_dAdphi parameter must be a matrix of real numbers.')

        # Dpr must be real numeric
        if not isinstance(Dpr, np.ndarray) or not np.isrealobj(Dpr):
            raise ValueError('ddf_dAdphi parameter must be a matrix of real numbers.')

        # All matrices must be square and the same size
        n = Dr.size
        if (
            Drr.shape[1] != n
            or Drr.shape[0] != Drr.shape[1]
            or Drr.shape != Dpp.shape
            or Dpp.shape != Drp.shape
            or Drp.shape != Dpr.shape
        ):
            raise ValueError('all input matrices must have the same, square dimensions.')
