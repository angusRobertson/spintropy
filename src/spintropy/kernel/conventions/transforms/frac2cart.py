"""
Converts fractional crystallographic coordinates to
Cartesian coordinates.

Syntax:

    XYZ, va, vb, vc = frac2cart(a, b, c, alp, bet, gam, ABC)

Parameters:

    a, b, c          - three unit cell dimensions

    alp, bet, gam    - three unit cell angles, degrees

    ABC              - fractional atomic coordinates as
                       Nx3 array of numbers (ndarray)

Outputs:

    XYZ              - Cartesian atomic coordinates as
                       Nx3 array of numbers (ndarray)

    va, vb, vc       - primitive lattice vectors (1D arrays)

Translated from frac2cart.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=frac2cart.m

"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float, Real

from spintropy import isnumeric


def frac2cart(
    a: int | float | np.integer | np.floating,
    b: int | float | np.integer | np.floating,
    c: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
    ABC: Real[np.ndarray, 'n 3'],
) -> tuple[
    Float[np.ndarray, 'n 3'],
    Float[np.ndarray, '3'],
    Float[np.ndarray, '3'],
    Float[np.ndarray, '3'],
]:
    """Converts fractional crystallographic coordinates to Cartesian
    coordinates. Returns (XYZ, va, vb, vc)."""

    # Check consistency
    _grumble(a, b, c, alp, bet, gam, ABC)

    # Cosines and sines of the angles, which are in degrees
    cos_alp, _ = _cosd_sind(alp)
    cos_bet, _ = _cosd_sind(bet)
    cos_gam, sin_gam = _cosd_sind(gam)

    # Compute the transformation matrix
    # DIV: c25e00b44c568b8b50540f
    v = a * b * c * np.sqrt(1 - cos_alp**2 - cos_bet**2 - cos_gam**2 + 2 * cos_alp * cos_bet * cos_gam)
    T = np.array(
        [
            [a, b * cos_gam, c * cos_bet],
            [0, b * sin_gam, c * (cos_alp - cos_bet * cos_gam) / sin_gam],
            [0, 0, v / (a * b * sin_gam)],
        ]
    )

    # Apply the transformation matrix
    XYZ = (T @ ABC.T).T

    # Get the primitive vectors
    va = T[:, 0]
    vb = T[:, 1]
    vc = T[:, 2]

    return XYZ, va, vb, vc


def _cosd_sind(angle: int | float | np.integer | np.floating) -> tuple[np.float64, np.float64]:
    """Cosine and sine of an angle in degrees, within an ulp of MATLAB's cosd and sind.

    The angle is reduced to within 45 degrees of a multiple of 90, so that a
    multiple of 90 gives exact zeros and ones, and the offsets of 30 and 45
    degrees take the values MATLAB returns for them. The results are numpy
    scalars because a division by a zero sine gives Inf or NaN, as it does in
    MATLAB, where a Python float raises.

    DIV: 00682d20f8a1a0e16c6026
    """

    # A non-finite angle has no reduction, and cosd and sind return NaN for it
    if not np.isfinite(angle):
        return np.float64(np.nan), np.float64(np.nan)

    # Offset from the nearest multiple of 90 degrees
    reduced = np.fmod(float(angle), 360.0)
    quadrant = np.round(reduced / 90.0)
    offset = reduced - quadrant * 90.0

    # Cosine and sine of the offset
    if abs(offset) == 30.0:
        cos_offset, sin_offset = np.sqrt(3.0) / 2.0, np.copysign(0.5, offset)
    elif abs(offset) == 45.0:
        cos_offset, sin_offset = np.sqrt(0.5), np.copysign(np.sqrt(0.5), offset)
    else:
        cos_offset, sin_offset = np.cos(np.deg2rad(offset)), np.sin(np.deg2rad(offset))

    # Rotate them through the whole quadrants
    if np.mod(quadrant, 4.0) == 0.0:
        cos_angle, sin_angle = cos_offset, sin_offset
    elif np.mod(quadrant, 4.0) == 1.0:
        cos_angle, sin_angle = -sin_offset, cos_offset
    elif np.mod(quadrant, 4.0) == 2.0:
        cos_angle, sin_angle = -cos_offset, -sin_offset
    else:
        cos_angle, sin_angle = sin_offset, -cos_offset

    # A zero cosine is positive and a zero sine has the sign of the angle, which decides the sign of an infinity
    if cos_angle == 0.0:
        cos_angle = 0.0
    if sin_angle == 0.0:
        sin_angle = np.copysign(0.0, angle)

    return np.float64(cos_angle), np.float64(sin_angle)


def _grumble(
    a: int | float | np.integer | np.floating,
    b: int | float | np.integer | np.floating,
    c: int | float | np.integer | np.floating,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
    ABC: Real[np.ndarray, 'n 3'],
) -> None:
    """Input validation for frac2cart."""
    if not isinstance(a, (int, float, np.integer, np.floating)) or not isnumeric(a) or not np.isreal(a) or a <= 0:
        raise ValueError('a, b, c must be positive real numbers.')
    if not isinstance(b, (int, float, np.integer, np.floating)) or not isnumeric(b) or not np.isreal(b) or b <= 0:
        raise ValueError('a, b, c must be positive real numbers.')
    if not isinstance(c, (int, float, np.integer, np.floating)) or not isnumeric(c) or not np.isreal(c) or c <= 0:
        raise ValueError('a, b, c must be positive real numbers.')
    if not isinstance(alp, (int, float, np.integer, np.floating)) or not isnumeric(alp) or not np.isreal(alp):
        raise ValueError('alp, bet, gam must be real scalars.')
    if not isinstance(bet, (int, float, np.integer, np.floating)) or not isnumeric(bet) or not np.isreal(bet):
        raise ValueError('alp, bet, gam must be real scalars.')
    if not isinstance(gam, (int, float, np.integer, np.floating)) or not isnumeric(gam) or not np.isreal(gam):
        raise ValueError('alp, bet, gam must be real scalars.')
    if not isinstance(ABC, np.ndarray) or not isnumeric(ABC):
        raise ValueError('ABC must be an Nx3 array of real numbers.')
    if not np.isrealobj(ABC):
        raise ValueError('ABC must be an Nx3 array of real numbers.')
    if ABC.ndim != 2 or ABC.shape[1] != 3:
        raise ValueError('ABC must be an Nx3 array of real numbers.')
