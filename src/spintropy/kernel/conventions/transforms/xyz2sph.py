"""
Converts Cartesian coordinates [x y z] into spherical
coordinates according to the ISO convention. Syntax:

    r, theta, phi = xyz2sph(x, y, z)

Parameters:

    x, y, z  - arrays of X, Y and Z coordinates

Outputs:

    r      - array of radii

    theta  - array of inclinations

    phi    - array of azimuth values

Translated from xyz2sph.m

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=xyz2sph.m

"""

from __future__ import annotations

import numpy as np

from spintropy import isnumeric


def xyz2sph(
    x: float | np.ndarray, y: float | np.ndarray, z: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converts Cartesian coordinates to spherical (ISO convention)."""

    # Check consistency
    _grumble(x, y, z)

    # Convert to numpy arrays
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    # Radius 0 <= r < Inf
    r = np.sqrt(x**2 + y**2 + z**2)

    # Inclination 0 <= theta <= pi (theta=0 by convention when r=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        cos_theta = np.where(r == 0, 1.0, z / r)
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))

    # Azimuth 0 <= phi < 2*pi
    phi = np.mod(np.arctan2(y, x), 2 * np.pi)

    return r, theta, phi


def _grumble(x: float | np.ndarray, y: float | np.ndarray, z: float | np.ndarray) -> None:
    """Input validation for xyz2sph."""
    if not isinstance(x, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(x):
        raise ValueError('all inputs must be numeric.')
    if not isinstance(y, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(y):
        raise ValueError('all inputs must be numeric.')
    if not isinstance(z, (int, float, np.integer, np.floating, np.ndarray)) or not isnumeric(z):
        raise ValueError('all inputs must be numeric.')
    if np.any(np.iscomplex(x)) or np.any(np.iscomplex(y)) or np.any(np.iscomplex(z)):
        raise ValueError('all inputs must be real.')
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    z_arr = np.asarray(z)
    if x_arr.shape != y_arr.shape or y_arr.shape != z_arr.shape:
        raise ValueError('all inputs must have the same size.')
