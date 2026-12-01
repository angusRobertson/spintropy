"""
Solid angle of a convex spherical polygon as described in

        https://doi.org/10.1109/TBME.1983.325207

Syntax:

             S = one_vcell_solidangle(v, centre=None)

Parameters:

    v      - (3, n) array of unit vectors giving
              the coordinates of each vertex

    centre - centre vertex coordinates, optional

Outputs:

    S      - the solid angle, radians

Translated from one_vcell_solidangle.m

MATLAB implementation author(s):

    brunoluong@yahoo.com
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=one_vcell_solidangle.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


@add_citation('VanOosterom1983', 'Solid angle of a plane triangle')
def one_vcell_solidangle(v: np.ndarray, centre: np.ndarray | None = None) -> float:
    """Solid angle of a convex spherical polygon.

    Parameters
    ----------
    v : numpy.ndarray
        (3, n) array of unit vectors giving the coordinates
        of each vertex of the spherical polygon.

    centre : numpy.ndarray or None, optional
        Centre vertex coordinates as a (3,) unit vector.
        If None, the fan triangulation starts from v[:, 0].

    Returns
    -------
    S : float
        The solid angle in radians.
    """

    # Check consistency
    _grumble(v, centre)

    # Handle degenerate case: insufficient vertices for a polygon
    if v.shape[1] < 2:
        return 0.0

    # Straightforward math
    if centre is None:
        n = v.shape[1]
        if n < 3:
            return 0.0
        s = np.zeros(n - 2)
        for k in range(1, n - 1):
            T = v[:, [0, k, k + 1]]
            num = np.linalg.det(T)
            denom = 1.0 + np.sum(np.sum(T * T[:, [1, 2, 0]], axis=0))
            s[k - 1] = np.arctan2(num, denom)

    else:
        # Close the polygon by appending the first vertex
        v = np.hstack([v, v[:, 0:1]])
        n = v.shape[1]
        s = np.zeros(n - 1)
        for k in range(n - 1):
            T = np.column_stack([centre, v[:, k], v[:, k + 1]])
            num = np.linalg.det(T)
            denom = 1.0 + np.sum(np.sum(T * T[:, [1, 2, 0]], axis=0))
            s[k] = np.arctan2(num, denom)

    S = 2.0 * np.sum(s)

    return S


def _grumble(v: np.ndarray, centre: np.ndarray | None) -> None:
    """Consistency enforcement for one_vcell_solidangle."""
    if (
        not np.issubdtype(np.asarray(v).dtype, np.number)
        or not np.isrealobj(v)
        or np.ndim(v) != 2
        or np.shape(v)[0] != 3
        or np.any(~np.isfinite(v))
    ):
        raise ValueError('v must be a finite real 3 x n array.')
    if np.any(np.abs(np.sum(v**2, axis=0) - 1.0) > 1e-6):
        raise ValueError('v must contain unit vectors.')
    if centre is not None:
        centre_arr = np.asarray(centre)
        if (
            not np.issubdtype(centre_arr.dtype, np.number)
            or not np.isrealobj(centre_arr)
            or centre_arr.ndim > 2
            or (centre_arr.ndim == 2 and centre_arr.shape[1] != 1)
            or centre_arr.size != 3
            or np.any(~np.isfinite(centre_arr))
        ):
            raise ValueError('centre must be a finite real three-element column vector.')
        if np.abs(np.linalg.norm(centre) - 1.0) > 1e-6:
            raise ValueError('centre must be a unit vector.')
