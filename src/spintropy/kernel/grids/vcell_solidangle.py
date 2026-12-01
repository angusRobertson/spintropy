"""
Solid angle of a spherical Voronoi cell. Syntax:

           S = vcell_solidangle(P, K, xyz=None)

Parameters:

     P    - (3, m) array with coordinates of the
             vertices of the Voronoi cell

     K    - list of length n, each K[j] contains the
             indices of the Voronoi cell vertices

     xyz  - optional (3, n) knot points to guide
            vcell_solidangle to compute the solid
            angle of the "right" cell containing
            the node (and not the complement cell)

Outputs:

     S    - (n,) array of solid angles of the Voronoi cells

Translated from vcell_solidangle.m

MATLAB implementation author(s):

    brunoluong@yahoo.com
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=vcell_solidangle.m

"""

from __future__ import annotations

import numpy as np

from spintropy import one_vcell_solidangle


def vcell_solidangle(P: np.ndarray, K: list, xyz: np.ndarray | None = None) -> np.ndarray:
    """Solid angle of spherical Voronoi cells.

    Parameters
    ----------
    P : numpy.ndarray
        (3, m) array of unit vectors giving Voronoi vertices.

    K : list of numpy.ndarray
        Each element contains the indices of the Voronoi cell
        vertices for one cell.

    xyz : numpy.ndarray or None, optional
        (3, n) array of knot points. When provided, each cell's
        solid angle is computed using the corresponding knot as
        the centre reference to resolve the sign ambiguity.

    Returns
    -------
    S : numpy.ndarray
        (n,) array of solid angles.
    """

    # Check consistency
    _grumble(P, K, xyz)

    # The grumble admits whole-number floats and rows or columns, but indexing needs flat integers
    K = [np.asarray(cell).ravel(order='F').astype(np.intp) for cell in K]

    # Adapt to the input
    if xyz is None:
        S = np.array([one_vcell_solidangle(P[:, k]) for k in K])
    else:
        n = xyz.shape[1]
        S = np.array([one_vcell_solidangle(P[:, K[j]], xyz[:, j]) for j in range(n)])

    return S


def _grumble(P: np.ndarray, K: list, xyz: np.ndarray | None) -> None:
    """Consistency enforcement for vcell_solidangle."""
    if (
        not np.issubdtype(np.asarray(P).dtype, np.number)
        or not np.isrealobj(P)
        or np.ndim(P) != 2
        or np.shape(P)[0] != 3
        or np.any(~np.isfinite(P))
    ):
        raise ValueError('P must be a finite real 3 x n array.')
    if np.any(np.abs(np.sum(P**2, axis=0) - 1.0) > 1e-6):
        raise ValueError('P must contain unit vectors.')

    # The vertex index lists must come as a list
    if not isinstance(K, list):
        raise ValueError('K must be a cell array of vertex index lists.')

    # Every cell must hold non-empty finite integer indices into the columns of P
    # DIV: a0b4f501945be796bd7f2f
    for n in range(len(K)):
        try:
            cell = np.asarray(K[n])
        except (TypeError, ValueError):
            cell = None
        if (
            cell is None
            or not np.issubdtype(cell.dtype, np.number)
            or np.issubdtype(cell.dtype, np.complexfloating)
            or cell.size == 0
            or np.any(~np.isfinite(cell))
            or np.any(cell % 1 != 0)
            or np.any(cell < 0)
            or np.any(cell >= np.shape(P)[1])
        ):
            raise ValueError('K must contain finite positive real integer indices into P.')

    # Knot points, when supplied, are one unit vector per Voronoi cell
    # DIV: 1174725a4fc291de86295e
    if xyz is not None:
        if (
            not np.issubdtype(np.asarray(xyz).dtype, np.number)
            or not np.isrealobj(xyz)
            or np.ndim(xyz) != 2
            or np.shape(xyz)[0] != 3
            or np.shape(xyz)[1] != len(K)
            or np.any(~np.isfinite(xyz))
        ):
            raise ValueError('xyz must be a finite real 3 x numel(K) array.')
        if np.any(np.abs(np.sum(xyz**2, axis=0) - 1.0) > 1e-6):
            raise ValueError('xyz must contain unit vectors.')
