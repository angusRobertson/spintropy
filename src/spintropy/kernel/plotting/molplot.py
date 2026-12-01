"""
Plots a stick representation of a molecule from Cartesian coordinates
supplied. Syntax:

    molplot(xyz, conmatrix)

Parameters:

    xyz       - Cartesian coordinates, as Nx3 array, in Angstroms

    conmatrix - NxN connectivity matrix indicating chemical bonds
                that should be drawn as sticks. If None is supplied,
                1.6 Angstrom cut-off distance is used

Outputs:

    this function creates a figure

Translated from molplot.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=molplot.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sps

from spintropy import conmat


def molplot(
    xyz: np.ndarray,
    conmatrix: np.ndarray | sps.spmatrix | None = None,
    ax: plt.Axes | None = None,
) -> None:
    """Plots a stick representation of a molecule.

    Parameters
    ----------
    xyz : numpy.ndarray
        Nx3 array of Cartesian coordinates in Angstroms.
    conmatrix : numpy.ndarray or scipy.sparse matrix or None
        NxN connectivity matrix. If None, a 1.6 Angstrom cutoff is used.
    ax : matplotlib axes or None
        3D axes to draw on. If None, the current axes are used.
    """

    # Treat a matrix with a zero dimension as None, reading the shape and not the stored values
    if conmatrix is not None:
        cm_shape = conmatrix.shape if hasattr(conmatrix, 'toarray') else np.asarray(conmatrix).shape
        if 0 in cm_shape:
            conmatrix = None

    # Check consistency
    _grumble(xyz, conmatrix)

    # Get the connectivity matrix
    if conmatrix is None:
        conmatrix = conmat(xyz, 1.6)

    # Convert sparse to dense if needed
    if hasattr(conmatrix, 'toarray'):
        conmatrix = conmatrix.toarray()

    # Prepare coordinate arrays
    rows, cols = np.nonzero(conmatrix)
    nbonds = len(rows)
    X = np.full(3 * nbonds, np.nan)
    Y = np.full(3 * nbonds, np.nan)
    Z = np.full(3 * nbonds, np.nan)
    for n in range(nbonds):
        X[3 * n] = xyz[rows[n], 0]
        X[3 * n + 1] = xyz[cols[n], 0]
        # X[3*n+2] remains NaN (line break)
        Y[3 * n] = xyz[rows[n], 1]
        Y[3 * n + 1] = xyz[cols[n], 1]
        # Y[3*n+2] remains NaN
        Z[3 * n] = xyz[rows[n], 2]
        Z[3 * n + 1] = xyz[cols[n], 2]
        # Z[3*n+2] remains NaN

    # Draw the molecule (use current 3D axes when available)
    if ax is None:
        ax = plt.gca()
        if not hasattr(ax, 'plot_surface'):
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
    # BUG: adbdc78bc96609d622dd54
    ax.plot(X, Y, Z, color=(0.5, 0.5, 0.5), linewidth=1.5)


def _grumble(
    xyz: np.ndarray,
    conmatrix: np.ndarray | sps.spmatrix | None,
) -> None:
    """Consistency enforcement for molplot inputs."""

    if not isinstance(xyz, np.ndarray):
        raise ValueError('xyz must be an Nx3 real matrix.')
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError('xyz must be an Nx3 real matrix.')
    if not np.isrealobj(xyz):
        raise ValueError('xyz must be an Nx3 real matrix.')

    if conmatrix is not None:
        if hasattr(conmatrix, 'toarray'):
            cm = conmatrix.toarray()
        else:
            cm = np.asarray(conmatrix)
        if cm.size == 0:
            # Treat empty conmatrix as None
            conmatrix = None
        elif cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.shape[0] != xyz.shape[0]:
            raise ValueError(
                'conmatrix must be a logical square matrix of the same dimension as the number of rows in xyz.'
            )


# The most terrifying fact about the universe is not that it is
# hostile but that it is indifferent... However vast the darkness,
# we must supply our own light.
#
# Stanley Kubrick
