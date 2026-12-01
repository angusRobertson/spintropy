"""
Draws hyperfine tensors and their eigensystems. Two styles are
implemented:

  A. Ellipsoids (symmetric tensors only):

     1. A unit sphere in a Cartesian space is scaled by
        abs(Axx) in the x direction, abs(Ayy) in the y
        direction and abs(Azz) in the z direction, where
        Axx, Ayy, Azz are the eigenvalues of the HFC ten-
        sor in units of milliTesla.

     2. A set of axes is drawn inside the sphere with a red
        axis for a positive eigenvalue, and a blue axis for
        a negative one.

     3. The sphere is translated to the point of corres-
        ponding nucleus and rotated into the molecular
        frame of reference.

  B. Spherical harmonics (default):

     1. The matrix is converted into irreducible spherical
        tensor operator coefficients.

     2. The coefficients are placed in front of the corres-
        ponding spherical harmonics, which are plotted in
        three dimensions and translated to the point of the
        corresponding nucleus.

Syntax:

    fig = hfc_display(props, atoms, scaling, conmatrix, options, ax)

Parameters:

    props     - output of gparse function

    atoms     - a list of element symbols or an array of
                integers, indicating the atoms for which
                hyperfine tensors should be visualised,
                e.g. ['C', 'H'] or [0, 1, 4]

    scaling   - a factor to scale the tensors by for
                visualisation

    conmatrix - binary connectivity matrix, 1 if a pair of
                atoms should be connected by a bond; when
                None or empty is supplied, a 1.6 Angstrom
                cutoff distance is used

    options['style']    - 'ellipsoids' or 'harmonics'

    options['kill_iso'] - set to True to eliminate the
                          isotropic parts of tensors before
                          plotting

    options['numbers']  - set to True to display atom numbers

    options['symbols']  - set to False to not display atom
                          symbols

    ax        - a matplotlib 3D axes to draw into, such as
                one panel of a figure; None (the default)
                opens a new figure

Outputs:

    fig - the matplotlib figure holding the plot

Translated from hfc_display.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hfc_display.m

"""

from __future__ import annotations


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from scipy.special import sph_harm_y

from spintropy import eig, kgrid, mat2sphten, molplot
from spintropy.matlab.lit_patch import lit_patch


def _spher_harmon(l: int, m: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Compute the complex spherical harmonic of rank l and projection m on the angle grids."""
    return sph_harm_y(l, m, theta, phi)


def _dense_matrix(conmatrix: np.ndarray | list) -> np.ndarray:
    """A connectivity matrix in any container, as a dense array of at least two dimensions."""
    return conmatrix.toarray() if hasattr(conmatrix, 'toarray') else np.atleast_2d(np.asarray(conmatrix))


def _grumble(
    props: dict,
    atoms: list | np.ndarray,
    scaling: int | float | np.integer | np.floating,
    conmatrix: np.ndarray | None,
    ax: plt.Axes | None,
) -> None:
    """Consistency enforcement."""
    if ax is not None and getattr(ax, 'name', None) != '3d':
        raise ValueError('ax must be a matplotlib 3D axes or None.')
    if 'std_geom' not in props:
        raise ValueError('Gaussian data structure does not contain std_geom field.')
    if 'symbols' not in props:
        raise ValueError('Gaussian data structure does not contain symbols field.')
    if 'hfc' not in props or 'full' not in props['hfc'] or 'matrix' not in props['hfc']['full']:
        raise ValueError('props structure does not contain hyperfine coupling matrices.')
    if isinstance(atoms, list) and all(isinstance(a, str) for a in atoms):
        # A list of element symbols is valid
        pass
    elif isinstance(atoms, (list, tuple, np.ndarray)):
        atoms_arr = np.asarray(atoms)
        if not np.isrealobj(atoms_arr) or np.any(atoms_arr < 0) or np.any(atoms_arr != atoms_arr.astype(int)):
            raise ValueError('when an array, atoms must contain non-negative integers.')
        if np.any(atoms_arr >= len(props['symbols'])):
            raise ValueError('specified index exceeds the number of atoms.')
    else:
        raise ValueError('atoms must be an array of integers or a list of strings.')
    if (
        not isinstance(scaling, (int, float, np.floating))
        or isinstance(scaling, bool)
        or not np.isreal(scaling)
        or scaling <= 0
    ):
        raise ValueError('scaling must be a positive real number.')
    if conmatrix is not None:
        conmatrix_dense = _dense_matrix(conmatrix)
        if conmatrix_dense.size > 0 and (
            conmatrix_dense.shape[0] != conmatrix_dense.shape[1]
            or conmatrix_dense.shape[0] != props['std_geom'].shape[0]
        ):
            raise ValueError('conmatrix must be a logical square matrix of the same dimension as the number of atoms.')


def hfc_display(
    props: dict,
    atoms: list | np.ndarray,
    scaling: int | float | np.integer | np.floating,
    conmatrix: np.ndarray | None = None,
    options: dict | None = None,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Draw hyperfine tensors and their eigensystems.

    Parameters
    ----------
    props : dict
        Output of the gparse function.
    atoms : list of str or array of int
        Atoms for which hyperfine tensors should be visualised.
    scaling : float
        Factor to scale the tensors by for visualisation.
    conmatrix : array_like or None, optional
        Binary connectivity matrix. If None or empty, 1.6 Angstrom cutoff is used.
    options : dict or None, optional
        Plotting options: 'style', 'kill_iso', 'numbers', 'symbols'.
    ax : matplotlib 3D axes or None, optional
        Axes to draw into. If None, a new figure is opened.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure that holds the plot.
    """

    # Check consistency
    _grumble(props, atoms, scaling, conmatrix, ax)

    # Set defaults on a copy, which the caller's dict never sees
    options = {} if options is None else dict(options)
    options.setdefault('style', 'harmonics')
    options.setdefault('kill_iso', False)
    options.setdefault('numbers', False)
    options.setdefault('symbols', True)

    # Set up graphics: the caller's axes, or a new figure
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
    else:
        fig = ax.get_figure(root=True)

    # Two lights, which light every surface drawn below
    # DIV: 32ba36373d7edcfcd56def
    lights = [{'position': [-2, 2, 20]}, {'position': [10, 10, 10]}]

    # An empty matrix takes the cutoff, and every nonzero is a bond
    if conmatrix is not None:
        bonded = _dense_matrix(conmatrix) != 0
        conmatrix = bonded if bonded.size > 0 else None

    # An axes that holds no data keeps a placeholder data box, which the tight limits must not include
    if not ax.has_data():
        ax.xy_dataLim.set(Bbox.null())
        ax.zz_dataLim.set(Bbox.null())

    # Draw the molecule
    molplot(props['std_geom'], conmatrix, ax)

    # Sample a unit sphere
    k = 5
    npts = 2**k - 1
    theta = np.linspace(0, np.pi, npts)
    phi = np.linspace(0, 2 * np.pi, npts)
    T, P = np.meshgrid(theta, phi, indexing='ij')
    X = np.sin(T) * np.cos(P)
    Y = np.sin(T) * np.sin(P)
    Z = np.cos(T)

    # The sampled grid as a patch: one quadrilateral face for each grid cell, row by row
    corner = np.arange(npts * npts).reshape(npts, npts)[:-1, :-1].ravel()
    faces = np.column_stack([corner, corner + npts, corner + npts + 1, corner + 1])

    # Atoms by number or name
    if isinstance(atoms, (list, tuple)) and all(isinstance(a, str) for a in atoms):
        idx = [i for i, s in enumerate(props['symbols']) if s in atoms]
    elif isinstance(atoms, (list, tuple, np.ndarray)):
        idx = list(np.asarray(atoms).flatten().astype(int))
    else:
        raise ValueError('incorrect atoms specification.')

    # Loop over atoms
    for n in idx:
        # Get the current tensor
        hfc = props['hfc']['full']['matrix'][n].copy()

        # Eliminate the isotropic part
        if options['kill_iso']:
            hfc = hfc - np.eye(3) * np.trace(hfc) / 3

        # Pick the style
        if options['style'] == 'ellipsoids':
            # Diagonalize the tensor
            # KEEP: ab44739b0050755e4ea81a
            if np.array_equal(hfc, np.conj(hfc).T):
                eigvals, eigvecs = np.linalg.eigh(hfc)
            else:
                eigvals, eigvecs = eig(hfc)

            # Make sure the tensor is symmetric
            if np.linalg.norm(np.conj(eigvecs).T @ eigvecs - np.eye(3), 2) > 1e-3:
                raise ValueError("significant antisymmetry found, use options['style']='harmonics'")

            # Scale vertex coordinates
            coords = np.array(
                [
                    X.ravel(order='F') * eigvals[0] * scaling,
                    Y.ravel(order='F') * eigvals[1] * scaling,
                    Z.ravel(order='F') * eigvals[2] * scaling,
                ]
            )

            # Rotate vertex coordinates
            coords = eigvecs @ coords

            # Translate vertex coordinates
            coords = coords + props['std_geom'][n, :].reshape(3, 1)

            # Reshape for plotting
            Xp = coords[0, :].reshape(npts, npts, order='F')
            Yp = coords[1, :].reshape(npts, npts, order='F')
            Zp = coords[2, :].reshape(npts, npts, order='F')

            # Complex vertex coordinates cannot be drawn
            # DIV: 6e861428d2dd78ec8a8f58
            if np.iscomplexobj(Xp) or np.iscomplexobj(Yp) or np.iscomplexobj(Zp):
                raise ValueError('X, Y, Z, and C cannot be complex.')

            # Simple grey colour
            Cp = np.full((npts, npts, 3), 0.5)

            # Draw the surface, each face in the colour of its first vertex, lit by the two lights
            vertices = np.column_stack([Xp.ravel(), Yp.ravel(), Zp.ravel()])
            lit_patch(ax, vertices, faces, Cp[:-1, :-1].reshape(-1, 3), 0.5, lights)

            # Scale and draw eigenvectors
            for i in range(3):
                vec = eigvecs[:, i] * eigvals[i] * scaling
                color = 'r' if eigvals[i] >= 0 else 'b'
                ax.plot3D(
                    [props['std_geom'][n, 0] - vec[0], props['std_geom'][n, 0] + vec[0]],
                    [props['std_geom'][n, 1] - vec[1], props['std_geom'][n, 1] + vec[1]],
                    [props['std_geom'][n, 2] - vec[2], props['std_geom'][n, 2] + vec[2]],
                    color + '-',
                    linewidth=1,
                )

        elif options['style'] == 'harmonics':
            # Get IST coefficients
            rank0, rank1, rank2 = mat2sphten(hfc)

            # Compute radii
            R = np.real(
                rank0 * _spher_harmon(0, 0, T, P)
                + rank1[0] * _spher_harmon(1, +1, T, P)
                + rank1[1] * _spher_harmon(1, 0, T, P)
                + rank1[2] * _spher_harmon(1, -1, T, P)
                + rank2[0] * _spher_harmon(2, +2, T, P)
                + rank2[1] * _spher_harmon(2, +1, T, P)
                + rank2[2] * _spher_harmon(2, 0, T, P)
                + rank2[3] * _spher_harmon(2, -1, T, P)
                + rank2[4] * _spher_harmon(2, -2, T, P)
            )

            # Scale vertex coordinates
            coords = scaling * np.array(
                [
                    R.ravel(order='F') * X.ravel(order='F'),
                    R.ravel(order='F') * Y.ravel(order='F'),
                    R.ravel(order='F') * Z.ravel(order='F'),
                ]
            )

            # Translate vertex coordinates
            coords = coords + props['std_geom'][n, :].reshape(3, 1)

            # Reshape for plotting
            Xp = coords[0, :].reshape(npts, npts, order='F')
            Yp = coords[1, :].reshape(npts, npts, order='F')
            Zp = coords[2, :].reshape(npts, npts, order='F')

            # Red for positive, blue for negative
            Rr = R.reshape(npts, npts, order='F')
            Cp = np.zeros((npts, npts, 3))
            Cp[:, :, 0] = (Rr > 0) / 2
            Cp[:, :, 2] = (Rr < 0) / 2

            # Draw the surface, each face in the colour of its first vertex, lit by the two lights
            vertices = np.column_stack([Xp.ravel(), Yp.ravel(), Zp.ravel()])
            lit_patch(ax, vertices, faces, Cp[:-1, :-1].reshape(-1, 3), 0.25, lights)

        else:
            raise ValueError('unknown plotting style')

    # Add atom numbers
    if options['numbers']:
        for n in range(props['std_geom'].shape[0]):
            ax.text(props['std_geom'][n, 0], props['std_geom'][n, 1], props['std_geom'][n, 2], str(n))

    # Add symbol labels
    if options['symbols']:
        for n in range(props['std_geom'].shape[0]):
            ax.text(props['std_geom'][n, 0], props['std_geom'][n, 1], props['std_geom'][n, 2], props['symbols'][n])

    # Tidy up the picture: limits tight on the data in the axes, then equal data units
    # DIV: 99cceccf0778816eaa6d65
    data_box = (ax.xy_dataLim.intervalx, ax.xy_dataLim.intervaly, ax.zz_dataLim.intervalx)
    for set_limits, (lower, upper) in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), data_box):
        if np.isfinite(lower) and np.isfinite(upper) and upper > lower:
            set_limits(lower, upper, view_margin=0)
    ax.set_aspect('equal', adjustable='box')

    # Perspective projection, and no tick labels
    ax.set_proj_type('persp')
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])

    # Box and grid
    kgrid(ax)

    return fig
