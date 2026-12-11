"""
Volume isosurface plotting utility with non-linear adaptive surface
spacing. The function plots the 3D volume and the three projections
onto the coordinate planes. Syntax:

    plot_3d(spin_system, spectrum, parameters, nsurf, delta, k, signs)

Parameters:

    spectrum     - a real cube containing the 3D NMR spectrum

    parameters['sweep']       -  three sweep widths, Hz

    parameters['spins']       -  list with three character strings
                                 specifying the working spins.

    parameters['offset']      -  three transmitter offsets, Hz

    parameters['axis_units']  -  axis units ('ppm','Hz','Gauss')

    nsurf     - the number of surfaces, a reasonable value is 20

    delta     - minimum and maximum elevation (as a fraction of the
                total intensity) of the surfaces above the baseline.
                A good starting value is [0.02, 0.2, 0.02, 0.2]. The
                first pair of numbers refers to the positive surfaces
                and the second pair to the negative ones.

    k    - a coefficient that controls the curvature of the surface
           spacing function: k=1 corresponds to linear spacing and
           k>1 bends the spacing curve to increase the sampling den-
           sity near the baseline. A reasonable value is 2.

    signs   - can be set to 'positive', 'negative' or 'both' - this
              will cause the corresponding surfaces to be plotted.

Outputs:

    this function creates a figure

Note: the following functions are used to compute surface levels:

 cont_levs_pos=delta[1]*smax*linspace(0,1,ncont)**k+smax*delta[0]
 cont_levs_neg=delta[1]*smin*linspace(0,1,ncont)**k+smin*delta[0]

where smin and smax are computed from the spectrum cube.

Translated from plot_3d.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=plot_3d.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import marching_cubes

from spintropy import report, contspacing, ft_axis, kxlabel, kylabel, kzlabel, plot_2d, scale_figure, spin
from spintropy.matlab.lit_patch import lit_patch


def plot_3d(
    spin_system: dict, spectrum: np.ndarray, parameters: dict, nsurf: int, delta: list[float], k: int, signs: str
) -> None:
    """3D isosurface plotting utility with projections.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    spectrum : numpy.ndarray
        Real 3D array containing the spectrum.
    parameters : dict
        Plotting parameters including sweep, spins, offset, axis_units.
    nsurf : int
        Number of isosurfaces.
    delta : list of float
        Four-element list [pos_min, pos_max, neg_min, neg_max].
    k : int
        Surface spacing curvature coefficient.
    signs : str
        'positive', 'negative', or 'both'.
    """

    # Check consistency
    _grumble(spectrum, parameters, nsurf, delta, k, signs)

    # Inform the user
    report(spin_system, 'plotting...')

    # Determine data extents and get surface levels
    xmax = np.nanmax(spectrum)
    xmin = np.nanmin(spectrum)
    surfaces, _, _ = contspacing(xmax, xmin, delta, k, signs, nsurf)

    # Build axes and apply offsets
    axis_f1 = ft_axis(parameters['offset'][0], parameters['sweep'][0], spectrum.shape[0])
    axis_f2 = ft_axis(parameters['offset'][1], parameters['sweep'][1], spectrum.shape[1])
    axis_f3 = ft_axis(parameters['offset'][2], parameters['sweep'][2], spectrum.shape[2])

    # Convert the units
    axis_units = parameters['axis_units']
    magnet = spin_system['inter']['magnet']
    spins = parameters['spins']

    if axis_units == 'ppm':
        _, gamma_f1, _ = spin(spins[0])
        _, gamma_f2, _ = spin(spins[1])
        _, gamma_f3, _ = spin(spins[2])
        axis_f1 = 1e6 * (2 * np.pi) * axis_f1 / (gamma_f1 * magnet)
        axis_f2 = 1e6 * (2 * np.pi) * axis_f2 / (gamma_f2 * magnet)
        axis_f3 = 1e6 * (2 * np.pi) * axis_f3 / (gamma_f3 * magnet)
        axis_label = 'ch. shift / ppm'

    elif axis_units == 'Gauss':
        _, gamma_e, _ = spin('E')
        axis_f1 = 10000 * (magnet - 2 * np.pi * axis_f1 / gamma_e)
        axis_f2 = 10000 * (magnet - 2 * np.pi * axis_f2 / gamma_e)
        axis_f3 = 10000 * (magnet - 2 * np.pi * axis_f3 / gamma_e)
        axis_label = 'magn. ind. / Gauss'

    elif axis_units == 'Hz':
        axis_label = 'lin. freq. / Hz'

    else:
        raise ValueError('unknown axis units.')

    # Draw into the current figure
    fig = plt.gcf()

    # Make the figure bigger before the panels are drawn, so that each colour bar's room is cut at the final size
    # DIV: b330c428a38525c1bae084
    scale_figure(np.array([2.0, 2.0]))

    # The box of the 3D panel, F2 on x, F1 on y and F3 on z
    box_low = np.array([min(axis_f2), min(axis_f1), min(axis_f3)])
    box_span = np.array([max(axis_f2), max(axis_f1), max(axis_f3)]) - box_low

    # The camlight: a point light 30 degrees right of and above the camera of the new axes, which looks down F3
    # with F1 upwards, as far from the box centre as that camera, five diagonals of the cube box
    # DIV: 74fea2411f74d0713f1d1b
    turn = np.deg2rad(30.0)
    light_direction = np.array([np.cos(turn) * np.sin(turn), np.sin(turn), np.cos(turn) * np.cos(turn)])
    light_position = box_low + box_span / 2 + 5 * np.sqrt(3) * light_direction * box_span
    lights = [{'position': light_position, 'style': 'local'}]

    # Plot the 3D spectrum (subplot 1)
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    for level in surfaces:
        # The isosurface at this level; a level that the cube does not cross has none
        try:
            verts, faces, _, _ = marching_cubes(spectrum, level=level)
        except (ValueError, RuntimeError):
            continue

        # Faces of a cell that holds a NaN leave a gap in the surface
        faces = faces[~np.any(np.isnan(verts[faces]), axis=(1, 2))]
        if len(faces) == 0:
            continue

        # Scale vertices to real coordinates
        if spectrum.shape[0] > 1:
            verts[:, 0] = verts[:, 0] / (spectrum.shape[0] - 1) * (axis_f1[-1] - axis_f1[0]) + axis_f1[0]
        if spectrum.shape[1] > 1:
            verts[:, 1] = verts[:, 1] / (spectrum.shape[1] - 1) * (axis_f2[-1] - axis_f2[0]) + axis_f2[0]
        if spectrum.shape[2] > 1:
            verts[:, 2] = verts[:, 2] / (spectrum.shape[2] - 1) * (axis_f3[-1] - axis_f3[0]) + axis_f3[0]

        # Put F2 on x and F1 on y
        verts[:, [0, 1]] = verts[:, [1, 0]]

        # Red and opaque, with no edges, lit by the camlight with Gouraud lighting
        # DIV: dd82f7b23c80943887778d
        lit_patch(ax1, verts, faces, [1.0, 0.0, 0.0], 1.0, lights, 'gouraud')

    # Set the limits, orientation and labels of the 3D axes
    ax1.set_xlim(min(axis_f2), max(axis_f2))
    ax1.set_ylim(min(axis_f1), max(axis_f1))
    ax1.set_zlim(min(axis_f3), max(axis_f3))
    ax1.set_box_aspect([1, 1, 1])
    ax1.xaxis.set_inverted(True)
    ax1.yaxis.set_inverted(True)
    ax1.zaxis.set_inverted(True)

    # Look from the camera position the .m sets, at the centre of the box, in MATLAB's orthographic projection
    camera_position = 100 * np.array(
        [min(axis_f2) - max(axis_f2), min(axis_f1) - max(axis_f1), min(axis_f3) - max(axis_f3)]
    )
    box_limits = np.array([ax1.get_xlim3d(), ax1.get_ylim3d(), ax1.get_zlim3d()])
    camera_offset = (camera_position - box_limits[:, 0]) / (box_limits[:, 1] - box_limits[:, 0]) - 0.5
    camera_elevation = np.degrees(np.arctan2(camera_offset[2], np.hypot(camera_offset[0], camera_offset[1])))
    camera_azimuth = np.degrees(np.arctan2(camera_offset[1], camera_offset[0]))
    ax1.view_init(elev=camera_elevation, azim=camera_azimuth)
    ax1.set_proj_type('ortho')

    # Label the axes
    kxlabel(f'{spins[1]} {axis_label}', ax=ax1)
    kylabel(f'{spins[0]} {axis_label}', ax=ax1)
    kzlabel(f'{spins[2]} {axis_label}', ax=ax1)
    ax1.grid(True)

    # Plot F3-F2 projection (subplot 3)
    ax3 = fig.add_subplot(2, 2, 3)
    plt.sca(ax3)
    proj_params = dict(parameters)
    proj_params['spins'] = [spins[2], spins[1]]
    proj_params['offset'] = [parameters['offset'][2], parameters['offset'][1]]
    proj_params['sweep'] = [parameters['sweep'][2], parameters['sweep'][1]]
    proj_params['npoints'] = [parameters['npoints'][2], parameters['npoints'][1]]
    proj_params['zerofill'] = [parameters['zerofill'][2], parameters['zerofill'][1]]
    proj_spec = np.sum(spectrum, axis=0).squeeze()
    plot_2d(spin_system, proj_spec, proj_params, 20, delta, 2, 256, 6, signs)
    ax3.set_box_aspect(1)
    ax3.grid(True)
    ax3.xaxis.set_inverted(True)
    ax3.yaxis.set_inverted(True)

    # Plot F2-F1 projection (subplot 4)
    ax4 = fig.add_subplot(2, 2, 4)
    plt.sca(ax4)
    proj_params = dict(parameters)
    proj_params['spins'] = [spins[1], spins[0]]
    proj_params['offset'] = [parameters['offset'][1], parameters['offset'][0]]
    proj_params['sweep'] = [parameters['sweep'][1], parameters['sweep'][0]]
    proj_params['npoints'] = [parameters['npoints'][1], parameters['npoints'][0]]
    proj_params['zerofill'] = [parameters['zerofill'][1], parameters['zerofill'][0]]
    proj_spec = np.sum(spectrum, axis=2).squeeze()
    plot_2d(spin_system, proj_spec, proj_params, 20, delta, 2, 256, 6, signs)
    ax4.set_box_aspect(1)
    ax4.grid(True)
    ax4.xaxis.set_inverted(True)
    ax4.yaxis.set_inverted(True)

    # Plot F3-F1 projection (subplot 2)
    ax2 = fig.add_subplot(2, 2, 2)
    plt.sca(ax2)
    proj_params = dict(parameters)
    proj_params['spins'] = [spins[2], spins[0]]
    proj_params['offset'] = [parameters['offset'][2], parameters['offset'][0]]
    proj_params['sweep'] = [parameters['sweep'][2], parameters['sweep'][0]]
    proj_params['npoints'] = [parameters['npoints'][2], parameters['npoints'][0]]
    proj_params['zerofill'] = [parameters['zerofill'][2], parameters['zerofill'][0]]
    proj_spec = np.sum(spectrum, axis=1).squeeze()
    plot_2d(spin_system, proj_spec, proj_params, 20, delta, 2, 256, 6, signs)
    ax2.set_box_aspect(1)
    ax2.grid(True)
    ax2.xaxis.set_inverted(True)
    ax2.yaxis.set_inverted(True)


def _grumble(spectrum: np.ndarray, parameters: dict, ncont: int, delta: list[float], k: int, signs: str) -> None:
    """Consistency enforcement for plot_3d inputs."""

    if not isinstance(spectrum, np.ndarray) or not np.isrealobj(spectrum) or spectrum.ndim != 3:
        raise ValueError('spectrum must be a real cube of numbers.')

    if 'offset' not in parameters:
        raise ValueError("offsets should be specified in parameters['offset'] variable.")
    if np.size(parameters['offset']) != 3:
        raise ValueError("parameters['offset'] array should have three elements.")

    if 'sweep' not in parameters:
        raise ValueError("sweep widths should be specified in parameters['sweep'] variable.")
    if np.size(parameters['sweep']) != 3:
        raise ValueError("parameters['sweep'] array should have three elements.")

    if 'npoints' not in parameters:
        raise ValueError("point counts should be specified in parameters['npoints'] variable.")
    npoints = np.atleast_1d(np.asarray(parameters['npoints']))
    if (
        not np.isrealobj(npoints)
        or npoints.size != 3
        or not np.all(np.isfinite(npoints))
        or np.any(np.mod(npoints, 1) != 0)
        or np.any(npoints < 1)
    ):
        raise ValueError("parameters['npoints'] must be a three-element vector of finite positive real integers.")

    if 'zerofill' not in parameters:
        raise ValueError("zero filling should be specified in parameters['zerofill'] variable.")
    zerofill = np.atleast_1d(np.asarray(parameters['zerofill']))
    if (
        not np.isrealobj(zerofill)
        or zerofill.size != 3
        or not np.all(np.isfinite(zerofill))
        or np.any(np.mod(zerofill, 1) != 0)
        or np.any(zerofill < 1)
    ):
        raise ValueError("parameters['zerofill'] must be a three-element vector of finite positive real integers.")

    if tuple(spectrum.shape) != tuple(int(z) for z in zerofill):
        raise ValueError("spectrum dimensions must match parameters['zerofill'].")

    if 'axis_units' not in parameters:
        raise ValueError("axis units must be specified in parameters['axis_units'] variable.")
    if not isinstance(parameters['axis_units'], str):
        raise ValueError("parameters['axis_units'] must be a character string.")

    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    if not isinstance(parameters['spins'], list):
        raise ValueError("parameters['spins'] should be a list of character strings.")
    if len(parameters['spins']) != 3:
        raise ValueError("parameters['spins'] list should have three elements.")

    if not (isinstance(ncont, (int, np.integer)) and ncont >= 1):
        raise ValueError('ncont parameter must be a positive integer.')

    delta_arr = np.asarray(delta)
    if delta_arr.size != 4 or not np.isrealobj(delta_arr):
        raise ValueError('delta parameter must be a vector with four real elements between 0 and 1.')
    if np.any(delta_arr > 1) or np.any(delta_arr < 0):
        raise ValueError('delta parameter must be a vector with four real elements between 0 and 1.')

    if not (isinstance(k, (int, np.integer)) and k >= 1):
        raise ValueError('k parameter must be a positive integer.')

    if not isinstance(signs, str):
        raise ValueError('signs parameter must be a character string.')


# The English are well known throughout the world for their lack of poli-
# tical scruples. They are experts at the art of hiding their misdeeds
# behind a facade of virtue. They have been at it for centuries, and it
# has become such a part of their nature that they hardly notice it any
# longer. They carry on with such a pious expression and deadly serious-
# ness that they even convince themselves that they are the exemplars of
# political virtue. They do not admit their hypocrisy to themselves. It
# never happens that one Englishman says to another with a wink or a smi-
# le "We don't want to fool ourselves, do we now." They do not only beha-
# ve as if they were the model of piety and virtue - they really believe
# that they are. That is both amusing and dangerous.
#
# Mickey Mouse
