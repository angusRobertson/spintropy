"""
Example of electric field gradient tensor visualisation for
an aluminosilicate solid. CASTEP log is parsed.

Translated from efg_silicate.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.dib@soton.ac.uk
    m.carravetta@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations


import matplotlib.pyplot as plt
import numpy as np

from spintropy.demodata import demodata_path
from spintropy import c2spinach, efg_display, kfigure, ktitle, scale_figure, spinach_capture


def efg_silicate():
    """Electric field gradient tensor visualisation for an aluminosilicate.

    Parses a CASTEP magres file and displays the aluminium EFG
    tensors in both ellipsoid and spherical harmonic representations.
    """

    # Import CASTEP data
    props = c2spinach(demodata_path('magres', 'alsilicate.magres'))

    # Camera position of both panels, in Angstroms
    camera_position = np.array([40.0, 40.0, 40.0])

    # Open one figure for both panels
    kfigure()
    scale_figure(np.array([1.875, 1.125]))

    # Display Al EFG tensors as ellipsoids
    options_ell = {'style': 'ellipsoids'}
    ax_ell = plt.subplot(1, 2, 1, projection='3d')
    efg_display(props, ['Al'], 100, None, options_ell, ax_ell)

    # Camera offset from the box centre, in the box units of the drawn axes
    box_limits = np.array([ax_ell.get_xlim3d(), ax_ell.get_ylim3d(), ax_ell.get_zlim3d()])
    camera_offset = ((camera_position - box_limits[:, 0]) / np.ptp(box_limits, axis=1) - 0.5) * ax_ell.get_box_aspect()
    camera_elevation = np.degrees(np.arctan2(camera_offset[2], np.hypot(camera_offset[0], camera_offset[1])))
    camera_azimuth = np.degrees(np.arctan2(camera_offset[1], camera_offset[0]))

    # Look from the camera, its eye ten focal lengths from the box centre
    ax_ell.view_init(elev=camera_elevation, azim=camera_azimuth)
    ax_ell.set_proj_type('persp', focal_length=np.linalg.norm(camera_offset) / 10)
    ktitle('ellipsoids')

    # Display Al EFG tensors as spherical harmonics
    options_har = {'style': 'harmonics'}
    ax_har = plt.subplot(1, 2, 2, projection='3d')
    efg_display(props, ['Al'], 100, None, options_har, ax_har)

    # Camera offset from the box centre, in the box units of the drawn axes
    box_limits = np.array([ax_har.get_xlim3d(), ax_har.get_ylim3d(), ax_har.get_zlim3d()])
    camera_offset = ((camera_position - box_limits[:, 0]) / np.ptp(box_limits, axis=1) - 0.5) * ax_har.get_box_aspect()
    camera_elevation = np.degrees(np.arctan2(camera_offset[2], np.hypot(camera_offset[0], camera_offset[1])))
    camera_azimuth = np.degrees(np.arctan2(camera_offset[1], camera_offset[0]))

    # Look from the camera, its eye ten focal lengths from the box centre
    ax_har.view_init(elev=camera_elevation, azim=camera_azimuth)
    ax_har.set_proj_type('persp', focal_length=np.linalg.norm(camera_offset) / 10)
    ktitle('spherical harmonics')

    # Show the figure
    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        props_std_geom=props['std_geom'],
        props_efg_193=props['efg'][192],
        props_efg_194=props['efg'][193],
        props_efg_195=props['efg'][194],
        props_efg_196=props['efg'][195],
    )


if __name__ == '__main__':
    efg_silicate()
