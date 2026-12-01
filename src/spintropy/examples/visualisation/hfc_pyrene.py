"""
Example of carbon hyperfine tensor visualisation for
pyrene cation radical. Gaussian log is parsed.

Translated from hfc_pyrene.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations


import matplotlib.pyplot as plt
import numpy as np

from spintropy.demodata import demodata_path
from spintropy import gparse, hfc_display, kfigure, ktitle, scale_figure, spinach_capture


def hfc_pyrene():
    """Carbon hyperfine tensor visualisation for pyrene cation radical.

    Parses a Gaussian log and displays carbon hyperfine coupling
    tensors in both ellipsoid and spherical harmonic representations.
    """

    # Read the Gaussian log
    props = gparse(demodata_path('gaussian', 'pyrene_cation.log'))

    # Camera position of both panels, in Angstroms
    camera_position = np.array([40.0, 40.0, 40.0])

    # Open one figure for both panels
    kfigure()

    # Display 13C HFC tensors as ellipsoids
    options_ell = {'style': 'ellipsoids'}
    ax_ell = plt.subplot(1, 2, 1, projection='3d')
    hfc_display(props, ['C'], 0.2, None, options_ell, ax_ell)

    # Camera offset from the box centre, in the box units of the drawn axes
    box_limits = np.array([ax_ell.get_xlim3d(), ax_ell.get_ylim3d(), ax_ell.get_zlim3d()])
    camera_offset = ((camera_position - box_limits[:, 0]) / np.ptp(box_limits, axis=1) - 0.5) * ax_ell.get_box_aspect()
    camera_elevation = np.degrees(np.arctan2(camera_offset[2], np.hypot(camera_offset[0], camera_offset[1])))
    camera_azimuth = np.degrees(np.arctan2(camera_offset[1], camera_offset[0]))

    # Look from the camera, its eye ten focal lengths from the box centre
    ax_ell.view_init(elev=camera_elevation, azim=camera_azimuth)
    ax_ell.set_proj_type('persp', focal_length=np.linalg.norm(camera_offset) / 10)
    ktitle('ellipsoids')

    # Display 13C HFC tensors as spherical harmonics
    options_har = {'style': 'harmonics'}
    ax_har = plt.subplot(1, 2, 2, projection='3d')
    hfc_display(props, ['C'], 0.2, None, options_har, ax_har)

    # Camera offset from the box centre, in the box units of the drawn axes
    box_limits = np.array([ax_har.get_xlim3d(), ax_har.get_ylim3d(), ax_har.get_zlim3d()])
    camera_offset = ((camera_position - box_limits[:, 0]) / np.ptp(box_limits, axis=1) - 0.5) * ax_har.get_box_aspect()
    camera_elevation = np.degrees(np.arctan2(camera_offset[2], np.hypot(camera_offset[0], camera_offset[1])))
    camera_azimuth = np.degrees(np.arctan2(camera_offset[1], camera_offset[0]))

    # Look from the camera, its eye ten focal lengths from the box centre
    ax_har.view_init(elev=camera_elevation, azim=camera_azimuth)
    ax_har.set_proj_type('persp', focal_length=np.linalg.norm(camera_offset) / 10)
    ktitle('spherical harmonics')

    # Scale the figure
    scale_figure(np.array([1.875, 1.125]))

    # Show the figure
    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        props_std_geom=props['std_geom'],
        props_hfc_full_matrix_1=props['hfc']['full']['matrix'][0],
        props_hfc_full_matrix_2=props['hfc']['full']['matrix'][1],
        props_hfc_full_matrix_3=props['hfc']['full']['matrix'][2],
        props_hfc_full_matrix_4=props['hfc']['full']['matrix'][3],
        props_hfc_full_matrix_5=props['hfc']['full']['matrix'][4],
        props_hfc_full_matrix_6=props['hfc']['full']['matrix'][5],
        props_hfc_full_matrix_7=props['hfc']['full']['matrix'][6],
        props_hfc_full_matrix_8=props['hfc']['full']['matrix'][7],
        props_hfc_full_matrix_9=props['hfc']['full']['matrix'][8],
        props_hfc_full_matrix_10=props['hfc']['full']['matrix'][9],
        props_hfc_full_matrix_11=props['hfc']['full']['matrix'][10],
        props_hfc_full_matrix_13=props['hfc']['full']['matrix'][12],
        props_hfc_full_matrix_14=props['hfc']['full']['matrix'][13],
        props_hfc_full_matrix_15=props['hfc']['full']['matrix'][14],
        props_hfc_full_matrix_16=props['hfc']['full']['matrix'][15],
        props_hfc_full_matrix_17=props['hfc']['full']['matrix'][16],
    )


if __name__ == '__main__':
    hfc_pyrene()
