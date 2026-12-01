"""
Example of carbon shielding tensor visualisation for
strychnine molecule. Gaussian log is parsed.

Note: antisymmetric components of the shielding ten-
      sors are ignored.

Translated from cst_strychnine.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations


import matplotlib.pyplot as plt
import numpy as np

from spintropy.demodata import demodata_path
from spintropy import cst_display, gparse, kfigure, ktitle, scale_figure, spinach_capture


def cst_strychnine():
    """Carbon chemical shielding tensor visualisation for strychnine.

    Parses a strychnine Gaussian log and displays 13C chemical
    shielding tensors in both ellipsoid and spherical harmonic
    representations.
    """

    # Read the Gaussian log
    props = gparse(demodata_path('gaussian', 'strychnine.log'))

    # Camera position of both panels, in Angstroms
    camera_position = np.array([40.0, 40.0, 40.0])

    # Open one figure for both panels
    kfigure()

    # Display 13C CST as ellipsoids
    options_ell = {'style': 'ellipsoids'}
    ax_ell = plt.subplot(1, 2, 1, projection='3d')
    cst_display(props, ['C'], 0.005, None, options_ell, ax_ell)

    # Camera offset from the box centre, in the box units of the drawn axes
    # DIV: 88de789de7e332ccd121c2
    box_limits = np.array([ax_ell.get_xlim3d(), ax_ell.get_ylim3d(), ax_ell.get_zlim3d()])
    camera_offset = ((camera_position - box_limits[:, 0]) / np.ptp(box_limits, axis=1) - 0.5) * ax_ell.get_box_aspect()
    camera_elevation = np.degrees(np.arctan2(camera_offset[2], np.hypot(camera_offset[0], camera_offset[1])))
    camera_azimuth = np.degrees(np.arctan2(camera_offset[1], camera_offset[0]))

    # Look from the camera, its eye ten focal lengths from the box centre
    ax_ell.view_init(elev=camera_elevation, azim=camera_azimuth)
    ax_ell.set_proj_type('persp', focal_length=np.linalg.norm(camera_offset) / 10)
    ktitle('ellipsoids')

    # Display 13C CST as spherical harmonics
    options_har = {'style': 'harmonics'}
    ax_har = plt.subplot(1, 2, 2, projection='3d')
    cst_display(props, ['C'], 0.01, None, options_har, ax_har)

    # Camera offset from the box centre, in the box units of the drawn axes
    # DIV: 88de789de7e332ccd121c2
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
        props_cst_1=props['cst'][0],
        props_cst_2=props['cst'][1],
        props_cst_3=props['cst'][2],
        props_cst_4=props['cst'][3],
        props_cst_5=props['cst'][4],
        props_cst_6=props['cst'][5],
        props_cst_8=props['cst'][7],
        props_cst_9=props['cst'][8],
        props_cst_10=props['cst'][9],
        props_cst_11=props['cst'][10],
        props_cst_12=props['cst'][11],
        props_cst_13=props['cst'][12],
        props_cst_14=props['cst'][13],
        props_cst_15=props['cst'][14],
        props_cst_16=props['cst'][15],
        props_cst_17=props['cst'][16],
        props_cst_18=props['cst'][17],
        props_cst_20=props['cst'][19],
        props_cst_21=props['cst'][20],
        props_cst_22=props['cst'][21],
        props_cst_23=props['cst'][22],
    )


if __name__ == '__main__':
    cst_strychnine()
