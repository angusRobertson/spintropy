"""
Example of proton hyperfine tensor visualisation for
copper porphyrine. ORCA log is parsed.

Translated from hfc_porphyrine.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations


import matplotlib.pyplot as plt
import numpy as np

from spintropy.demodata import demodata_path
from spintropy import hfc_display, kfigure, ktitle, oparse, scale_figure, spinach_capture


def hfc_porphyrine():
    """Proton hyperfine tensor visualisation for copper porphyrine.

    Parses an ORCA output file and displays proton hyperfine
    coupling tensors in both ellipsoid and spherical harmonic
    representations.
    """

    # Read the ORCA log
    props = oparse(demodata_path('gaussian', 'porphyrine.out'))

    # Camera position of both panels, in Angstroms
    camera_position = np.array([40.0, 40.0, 40.0])

    # Open one figure for both panels
    kfigure()

    # Display 1H HFC tensors as ellipsoids
    options_ell = {'style': 'ellipsoids'}
    ax_ell = plt.subplot(1, 2, 1, projection='3d')
    hfc_display(props, ['H'], 2.0, None, options_ell, ax_ell)

    # Camera offset from the box centre, in the box units of the drawn axes
    box_limits = np.array([ax_ell.get_xlim3d(), ax_ell.get_ylim3d(), ax_ell.get_zlim3d()])
    camera_offset = ((camera_position - box_limits[:, 0]) / np.ptp(box_limits, axis=1) - 0.5) * ax_ell.get_box_aspect()
    camera_elevation = np.degrees(np.arctan2(camera_offset[2], np.hypot(camera_offset[0], camera_offset[1])))
    camera_azimuth = np.degrees(np.arctan2(camera_offset[1], camera_offset[0]))

    # Look from the camera, its eye ten focal lengths from the box centre
    ax_ell.view_init(elev=camera_elevation, azim=camera_azimuth)
    ax_ell.set_proj_type('persp', focal_length=np.linalg.norm(camera_offset) / 10)
    ktitle('ellipsoids')

    # Display 1H HFC tensors as spherical harmonics
    options_har = {'style': 'harmonics'}
    ax_har = plt.subplot(1, 2, 2, projection='3d')
    hfc_display(props, ['H'], 2.0, None, options_har, ax_har)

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
        props_hfc_full_matrix_26=props['hfc']['full']['matrix'][25],
        props_hfc_full_matrix_27=props['hfc']['full']['matrix'][26],
        props_hfc_full_matrix_28=props['hfc']['full']['matrix'][27],
        props_hfc_full_matrix_29=props['hfc']['full']['matrix'][28],
        props_hfc_full_matrix_30=props['hfc']['full']['matrix'][29],
        props_hfc_full_matrix_31=props['hfc']['full']['matrix'][30],
        props_hfc_full_matrix_32=props['hfc']['full']['matrix'][31],
        props_hfc_full_matrix_33=props['hfc']['full']['matrix'][32],
        props_hfc_full_matrix_34=props['hfc']['full']['matrix'][33],
        props_hfc_full_matrix_35=props['hfc']['full']['matrix'][34],
        props_hfc_full_matrix_36=props['hfc']['full']['matrix'][35],
        props_hfc_full_matrix_37=props['hfc']['full']['matrix'][36],
    )


if __name__ == '__main__':
    hfc_porphyrine()
