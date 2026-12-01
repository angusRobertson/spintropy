"""
Example of shielding tensor visualisation for a peptide
bond. Gaussian log is parsed.

Note: antisymmetric components of the shielding ten-
      sors are ignored.

Translated from cst_peptide_bond.m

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


def cst_peptide_bond():
    """Chemical shielding tensor visualisation for a peptide bond.

    Parses an alanine Gaussian log and displays 13C, 1H, and
    15N chemical shielding tensors using spherical harmonics.
    """

    # Read the Gaussian log
    props = gparse(demodata_path('gaussian', 'amino_acids', 'ala.log'))

    # Visualisation options
    options = {'style': 'harmonics'}

    # Camera position of every panel, in Angstroms
    # DIV: 31784347b06e0b0657af5a
    camera_position = np.array([40.0, 40.0, 40.0])

    # Open one figure for the three panels
    kfigure()
    scale_figure(np.array([2.0, 1.0]))

    # Display 13C chemical shielding tensors
    ax_c = plt.subplot(1, 3, 1, projection='3d')
    cst_display(props, ['C'], 0.01, None, options, ax_c)

    # Camera offset from the box centre, in the box units of the drawn axes
    box_limits = np.array([ax_c.get_xlim3d(), ax_c.get_ylim3d(), ax_c.get_zlim3d()])
    camera_offset = ((camera_position - box_limits[:, 0]) / np.ptp(box_limits, axis=1) - 0.5) * ax_c.get_box_aspect()
    camera_elevation = np.degrees(np.arctan2(camera_offset[2], np.hypot(camera_offset[0], camera_offset[1])))
    camera_azimuth = np.degrees(np.arctan2(camera_offset[1], camera_offset[0]))

    # Look from the camera, its eye ten focal lengths from the box centre
    ax_c.view_init(elev=camera_elevation, azim=camera_azimuth)
    ax_c.set_proj_type('persp', focal_length=np.linalg.norm(camera_offset) / 10)
    ktitle(r'$^{13}$C CST')

    # Display 1H chemical shielding tensors
    ax_h = plt.subplot(1, 3, 2, projection='3d')
    cst_display(props, ['H'], 0.05, None, options, ax_h)

    # Camera offset from the box centre, in the box units of the drawn axes
    box_limits = np.array([ax_h.get_xlim3d(), ax_h.get_ylim3d(), ax_h.get_zlim3d()])
    camera_offset = ((camera_position - box_limits[:, 0]) / np.ptp(box_limits, axis=1) - 0.5) * ax_h.get_box_aspect()
    camera_elevation = np.degrees(np.arctan2(camera_offset[2], np.hypot(camera_offset[0], camera_offset[1])))
    camera_azimuth = np.degrees(np.arctan2(camera_offset[1], camera_offset[0]))

    # Look from the camera, its eye ten focal lengths from the box centre
    ax_h.view_init(elev=camera_elevation, azim=camera_azimuth)
    ax_h.set_proj_type('persp', focal_length=np.linalg.norm(camera_offset) / 10)
    ktitle(r'$^{1}$H CST')

    # Display 15N chemical shielding tensors
    ax_n = plt.subplot(1, 3, 3, projection='3d')
    cst_display(props, ['N'], 0.01, None, options, ax_n)

    # Camera offset from the box centre, in the box units of the drawn axes
    box_limits = np.array([ax_n.get_xlim3d(), ax_n.get_ylim3d(), ax_n.get_zlim3d()])
    camera_offset = ((camera_position - box_limits[:, 0]) / np.ptp(box_limits, axis=1) - 0.5) * ax_n.get_box_aspect()
    camera_elevation = np.degrees(np.arctan2(camera_offset[2], np.hypot(camera_offset[0], camera_offset[1])))
    camera_azimuth = np.degrees(np.arctan2(camera_offset[1], camera_offset[0]))

    # Look from the camera, its eye ten focal lengths from the box centre
    ax_n.view_init(elev=camera_elevation, azim=camera_azimuth)
    ax_n.set_proj_type('persp', focal_length=np.linalg.norm(camera_offset) / 10)
    ktitle(r'$^{15}$N CST')

    # Show the figure
    plt.show()

    # Record the outputs for parity comparison
    spinach_capture(
        props_std_geom=props['std_geom'],
        props_cst_1=props['cst'][0],
        props_cst_3=props['cst'][2],
        props_cst_4=props['cst'][3],
        props_cst_5=props['cst'][4],
        props_cst_6=props['cst'][5],
        props_cst_7=props['cst'][6],
        props_cst_8=props['cst'][7],
        props_cst_9=props['cst'][8],
        props_cst_10=props['cst'][9],
        props_cst_11=props['cst'][10],
        props_cst_12=props['cst'][11],
        props_cst_13=props['cst'][12],
        props_cst_15=props['cst'][14],
        props_cst_16=props['cst'][15],
        props_cst_17=props['cst'][16],
        props_cst_18=props['cst'][17],
        props_cst_19=props['cst'][18],
        props_cst_20=props['cst'][19],
        props_cst_21=props['cst'][20],
        props_cst_22=props['cst'][21],
    )


if __name__ == '__main__':
    cst_peptide_bond()
