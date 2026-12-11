"""
Cobalt-related defect spin system for diamond. Syntax:

         sys, inter = diamond_co(parameters)

Magnetic parameters from Nadolinny et al., Crystals 7, 237 (2017),
https://doi.org/10.3390/cryst7080237

Parameters:

    parameters is a dictionary with the following keys:

      'centre'       - 'o4' or 'nlo2'

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_co.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_co.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, rotmat_align, spin


@add_citation('Nadolinny2017', 'Diamond split-vacancy defect spin parameters')
def diamond_co(parameters: dict) -> tuple[dict, dict]:
    """Cobalt-related defect spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with a 'centre' key holding either 'o4' or 'nlo2',
        and an 'orientation' key holding '111', '110' or '100' -- the
        crystal plane normal aligned with the magnetic field.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the two
        isotopes of the centre: the electron and the cobalt nucleus.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor and the electron-cobalt hyperfine tensor,
        both rotated into the laboratory frame.
    """

    # Check consistency
    _grumble(parameters)

    # Set field-unit conversion constants
    _, gamma_electron, _ = spin('E')
    hz_per_mt = abs(gamma_electron) / (2 * np.pi) * 1e-3

    # Select the cobalt centre
    centre = parameters['centre'].lower()
    electron = 'E'

    # Get cobalt centre table data
    if centre == 'o4':
        g_vals = np.array([2.3463, 1.8438, 1.7045])
        a_co = np.array([8.86, 6.43, 5.82])
        alpha_deg = 29.0
    elif centre == 'nlo2':
        g_vals = np.array([2.3277, 1.7982, 1.7149])
        a_co = np.array([8.24, 6.57, 5.76])
        alpha_deg = 28.0
    else:
        raise ValueError('unknown cobalt centre.')

    # Assemble the cobalt principal-axis frame
    # DIV: 1139d9216f9c3e80923e52
    y_axis = np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0)
    x_base = np.array([1.0, 0.0, 0.0])
    z_base = np.cross(x_base, y_axis)
    x_axis = np.cos(np.deg2rad(alpha_deg)) * x_base + np.sin(np.deg2rad(alpha_deg)) * z_base
    z_axis = np.cross(x_axis, y_axis)
    frame = np.column_stack([x_axis, y_axis, z_axis])

    # Orthogonalise the frame
    # DIV: 178e4e55c4936046442cfc
    frame, _ = np.linalg.qr(frame, mode='reduced')

    # Enforce right-handed axes
    if np.linalg.det(frame) < 0:
        frame[:, 2] = -frame[:, 2]

    # Build electron and cobalt tensors
    g_matrix = frame @ np.diag(g_vals) @ frame.T
    nucleus = {'iso': '59Co', 'a_tensor': frame @ np.diag(a_co * hz_per_mt) @ frame.T}

    # Build the crystal orientation rotation
    if parameters['orientation'] == '111':
        rot_mat = rotmat_align(np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]))
    elif parameters['orientation'] == '110':
        rot_mat = rotmat_align(np.array([1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    elif parameters['orientation'] == '100':
        rot_mat = rotmat_align(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    else:
        raise ValueError('unknown orientation specification.')

    # Build the Spinach system structure
    sys: dict = {}
    sys['isotopes'] = [electron, nucleus['iso']]

    # Build the Spinach interaction structure
    # DIV: d0b7ec5b4e2e351e022167
    nspins = len(sys['isotopes'])
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['matrix'] = [None] * nspins
    inter['zeeman']['matrix'][0] = rot_mat @ g_matrix @ rot_mat.T
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[None] * nspins for _ in range(nspins)]
    inter['coupling']['matrix'][0][1] = rot_mat @ nucleus['a_tensor'] @ rot_mat.T

    return sys, inter


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_co inputs.

    Parameters
    ----------
    parameters : dict
        Must carry a 'centre' key ('o4' or 'nlo2', matched case-
        insensitively) and an 'orientation' key ('111', '110' or
        '100', matched case-sensitively).
    """

    # The parameter container must be a structure
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a structure.')

    # The cobalt centre must be present, must be a string, and must be one of two names
    if 'centre' not in parameters:
        raise ValueError('parameters.centre field is required.')
    if not isinstance(parameters['centre'], str):
        raise ValueError('parameters.centre must be a character string.')
    if parameters['centre'].lower() not in ('o4', 'nlo2'):
        raise ValueError("parameters.centre must be 'o4' or 'nlo2'.")

    # The orientation must be present, must be a string, and must be one of three names
    if 'orientation' not in parameters:
        raise ValueError('parameters.orientation field is required.')
    if not isinstance(parameters['orientation'], str):
        raise ValueError('parameters.orientation must be a character string.')
    if parameters['orientation'] not in ('111', '110', '100'):
        raise ValueError("parameters.orientation must be '111', '110', or '100'.")
