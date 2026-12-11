"""
Nitrogen interstitial spin system for diamond. Syntax:

         sys, inter = diamond_n_inter(parameters)

Magnetic parameters from Felton et al., J. Phys. Condens. Matter
21, 364212 (2009), https://doi.org/10.1088/0953-8984/21/36/364212

Parameters:

    parameters is a dictionary with the following keys:

      'centre'       - 'war9' or 'war10'

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

      'nitrogen'     - '14N' or '15N'

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_n_inter.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_n_inter.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, rotmat_align, spin


@add_citation('Felton2009a', 'Diamond interstitial nitrogen defect parameters')
def diamond_n_inter(parameters: dict) -> tuple[dict, dict]:
    """Nitrogen interstitial spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with a 'centre' key holding either 'war9' or
        'war10' -- matched case-insensitively -- an 'orientation' key
        holding '111', '110' or '100', the crystal plane normal
        aligned with the magnetic field, and a 'nitrogen' key holding
        either '14N' or '15N'.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the two
        isotopes of the centre: the electron and the nitrogen nucleus.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor and the electron-nitrogen hyperfine tensor,
        both rotated into the laboratory frame.
    """

    # Check consistency
    _grumble(parameters)

    # Build the common frame
    electron = 'E'
    g_frame = _diamond_frame_xyz(
        np.array([_sind(90) * _cosd(45), _sind(90) * _sind(45), _cosd(90)]),
        np.array([_sind(180) * _cosd(45), _sind(180) * _sind(45), _cosd(180)]),
        np.array([_sind(90) * _cosd(315), _sind(90) * _sind(315), _cosd(90)]),
    )

    # Select the interstitial centre
    centre = parameters['centre'].lower()
    if centre == 'war9':
        g_matrix = g_frame @ np.diag([2.00343, 2.00272, 2.00268]) @ g_frame.T
        a_matrix = g_frame @ np.diag([8.30e6, 7.85e6, 8.17e6]) @ g_frame.T
    elif centre == 'war10':
        a_frame = _diamond_frame_xyz(
            np.array([_sind(44.8) * _cosd(45.0), _sind(44.8) * _sind(45.0), _cosd(44.8)]),
            np.array([_sind(134.8) * _cosd(45.0), _sind(134.8) * _sind(45.0), _cosd(134.8)]),
            np.array([_sind(90) * _cosd(315), _sind(90) * _sind(315), _cosd(90)]),
        )
        g_matrix = g_frame @ np.diag([2.00344, 2.00272, 2.00269]) @ g_frame.T
        a_matrix = a_frame @ np.diag([1.00e6, -1.01e6, 0.00e6]) @ a_frame.T
    else:
        raise ValueError('unknown nitrogen interstitial centre.')

    # Add the nitrogen hyperfine tensor
    # DIV: 3907f5f98a63f69ff4da7f
    if parameters['nitrogen'] == '15N':
        nucleus = {'iso': '15N', 'a_tensor': a_matrix}
    elif parameters['nitrogen'] == '14N':
        _, gamma_14n, _ = spin('14N')
        _, gamma_15n, _ = spin('15N')
        scale = gamma_14n / gamma_15n
        nucleus = {'iso': '14N', 'a_tensor': scale * a_matrix}
    else:
        raise ValueError("parameters.nitrogen must be '14N' or '15N'.")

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
    # DIV: 5dff244d689379ab38e075
    nspins = len(sys['isotopes'])
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['matrix'] = [None] * nspins
    inter['zeeman']['matrix'][0] = rot_mat @ g_matrix @ rot_mat.T
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[None] * nspins for _ in range(nspins)]
    inter['coupling']['matrix'][0][1] = rot_mat @ nucleus['a_tensor'] @ rot_mat.T

    return sys, inter


def _diamond_frame_xyz(x_axis: np.ndarray, y_axis: np.ndarray, z_axis: np.ndarray) -> np.ndarray:
    """Make a principal-axis frame from three vectors.

    Parameters
    ----------
    x_axis, y_axis, z_axis : np.ndarray
        Three-element vectors giving the frame axes in order.

    Returns
    -------
    frame : np.ndarray
        3x3 orthonormal right-handed matrix carrying the
        orthogonalised axes in its columns.
    """

    # Assemble the axes into columns
    frame = np.column_stack(
        [
            np.asarray(x_axis, dtype=float).ravel(order='F'),
            np.asarray(y_axis, dtype=float).ravel(order='F'),
            np.asarray(z_axis, dtype=float).ravel(order='F'),
        ]
    )

    # Orthogonalise the frame
    # DIV: 29fdb1bbee15507061d407
    frame, _ = np.linalg.qr(frame, mode='reduced')

    # Enforce right-handed axes
    if np.linalg.det(frame) < 0:
        frame[:, 2] = -frame[:, 2]

    return frame


def _cosd(angle: int | float | np.integer | np.floating) -> float:
    """Cosine of an argument given in degrees, mirroring MATLAB's cosd.

    MATLAB documents cosd(n*90) as exactly zero for odd integer n, where
    cos(n*pi/2) returns a value of order eps. The frame axes here are
    written with cosd(90) and cosd(180) factors, so the exactness decides
    whether the assembled columns are orthonormal to the last bit.

    Parameters
    ----------
    angle : int, float, np.integer or np.floating
        Angle in degrees.

    Returns
    -------
    float
        Cosine of the angle.
    """

    # Locate the odd integer multiples of 90 degrees, leaving non-finite angles out
    # DIV: b210252b5764bd5dcc659c
    angle = float(angle)
    if np.isfinite(angle):
        quadrants = angle / 90.0
        rounded = np.round(quadrants)
        if (quadrants == rounded) and (np.mod(rounded, 2.0) == 1.0):
            # Force the documented exact zero
            return 0.0

    # Take the cosine of the angle converted to radians
    return float(np.cos(np.deg2rad(angle)))


def _sind(angle: int | float | np.integer | np.floating) -> float:
    """Sine of an argument given in degrees, mirroring MATLAB's sind.

    MATLAB documents sind(n*180) as exactly zero for integer n, where
    sin(n*pi) returns a value of order eps. The y-axis of the common frame
    is built entirely from sind(180) factors, so the exactness decides
    whether its in-plane components vanish.

    Parameters
    ----------
    angle : int, float, np.integer or np.floating
        Angle in degrees.

    Returns
    -------
    float
        Sine of the angle.
    """

    # Locate the integer multiples of 180 degrees, leaving non-finite angles out
    # DIV: b210252b5764bd5dcc659c
    angle = float(angle)
    if np.isfinite(angle):
        half_turns = angle / 180.0
        if half_turns == np.round(half_turns):
            # Force the documented exact zero
            return 0.0

    # Take the sine of the angle converted to radians
    return float(np.sin(np.deg2rad(angle)))


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_n_inter inputs.

    Parameters
    ----------
    parameters : dict
        Must carry 'centre', 'orientation' and 'nitrogen' string keys.
        Only 'nitrogen' has its value gated here, to '14N' or '15N';
        'centre' and 'orientation' are checked for type alone and an
        unknown value is caught by the body.
    """

    # The parameter container must be a structure
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a structure.')

    # The centre must be present and must be a string
    if 'centre' not in parameters:
        raise ValueError('parameters.centre field is required.')
    if not isinstance(parameters['centre'], str):
        raise ValueError('parameters.centre must be a character string.')

    # The orientation must be present and must be a string
    if 'orientation' not in parameters:
        raise ValueError('parameters.orientation field is required.')
    if not isinstance(parameters['orientation'], str):
        raise ValueError('parameters.orientation must be a character string.')

    # The nitrogen isotope must be present, must be a string, and must be one of two names
    if 'nitrogen' not in parameters:
        raise ValueError('parameters.nitrogen field is required.')
    if not isinstance(parameters['nitrogen'], str):
        raise ValueError('parameters.nitrogen must be a character string.')
    if parameters['nitrogen'] not in ('14N', '15N'):
        raise ValueError("parameters.nitrogen must be '14N' or '15N'.")
