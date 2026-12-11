"""
Titanium-related defect spin system for diamond. Syntax:

         sys, inter = diamond_ti(parameters)

Magnetic parameters from Nadolinny et al., Crystals 7, 237 (2017),
https://doi.org/10.3390/cryst7080237

Parameters:

    parameters is a dictionary with the following keys:

      'centre'       - 'n3' or 'ok1'

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

      'titanium'     - titanium isotope label, or 'none'

      'n_13c'        - number of reported 13C hyperfine couplings
                       to include, from 0 to 2; applies only to OK1

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_ti.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_ti.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, rotmat_align, spin


@add_citation('Nadolinny2017', 'Diamond split-vacancy defect spin parameters')
def diamond_ti(parameters: dict) -> tuple[dict, dict]:
    """Titanium-related defect spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with a 'centre' key holding either 'n3' or 'ok1', an
        'orientation' key holding '111', '110' or '100' -- the crystal
        plane normal aligned with the magnetic field -- a 'titanium' key
        naming the titanium isotope label or 'none', and, for the OK1
        centre only, an 'n_13c' key giving the number of reported 13C
        hyperfine couplings to include, from 0 to 2.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the electron of
        the centre, the nitrogen nucleus, and any titanium and carbon
        nuclei the centre tables report.
    inter : dict
        Spinach interaction specification structure, carrying the electron
        g-tensor and the electron-nuclear hyperfine tensors, all rotated
        into the laboratory frame.
    """

    # Check consistency
    _grumble(parameters)

    # Set irrelevant carbon count to zero
    # DIV: a0721e8ff192de587ae639
    if parameters['centre'].lower() != 'ok1':
        n_13c = 0
    else:
        n_13c = int(np.asarray(parameters['n_13c']).item())

    # Set field-unit conversion constants
    _, gamma_electron, _ = spin('E')
    hz_per_mt = abs(gamma_electron) / (2 * np.pi) * 1e-3

    # Select the titanium centre
    centre = parameters['centre'].lower()
    electron = 'E'
    nuclei: list[dict] = []

    # Select centre-specific magnetic parameters
    if centre == 'n3':
        g_vals = np.array([2.0022, 2.0025, 2.0020])
        a_nitrogen = np.array([0.11, 0.15, 0.11])
        a_titanium = np.array([0.28, 0.40, 0.28])
        g_alpha_deg = 32.0
        a_alpha_deg = 26.0
    elif centre == 'ok1':
        g_vals = np.array([2.0031, 2.0019, 2.0025])
        a_nitrogen = np.array([0.55, 0.77, 0.54])
        a_titanium = np.array([0.06, 0.06, 0.06])
        g_alpha_deg = 40.0
        a_alpha_deg = 20.0
    else:
        raise ValueError('unknown titanium centre.')

    # Build the g-tensor and hyperfine principal-axis frames
    g_frame = _diamond_frame_alpha(g_alpha_deg)
    a_frame = _diamond_frame_alpha(a_alpha_deg)
    g_matrix = g_frame @ np.diag(g_vals) @ g_frame.T

    # Add the nitrogen hyperfine tensor
    # DIV: ab4f00cecaf5caceb15d2a
    nuclei.append({'iso': '14N', 'a_tensor': a_frame @ np.diag(a_nitrogen * hz_per_mt) @ a_frame.T})

    # Add the titanium isotope if requested
    titanium = parameters['titanium']
    if titanium != 'none':
        nuclei.append({'iso': titanium, 'a_tensor': a_frame @ np.diag(a_titanium * hz_per_mt) @ a_frame.T})

    # Add reported OK1 nearest-neighbour carbons
    if centre == 'ok1' and n_13c > 0:
        carbon_frames = [
            _diamond_frame_xz(np.array([1.0, 1.0, 0.0]), np.array([1.0, -1.0, -1.0])),
            _diamond_frame_xz(np.array([1.0, 1.0, 0.0]), np.array([-1.0, 1.0, -1.0])),
        ]
        for n in range(n_13c):
            carbon_eigs = np.array([2.62, 2.62, 4.38]) * hz_per_mt
            carbon_a_tensor = carbon_frames[n] @ np.diag(carbon_eigs) @ carbon_frames[n].T
            nuclei.append({'iso': '13C', 'a_tensor': carbon_a_tensor})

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
    sys['isotopes'] = [electron] + [nucleus['iso'] for nucleus in nuclei]

    # Build the Spinach interaction structure
    # DIV: 015c6dca596f2da2ece95e
    nspins = len(sys['isotopes'])
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['matrix'] = [None] * nspins
    inter['zeeman']['matrix'][0] = rot_mat @ g_matrix @ rot_mat.T
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[None] * nspins for _ in range(nspins)]

    # Rotate the hyperfine tensors into the laboratory frame
    for n in range(len(nuclei)):
        if 'a_tensor' in nuclei[n] and np.linalg.norm(nuclei[n]['a_tensor'], 2) > 0:
            inter['coupling']['matrix'][0][n + 1] = rot_mat @ nuclei[n]['a_tensor'] @ rot_mat.T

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
        3x3 orthonormal right-handed matrix carrying the orthogonalised
        axes in its columns.
    """

    # Assemble the axes into columns
    frame = np.column_stack([_as_flat_vector(x_axis), _as_flat_vector(y_axis), _as_flat_vector(z_axis)])

    # Orthogonalise the frame
    # DIV: c9335f1475c60bc48cf12e
    frame, _ = np.linalg.qr(frame, mode='reduced')

    # Enforce right-handed axes
    if np.linalg.det(frame) < 0:
        frame[:, 2] = -frame[:, 2]

    return frame


def _diamond_frame_alpha(alpha_deg: int | float | np.integer | np.floating) -> np.ndarray:
    """Frame used in the Nadolinny nickel and titanium tables.

    Parameters
    ----------
    alpha_deg : int or float
        Tilt angle in degrees, carrying the y axis away from the
        [1 1 0]/sqrt(2) direction and towards [0 0 1].

    Returns
    -------
    frame : np.ndarray
        3x3 orthonormal right-handed matrix carrying the tilted principal
        axes in its columns.
    """

    # Set the untilted axes
    x_axis = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    y_base = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    z_base = np.array([0.0, 0.0, 1.0])

    # Tilt the y axis out of the [1 1 0] direction
    # DIV: 159416989595ef8ee938f6
    y_axis = np.cos(np.deg2rad(alpha_deg)) * y_base + np.sin(np.deg2rad(alpha_deg)) * z_base

    # Close the triad
    z_axis = np.cross(x_axis, y_axis)

    return _diamond_frame_xyz(x_axis, y_axis, z_axis)


def _diamond_frame_xz(x_axis: np.ndarray, z_axis: np.ndarray) -> np.ndarray:
    """Principal-axis frame from a specified x axis and z axis.

    Parameters
    ----------
    x_axis : np.ndarray
        Three-element vector giving the frame x axis; it need not arrive
        normalised.
    z_axis : np.ndarray
        Three-element vector giving the frame z axis; it need not arrive
        normalised or orthogonal to the x axis.

    Returns
    -------
    frame : np.ndarray
        3x3 orthonormal right-handed matrix carrying the orthogonalised
        axes in its columns.
    """

    # Flatten both axes column-major
    x_axis = _as_flat_vector(x_axis)
    z_axis = _as_flat_vector(z_axis)

    # Normalise the x axis
    x_axis = x_axis / np.linalg.norm(x_axis)

    # Orthogonalise the z axis against the x axis
    z_axis = z_axis - x_axis * float(np.dot(x_axis, z_axis))

    # Normalise the orthogonalised z axis
    z_axis = z_axis / np.linalg.norm(z_axis)

    # Close the triad
    y_axis = np.cross(z_axis, x_axis)

    return _diamond_frame_xyz(x_axis, y_axis, z_axis)


def _as_flat_vector(value: np.ndarray) -> np.ndarray:
    """The input as a one-dimensional float array, flattened column-major.

    Parameters
    ----------
    value : np.ndarray
        Vector holding one of the frame axes.

    Returns
    -------
    flat : np.ndarray
        One-dimensional float copy of the input, in column-major order.
    """

    return np.reshape(np.asarray(value, dtype=float), -1, order='F')


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_ti inputs.

    Parameters
    ----------
    parameters : dict
        Must carry 'centre', 'orientation' and 'titanium' string keys. When
        the centre is 'ok1' (matched case-insensitively), 'n_13c' is also
        required and must be an integer scalar between 0 and 2; for any
        other centre a nonzero 'n_13c' is rejected.
    """

    # The parameter container must be a dict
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

    # The titanium isotope label must be present and must be a string
    if 'titanium' not in parameters:
        raise ValueError('parameters.titanium field is required.')
    if not isinstance(parameters['titanium'], str):
        raise ValueError('parameters.titanium must be a character string.')

    # The carbon count, when present, must be one real integer-valued number,
    # a size-one array included; the rounding test lets infinity through to
    # the range checks below, and rejects NaN
    if 'n_13c' in parameters:
        n_13c = parameters['n_13c']
        if not isinstance(n_13c, (int, float, np.integer, np.floating, np.ndarray)):
            raise ValueError('parameters.n_13c must be an integer scalar.')
        n_13c_array = np.asarray(n_13c)
        if (
            not np.issubdtype(n_13c_array.dtype, np.number)
            or np.issubdtype(n_13c_array.dtype, np.complexfloating)
            or n_13c_array.size != 1
            or n_13c_array.ravel()[0] != np.round(n_13c_array.ravel()[0])
        ):
            raise ValueError('parameters.n_13c must be an integer scalar.')

    # The OK1 centre requires the carbon count field
    if parameters['centre'].lower() == 'ok1' and 'n_13c' not in parameters:
        raise ValueError('parameters.n_13c field is required for OK1 centre.')

    # The OK1 carbon count must be between 0 and 2
    if parameters['centre'].lower() == 'ok1':
        n_13c_value = np.asarray(parameters['n_13c']).ravel()[0]
        if n_13c_value < 0 or n_13c_value > 2:
            raise ValueError('parameters.n_13c must be between 0 and 2.')

    # A nonzero carbon count is only supported for the OK1 centre
    if (
        parameters['centre'].lower() != 'ok1'
        and 'n_13c' in parameters
        and np.asarray(parameters['n_13c']).ravel()[0] != 0
    ):
        raise ValueError('parameters.n_13c is only supported for OK1 centre.')
