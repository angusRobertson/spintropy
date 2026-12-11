"""
N2V- spin system for diamond. Syntax:

         sys, inter = diamond_n2vm(parameters)

Magnetic parameters from Green et al., Phys. Rev. B 92,
165204 (2015), https://doi.org/10.1103/PhysRevB.92.165204

Parameters:

    parameters is a dictionary with the following required keys:

      'nitrogen'     - '14N' or '15N'

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

      'include_13c'  - include reported 13C hyperfine couplings,
                       True or False

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_n2vm.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_n2vm.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, anax2dcm, mat2ias, rotmat_align, spin, zfs2mat


@add_citation('Green2015', 'Diamond N2V defect spin parameters')
def diamond_n2vm(parameters: dict) -> tuple[dict, dict]:
    """N2V- spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with a 'nitrogen' key holding '14N' or '15N', an
        'orientation' key holding '111', '110' or '100' -- the crystal
        plane normal aligned with the magnetic field -- and an
        'include_13c' key holding a logical flag that switches the two
        reported nearest-neighbour 13C hyperfine couplings on or off.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the electron,
        the two symmetry-related nitrogen nuclei and, when requested,
        the two reported nearest-neighbour 13C nuclei.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor, the electron-nucleus hyperfine tensors and,
        for 14N, the nuclear quadrupolar tensors, all rotated into the
        laboratory frame.
    """

    # Check consistency
    _grumble(parameters)

    # Take the carbon inclusion flag as a plain bool, unwrapping a size-one array
    # DIV: 1cbdd1ecb7adc37da0dd55
    include_13c = bool(np.asarray(parameters['include_13c']).item())

    # Build the reported frames
    c2_rot = anax2dcm(np.array([0.0, 0.0, 1.0]), np.pi)
    g_frame = _diamond_frame_xyz(np.array([1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, -1.0, 0.0]))
    n_frame = anax2dcm(np.array([1.0, -1.0, 0.0]), -3.5 * np.pi / 180) @ _diamond_frame_xyz(
        np.array([1.0, 1.0, -2.0]), np.array([1.0, 1.0, 1.0]), np.array([1.0, -1.0, 0.0])
    )

    # Orthogonalise the carbon hyperfine frame axes
    x_axis = np.array([-1.0, -1.0, 0.0])
    x_axis = x_axis / np.linalg.norm(x_axis, 2)
    z_axis = np.array([-1.0, 1.0, 1.0])
    z_axis = z_axis - x_axis * np.dot(x_axis, z_axis)
    z_axis = z_axis / np.linalg.norm(z_axis, 2)
    y_axis = np.cross(z_axis, x_axis)
    c_frame = anax2dcm(np.array([-1.0, -1.0, 0.0]), 2.0 * np.pi / 180) @ _diamond_frame_xyz(x_axis, y_axis, z_axis)

    # Build the electron tensors
    electron = 'E'
    g_matrix = g_frame @ np.diag([2.00345, 2.00274, 2.00271]) @ g_frame.T
    nuclei: list[dict] = []

    # Add nitrogen tensors
    # DIV: 5f96d51de4a475fa283459
    if parameters['nitrogen'] == '15N':
        nuclei.append({'iso': '15N', 'a_tensor': n_frame @ np.diag([3.47e6, 4.51e6, 4.09e6]) @ n_frame.T})
        nuclei.append(
            {
                'iso': '15N',
                'a_tensor': (c2_rot @ n_frame) @ np.diag([3.47e6, 4.51e6, 4.09e6]) @ (c2_rot @ n_frame).T,
            }
        )

    elif parameters['nitrogen'] == '14N':
        # Scale the reported 15N hyperfine couplings to the 14N magnetogyric ratio
        # DIV: affc5eff4dbc569964b501
        _, gamma_14n, _ = spin('14N')
        _, gamma_15n, _ = spin('15N')
        scale = gamma_14n / gamma_15n

        # Set the trigonal quadrupolar principal-axis frame
        q_frame = np.array(
            [
                [-1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
                [1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
                [0, 2 / np.sqrt(6), 1 / np.sqrt(3)],
            ]
        )

        # Build the hyperfine and quadrupolar tensors of both nitrogen sites
        nuclei.append(
            {
                'iso': '14N',
                'a_tensor': scale * (n_frame @ np.diag([3.47e6, 4.51e6, 4.09e6]) @ n_frame.T),
                'q_tensor': q_frame @ zfs2mat(-5.0e6, 0, 0, 0, 0) @ q_frame.T,
            }
        )
        nuclei.append(
            {
                'iso': '14N',
                'a_tensor': scale * ((c2_rot @ n_frame) @ np.diag([3.47e6, 4.51e6, 4.09e6]) @ (c2_rot @ n_frame).T),
                'q_tensor': (c2_rot @ q_frame) @ zfs2mat(-5.0e6, 0, 0, 0, 0) @ (c2_rot @ q_frame).T,
            }
        )

    else:
        raise ValueError("parameters.nitrogen must be '14N' or '15N'.")

    # Add reported nearest-neighbour carbons
    if include_13c:
        nuclei.append({'iso': '13C', 'a_tensor': c_frame @ np.diag([202.3e6, 202.3e6, 317.5e6]) @ c_frame.T})
        nuclei.append(
            {
                'iso': '13C',
                'a_tensor': (c2_rot @ c_frame) @ np.diag([202.3e6, 202.3e6, 317.5e6]) @ (c2_rot @ c_frame).T,
            }
        )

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
    # DIV: f7b2d6ff0c8e39b21ce6d4
    nspins = len(sys['isotopes'])
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['matrix'] = [None] * nspins
    inter['zeeman']['matrix'][0] = rot_mat @ g_matrix @ rot_mat.T
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[None] * nspins for _ in range(nspins)]

    # Rotate the nuclear tensors into the laboratory frame
    for n in range(len(nuclei)):
        # Place the hyperfine tensor on the electron-nucleus off-diagonal
        if 'a_tensor' in nuclei[n] and np.linalg.norm(nuclei[n]['a_tensor'], 2) > 0:
            inter['coupling']['matrix'][0][n + 1] = rot_mat @ nuclei[n]['a_tensor'] @ rot_mat.T

        # Keep the traceless symmetric part of the quadrupolar tensor
        # DIV: 43ba279c5441a610bc45e7
        if 'q_tensor' in nuclei[n] and nuclei[n]['q_tensor'] is not None:
            _, _, nqi = mat2ias(rot_mat @ nuclei[n]['q_tensor'] @ rot_mat.T)
            inter['coupling']['matrix'][n + 1][n + 1] = nqi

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
            np.asarray(x_axis, dtype=float).ravel(),
            np.asarray(y_axis, dtype=float).ravel(),
            np.asarray(z_axis, dtype=float).ravel(),
        ]
    )

    # Orthogonalise the frame
    # DIV: 981fee28e36bab06d918ad
    frame, _ = np.linalg.qr(frame, mode='reduced')

    # Enforce right-handed axes
    if np.linalg.det(frame) < 0:
        frame[:, 2] = -frame[:, 2]

    return frame


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_n2vm inputs.

    Parameters
    ----------
    parameters : dict
        Must carry an 'orientation' key ('111', '110' or '100'), a
        'nitrogen' key ('14N' or '15N') and an 'include_13c' key
        holding a logical scalar. All three are matched
        case-sensitively.
    """

    # The parameter container must be a structure
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a structure.')

    # The orientation field is required
    if 'orientation' not in parameters:
        raise ValueError('parameters.orientation field is required.')

    # The nitrogen isotope field is required
    if 'nitrogen' not in parameters:
        raise ValueError('parameters.nitrogen field is required.')

    # The carbon inclusion field is required
    if 'include_13c' not in parameters:
        raise ValueError('parameters.include_13c field is required.')

    # The orientation must be a string naming one of three crystal planes
    if not isinstance(parameters['orientation'], str):
        raise ValueError('parameters.orientation must be a character string.')
    if parameters['orientation'] not in ('111', '110', '100'):
        raise ValueError("parameters.orientation must be '111', '110', or '100'.")

    # The nitrogen isotope must be a string naming one of two isotopes
    if not isinstance(parameters['nitrogen'], str):
        raise ValueError('parameters.nitrogen must be a character string.')
    if parameters['nitrogen'] not in ('14N', '15N'):
        raise ValueError("parameters.nitrogen must be '14N' or '15N'.")

    # The carbon inclusion flag must be one boolean: a bool, or a size-one
    # boolean array; an integer is rejected, whatever its value
    include_13c = parameters['include_13c']
    is_logical = isinstance(include_13c, (bool, np.bool_)) or (
        isinstance(include_13c, np.ndarray) and np.issubdtype(include_13c.dtype, np.bool_)
    )
    if not is_logical or np.size(include_13c) != 1:
        raise ValueError('parameters.include_13c must be a logical scalar.')
