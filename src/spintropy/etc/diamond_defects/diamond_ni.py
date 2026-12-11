"""
Nickel-related defect spin system for diamond. Syntax:

         sys, inter = diamond_ni(parameters)

W8 magnetic parameters from Isoya, Kanda, Norris, Tang, and Bowman,
Phys. Rev. B 41, 3905 (1990), https://doi.org/10.1103/PhysRevB.41.3905
The W8 quartet entry assumes zero ZFS: no ZFS parameters were
reported in the cited data, and off-central transitions are treated
as unresolved rather than explicitly modelled.
Other nickel-centre table values from Nadolinny et al., Crystals
7, 237 (2017), https://doi.org/10.3390/cryst7080237
The zero-field splitting column of Table 2 of that review is in
tesla, as its header states: Nadolinny et al., Diam. Relat. Mater.
11, 627 (2002) report D = -171 GHz for NOL1 (NIRIM5), and Landolt-
Bornstein III/41A2a gives D = 31.72 GHz for AB5; both splittings
greatly exceed the 9.5 GHz X-band quantum, and the AB5 one is
below the 94 GHz W-band quantum of the shipped example.

Parameters:

    parameters is a dictionary with the following keys:

      'centre'       - 'w8', 'ne1', 'ne2', 'ne3', 'ne4', 'ne5',
                       'ne8', 'ab1', 'ab2', 'ab3', 'ab4', 'ab5',
                       'nol1', or 'nirim5'

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

      'nickel'       - '61Ni', 'none', or another nickel isotope;
                       required when 'centre' is 'w8', and ignored
                       without warning for all other centres

      'n_13c'        - number of reported 13C hyperfine couplings
                       to include, from 0 to 4; applies only to
                       W8. Carbons are placed, in the order given,
                       on the [111], [1-1-1], [-11-1], and [-1-11]
                       nearest-neighbour bonds, so a count below
                       four selects one specific isotopomer rather
                       than an average over them. That choice is
                       observable: with 'orientation'='111' the
                       [111] carbon splits by 1.339 mT and each of
                       the other three by 0.451 mT. For other
                       isotopomers, or for a mixture, request all
                       four carbons and drop or weight them in the
                       calling script

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_ni.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_ni.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, mat2ias, rotmat_align, spin, zfs2mat


@add_citation('LandoltBornstein2002', 'AB5 zero-field splitting value')
@add_citation('Isoya1990', 'Diamond nickel defect spin parameters')
@add_citation('Nadolinny2017', 'Diamond split-vacancy defect spin parameters')
@add_citation('Nadolinny2002', 'NOL1 (NIRIM5) zero-field splitting value')
def diamond_ni(parameters: dict) -> tuple[dict, dict]:
    """Nickel-related defect spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with a 'centre' key naming one of the fourteen
        tabulated nickel centres, an 'orientation' key holding '111',
        '110' or '100' -- the crystal plane normal aligned with the
        magnetic field -- and, for the W8 centre only, a 'nickel' key
        naming the nickel isotope (or 'none') and an 'n_13c' key
        giving the number of reported 13C hyperfine couplings to
        include, from 0 to 4.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the electron
        of the centre and any nuclei the centre tables report.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor, the zero-field splitting for the triplet
        centres, and the hyperfine tensors, all rotated into the
        laboratory frame.
    """

    # Check consistency
    _grumble(parameters)

    # Set irrelevant carbon count to zero
    # DIV: 7aaf57ce8c0c5ff34a8329
    if parameters['centre'].lower() != 'w8':
        n_13c = 0
    else:
        n_13c = int(np.asarray(parameters['n_13c']).item())

    # Set field-unit conversion constants
    _, gamma_electron, _ = spin('E')
    hz_per_mt = abs(gamma_electron) / (2 * np.pi) * 1e-3
    hz_per_t = abs(gamma_electron) / (2 * np.pi)

    # Select the nickel centre
    centre = parameters['centre'].lower()

    # Set the trigonal principal-axis frame
    frame_111 = np.array(
        [
            [-1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
            [1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
            [0, 2 / np.sqrt(6), 1 / np.sqrt(3)],
        ]
    )

    # Start with no nuclei and no zero-field splitting
    nuclei: list[dict] = []
    zfs: np.ndarray | None = None

    # Get the centre's electron label and tensor data
    if centre == 'w8':
        electron = 'E4'
        g_matrix = np.eye(3) * 2.032

        # Add the nickel nucleus when requested
        nickel = parameters['nickel']
        if nickel == '61Ni':
            nuclei.append({'iso': '61Ni', 'a_tensor': np.eye(3) * 0.65 * hz_per_mt})
        elif nickel != 'none':
            nuclei.append({'iso': nickel})

        # Add the requested number of 13C neighbours
        # DIV: 0ff040ca4ff88e99b358fd
        if n_13c > 0:
            # Nearest-neighbour bond directions of the Td centre
            # fmt: off
            bond_dirs = np.array([[+1.0, +1.0, +1.0],
                                  [+1.0, -1.0, -1.0],
                                  [-1.0, +1.0, -1.0],
                                  [-1.0, -1.0, +1.0]]) / np.sqrt(3)
            # fmt: on

            # Build an axial hyperfine tensor about each bond direction
            # DIV: 2a6c1f80b4d95e7c33ab04
            for n in range(n_13c):
                bond_rot_mat = rotmat_align(np.array([0.0, 0.0, 1.0]), bond_dirs[n, :])
                hfc_mat = bond_rot_mat @ np.diag(np.array([0.340, 0.340, 1.339]) * hz_per_mt) @ bond_rot_mat.T
                nuclei.append({'iso': '13C', 'a_tensor': hfc_mat})

    elif centre in ('ne1', 'ne2', 'ne3', 'ne5', 'ne8'):
        electron = 'E'

        # Get tabulated NE centre parameters
        if centre == 'ne1':
            g_vals = np.array([2.1282, 2.0070, 2.0908])
            alpha_deg = 14.0
            a_values = np.array([[2.09, 1.43, 1.45], [2.09, 1.43, 1.45]])
        elif centre == 'ne2':
            g_vals = np.array([2.1301, 2.0100, 2.0931])
            alpha_deg = 14.0
            a_values = np.array([[2.10, 1.42, 1.41], [1.87, 1.18, 1.25], [0.18, 0.35, 0.25]])
        elif centre == 'ne3':
            g_vals = np.array([2.0729, 2.0100, 2.0476])
            alpha_deg = 14.0
            a_values = np.array([[1.60, 1.24, 1.15], [0.66, 0.50, 0.50], [0.66, 0.50, 0.50]])
        elif centre == 'ne5':
            g_vals = np.array([2.0329, 2.0898, 2.0476])
            alpha_deg = 27.5
            a_values = np.array([[1.22, 0.98, 0.89], [1.22, 0.98, 0.89]])
        elif centre == 'ne8':
            g_vals = np.array([2.0439, 2.1722, 2.0476])
            alpha_deg = 27.5
            a_values = np.array([[1.14, 0.78, 0.75], [1.14, 0.78, 0.75], [1.14, 0.78, 0.75], [1.14, 0.78, 0.75]])

        # Build the Nadolinny table frame
        # DIV: 681bfa1deb26c1270e6fe2
        x_axis = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
        y_base = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
        z_base = np.array([0.0, 0.0, 1.0])
        y_axis = np.cos(np.deg2rad(alpha_deg)) * y_base + np.sin(np.deg2rad(alpha_deg)) * z_base
        z_axis = np.cross(x_axis, y_axis)
        frame = _diamond_frame_xyz(x_axis, y_axis, z_axis)

        # Build electron and nitrogen tensors
        # DIV: 0ff040ca4ff88e99b358fd
        g_matrix = frame @ np.diag(g_vals) @ frame.T
        for n in range(a_values.shape[0]):
            nuclei.append({'iso': '14N', 'a_tensor': frame @ np.diag(a_values[n, :] * hz_per_mt) @ frame.T})

    elif centre == 'ne4':
        electron = 'E'
        frame = frame_111
        g_matrix = frame @ np.diag([2.0988, 2.0988, 2.0227]) @ frame.T

    elif centre in ('ab1', 'ab2', 'ab3', 'ab4'):
        electron = 'E'

        # Get tabulated AB centre parameters
        if centre == 'ab1':
            frame = frame_111
            g_vals = np.array([2.0920, 2.0920, 2.0024])
        elif centre == 'ab2':
            frame = frame_111
            g_vals = np.array([2.0672, 2.0672, 2.0072])
        elif centre == 'ab3':
            frame = _diamond_frame_xyz(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 1.0]), np.array([0.0, -1.0, 1.0]))
            g_vals = np.array([2.1105, 2.0663, 2.0181])
        elif centre == 'ab4':
            frame = _diamond_frame_xyz(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 1.0]), np.array([0.0, -1.0, 1.0]))
            g_vals = np.array([2.0220, 2.0094, 2.0084])
        g_matrix = frame @ np.diag(g_vals) @ frame.T

    elif centre == 'ab5':
        electron = 'E3'
        frame = frame_111
        g_matrix = frame @ np.diag([2.022, 2.022, 2.037]) @ frame.T
        zfs = frame @ zfs2mat(1.132 * hz_per_t, 0, 0, 0, 0) @ frame.T

    elif centre in ('nol1', 'nirim5'):
        electron = 'E3'
        frame = frame_111
        g_matrix = frame @ np.diag([2.002, 2.002, 2.0235]) @ frame.T
        zfs = frame @ zfs2mat(-6.10 * hz_per_t, 0, 0, 0, 0) @ frame.T

    else:
        raise ValueError('unknown nickel centre.')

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
    # DIV: e8dad90681ffd9c662aa4a
    nspins = len(sys['isotopes'])
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['matrix'] = [None] * nspins
    inter['zeeman']['matrix'][0] = rot_mat @ g_matrix @ rot_mat.T
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[None] * nspins for _ in range(nspins)]

    # Keep the traceless symmetric part of the laboratory-frame ZFS
    if zfs is not None:
        _, _, zfs = mat2ias(rot_mat @ zfs @ rot_mat.T)
        inter['coupling']['matrix'][0][0] = zfs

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
    # DIV: b06b4061bda056c420b299
    frame, _ = np.linalg.qr(frame, mode='reduced')

    # Enforce right-handed axes
    if np.linalg.det(frame) < 0:
        frame[:, 2] = -frame[:, 2]

    return frame


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_ni inputs.

    Parameters
    ----------
    parameters : dict
        Must carry 'centre' and 'orientation' string keys. When the
        centre is 'w8' (matched case-insensitively), 'nickel' and
        'n_13c' are also required, and 'n_13c' must be an integer
        scalar between 0 and 4; for any other centre a nonzero
        'n_13c' is rejected.
    """

    # The parameter container must be a structure
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a structure.')

    # The centre and orientation fields are required
    for required_field in ('centre', 'orientation'):
        if required_field not in parameters:
            raise ValueError('parameters.' + required_field + ' field is required.')

    # The centre must be a string
    if not isinstance(parameters['centre'], str):
        raise ValueError('parameters.centre must be a character string.')

    # The orientation must be a string
    if not isinstance(parameters['orientation'], str):
        raise ValueError('parameters.orientation must be a character string.')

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

    # The W8 centre requires the nickel isotope field
    if parameters['centre'].lower() == 'w8' and 'nickel' not in parameters:
        raise ValueError('parameters.nickel field is required for W8 centre.')

    # The W8 centre requires the carbon count field
    if parameters['centre'].lower() == 'w8' and 'n_13c' not in parameters:
        raise ValueError('parameters.n_13c field is required for W8 centre.')

    # The W8 carbon count must be between 0 and 4
    if parameters['centre'].lower() == 'w8':
        n_13c_value = np.asarray(parameters['n_13c']).ravel()[0]
        if n_13c_value < 0 or n_13c_value > 4:
            raise ValueError('parameters.n_13c must be between 0 and 4.')

    # A nonzero carbon count is only supported for the W8 centre
    if (
        parameters['centre'].lower() != 'w8'
        and 'n_13c' in parameters
        and np.asarray(parameters['n_13c']).ravel()[0] != 0
    ):
        raise ValueError('parameters.n_13c is only supported for W8 centre.')

    # The nickel isotope, when present, must be a string
    if 'nickel' in parameters and not isinstance(parameters['nickel'], str):
        raise ValueError('parameters.nickel must be a character string.')
