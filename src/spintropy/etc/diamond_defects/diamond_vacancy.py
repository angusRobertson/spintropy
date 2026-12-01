"""
Vacancy-family defect spin systems for diamond. Syntax:

         sys, inter = diamond_vacancy(parameters)

R4/W6 parameters from Twitchen et al., Phys. Rev. B 59, 12900
(1999), https://doi.org/10.1103/PhysRevB.59.12900; W29
parameters from Kirui et al., Diam. Relat. Mater. 8, 1569
(1999), https://doi.org/10.1016/S0925-9635(99)00037-0;
R5/O1/R6/R10/R11 parameters from Iakoubovskii and Stesmans,
Phys. Rev. B 66, 045406 (2002),
https://doi.org/10.1103/PhysRevB.66.045406; ZFS table values
cross-checked against Ball, PhD thesis, OIST Graduate University
(2021).

Parameters:

    parameters is a dictionary with the following keys:

      'centre'       - 'r4_w6', 'w6', 'r4', 'w29', 'r5', 'o1',
                       'r6', 'r10', or 'r11'

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_vacancy.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_vacancy.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, mat2ias, rotmat_align


@add_citation('Twitchen1999', 'Diamond divacancy defect spin parameters')
@add_citation('Kirui1999', 'Diamond divacancy ESR parameters')
@add_citation('Iakoubovskii2002', 'Diamond vacancy defect spin parameters')
def diamond_vacancy(parameters: dict) -> tuple[dict, dict]:
    """Vacancy-family defect spin systems for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with a 'centre' key naming one of the nine tabulated
        vacancy centres -- 'r4_w6', 'w6', 'r4', 'w29', 'r5', 'o1', 'r6',
        'r10' or 'r11', matched case-insensitively -- and an
        'orientation' key holding '111', '110' or '100', the crystal
        plane normal aligned with the magnetic field.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the single
        high-multiplicity electron that represents the vacancy centre.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor and the traceless symmetric part of the
        zero-field splitting tensor, both rotated into the laboratory
        frame.
    """

    # Check consistency
    # DIV: 49e534ecb7718c48a6bcca
    _grumble(parameters)

    # Select the vacancy centre
    centre = parameters['centre'].lower()

    # Set R4/W6 principal-axis frame
    # DIV: bd15237df87ef81e78593b
    r4_x = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    r4_z = np.array(
        [
            np.sin(np.deg2rad(54.2)) * np.cos(np.deg2rad(45.0)),
            np.sin(np.deg2rad(54.2)) * np.sin(np.deg2rad(45.0)),
            np.cos(np.deg2rad(54.2)),
        ]
    )
    r4_z = r4_z / np.linalg.norm(r4_z)
    r4_y = np.cross(r4_z, r4_x)
    r4_y = r4_y / np.linalg.norm(r4_y)

    # Assemble the R4/W6 axes into the columns of a frame
    # KEEP: 57fb080772afb60e1c6e5a
    frame_r4 = np.column_stack([r4_x, r4_y, r4_z])

    # Set W29 principal-axis frame
    w29_x = np.array([0.0, -1.0, 1.0]) / np.sqrt(2.0)
    w29_z = np.array([0.619, -0.556, -0.556])
    w29_z = w29_z / np.linalg.norm(w29_z)
    w29_y = np.cross(w29_z, w29_x)
    w29_y = w29_y / np.linalg.norm(w29_y)
    frame_w29 = np.column_stack([w29_x, w29_y, w29_z])

    # Set vacancy-chain principal-axis frame
    # fmt: off
    frame_110 = np.array([[-1 / np.sqrt(2.0), 0.0, 1 / np.sqrt(2.0)],
                          [ 1 / np.sqrt(2.0), 0.0, 1 / np.sqrt(2.0)],
                          [ 0.0,              1.0, 0.0             ]])
    # fmt: on

    # Get the centre table data and build its g-tensor and ZFS tensor
    if centre in ('r4_w6', 'w6', 'r4'):
        electron = 'E3'
        g_matrix = frame_r4 @ np.diag(np.array([2.0022, 2.0026, 2.0013])) @ frame_r4.T
        zfs = frame_r4 @ np.diag(np.array([105.0, 197.0, -303.0]) * 1e6) @ frame_r4.T
    elif centre == 'w29':
        electron = 'E4'
        g_matrix = frame_w29 @ np.diag(np.array([2.002, 1.997, 2.005])) @ frame_w29.T
        zfs = frame_w29 @ np.diag(np.array([297.0, 156.0, -453.0]) * 1e6) @ frame_w29.T
    elif centre == 'r5':
        electron = 'E3'
        g_matrix = frame_110 @ np.diag(np.array([2.00275, 2.00265, 2.00205])) @ frame_110.T
        zfs = frame_110 @ np.diag(np.array([283.0, 244.0, -524.0]) * 1e6) @ frame_110.T
    elif centre == 'o1':
        electron = 'E3'
        g_matrix = frame_110 @ np.diag(np.array([2.00299, 2.00273, 2.00212])) @ frame_110.T
        zfs = frame_110 @ np.diag(np.array([109.0, 95.0, -205.0]) * 1e6) @ frame_110.T
    elif centre == 'r6':
        electron = 'E3'
        g_matrix = frame_110 @ np.diag(np.array([2.00299, 2.00273, 2.00212])) @ frame_110.T
        zfs = frame_110 @ np.diag(np.array([62.0, 59.0, -120.0]) * 1e6) @ frame_110.T
    elif centre == 'r10':
        electron = 'E3'
        g_matrix = frame_110 @ np.diag(np.array([2.00295, 2.00269, 2.00212])) @ frame_110.T
        zfs = frame_110 @ np.diag(np.array([36.0, 36.0, -73.0]) * 1e6) @ frame_110.T
    elif centre == 'r11':
        electron = 'E3'
        g_matrix = frame_110 @ np.diag(np.array([2.00301, 2.00278, 2.00])) @ frame_110.T
        zfs = frame_110 @ np.diag(np.array([27.0, 27.0, -53.0]) * 1e6) @ frame_110.T
    else:
        raise ValueError('unknown vacancy centre.')

    # Build the crystal orientation rotation
    # KEEP: db63700cd2f1345f375eef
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
    sys['isotopes'] = [electron]

    # Build the Spinach interaction structure
    # DIV: bb5851619a689eb79e6a19
    nspins = len(sys['isotopes'])
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['matrix'] = [None] * nspins
    inter['zeeman']['matrix'][0] = rot_mat @ g_matrix @ rot_mat.T
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[None] * nspins for _ in range(nspins)]

    # Keep the traceless symmetric part of the laboratory-frame ZFS tensor
    _, _, zfs = mat2ias(rot_mat @ zfs @ rot_mat.T)
    inter['coupling']['matrix'][0][0] = zfs

    return sys, inter


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_vacancy inputs.

    Parameters
    ----------
    parameters : dict
        Must be a dict carrying a 'centre' key and an
        'orientation' key, both of them character strings. The values
        themselves are not checked here -- an unknown centre or
        orientation is caught by the selection blocks in the main
        function.
    """

    # The parameter container must be a structure
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a structure.')

    # The vacancy centre field must be present
    if 'centre' not in parameters:
        raise ValueError('parameters.centre must be specified.')

    # The orientation field must be present
    if 'orientation' not in parameters:
        raise ValueError('parameters.orientation must be specified.')

    # The vacancy centre must be a character string
    # DIV: e5008475842b4d53d5877d
    if not isinstance(parameters['centre'], str):
        raise ValueError('parameters.centre must be a character string.')

    # The orientation must be a character string
    if not isinstance(parameters['orientation'], str):
        raise ValueError('parameters.orientation must be a character string.')
