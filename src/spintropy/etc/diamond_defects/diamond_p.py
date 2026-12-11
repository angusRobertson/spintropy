"""
Phosphorus-related defect spin system for diamond. Syntax:

         sys, inter = diamond_p(parameters)

Magnetic parameters from Nadolinny et al., Crystals 7, 237 (2017),
https://doi.org/10.3390/cryst7080237

Parameters:

    parameters is a dictionary with the following keys:

      'centre'       - 'ma1', 'np1', 'np2', 'np3', 'np4', 'np5',
                       'np6', 'np8', or 'np9'

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

      'include_13c'  - include the reported 13C hyperfine coupling;
                       applies only to MA1 and defaults to false

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_p.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_p.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, rotmat_align, spin


@add_citation('Nadolinny2017', 'Diamond split-vacancy defect spin parameters')
def diamond_p(parameters: dict) -> tuple[dict, dict]:
    """Phosphorus-related defect spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with a 'centre' key naming one of the nine tabulated
        phosphorus centres, an 'orientation' key holding '111', '110' or
        '100' -- the crystal plane normal aligned with the magnetic field
        -- and an optional 'include_13c' key holding a scalar logical
        that adds the reported 13C hyperfine coupling of the MA1 centre.
        It defaults to False and may not be true for any other centre.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the electron of
        the centre and whichever nuclei the centre table reports.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor and the hyperfine tensors, all rotated into the
        laboratory frame.
    """

    # Set carbon coupling default
    # DIV: f10aa2a703e20bc918a254
    if isinstance(parameters, dict) and 'include_13c' not in parameters:
        parameters = dict(parameters)
        parameters['include_13c'] = False

    # Check consistency
    _grumble(parameters)

    # Set field-unit conversion constants
    _, gamma_electron, _ = spin('E')
    hz_per_mt = abs(gamma_electron) / (2 * np.pi) * 1e-3

    # Select the phosphorus centre
    centre = parameters['centre'].lower()
    electron = 'E'
    nuclei: list[dict] = []
    frame = np.eye(3)

    # Set the trigonal principal-axis frame
    frame_111 = np.array(
        [
            [-1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
            [1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
            [0, 2 / np.sqrt(6), 1 / np.sqrt(3)],
        ]
    )

    # Get phosphorus centre table data
    # DIV: b77e4c48b4a0435763af1a
    if centre == 'ma1':
        g_matrix = np.eye(3) * 2.0025
        a_31p = frame_111 @ np.diag(np.array([1.96, 1.96, 2.32]) * hz_per_mt) @ frame_111.T
        nuclei.append({'iso': '31P', 'a_tensor': a_31p})

        # Add the reported carbon hyperfine coupling when it is requested
        if parameters['include_13c']:
            a_13c = frame_111 @ np.diag(np.array([13.92, 13.92, 18.13]) * hz_per_mt) @ frame_111.T
            nuclei.append({'iso': '13C', 'a_tensor': a_13c})

    elif centre == 'np1':
        g_matrix = frame @ np.diag([2.00243, 2.0028, 2.0026]) @ frame.T
        a_31p = frame @ np.diag(np.array([2.08, 2.02, 2.18]) * hz_per_mt) @ frame.T
        a_14n = frame @ np.diag(np.array([4.08, 3.10, 3.00]) * hz_per_mt) @ frame.T
        nuclei.append({'iso': '31P', 'a_tensor': a_31p})
        nuclei.append({'iso': '14N', 'a_tensor': a_14n})

    elif centre == 'np2':
        g_matrix = np.eye(3) * 2.0025
        a_31p = frame_111 @ np.diag(np.array([2.09, 2.09, 2.34]) * hz_per_mt) @ frame_111.T
        a_14n = frame_111 @ np.diag(np.array([3.09, 3.09, 6.42]) * hz_per_mt) @ frame_111.T
        nuclei.append({'iso': '31P', 'a_tensor': a_31p})
        nuclei.append({'iso': '14N', 'a_tensor': a_14n})

    elif centre == 'np3':
        g_matrix = np.eye(3) * 2.0025
        a_31p = frame_111 @ np.diag(np.array([18.23, 18.23, 17.48]) * hz_per_mt) @ frame_111.T
        a_14n = frame_111 @ np.diag(np.array([0.33, 0.33, 0.10]) * hz_per_mt) @ frame_111.T
        nuclei.append({'iso': '31P', 'a_tensor': a_31p})
        nuclei.append({'iso': '14N', 'a_tensor': a_14n})

    elif centre == 'np4':
        g_matrix = frame @ np.diag([2.0009, 2.0012, 2.00047]) @ frame.T
        a_31p = frame @ np.diag(np.array([5.456, 3.838, 3.80]) * hz_per_mt) @ frame.T
        nuclei.append({'iso': '31P', 'a_tensor': a_31p})

    elif centre == 'np5':
        g_matrix = frame_111 @ np.diag([2.0009, 2.0009, 2.00087]) @ frame_111.T
        a_31p = frame_111 @ np.diag(np.array([1.024, 1.024, 6.522]) * hz_per_mt) @ frame_111.T
        nuclei.append({'iso': '31P', 'a_tensor': a_31p})

    # The NP6 g-tensor is built in the trigonal frame while its hyperfine
    # tensor is built in the identity frame; both are transcribed as written
    # KEEP: 0149744afe7374464fee9b
    elif centre == 'np6':
        g_matrix = frame_111 @ np.diag([2.00083, 2.00083, 2.00085]) @ frame_111.T
        a_31p = frame @ np.diag(np.array([7.585, 2.942, 2.328]) * hz_per_mt) @ frame.T
        nuclei.append({'iso': '31P', 'a_tensor': a_31p})

    elif centre == 'np8':
        g_matrix = frame_111 @ np.diag([2.0016, 2.0016, 2.0048]) @ frame_111.T
        a_31p_1 = frame_111 @ np.diag(np.array([3.2, 3.2, 5.6]) * hz_per_mt) @ frame_111.T
        a_31p_2 = frame_111 @ np.diag(np.array([8.8, 8.8, 13.6]) * hz_per_mt) @ frame_111.T
        nuclei.append({'iso': '31P', 'a_tensor': a_31p_1})
        nuclei.append({'iso': '31P', 'a_tensor': a_31p_2})

    elif centre == 'np9':
        g_matrix = frame_111 @ np.diag([2.0038, 2.0038, 2.0030]) @ frame_111.T
        a_31p = frame_111 @ np.diag(np.array([2.2, 2.2, 1.4]) * hz_per_mt) @ frame_111.T
        nuclei.append({'iso': '31P', 'a_tensor': a_31p})

    else:
        raise ValueError('unknown phosphorus centre.')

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
    # DIV: 486dd90101ed9d5ce708ff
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


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_p inputs.

    Parameters
    ----------
    parameters : dict
        Must carry a 'centre' key naming one of the nine tabulated
        phosphorus centres, matched case-insensitively, an 'orientation'
        key holding '111', '110' or '100', matched case-sensitively, and
        an 'include_13c' key holding a scalar logical that may only be
        true for the MA1 centre.
    """

    # The parameter container must be a structure
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a structure.')

    # The phosphorus centre must be present, must be a string, and must be tabulated
    if 'centre' not in parameters:
        raise ValueError('parameters.centre field is required.')
    if not isinstance(parameters['centre'], str):
        raise ValueError('parameters.centre must be a character string.')
    if parameters['centre'].lower() not in ('ma1', 'np1', 'np2', 'np3', 'np4', 'np5', 'np6', 'np8', 'np9'):
        raise ValueError('parameters.centre has an unsupported value.')

    # The orientation must be present, must be a string, and must be one of three names
    if 'orientation' not in parameters:
        raise ValueError('parameters.orientation field is required.')
    if not isinstance(parameters['orientation'], str):
        raise ValueError('parameters.orientation must be a character string.')
    if parameters['orientation'] not in ('111', '110', '100'):
        raise ValueError("parameters.orientation must be '111', '110', or '100'.")

    # The carbon inclusion flag must be one boolean: a bool or a one-element
    # boolean array, where a numeric 1 is not a boolean
    # DIV: 1c5dc321e118a9628a6443
    include_13c = parameters['include_13c']
    is_logical = isinstance(include_13c, (bool, np.bool_)) or (
        isinstance(include_13c, np.ndarray) and include_13c.dtype == bool
    )
    if not is_logical or np.size(include_13c) != 1:
        raise ValueError('parameters.include_13c must be a scalar logical.')

    # The carbon hyperfine coupling is only tabulated for the MA1 centre
    if parameters['centre'].lower() != 'ma1' and bool(include_13c):
        raise ValueError('parameters.include_13c is only supported for MA1 centre.')
