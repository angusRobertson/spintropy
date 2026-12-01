"""
NV centre ground state spin system for diamond. Syntax:

         sys, inter = diamond_nvm_gs(parameters)

Magnetic parameters from:

    S. Felton et al., Phys. Rev. B 79, 075203 (2009),
    https://doi.org/10.1103/PhysRevB.79.075203

Parameters:

    parameters is a dictionary in which the following keys
    are recognised, both of them optional:

      'orientation'  - '111', '110', or '100' crystal
                       plane normal aligned with the
                       magnetic field, def. is '111'

      'nitrogen'     - '14N' or '15N', default is '14N'

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_nvm_gs.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_nvm_gs.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, rotmat_align, zfs2mat


@add_citation('Felton2009b', 'NV centre ground state hyperfine parameters')
def diamond_nvm_gs(parameters: dict) -> tuple[dict, dict]:
    """NV centre ground state spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary that may carry an 'orientation' key holding '111',
        '110' or '100' -- the crystal plane normal aligned with the
        magnetic field, defaulting to '111' -- and a 'nitrogen' key
        holding '14N' or '15N', defaulting to '14N'.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the two
        isotopes of the centre: the triplet electron ('E3') and the
        nitrogen nucleus.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor, the electron zero-field splitting, the
        electron-nitrogen hyperfine tensor and, for 14N, the nitrogen
        quadrupolar tensor, all rotated into the laboratory frame.
    """

    # Check consistency
    _grumble(parameters)

    # Set default parameters
    # DIV: 6bb7d2b7fe8ffab0031ac6
    orientation = parameters.get('orientation', '111')
    nitrogen = parameters.get('nitrogen', '14N')

    # Define spin system isotopes
    # DIV: 3e5c9c0c00cbbd3d2ba57b
    sys: dict = {}
    sys['isotopes'] = ['E3', nitrogen]
    nspins = len(sys['isotopes'])
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['matrix'] = [None] * nspins
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[None] * nspins for _ in range(nspins)]

    # Set the trigonal principal-axis frame
    # fmt: off
    frame = np.array([[-1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
                      [ 1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
                      [ 0,               2 / np.sqrt(6), 1 / np.sqrt(3)]])
    # fmt: on

    # Rotation matrix for orientation
    if orientation == '100':
        rot_mat = rotmat_align(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))

    elif orientation == '110':
        rot_mat = rotmat_align(np.array([1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))

    elif orientation == '111':
        rot_mat = rotmat_align(np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]))

    else:
        # Complain and bomb out
        raise ValueError('unknown orientation specification')

    # Electron g-tensor
    inter['zeeman']['matrix'][0] = rot_mat @ frame @ np.diag([2.0031, 2.0031, 2.0029]) @ frame.T @ rot_mat.T

    # Electron ZFS tensor
    inter['coupling']['matrix'][0][0] = rot_mat @ frame @ zfs2mat(2872e6, 0, 0, 0, 0) @ frame.T @ rot_mat.T

    # HFC and NQI tensor
    if nitrogen == '14N':
        # Hyperfine and quadrupolar coupling
        inter['coupling']['matrix'][0][1] = rot_mat @ frame @ np.diag([-2.70e6, -2.70e6, -2.14e6]) @ frame.T @ rot_mat.T
        inter['coupling']['matrix'][1][1] = rot_mat @ frame @ zfs2mat(-5.01e6, 0, 0, 0, 0) @ frame.T @ rot_mat.T

    elif nitrogen == '15N':
        # Only hyperfine coupling, opposite sign
        inter['coupling']['matrix'][0][1] = rot_mat @ frame @ np.diag([3.65e6, 3.65e6, 3.03e6]) @ frame.T @ rot_mat.T

    else:
        # Complain and bomb out
        raise ValueError('wrong nitrogen isotope.')

    return sys, inter


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_nvm_gs inputs.

    Parameters
    ----------
    parameters : dict
        Must be a dictionary. Both recognised keys are optional; when
        'orientation' is present it must be a string. The 'nitrogen'
        key is deliberately not checked here: the isotope selection in
        the body rejects an unknown value.
    """

    # The parameter container must be a structure
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a structure.')

    # The orientation, when supplied, must be a character string
    if 'orientation' in parameters:
        if not isinstance(parameters['orientation'], str):
            raise ValueError('parameters.orientation must be a character string.')
