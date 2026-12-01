"""
P1 centre spin system for diamond. Syntax:

         sys, inter = diamond_p1(parameters)

Magnetic parameters from: Nir-Arad et al. Phys. Chem. Chem. Phys. 26,
27633 (2024), https://doi.org/10.1039/d4cp03055a, and
Smith et al. Phys. Rev. 115, 1546 (1959),
https://doi.org/10.1103/PhysRev.115.1546.

Parameters:

    parameters is a dictionary with the following keys:

      'orientation'  - '111', '110', or '100' crystal
                        plane normal aligned with the
                        magnetic field, def. is '111'

      'nitrogen'     - '14N' or '15N', default is '14N'

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_p1.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_p1.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, rotmat_align, zfs2mat


@add_citation('NirArad2024', 'P1 centre spin Hamiltonian parameters')
@add_citation('Smith1959', 'Diamond P1 centre spin Hamiltonian parameters')
def diamond_p1(parameters: dict) -> tuple[dict, dict]:
    """P1 centre spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with an optional 'orientation' key holding '111',
        '110' or '100' -- the crystal plane normal aligned with the
        magnetic field, default '111' -- and an optional 'nitrogen'
        key holding '14N' or '15N', default '14N'.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the two
        isotopes of the centre: the electron and the nitrogen nucleus.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor, the electron-nitrogen hyperfine tensor and,
        for '14N', the nitrogen quadrupolar tensor.
    """

    # Check consistency
    _grumble(parameters)

    # Set default parameters
    # DIV: 29b15c7113d5ab461a307e
    orientation = parameters.get('orientation', '111')
    nitrogen = parameters.get('nitrogen', '14N')

    # Define spin system isotopes
    # DIV: 0d2b18f75dd929e514a288
    sys: dict = {}
    sys['isotopes'] = ['E', nitrogen]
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
        raise ValueError('unknown oritentation specification')

    # Electron g-tensor
    inter['zeeman']['matrix'][0] = rot_mat @ frame @ np.diag([2.00220, 2.00220, 2.00218]) @ frame.T @ rot_mat.T

    # HFC and NQI tensor
    if nitrogen == '14N':
        # Hyperfine and quadrupolar coupling
        inter['coupling']['matrix'][0][1] = rot_mat @ frame @ np.diag([81.3e6, 81.3e6, 114.0e6]) @ frame.T @ rot_mat.T
        inter['coupling']['matrix'][1][1] = rot_mat @ frame @ zfs2mat(-3.97e6, 0, 0, 0, 0) @ frame.T @ rot_mat.T

    elif nitrogen == '15N':
        # Only hyperfine coupling, opposite sign
        inter['coupling']['matrix'][0][1] = (
            rot_mat @ frame @ np.diag([-114.0e6, -114.0e6, -159.9e6]) @ frame.T @ rot_mat.T
        )

    else:
        # Complain and bomb out
        raise ValueError('wrong nitrogen isotope.')

    return sys, inter


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_p1 inputs.

    Parameters
    ----------
    parameters : dict
        Must be a dictionary. If an 'orientation' key is present it
        must hold a character string; nothing else is checked here.
    """

    # The parameter container must be a structure
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a structure.')

    # The orientation is optional, but when supplied it must be a string
    if 'orientation' in parameters:
        if not isinstance(parameters['orientation'], str):
            raise ValueError('parameters.orientation must be a character string.')
