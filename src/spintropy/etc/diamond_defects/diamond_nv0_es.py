"""
NV0 excited-state spin system for diamond. Syntax:

         sys, inter = diamond_nv0_es(parameters)

Magnetic parameters from Felton et al., Phys. Rev. B 77,
081201 (2008), https://doi.org/10.1103/PhysRevB.77.081201

Parameters:

    parameters is a dictionary with the following required keys:

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

      'nitrogen'     - '14N' or '15N'; 14N hyperfine couplings
                       are scaled from 15N, with no NQI included
                       because none is reported for this state

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_nv0_es.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_nv0_es.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, mat2ias, rotmat_align, spin, zfs2mat


@add_citation('Felton2008', 'Diamond NV0 spin Hamiltonian parameters')
def diamond_nv0_es(parameters: dict) -> tuple[dict, dict]:
    """NV0 excited-state spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with an 'orientation' key holding '111', '110' or
        '100' -- the crystal plane normal aligned with the magnetic
        field -- and a 'nitrogen' key holding '14N' or '15N'.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the two
        isotopes of the centre: the quartet electron and the nitrogen
        nucleus.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor, the electron zero-field splitting and the
        electron-nitrogen hyperfine tensor, all rotated into the
        laboratory frame.
    """

    # Check consistency
    _grumble(parameters)

    # Build the electron tensors
    frame = np.array(
        [
            [-1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
            [1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
            [0.0, 2 / np.sqrt(6), 1 / np.sqrt(3)],
        ]
    )
    electron = 'E4'
    g_matrix = frame @ np.diag([2.0035, 2.0035, 2.0029]) @ frame.T
    zfs_matrix = frame @ zfs2mat(1685e6, 0, 0, 0, 0) @ frame.T

    # Add the nitrogen hyperfine tensor
    # DIV: fab6f9b25a7af6fb266acb
    a_matrix = frame @ np.diag([-23.8e6, -23.8e6, -35.7e6]) @ frame.T
    if parameters['nitrogen'] == '15N':
        nucleus: dict = {'iso': '15N', 'a_tensor': a_matrix}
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
    # DIV: d13cea2a4335ddbde7a442
    nspins = len(sys['isotopes'])
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['matrix'] = [None] * nspins
    inter['zeeman']['matrix'][0] = rot_mat @ g_matrix @ rot_mat.T
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[None] * nspins for _ in range(nspins)]

    # Keep the traceless symmetric part of the rotated zero-field splitting
    _, _, zfs_matrix = mat2ias(rot_mat @ zfs_matrix @ rot_mat.T)
    inter['coupling']['matrix'][0][0] = zfs_matrix
    inter['coupling']['matrix'][0][1] = rot_mat @ nucleus['a_tensor'] @ rot_mat.T

    return sys, inter


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_nv0_es inputs.

    Parameters
    ----------
    parameters : dict
        Must carry an 'orientation' key ('111', '110' or '100') and a
        'nitrogen' key ('14N' or '15N'), both matched case-sensitively.
    """

    # The parameter container must be a structure
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a structure.')

    # The orientation must be present, must be a string, and must be one of three names
    if 'orientation' not in parameters:
        raise ValueError('parameters.orientation field is required.')
    if not isinstance(parameters['orientation'], str):
        raise ValueError('parameters.orientation must be a character string.')
    if parameters['orientation'] not in ('111', '110', '100'):
        raise ValueError("parameters.orientation must be '111', '110', or '100'.")

    # The nitrogen isotope must be present, must be a string, and must be one of two names
    if 'nitrogen' not in parameters:
        raise ValueError('parameters.nitrogen field is required.')
    if not isinstance(parameters['nitrogen'], str):
        raise ValueError('parameters.nitrogen must be a character string.')
    if parameters['nitrogen'] not in ('14N', '15N'):
        raise ValueError("parameters.nitrogen must be '14N' or '15N'.")
