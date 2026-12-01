"""
R2 self-interstitial spin system for diamond. Syntax:

         sys, inter = diamond_r2(parameters)

Magnetic parameters from Hunt et al., Phys. Rev. B 61,
3863 (2000), https://doi.org/10.1103/PhysRevB.61.3863

Parameters:

    parameters is a dictionary with the following keys:

      'd_sign'       - sign of D

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_r2.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_r2.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, mat2ias, rotmat_align, zfs2mat


@add_citation('Hunt2000', 'Diamond R2 defect spin parameters')
def diamond_r2(parameters: dict) -> tuple[dict, dict]:
    """R2 self-interstitial spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with a 'd_sign' key holding the sign of the zero-
        field splitting D as a real scalar, and an 'orientation' key
        holding '111', '110' or '100' -- the crystal plane normal
        aligned with the magnetic field.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the single
        spin-1 electron of the centre.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor and the zero-field splitting, both rotated
        into the laboratory frame.
    """

    # Check consistency
    _grumble(parameters)

    # Take the D sign as a plain float, unwrapping the size-one array the validator accepts
    # DIV: a317b1736c799a7f3ab925
    d_sign = float(np.asarray(parameters['d_sign']).item())

    # Build the electron tensors
    electron = 'E3'
    frame = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    g_matrix = frame @ np.diag([2.0019, 2.0019, 2.0021]) @ frame.T
    zfs = frame @ zfs2mat(d_sign * 4173e6, 0, 0, 0, 0) @ frame.T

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
    sys['isotopes'] = [electron]

    # Build the Spinach interaction structure
    # DIV: 01c9dd13c6c8a0b4e4e6fb
    nspins = len(sys['isotopes'])
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['matrix'] = [None] * nspins
    inter['zeeman']['matrix'][0] = rot_mat @ g_matrix @ rot_mat.T
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[None] * nspins for _ in range(nspins)]

    # Keep the traceless symmetric part of the laboratory-frame ZFS
    _, _, zfs = mat2ias(rot_mat @ zfs @ rot_mat.T)
    inter['coupling']['matrix'][0][0] = zfs

    return sys, inter


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_r2 inputs.

    Parameters
    ----------
    parameters : dict
        Must carry an 'orientation' key holding '111', '110' or '100',
        matched case-sensitively, and a 'd_sign' key holding a real
        numeric scalar.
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

    # The D sign must be present, and must be one real number, a size-one
    # array included; the numeric and real checks read the type, not the value
    # DIV: cd23020e3a4a9e003492b4
    if 'd_sign' not in parameters:
        raise ValueError('parameters.d_sign field is required.')
    if not isinstance(parameters['d_sign'], (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('parameters.d_sign must be a real scalar.')
    d_sign_array = np.asarray(parameters['d_sign'])
    if (
        not np.issubdtype(d_sign_array.dtype, np.number)
        or np.issubdtype(d_sign_array.dtype, np.complexfloating)
        or d_sign_array.size != 1
    ):
        raise ValueError('parameters.d_sign must be a real scalar.')
