"""
GeV0 spin system for diamond. Syntax:

         sys, inter = diamond_gev0(parameters)

Magnetic parameters from Nadolinny et al., Phys. Status Solidi A
213, 2623 (2016), https://doi.org/10.1002/pssa.201600211

Parameters:

    parameters is a dictionary with the following keys:

      'germanium'    - '73Ge', 'none', or another germanium isotope

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_gev0.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_gev0.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, mat2ias, rotmat_align, spin, zfs2mat


@add_citation('Nadolinny2016', 'Germanium-vacancy diamond EPR parameters')
def diamond_gev0(parameters: dict) -> tuple[dict, dict]:
    """GeV0 spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with a 'germanium' key holding '73Ge', 'none', or
        the name of another germanium isotope, and an 'orientation'
        key holding '111', '110' or '100' -- the crystal plane normal
        aligned with the magnetic field.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the triplet
        electron and, when one is requested, the germanium nucleus.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor, the electron zero-field splitting, and the
        electron-germanium hyperfine tensor, all rotated into the
        laboratory frame.
    """

    # Check consistency
    _grumble(parameters)

    # Set field-unit conversion constants
    _, gamma_electron, _ = spin('E')
    hz_per_mt = abs(gamma_electron) / (2 * np.pi) * 1e-3

    # Build the electron tensors
    electron = 'E3'

    # Set the trigonal principal-axis frame
    # fmt: off
    frame = np.array([[-1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
                      [ 1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
                      [ 0.0,             2 / np.sqrt(6), 1 / np.sqrt(3)]])
    # fmt: on

    # Back-transform the diagonal g-tensor and zero-field splitting
    g_matrix = frame @ np.diag([2.0027, 2.0027, 2.0025]) @ frame.T
    zfs = frame @ zfs2mat(80.3 * hz_per_mt, 0, 0, 0, 0) @ frame.T

    # Start with no nuclei
    nuclei: list[dict] = []

    # Add the germanium isotope if requested
    # DIV: 27e470b902ba30f05ce01b
    germanium = parameters['germanium']
    if germanium == '73Ge':
        nuclei.append({'iso': '73Ge', 'a_tensor': np.eye(3) * 1.64 * hz_per_mt})
    elif germanium != 'none':
        nuclei.append({'iso': germanium})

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
    # DIV: aa09b972ff837853ccbb8f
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

    # Rotate the hyperfine tensors into the laboratory frame
    for n in range(len(nuclei)):
        if 'a_tensor' in nuclei[n] and np.linalg.norm(nuclei[n]['a_tensor'], 2) > 0:
            inter['coupling']['matrix'][0][n + 1] = rot_mat @ nuclei[n]['a_tensor'] @ rot_mat.T

    return sys, inter


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_gev0 inputs.

    Parameters
    ----------
    parameters : dict
        Must carry an 'orientation' key holding '111', '110' or '100',
        matched case-sensitively, and a 'germanium' key holding any
        character string.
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

    # The germanium isotope must be present and must be a string, but is not otherwise constrained
    # KEEP: 7e7a8a70e14337c3d04290
    if 'germanium' not in parameters:
        raise ValueError('parameters.germanium field is required.')
    if not isinstance(parameters['germanium'], str):
        raise ValueError('parameters.germanium must be a character string.')
