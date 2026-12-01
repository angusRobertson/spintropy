"""
SiV0 spin system for diamond. Syntax:

         sys, inter = diamond_siv0(parameters)

Magnetic parameters from Edmonds et al., Phys. Rev. B 77,
245205 (2008), https://doi.org/10.1103/PhysRevB.77.245205

Parameters:

    parameters is a dictionary with the following required keys:

      'silicon'      - '29Si', 'none', or another silicon isotope

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

      'n_13c'        - number of reported nearest-neighbour 13C
                       hyperfine couplings, between 0 and 6.
                       Carbons are added by cycling through the
                       three dangling-bond lines [1-1-1], [-11-1],
                       and [-1-11], which carry two carbons each,
                       so a count below six selects one specific
                       isotopomer rather than an average over
                       them. With 'orientation'='111' the three
                       lines are equivalent and the choice is
                       immaterial, but with '110' one of them
                       splits by 54.2 MHz against 30.2 MHz for
                       the other two. For other isotopomers, or
                       for a mixture, request all six carbons and
                       drop or weight them in the calling script

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_siv0.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_siv0.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, mat2ias, rotmat_align, zfs2mat


@add_citation('Edmonds2008', 'Diamond silicon-vacancy defect parameters')
def diamond_siv0(parameters: dict) -> tuple[dict, dict]:
    """SiV0 spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with a 'silicon' key naming the silicon isotope
        ('29Si', 'none', or any other silicon isotope label), an
        'orientation' key holding '111', '110' or '100' -- the crystal
        plane normal aligned with the magnetic field -- and an 'n_13c'
        key giving the number of reported nearest-neighbour 13C
        hyperfine couplings to include, from 0 to 6. Carbons are
        added by cycling through the three dangling-bond lines,
        which carry two sites each, so a count below six selects
        one specific isotopomer rather than an average over them.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the triplet
        electron of the centre followed by any silicon and carbon
        nuclei that were requested.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor, the zero-field splitting and the hyperfine
        tensors, all rotated into the laboratory frame.
    """

    # Check consistency
    _grumble(parameters)

    # Take the carbon count as a plain integer so that a size-one array
    # never reaches the loop bounds
    # DIV: 86404dab24638717363bc6
    n_13c = int(np.asarray(parameters['n_13c']).item())

    # Build the electron tensors
    electron = 'E3'
    frame = np.array(
        [
            [-1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
            [1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
            [0, 2 / np.sqrt(6), 1 / np.sqrt(3)],
        ]
    )
    g_matrix = frame @ np.diag([2.0035, 2.0035, 2.0042]) @ frame.T
    zfs = frame @ zfs2mat(1000e6, 0, 0, 0, 0) @ frame.T
    nuclei: list[dict] = []

    # Add the silicon isotope if requested
    silicon = parameters['silicon']
    if silicon == '29Si':
        nuclei.append({'iso': '29Si', 'a_tensor': frame @ np.diag([78.9e6, 78.9e6, 76.3e6]) @ frame.T})
    elif silicon != 'none':
        nuclei.append({'iso': silicon})

    # Add reported nearest-neighbour carbons
    # DIV: c6791f712b610738dce823
    if n_13c > 0:
        # Dangling-bond lines of the split-vacancy carbons, two sites each
        bond_dirs = np.array([[1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]) / np.sqrt(3)

        # Build an axial hyperfine tensor about each dangling-bond line
        for n in range(n_13c):
            bond_rot = rotmat_align(np.array([0.0, 0.0, 1.0]), bond_dirs[n % 3])
            hfc_matrix = bond_rot @ np.diag([30.2e6, 30.2e6, 66.2e6]) @ bond_rot.T
            nuclei.append({'iso': '13C', 'a_tensor': hfc_matrix})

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
    # DIV: b4ac955a7c498b22401aad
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
    """Consistency enforcement for diamond_siv0 inputs.

    Parameters
    ----------
    parameters : dict
        Must carry an 'orientation' key holding one of '111', '110' or
        '100', a 'silicon' key holding a string, and an 'n_13c' key
        holding a real numeric scalar whole number between 0 and 6.
    """

    # The parameter container must be a structure
    if not isinstance(parameters, dict):
        raise ValueError('parameters must be a structure.')

    # The orientation must be present, must be a string, and must be one of three names
    if 'orientation' not in parameters:
        raise ValueError('parameters.orientation field is missing.')
    if not isinstance(parameters['orientation'], str):
        raise ValueError('parameters.orientation must be a character string.')
    if parameters['orientation'] not in ('111', '110', '100'):
        raise ValueError("parameters.orientation must be '111', '110', or '100'.")

    # The silicon isotope must be present and must be a string
    if 'silicon' not in parameters:
        raise ValueError('parameters.silicon field is missing.')
    if not isinstance(parameters['silicon'], str):
        raise ValueError('parameters.silicon must be a character string.')

    # The carbon count must be present
    if 'n_13c' not in parameters:
        raise ValueError('parameters.n_13c field is missing.')

    # The carbon count must be one real number, a size-one array included
    # DIV: 019c8a2afa585204eac50c
    n_13c = parameters['n_13c']
    if not isinstance(n_13c, (int, float, np.integer, np.floating, np.ndarray)):
        raise ValueError('parameters.n_13c must be an integer between 0 and 6.')
    n_13c_array = np.asarray(n_13c)
    if not _is_real_numeric(n_13c_array) or n_13c_array.size != 1:
        raise ValueError('parameters.n_13c must be an integer between 0 and 6.')

    # The carbon count must lie between 0 and 6 and have a zero fractional
    # part; the range clauses are tested first, so a non-finite count never
    # reaches the modulo, and a NaN count fails the last clause
    n_13c_value = n_13c_array.ravel()[0]
    if n_13c_value < 0 or n_13c_value > 6 or np.mod(n_13c_value, 1) != 0:
        raise ValueError('parameters.n_13c must be an integer between 0 and 6.')


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    The test reads the dtype, so a boolean array is not numeric, and a
    complex one is rejected too.

    Parameters
    ----------
    array : np.ndarray
        Array whose dtype is under test.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)
