"""
Neutral oxygen-vacancy (OV0, WAR5) centre ground state spin system
for diamond. Syntax:

         sys, inter = diamond_ov0(parameters)

Magnetic parameters from Tables 9-2 and 9-3 of:

    B.L. Cann, Magnetic Resonance Studies of Point Defects in
    Diamond, PhD thesis, University of Warwick (2009),
    https://wrap.warwick.ac.uk/id/eprint/3125

The zero-field splitting is confirmed at 4 K, and the defect is
assigned to OV0, in:

    S. Mukherjee et al., Phys. Rev. B 114, 074105 (2026),
    https://doi.org/10.1103/3dcd-mkcq

The centre has S=1 and C3v symmetry; the electron Zeeman and zero-
field splitting tensors are axial about the trigonal axis, and the
rhombicity is zero within the experimental error. Oxygen is left out
of the spin system because 16O, which makes up the overwhelming ma-
jority of the natural isotope mixture, has no nuclear spin.

Four 13C hyperfine tensors are resolved in the experimental spectra,
labelled a, g, l, and c after the corresponding shells of the NV(-)
centre; the thesis assigns 3, 6, 3, and 3 symmetry-equivalent carbon
atoms to them respectively. One carbon per shell is returned here;
the tensors of the remaining atoms of each shell are obtained by the
C3v operations around the trigonal axis. For the a and g shells the
symmetry-relaxed fit is used, which the thesis reports as the better
of the two.

Parameters:

    parameters is a dictionary with the following required key:

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_ov0.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_ov0.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, rotmat_align, zfs2mat


@add_citation('Cann2009', 'OV0 centre magnetic parameters')
@add_citation('Mukherjee2026', 'Diamond OV0 defect spin parameters')
def diamond_ov0(parameters: dict) -> tuple[dict, dict]:
    """Neutral oxygen-vacancy (OV0, WAR5) centre spin system for diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with an 'orientation' key holding '111', '110' or
        '100' -- the crystal plane normal aligned with the magnetic
        field.

    Returns
    -------
    sys : dict
        Spinach system specification structure, carrying the triplet
        electron of the centre followed by one 13C nucleus from each
        of the four resolved hyperfine shells.
    inter : dict
        Spinach interaction specification structure, carrying the
        electron g-tensor, the zero-field splitting and the four 13C
        hyperfine tensors, all rotated into the requested orientation.
    """

    # Check consistency
    _grumble(parameters)

    # Set the trigonal principal-axis frame
    frame = np.array(
        [
            [-1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
            [1 / np.sqrt(2), -1 / np.sqrt(6), 1 / np.sqrt(3)],
            [0, 2 / np.sqrt(6), 1 / np.sqrt(3)],
        ]
    )

    # Rotation matrix for orientation
    if parameters['orientation'] == '100':
        C = rotmat_align(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    elif parameters['orientation'] == '110':
        C = rotmat_align(np.array([1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    elif parameters['orientation'] == '111':
        C = rotmat_align(np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]))
    else:
        # Complain and bomb out
        raise ValueError('unknown orientation specification.')

    # Define spin system isotopes and labels
    sys: dict = {}
    sys['isotopes'] = ['E3', '13C', '13C', '13C', '13C']
    sys['labels'] = ['OV0', 'C_a', 'C_g', 'C_l', 'C_c']
    nspins = len(sys['isotopes'])
    inter: dict = {}
    inter['zeeman'] = {'matrix': [None] * nspins}
    inter['coupling'] = {'matrix': [[None] * nspins for _ in range(nspins)]}

    # Electron g-tensor
    inter['zeeman']['matrix'][0] = C @ frame @ np.diag([2.0025, 2.0025, 2.0029]) @ frame.T @ C.T

    # Electron ZFS tensor
    inter['coupling']['matrix'][0][0] = C @ frame @ zfs2mat(2888e6, 0, 0, 0, 0) @ frame.T @ C.T

    # fmt: off

    # 13C hyperfine eigenvalues, MHz
    hfc_vals = np.array([[197.4, 117.3, 118.2],
                         [17.5,  11.7,  13.0],
                         [12.6,  8.5,   8.5],
                         [7.4,   4.3,   4.3]])

    # 13C hyperfine principal-axis polar angles from [001], degrees
    hfc_theta = np.array([[53.86, 143.86, 90.00],
                          [60.40, 150.40, 90.00],
                          [54.70, 144.74, 90.00],
                          [54.70, 144.74, 90.00]])

    # 13C hyperfine principal-axis azimuths from [100], degrees
    hfc_phi = np.array([[225.26, 225.00, 135.00],
                        [225.26, 225.00, 135.00],
                        [225.26, 225.00, 135.00],
                        [225.26, 225.00, 135.00]])

    # fmt: on

    # Build and rotate the 13C hyperfine tensors
    for n in range(hfc_vals.shape[0]):
        # Convert principal-axis directions from polar angles
        theta = np.deg2rad(hfc_theta[n, :])
        phi = np.deg2rad(hfc_phi[n, :])
        axis_xyz = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])

        # Build the crystal-frame hyperfine tensor
        hfc_cub = axis_xyz @ np.diag(1e6 * hfc_vals[n, :]) @ axis_xyz.T

        # Symmetrise and rotate into the requested orientation
        inter['coupling']['matrix'][0][n + 1] = C @ ((hfc_cub + hfc_cub.T) / 2) @ C.T

    return sys, inter


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_ov0 inputs.

    Parameters
    ----------
    parameters : dict
        Must carry an 'orientation' key holding one of '111', '110'
        or '100'.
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
