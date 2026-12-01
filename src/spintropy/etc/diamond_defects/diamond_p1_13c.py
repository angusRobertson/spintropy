"""
P1 centre spin system with 13C neighbours in diamond. Syntax:

         sys, inter = diamond_p1_13c(parameters)

The electron and nitrogen parameters follow diamond_p1. The 13C
hyperfine tensors and site assignments are from:

    R C Barklie and J Guven, J. Phys. C: Solid State Phys. 14,
    3621-3631 (1981), doi:10.1088/0022-3719/14/25/009

    A Cox, M E Newton, and J M Baker, J. Phys.: Condens. Matter
    6, 551-563 (1994), doi:10.1088/0953-8984/6/2/012

    C V Peaker, M K Atumi, J P Goss, P R Briddon, A B Horsfall,
    M J Rayson, and R Jones, Diamond Relat. Mater. 70, 118-123
    (2016), doi:10.1016/j.diamond.2016.10.013

Coordinates are representative site coordinates reconstructed from
Peaker et al. Figure 1 and Tables 2-4. Their paper reports distances
from the mid-point of the broken N-C bond in units of a0, but does
not report relaxed Cartesian coordinates. The directions below use
ideal diamond-lattice site directions, the radial distances use the
Peaker et al. tabulated d/a0 values, and a0 is set to 3.567 Angstrom.
The nitrogen atom is placed at the origin. The electron coordinate is
left empty to avoid adding point-dipolar electron-nuclear couplings
on top of the measured or calculated hyperfine tensors.

The routine initialises the spin system with one nitrogen nucleus and
eighteen 13C nuclei. Nuclei are labelled according to Peaker, 2016, and
labels are listed in sys['labels']

Parameters:

    parameters is a dictionary with the following keys:

      'orientation'  - '111', '110', or '100' crystal plane normal
                       aligned with the magnetic field

      'nitrogen'     - '14N' or '15N'

Outputs:

    sys   - Spinach system specification structure

    inter - Spinach interaction specification structure

Translated from diamond_p1_13c.m

MATLAB implementation author(s):

    alexey.bogdanov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=diamond_p1_13c.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, rotmat_align, zfs2mat


@add_citation('Barklie1981', 'Diamond P1 centre 13C hyperfine parameters')
@add_citation('Bermejo1994', 'Diamond P1 centre 13C hyperfine parameters')
@add_citation('Peaker2016', 'Diamond P1 centre 13C hyperfine parameters')
def diamond_p1_13c(parameters: dict) -> tuple[dict, dict]:
    """P1 centre spin system with 13C neighbours in diamond.

    Parameters
    ----------
    parameters : dict
        Dictionary with an 'orientation' key holding '111', '110' or
        '100' -- the crystal plane normal aligned with the magnetic
        field -- and a 'nitrogen' key holding '14N' or '15N'.

    Returns
    -------
    sys : dict
        Spinach system specification structure: the electron, the
        nitrogen nucleus and eighteen 13C nuclei, with the Peaker
        2016 site labels in sys['labels'].
    inter : dict
        Spinach interaction specification structure: the electron
        g-tensor, the electron-nitrogen hyperfine tensor (with the
        nitrogen quadrupolar tensor for 14N), the eighteen
        electron-13C hyperfine tensors, and the nuclear coordinates.
    """

    # Check consistency
    _grumble(parameters)

    # Set crystal-to-defect frame rotation
    crys2def = rotmat_align(np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0]))

    # Set the same orientation convention as diamond_p1
    if parameters['orientation'] == '100':
        rot_mat = rotmat_align(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])) @ crys2def.T
    elif parameters['orientation'] == '110':
        rot_mat = rotmat_align(np.array([1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])) @ crys2def.T
    elif parameters['orientation'] == '111':
        rot_mat = rotmat_align(np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0])) @ crys2def.T
    else:
        # Complain and bomb out
        raise ValueError('unknown orientation specification.')

    # Define the 13C site labels
    site_lbl = [
        'G1_C1',
        'G2_C3',
        'G3_calc',
        'G4_C5',
        'G5_calc',
        'G6_calc',
        'G7_calc',
        'G8_C2',
        'G9_calc',
        'G10_calc',
        'G11_calc',
        'G12_calc',
        'G13_calc',
        'G14_C4',
        'G15_calc',
        'G16_calc',
        'G17_calc',
        'G18_calc',
    ]

    # Define spin system isotopes and labels
    # DIV: 2ee2e286d2b3ea08ecd9df
    sys: dict = {}
    sys['isotopes'] = ['E', parameters['nitrogen']] + ['13C'] * len(site_lbl)
    sys['labels'] = ['E', 'N_' + parameters['nitrogen']] + site_lbl
    nspins = len(sys['isotopes'])
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['matrix'] = [None] * nspins
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[None] * nspins for _ in range(nspins)]

    # Electron g-tensor
    inter['zeeman']['matrix'][0] = rot_mat @ np.diag([2.00220, 2.00220, 2.00218]) @ rot_mat.T

    # HFC and NQI tensor
    if parameters['nitrogen'] == '14N':
        # Hyperfine and quadrupolar coupling
        inter['coupling']['matrix'][0][1] = rot_mat @ np.diag([81.3e6, 81.3e6, 114.0e6]) @ rot_mat.T
        inter['coupling']['matrix'][1][1] = rot_mat @ zfs2mat(-3.97e6, 0, 0, 0, 0) @ rot_mat.T

    elif parameters['nitrogen'] == '15N':
        # Only hyperfine coupling, opposite sign
        inter['coupling']['matrix'][0][1] = rot_mat @ np.diag([-114.0e6, -114.0e6, -159.9e6]) @ rot_mat.T

    else:
        # Complain and bomb out
        raise ValueError('wrong nitrogen isotope.')

    # 13C site source map, in row order below:
    #
    # G1_C1    - C1, Cox et al. 1994, Table 2
    # G2_C3    - C3, Cox et al. 1994, Table 2, with sign from Peaker et al. 2016
    # G3_calc  - Peaker et al. 2016, Table 4
    # G4_C5    - C5, Cox et al. 1994, Table 2, assignment from Peaker et al. 2016
    # G5_calc  - Peaker et al. 2016, Table 4
    # G6_calc  - Peaker et al. 2016, Table 4
    # G7_calc  - Peaker et al. 2016, Table 4
    # G8_C2    - C2, Cox et al. 1994, Table 2, assignment from Peaker et al. 2016
    # G9_calc  - Peaker et al. 2016, Table 4
    # G10_calc - Peaker et al. 2016, Table 4
    # G11_calc - Peaker et al. 2016, Table 4
    # G12_calc - Peaker et al. 2016, Table 4
    # G13_calc - Peaker et al. 2016, Table 4
    # G14_C4   - C4, Cox et al. 1994, Table 2, assignment from Peaker et al. 2016
    # G15_calc - Peaker et al. 2016, Table 4
    # G16_calc - Peaker et al. 2016, Table 4
    # G17_calc - Peaker et al. 2016, Table 4
    # G18_calc - Peaker et al. 2016, Table 4

    # 13C hyperfine eigenvalues in MHz
    # fmt: off
    hfc_vals = np.array([[+139.531, +139.531, +338.171],
                         [-26.488,  -22.771,  -25.319],
                         [-5.0,     -4.4,     -1.8],
                         [+11.757,  +8.579,   +8.122],
                         [+1.0,     +1.1,     +2.8],
                         [+3.7,     +3.9,     +5.8],
                         [+2.5,     +2.7,     +3.8],
                         [+30.921,  +40.292,  +31.662],
                         [+3.2,     +3.5,     +4.8],
                         [+2.7,     +2.7,     +4.8],
                         [+2.3,     +2.4,     +3.4],
                         [+1.0,     +1.0,     +1.7],
                         [+1.5,     +1.6,     +2.2],
                         [+10.638,  +14.153,  +10.618],
                         [+4.3,     +4.3,     +5.6],
                         [+0.8,     +0.8,     +1.4],
                         [+1.5,     +1.5,     +2.6],
                         [+1.2,     +1.3,     +1.8]])
    # fmt: on

    # 13C hyperfine principal-axis polar angles, degrees
    # fmt: off
    hfc_theta = np.array([[90.00, 35.264, 54.736],
                          [90.00, 52.36,  37.64],
                          [90.00, 13.00,  77.00],
                          [71.50, 138.60, 55.00],
                          [54.00, 37.00,  85.00],
                          [90.00, 59.00,  31.00],
                          [90.00, 75.00,  15.00],
                          [90.00, 58.66,  31.34],
                          [90.00, 23.00,  67.00],
                          [71.00, 90.00,  19.00],
                          [90.00, 68.00,  22.00],
                          [90.00, 52.00,  38.00],
                          [90.00, 64.00,  26.00],
                          [90.00, 59.19,  30.81],
                          [90.00, 29.00,  61.00],
                          [35.00, 90.00,  55.00],
                          [90.00, 29.00,  61.00],
                          [28.00, 90.00,  62.00]])
    # fmt: on

    # 13C hyperfine principal-axis azimuths, degrees
    # fmt: off
    hfc_phi = np.array([[135.00, 225.00, 45.00],
                        [315.00, 45.00,  225.00],
                        [315.00, 45.00,  225.00],
                        [33.20,  101.00, 137.00],
                        [21.00,  211.00, 115.00],
                        [315.00, 45.00,  225.00],
                        [135.00, 45.00,  225.00],
                        [315.00, 45.00,  225.00],
                        [135.00, 225.00, 45.00],
                        [224.00, 315.00, 45.00],
                        [315.00, 225.00, 45.00],
                        [315.00, 45.00,  225.00],
                        [135.00, 45.00,  225.00],
                        [315.00, 45.00,  225.00],
                        [135.00, 45.00,  225.00],
                        [225.00, 315.00, 45.00],
                        [135.00, 225.00, 45.00],
                        [45.00,  135.00, 225.00]])
    # fmt: on

    # Representative ideal-lattice directions for G1...G18
    # fmt: off
    site_frac = np.array([[+0.25, +0.25, +0.25],
                          [+0.00, +0.50, +0.50],
                          [-0.25, -0.25, +0.25],
                          [+0.75, -0.25, +0.25],
                          [-0.50, +0.00, +0.50],
                          [+0.25, -0.75, +0.25],
                          [-0.75, +0.25, +0.25],
                          [+0.25, +0.75, +0.75],
                          [+0.00, +0.00, +1.00],
                          [+0.50, +0.50, +1.00],
                          [+0.25, +0.25, +1.25],
                          [+1.25, -0.25, -0.25],
                          [-0.25, -0.25, +1.25],
                          [+0.00, +1.00, +1.00],
                          [-1.00, +0.50, +0.50],
                          [+1.00, +1.00, +1.00],
                          [-1.00, -0.50, -0.50],
                          [-1.00, -1.00, +0.00]])
    # fmt: on

    # Peaker et al. tabulated distances from N-G1 bond mid-point, units of a0
    # fmt: off
    site_rad = np.array([0.284, 0.545, 0.553, 0.735, 0.735, 0.894, 0.894, 0.899, 0.906,
                         1.024, 1.033, 1.242, 1.242, 1.246, 1.252, 1.514, 1.596, 1.947])
    # fmt: on

    # Set the diamond lattice parameter and the N-G1 bond mid-point
    a0 = 3.567
    mid_frac = 0.284 * np.array([1.0, 1.0, 1.0]) / np.sqrt(3)

    # Preallocate 13C coordinates
    xyz_cub = np.zeros((len(site_lbl), 3))

    # Reconstruct 13C coordinates from direction and radius
    for n in range(len(site_lbl)):
        # Get radial direction from the N-G1 bond mid-point
        site_dir = site_frac[n, :] - mid_frac
        site_dir = site_dir / np.linalg.norm(site_dir)

        # Put the site at the tabulated Peaker radius
        xyz_cub[n, :] = a0 * (mid_frac + site_rad[n] * site_dir)

    # Preallocate coordinate list
    # DIV: 2ee2e286d2b3ea08ecd9df
    inter['coordinates'] = [None] * nspins

    # Leave the electron coordinate unknown
    inter['coordinates'][0] = None

    # Place nitrogen at the origin
    inter['coordinates'][1] = np.array([0.0, 0.0, 0.0])

    # Rotate coordinates into the requested orientation
    xyz_def = (crys2def @ xyz_cub.T).T
    xyz_lab = (rot_mat @ xyz_def.T).T
    for n in range(len(site_lbl)):
        inter['coordinates'][n + 2] = xyz_lab[n, :]

    # Build and rotate all 13C hyperfine tensors
    for n in range(len(site_lbl)):
        # Convert principal-axis directions from polar angles
        # DIV: 567a3df364a8ded478811d
        theta_rad = np.deg2rad(hfc_theta[n, :])
        phi_rad = np.deg2rad(hfc_phi[n, :])
        axis_xyz = np.array(
            [np.sin(theta_rad) * np.cos(phi_rad), np.sin(theta_rad) * np.sin(phi_rad), np.cos(theta_rad)]
        )

        # Build the crystal-frame hyperfine tensor
        hfc_cub = axis_xyz @ np.diag(1e6 * hfc_vals[n, :]) @ axis_xyz.T
        hfc_cub = (hfc_cub + hfc_cub.T) / 2

        # Rotate into the requested orientation
        hfc_def = crys2def @ hfc_cub @ crys2def.T
        inter['coupling']['matrix'][0][n + 2] = rot_mat @ hfc_def @ rot_mat.T

    return sys, inter


def _grumble(parameters: dict) -> None:
    """Consistency enforcement for diamond_p1_13c inputs.

    Parameters
    ----------
    parameters : dict
        Must carry an 'orientation' key ('111', '110' or '100') and
        a 'nitrogen' key ('14N' or '15N'), both matched
        case-sensitively.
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
