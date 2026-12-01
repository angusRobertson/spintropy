"""
Coordinates for the four atoms of a methyl group. Syntax:

    xyz = methyl_group(c_xyz, cc_th, cc_ph, phase)

Parameters:

    c_xyz   - coordinates of C, 1D array, Angstrom

    cc_th   - polar theta angle of the C-C bond, radians

    cc_ph   - polar phi angle of the C-C bond, radians

    phase   - phase of the methyl group with respect to
              its rotation around the C-C bond, radians

Outputs:

    xyz     - a list of Cartesian XYZ 1D arrays;
              carbon is the first atom

Translated from methyl_group.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=methyl_group.m

"""

from __future__ import annotations

import numpy as np

from spintropy import euler2dcm


def _grumble(
    c_xyz: np.ndarray,
    cc_th: int | float | np.integer | np.floating,
    cc_ph: int | float | np.integer | np.floating,
    phase: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement."""
    if not isinstance(c_xyz, np.ndarray) or not np.isrealobj(c_xyz) or c_xyz.ndim != 1 or c_xyz.size != 3:
        raise ValueError('c_xyz must be a three-element real 1D array.')
    if not isinstance(cc_th, (int, float, np.floating)) or not np.isreal(cc_th):
        raise ValueError('cc_th must be a real scalar.')
    if not isinstance(cc_ph, (int, float, np.floating)) or not np.isreal(cc_ph):
        raise ValueError('cc_ph must be a real scalar.')
    if not isinstance(phase, (int, float, np.floating)) or not np.isreal(phase):
        raise ValueError('phase must be a real scalar.')


def methyl_group(
    c_xyz: np.ndarray,
    cc_th: int | float | np.integer | np.floating,
    cc_ph: int | float | np.integer | np.floating,
    phase: int | float | np.integer | np.floating,
) -> list[np.ndarray]:
    """Coordinates for the four atoms of a methyl group.

    Parameters
    ----------
    c_xyz : np.ndarray
        Coordinates of C, 1D array of 3 elements, Angstrom.
    cc_th : float
        Polar theta angle of the C-C bond, radians.
    cc_ph : float
        Polar phi angle of the C-C bond, radians.
    phase : float
        Phase of the methyl group with respect to its rotation around
        the C-C bond, radians.

    Returns
    -------
    xyz : list of np.ndarray
        A list of Cartesian XYZ row vectors; carbon is the first atom.

    References
    ----------
    ilya.kuprov@weizmann.ac.il
    https://spindynamics.org/wiki/index.php?title=methyl_group.m
    """
    # Check consistency
    _grumble(c_xyz, cc_th, cc_ph, phase)

    # Generate a canonical methyl group
    theta = np.arccos(1.0 / 3.0)
    xyz = np.array(
        [
            [0.000, 0.000, 0.000],
            np.array([0.000, 0.000, 1.050]) @ euler2dcm(0, theta, 0 * np.pi / 3 + phase),
            np.array([0.000, 0.000, 1.050]) @ euler2dcm(0, theta, 2 * np.pi / 3 + phase),
            np.array([0.000, 0.000, 1.050]) @ euler2dcm(0, theta, 4 * np.pi / 3 + phase),
        ]
    )

    # Rotate the CC bond
    xyz = xyz @ euler2dcm(0, -cc_th, -cc_ph)

    # Translate the carbon
    xyz = xyz + c_xyz

    # Return as a list of arrays
    result = [xyz[i, :] for i in range(4)]

    return result
