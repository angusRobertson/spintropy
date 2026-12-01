"""
Converts Cartesian coordinates of a pair of nuclei and an order
matrix into residual dipolar coupling. Syntax:

    rdc = xyz2rdc(spin_a, spin_b, xyz_a, xyz_b, order_spec)

Parameters:

    spin_a, spin_b - strings indicating spin type, e.g. '13C'

    xyz_a, xyz_b   - three-element arrays specifying Cartesian
                     coordinates of the two spins in Angstroms

    order_spec     - (S, 'saupe') tuple; S is a traceless symmetric
                     3x3 Saupe order matrix, dimensionless

Outputs:

    rdc            - residual dipolar coupling in the heteronuclear
                     case, Hz

Translated from xyz2rdc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=xyz2rdc.m

"""

from __future__ import annotations

import numpy as np

from spintropy import xyz2dd


def xyz2rdc(spin_a: str, spin_b: str, xyz_a: np.ndarray, xyz_b: np.ndarray, order_spec: tuple) -> float:
    """Computes residual dipolar coupling from coordinates and order matrix.

    Parameters
    ----------
    spin_a : str
        Isotope string for first spin, e.g. '13C'.
    spin_b : str
        Isotope string for second spin, e.g. '1H'.
    xyz_a : np.ndarray
        Cartesian coordinates of first spin (3-element), Angstroms.
    xyz_b : np.ndarray
        Cartesian coordinates of second spin (3-element), Angstroms.
    order_spec : tuple
        (S, 'saupe') where S is a traceless symmetric 3x3 matrix.

    Returns
    -------
    rdc : float
        Residual dipolar coupling in Hz.
    """

    # Check consistency
    _grumble(spin_a, spin_b, xyz_a, xyz_b, order_spec)

    # Choose the path
    order_type = order_spec[1]

    if order_type == 'saupe':
        S = np.asarray(order_spec[0], dtype=float)

        # Get the dipole coupling tensor in rad/s
        _, _, _, _, D = xyz2dd(xyz_a, xyz_b, spin_a, spin_b, compute_matrix=True)

        # Get weak heteronuclear RDC in Hz
        rdc = (2.0 / 3.0) * np.trace(S @ D) / (2 * np.pi)

    else:
        raise ValueError('unknown order specification type.')

    return float(np.real(rdc))


def _grumble(spin_a: str, spin_b: str, xyz_a: np.ndarray, xyz_b: np.ndarray, order_spec: tuple) -> None:
    """Consistency enforcement for xyz2rdc."""
    if (not isinstance(order_spec, (tuple, list))) or (len(order_spec) not in (2, 4)):
        raise ValueError('order_spec must be a tuple with 2 or 4 elements.')
    S = np.asarray(order_spec[0])
    if (not np.isrealobj(S)) or (S.shape != (3, 3)):
        raise ValueError('order_spec[0] must be a real 3x3 matrix.')
    if np.abs(np.trace(S)) > 10 * np.linalg.norm(S, 2) * np.finfo(float).eps:
        raise ValueError('order_spec[0] must be traceless.')
    if np.linalg.norm(S - S.T, 1) > 10 * np.linalg.norm(S, 2) * np.finfo(float).eps:
        raise ValueError('order_spec[0] must be symmetric.')
    if (not isinstance(spin_a, str)) or (not isinstance(spin_b, str)):
        raise ValueError('spin_a and spin_b must be strings.')
    if spin_a == spin_b:
        raise ValueError('spins A and B must belong to different isotopes.')
    xyz_a = np.asarray(xyz_a)
    xyz_b = np.asarray(xyz_b)
    if (not np.isrealobj(xyz_a)) or (xyz_a.size != 3):
        raise ValueError('xyz_a and xyz_b must be real vectors with three elements each.')
    if (not np.isrealobj(xyz_b)) or (xyz_b.size != 3):
        raise ValueError('xyz_a and xyz_b must be real vectors with three elements each.')
