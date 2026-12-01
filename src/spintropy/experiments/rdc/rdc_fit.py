"""
Linear least squares fitter for residual dipolar couplings.
Isotope pairs are arbitrary heteronuclear; multiple isotope
pairs may be supplied at the same time. Syntax:

    S = rdc_fit(isotopes, xyz, rdc)

Parameters:

    isotopes - list of [str, str] pairs with isotope specifications,
               e.g. [['13C', '1H'], ['15N', '1H']]

    xyz      - list of [array, array] pairs with Cartesian coordinates
               in Angstroms

    rdc      - column vector with residual dipolar couplings in Hz

Outputs:

    S        - Saupe order matrix, a symmetric real dimensionless
               3x3 matrix

Translated from rdc_fit.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rdc_fit.m

"""

from __future__ import annotations

import numpy as np

from spintropy import xyz2dd, mat2sphten, sphten2mat
from spintropy.kernel.utilities.transfermat import _mldivide, _pivoted_qr


def rdc_fit(isotopes: list[list[str]], xyz: list[list[np.ndarray]], rdc: np.ndarray) -> np.ndarray:
    """Fits Saupe order matrix to residual dipolar coupling data.

    Parameters
    ----------
    isotopes : list of [str, str]
        Isotope pairs, e.g. [['13C', '1H'], ['15N', '1H']].
    xyz : list of [np.ndarray, np.ndarray]
        Coordinate pairs, each element a 3-element vector in Angstroms.
    rdc : np.ndarray
        Column vector of RDC values in Hz.

    Returns
    -------
    S : np.ndarray
        Saupe order matrix (3x3, symmetric, traceless, dimensionless).
    """

    # Check consistency
    _grumble(isotopes, xyz, rdc)

    rdc = np.asarray(rdc, dtype=float).ravel()
    n_pairs = len(isotopes)

    # Build dipolar tensor array
    D_list = []
    for n in range(n_pairs):
        # Get the dipole-dipole coupling tensor
        _, _, _, _, D_n = xyz2dd(xyz[n][0], xyz[n][1], isotopes[n][0], isotopes[n][1], compute_matrix=True)

        # Extract second rank component
        _, _, D_n = mat2sphten(D_n)
        D_list.append(D_n)

    # Stack the rank-2 components into an (n_pairs, 5) matrix, conjugated, one row per pair
    D_matrix = np.column_stack(D_list).conj().T

    # Run pseudoinverse least squares
    S = (3.0 / 2.0) * _backslash(D_matrix, 2 * np.pi * rdc)

    # Convert back into a matrix
    S = np.real(sphten2mat(None, None, S))

    return S


def _backslash(D_matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """MATLAB's backslash on the dipolar matrix.

    With full column rank the least squares solution is unique. Short of that,
    a square matrix goes through LU, whose zero pivot gives Inf or NaN, and a
    rectangular one has the basic solution of QR with column pivoting. The rank
    and its tolerance are those MATLAB R2025b's backslash prints in its warning.

    DIV: 57a31983df6362ec2bea9a
    """

    # Full column rank has one answer, whichever factorisation finds it
    _, _, _, rank, _ = _pivoted_qr(D_matrix)
    if rank == D_matrix.shape[1]:
        return np.linalg.lstsq(D_matrix, rhs, rcond=None)[0]

    # Short of it, the answer and any warning are those of backslash
    return _mldivide(D_matrix, rhs[:, np.newaxis])[:, 0]


def _grumble(isotopes: list[list[str]], xyz: list[list[np.ndarray]], rdc: np.ndarray) -> None:
    """Consistency enforcement for rdc_fit."""
    if not isinstance(isotopes, list):
        raise ValueError('isotopes must be a list of [str, str] pairs.')
    for n, pair in enumerate(isotopes):
        if (not isinstance(pair, (list, tuple))) or (len(pair) != 2):
            raise ValueError('isotopes must be a list of [str, str] pairs.')
        if (not isinstance(pair[0], str)) or (not isinstance(pair[1], str)):
            raise ValueError('isotopes must be a list of [str, str] pairs.')
        if pair[0] == pair[1]:
            raise ValueError('spins in each pair must belong to different isotopes.')
    if not isinstance(xyz, list):
        raise ValueError('xyz must be a list of [array, array] pairs.')
    for n, pair in enumerate(xyz):
        if (not isinstance(pair, (list, tuple))) or (len(pair) != 2):
            raise ValueError('xyz must be a list of [array, array] pairs.')
        for vec in pair:
            vec = np.asarray(vec)
            if (not np.isrealobj(vec)) or (vec.size != 3):
                raise ValueError('elements of xyz must be real three-element vectors.')
    rdc = np.asarray(rdc)
    if not np.isrealobj(rdc):
        raise ValueError('rdc must be a vector with real elements.')
    if (len(isotopes) != len(xyz)) or (len(xyz) != rdc.size):
        raise ValueError('all inputs must have the same number of rows.')
