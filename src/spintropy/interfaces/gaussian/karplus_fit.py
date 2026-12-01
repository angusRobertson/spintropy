"""
Fits a Karplus curve to a Gaussian dihedral angle scan. Syntax:

    A, B, C, sA, sB, sC = karplus_fit(dir_path, atoms)

Parameters:

    dir_path - path to the directory containing the
               Gaussian logs

    atoms    - a list of 4-element vectors of 0-based
               indices specifying atoms making up the dihe-
               dral angles of interest

Outputs:

    A,B,C    - coefficients for A*cos(phi)^2+B*cos(phi)+C

    sA,sB,sC - standard deviations of those coefficients

The directory specified in the first argument should contain
a series of Gaussian J-coupling calculation logs that differ
only in the value of the dihedral angle in question.

Translated from karplus_fit.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=Karplus_fit.m

"""

from __future__ import annotations

import os
import glob

import numpy as np
import matplotlib.pyplot as plt

from spintropy import jacobianest, dihedral, parfor, kfigure, kgrid, kxlabel, kylabel


def _karplus_fit_algorithm(n: int, logfiles: list[str]) -> dict:
    """One Gaussian log file."""

    # Import here to avoid circular imports
    from spintropy import gparse

    # Parse the file
    return gparse(logfiles[n])


def _grumble(dir_path: str, atoms: list[np.ndarray]) -> None:
    """Consistency enforcement."""
    if not isinstance(dir_path, str):
        raise ValueError('dir_path must be a character string.')
    if not isinstance(atoms, list):
        raise ValueError('atoms must be a list of 4-element vectors.')


def karplus_fit(dir_path: str, atoms: list[np.ndarray]) -> tuple[float, float, float, float, float, float]:
    """Fits a Karplus curve to a Gaussian dihedral angle scan.

    Parameters
    ----------
    dir_path : str
        Path to the directory containing the Gaussian logs.
    atoms : list of np.ndarray
        A list of 4-element arrays specifying atoms making up the
        dihedral angles of interest.

    Returns
    -------
    A : float
        Karplus coefficient A.
    B : float
        Karplus coefficient B.
    C : float
        Karplus coefficient C.
    sA : float
        Standard deviation of A.
    sB : float
        Standard deviation of B.
    sC : float
        Standard deviation of C.

    References
    ----------
    ilya.kuprov@weizmann.ac.il
    https://spindynamics.org/wiki/index.php?title=Karplus_fit.m
    """
    # Check consistency
    _grumble(dir_path, atoms)

    # Get all log files in the directory
    logfiles = sorted(glob.glob(os.path.join(dir_path, '*.log')))

    # Preallocate the arrays
    n_atoms = len(atoms)
    n_files = len(logfiles)
    phi = np.zeros((n_atoms, n_files))
    J = np.zeros((n_atoms, n_files))

    # Parse the files
    props = parfor(_karplus_fit_algorithm, range(n_files), (logfiles,))

    # Extract parameters
    for n in range(n_files):
        try:
            for k in range(n_atoms):
                a = atoms[k]
                phi[k, n] = dihedral(
                    props[n]['std_geom'][a[0]],
                    props[n]['std_geom'][a[1]],
                    props[n]['std_geom'][a[2]],
                    props[n]['std_geom'][a[3]],
                )
                J[k, n] = props[n]['j_couplings'][a[0], a[3]]
        except Exception:
            print(f'Gaussian log file {os.path.basename(logfiles[n])} could not be interpreted, skipped.')
            phi[:, n] = np.nan
            J[:, n] = np.nan

    # Eliminate NaNs
    mask = np.isnan(phi) | np.isnan(J)
    phi[mask] = np.nan
    J[mask] = np.nan
    phi_flat = phi.ravel(order='F')
    J_flat = J.ravel(order='F')
    valid = ~np.isnan(phi_flat)
    phi_flat = phi_flat[valid]
    J_flat = J_flat[valid]

    # Rotate phi into [0, 360]
    phi_flat = np.mod(phi_flat, 360.0)

    # Compute basis cosines
    cosine_2 = np.cos(np.deg2rad(phi_flat)) ** 2
    cosine_1 = np.cos(np.deg2rad(phi_flat))
    cosine_0 = np.ones_like(phi_flat)

    # Run linear least squares
    basis = np.column_stack([cosine_2, cosine_1, cosine_0])
    result, _, _, _ = np.linalg.lstsq(basis, J_flat, rcond=None)
    A_val = result[0]
    B_val = result[1]
    C_val = result[2]

    # Vector of residuals
    def vec_res(x: np.ndarray) -> np.ndarray:
        return J_flat - x[0] * cosine_2 - x[1] * cosine_1 - x[2] * cosine_0

    # Sum of squared residuals
    def sum_res_sq(x: np.ndarray) -> float:
        return float(np.sum(vec_res(x) ** 2))

    # Compute the Jacobian at the optimal point
    jac, _ = jacobianest(vec_res, result)

    # Get the Studentized residual
    sdr = np.sqrt(sum_res_sq(result) / (len(J_flat) - 3))

    # Get the standard deviations
    jtj = jac.T @ jac
    jtj_inv = np.linalg.inv(jtj)
    stdevs = np.sqrt(np.diag(sdr**2 * jtj_inv))
    sA = stdevs[0]
    sB = stdevs[1]
    sC = stdevs[2]

    # Plot Karplus curve
    # DIV: 81c32012e0a11f96cd9ac6
    kfigure()
    plt.plot(phi_flat, J_flat, 'ro')
    kgrid()
    psi = np.linspace(0, 360, 128)
    plt.plot(psi, A_val * np.cos(np.deg2rad(psi)) ** 2 + B_val * np.cos(np.deg2rad(psi)) + C_val, 'b-')

    # Axis labels and tight limits
    kxlabel('dihedral angle, degrees')
    kylabel('$J$-coupling, Hz')
    plt.autoscale(tight=True)

    return A_val, B_val, C_val, sA, sB, sC
