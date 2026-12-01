"""
Calculates a high-temperature estimate of the residual anisotropic
chemical shift from user-supplied CSA tensor and magnetic susceptibility
tensor. Syntax:

    racs = csa2racs(csa, chi, B, T)

Parameters:

    csa  - 3x3 chemical shift tensor in ppm

    chi  - 3x3 magnetic susceptibility tensor in cubic Angstroms

    T    - absolute temperature in Kelvin

    B    - magnetic induction in Tesla

Outputs:

    racs - residual anisotropic chemical shift in ppm

The function implements Equation (2) from the paper by Otting
and company: http://dx.doi.org/10.1021/ja0564259

Translated from csa2racs.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=csa2racs.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, isnumeric, mat2sphten, sphten2mat


@add_citation('John2005', 'Residual CSA correction for pseudocontact shifts')
def csa2racs(
    csa: np.ndarray,
    chi: np.ndarray,
    B: int | float | np.integer | np.floating,
    T: int | float | np.integer | np.floating,
) -> float:
    """Computes residual anisotropic chemical shift.

    Parameters
    ----------
    csa : np.ndarray
        3x3 chemical shift tensor in ppm.
    chi : np.ndarray
        3x3 magnetic susceptibility tensor in cubic Angstroms.
    B : float
        Magnetic induction in Tesla.
    T : float
        Absolute temperature in Kelvin.

    Returns
    -------
    racs : float
        Residual anisotropic chemical shift in ppm.
    """

    # Check consistency
    _grumble(csa, chi, B, T)

    # Fundamental constants
    mu_0 = 4 * np.pi * 1e-7
    k_b = 1.38064852e-23

    # Keep the second rank in the CSA
    rank0, rank1, rank2 = mat2sphten(csa)
    csa = sphten2mat(np.zeros(1), np.zeros(3), rank2)

    # Keep the second rank in the susceptibility
    rank0, rank1, rank2 = mat2sphten(chi)
    chi = sphten2mat(np.zeros(1), np.zeros(3), rank2)

    # Reduce the field and the temperature to scalars, so that a size-one array does not make the answer an array
    B = np.asarray(B).item()
    T = np.asarray(T).item()

    # Compute the RACS
    racs = 1e-30 * (B**2 / (15 * mu_0 * k_b * T)) * np.trace(csa @ chi)

    return float(np.real(racs))


def _grumble(
    csa: np.ndarray,
    chi: np.ndarray,
    B: int | float | np.integer | np.floating,
    T: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for csa2racs."""
    if (not np.isrealobj(csa)) or (csa.ndim != 2) or (csa.shape != (3, 3)):
        raise ValueError('csa must be a real 3x3 matrix.')
    if (not np.isrealobj(chi)) or (chi.ndim != 2) or (chi.shape != (3, 3)):
        raise ValueError('chi must be a real 3x3 matrix.')
    if not (isnumeric(B) and np.isrealobj(B) and np.size(B) == 1):
        raise ValueError('B must be a real scalar.')
    if not (isnumeric(T) and np.isrealobj(T) and np.size(T) == 1 and np.asarray(T).ravel()[0] > 0):
        raise ValueError('T must be a positive real scalar.')
