"""
Redfield theory expressions for CSA relaxation, including
contributions from the antisymmetric part. Syntax:

    r1, r2 = rlx_csa(B0, isotope, Z, tau_c)

Parameters:

    B0       - magnet field, Tesla

    isotope  - the spins involved, e.g. '15N'

    Z        - chemical shift tensor, 3x3
               matrix in ppm

    tau_c    - second rank (1/6D) rotational
               correlation time, seconds

Outputs:

    r1       - longitudinal relaxation rate, Hz

    r2       - transverse relaxation rate, Hz

Note: CSA relaxation rate expressions do not depend on
      the spin quantum number

Translated from rlx_csa.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rlx_csa.m

"""

from __future__ import annotations

import numpy as np

from spintropy import spin, blinv


def rlx_csa(
    B0: int | float | np.integer | np.floating,
    isotope: str,
    Z: np.ndarray,
    tau_c: int | float | np.integer | np.floating,
) -> tuple[float, float]:
    """
    Redfield theory expressions for CSA relaxation, including
    contributions from the antisymmetric part.

    Parameters
    ----------
    B0 : float
        Magnet field in Tesla.

    isotope : str
        Isotope specification string, e.g. '15N'.

    Z : np.ndarray
        Chemical shift tensor, 3x3 matrix in ppm.

    tau_c : float
        Second rank (1/6D) rotational correlation time
        in seconds.

    Returns
    -------
    r1 : float
        Longitudinal relaxation rate in Hz.

    r2 : float
        Transverse relaxation rate in Hz.
    """

    # Check consistency
    _grumble(B0, isotope, Z, tau_c)

    # Get the carrier frequency
    _multipl, gamma, _ = spin(isotope)
    omega = B0 * (1 + np.trace(1e-6 * Z) / 3) * gamma

    # Get Blicharski's invariants
    Lsq, Dsq = blinv(1e-6 * Z)

    # Do the textbook math
    r1 = (1.0 / 2) * Lsq * omega**2 * tau_c / (1 + 9 * tau_c**2 * omega**2) + (2.0 / 15) * Dsq * omega**2 * tau_c / (
        1 + tau_c**2 * omega**2
    )

    r2 = (1.0 / 4) * Lsq * omega**2 * tau_c / (1 + 9 * tau_c**2 * omega**2) + (1.0 / 45) * Dsq * omega**2 * tau_c * (
        4 + 3 / (1 + tau_c**2 * omega**2)
    )

    return r1, r2


def _grumble(
    B0: int | float | np.integer | np.floating,
    isotope: str,
    Z: np.ndarray,
    tau_c: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for rlx_csa inputs."""
    if not isinstance(B0, (int, float, np.integer, np.floating)):
        raise ValueError('B0 must be a real number.')
    if not np.isreal(B0):
        raise ValueError('B0 must be a real number.')
    if not isinstance(tau_c, (int, float, np.integer, np.floating)):
        raise ValueError('tau_c must be a positive real number.')
    if not np.isreal(tau_c) or tau_c <= 0:
        raise ValueError('tau_c must be a positive real number.')
    if not isinstance(isotope, str):
        raise ValueError('isotope must be a character string.')
    if not isinstance(Z, np.ndarray) or not np.isrealobj(Z) or Z.shape != (3, 3):
        raise ValueError('Z must be a real 3x3 matrix.')


# Reality is that which, when you stop believing
# in it, doesn't go away.
#
# Philip K. Dick
