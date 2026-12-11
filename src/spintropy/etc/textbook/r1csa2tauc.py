"""
Estimates the rotational correlation time from the longitudinal
CSA relaxation rate. Syntax:

    tauc = r1csa2tauc(R1, del_sq, B0, isotope)

Parameters:

    R1      - longitudinal relaxation rate, Hz

    del_sq  - second rank invariant of the CSA,
              see blinv function

    B0      - magnetic field, Tesla

    isotope - isotope specification string, e.g. '1H'

Outputs:

    tauc    - rotational correlation time, seconds
              (two-element array with both roots of
              the quadratic equation)

Translated from r1csa2tauc.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=r1csa2tauc.m

"""

from __future__ import annotations

import numpy as np

from spintropy import spin


def r1csa2tauc(
    R1: int | float | np.integer | np.floating,
    del_sq: int | float | np.integer | np.floating,
    B0: int | float | np.integer | np.floating,
    isotope: str,
) -> np.ndarray:
    """
    Estimates the rotational correlation time from the
    longitudinal CSA relaxation rate.

    Parameters
    ----------
    R1 : float
        Longitudinal relaxation rate in Hz.

    del_sq : float
        Second rank invariant of the CSA.

    B0 : float
        Magnetic field in Tesla.

    isotope : str
        Isotope specification string, e.g. '1H'.

    Returns
    -------
    tauc : np.ndarray
        Two-element array of rotational correlation times
        in seconds (roots of the quadratic equation).
    """

    # Check consistency
    _grumble(R1, del_sq, B0, isotope)

    # Take plain numbers as NumPy doubles, whose division by zero and overflow give Inf
    # or NaN rather than raising; another NumPy float keeps its own type
    if not any(isinstance(value, np.floating) and value.dtype != np.float64 for value in (R1, del_sq, B0)):
        R1, del_sq, B0 = np.float64(R1), np.float64(del_sq), np.float64(B0)

    # Get the Zeeman frequency
    _multipl, gamma, _ = spin(isotope)
    omega = -B0 * gamma

    # Solve the quadratic equation, larger root first to avoid cancellation
    # DIV: 31943e1a795fe9de53410e
    with np.errstate(all='ignore'):
        discriminant = del_sq**2 * omega**4 - 225 * omega**2 * R1**2
        denominator = 15 * omega**2 * R1
        stays_real = denominator == 0 or np.isnan(discriminant) or np.isposinf(discriminant)
        sqrt_disc = np.sqrt(discriminant) if stays_real else np.sqrt(complex(discriminant))
        tauc_1 = (del_sq * omega**2 + sqrt_disc) / denominator
        tauc_0 = 1 / (omega**2 * tauc_1)

    # Check for imaginary components
    if not np.isreal(tauc_0) and not np.isreal(tauc_1):
        raise ValueError('no real solutions - physically impossible case.')

    tauc = np.array([np.real(tauc_0), np.real(tauc_1)])

    return tauc


def _grumble(
    R1: int | float | np.integer | np.floating,
    del_sq: int | float | np.integer | np.floating,
    B0: int | float | np.integer | np.floating,
    isotope: str,
) -> None:
    """Consistency enforcement for r1csa2tauc inputs."""
    if not isinstance(R1, (int, float, np.integer, np.floating)):
        raise ValueError('R1 must be a positive real number.')
    if not np.isreal(R1) or R1 <= 0:
        raise ValueError('R1 must be a positive real number.')
    if not isinstance(del_sq, (int, float, np.integer, np.floating)):
        raise ValueError('del_sq must be a positive real number.')
    if not np.isreal(del_sq) or del_sq <= 0:
        raise ValueError('del_sq must be a positive real number.')
    if not isinstance(B0, (int, float, np.integer, np.floating)):
        raise ValueError('B0 must be a real number.')
    if not np.isreal(B0):
        raise ValueError('B0 must be a real number.')
    if not isinstance(isotope, str):
        raise ValueError('isotope must be a character string.')


# Yet again, the attack is described as 'cowardly'. This
# is simply untrue: it must require immense, though repel-
# lent, courage to blow yourself up.
#
# Charles Moore
