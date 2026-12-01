"""
2nd and 4th order Iserles product quadrature generators for one
time propagation step in the case of state-independent Hamiltonian.

Syntax:

    H = isergen(HL, HM, HR, dt)

    H = isergen(HL, HM, HR, dt, spin_system=spin_system)

Parameters:

    HL - Hamiltonian at the left edge of the interval

    HM - (optional) Hamiltonian at the interval mid-
         point; if this is None, second order quad-
         rature is used.

    HR - Hamiltonian at the right edge of the interval

    dt - interval duration, seconds

    spin_system - (optional, keyword only) Spinach data object,
                  used only to report a product of two sparse
                  GPU matrices that is computed on the CPU; if
                  it is None, such a report goes to the console

Outputs:

    H  - effective evolution generator, to be used
         as exp(-1i*H*dt)

Translated from isergen.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.graham@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=isergen.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import mtimes_fallback


# DIV: 3b98c791e8ccf33b1963ab
def isergen(
    HL: np.ndarray | sps.spmatrix,
    HM: np.ndarray | sps.spmatrix | None,
    HR: np.ndarray | sps.spmatrix,
    dt: int | float | np.integer | np.floating,
    *,
    spin_system: dict | None = None,
) -> np.ndarray | sps.spmatrix:
    """Iserles product quadrature generator for one propagation step."""

    # Check consistency
    _grumble(HL, HM, HR, dt, spin_system)

    # Decide the quadrature
    if HM is None:
        # Second order product quadrature
        # DIV: 487fa6a486303a1aed9749
        H = (HL + HR) / 2.0 + (1j * dt / 6.0) * (
            mtimes_fallback(spin_system, HL, HR) - mtimes_fallback(spin_system, HR, HL)
        )

    else:
        # Fourth order product quadrature
        # DIV: 487fa6a486303a1aed9749
        H = (HL + 4.0 * HM + HR) / 6.0 + (1j * dt / 12.0) * (
            mtimes_fallback(spin_system, HL, HR) - mtimes_fallback(spin_system, HR, HL)
        )

    return H


def _grumble(
    HL: np.ndarray | sps.spmatrix,
    HM: np.ndarray | sps.spmatrix | None,
    HR: np.ndarray | sps.spmatrix,
    dt: int | float | np.integer | np.floating,
    spin_system: dict | None,
) -> None:
    """Input validation for isergen."""

    if not hasattr(HL, 'shape') or HL.shape[0] != HL.shape[1]:
        raise ValueError('HL must be a square matrix.')

    if not hasattr(HR, 'shape') or HR.shape[0] != HR.shape[1]:
        raise ValueError('HR must be a square matrix.')

    if HM is not None:
        if not hasattr(HM, 'shape') or HM.shape[0] != HM.shape[1]:
            raise ValueError('HM, if non-None, must be a square matrix.')

    if not np.isscalar(dt) or not np.isreal(dt):
        raise ValueError('dt must be a real scalar.')

    if (spin_system is not None) and (not isinstance(spin_system, dict)):
        raise ValueError('spin_system, if given, must be a Spinach data object.')
