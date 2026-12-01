"""
Directional derivatives for the trapezium product quadrature published
by Iserles and Norsett (see Corollary 3.3) in

              https://doi.org/10.1098/rsta.1999.0362

The derivatives are of the following propagator:

         expm(-i*((HL+HR)/2+i*dt*(sqrt(3)/12)*[HL,HR])*dt)

with respect to the coefficients cL,cR in the evolution generators
HL and HR on the left and the right side of the interval respectively.
Evolution generators HL and HR are split into the drift part Ho and
the control part Hc, such that HL=Ho+cL*Hc and HR=Ho+cR*Hc on the
left and the right edge of the interval.

The derivatives are calculated using Eq 16 of Goodwin and Kuprov

                https://doi.org/10.1063/1.4928978

Syntax:

            DL, DR = trapdiff(spin_system, Hd, Hc, dt, cL, cR)

Parameters:

    Hd - a list of two matrices containing drift
         generators at the left (first element) and the
         right (second element) edge of the interval

    Hc - control operator or superoperator

    dt - interval duration, seconds

    cL - control operator coefficient at the
         left edge of the interval

    cR - control operator coefficient at the
         right edge of the interval

Outputs:

    DL - derivative of the interval propagator
         with respect to cL

    DR - derivative of the interval propagator
         with respect to cR

Translated from trapdiff.m

MATLAB implementation author(s):

    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=trapdiff.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import add_citation


@add_citation('Iserles1999', 'Lie group differential equation solvers')
@add_citation('Goodwin2015', 'Auxiliary matrix formalism')
def trapdiff(
    spin_system: dict,
    Hd: list,
    Hc: np.ndarray | sps.spmatrix,
    dt: int | float | np.integer | np.floating,
    cL: int | float | np.integer | np.floating,
    cR: int | float | np.integer | np.floating,
) -> tuple[np.ndarray | sps.spmatrix, np.ndarray | sps.spmatrix]:
    """Compute directional derivatives for the trapezium product quadrature.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    Hd : list
        List of two matrices: drift generators at left and right edges.
    Hc : matrix
        Control operator or superoperator.
    dt : float
        Interval duration in seconds.
    cL : float
        Control coefficient at the left edge.
    cR : float
        Control coefficient at the right edge.

    Returns
    -------
    DL : matrix
        Derivative w.r.t. cL.
    DR : matrix
        Derivative w.r.t. cR.
    """
    # Lazy import to avoid circular dependencies
    from spintropy import dirdiff

    # Check consistency
    _grumble(Hd, Hc, dt, cL, cR)

    # Precompute directions
    H_dir_L = (1 / 2) * Hc + 1j * dt * (np.sqrt(3) / 12) * (Hc @ Hd[1] - Hd[1] @ Hc)
    H_dir_R = (1 / 2) * Hc + 1j * dt * (np.sqrt(3) / 12) * (Hd[0] @ Hc - Hc @ Hd[0])

    # Call directional derivative function
    D = dirdiff(spin_system, (Hd[0] + Hd[1]) / 2 + cL * H_dir_L + cR * H_dir_R, H_dir_L, dt, 2)
    DL = D[1]

    D = dirdiff(spin_system, (Hd[0] + Hd[1]) / 2 + cL * H_dir_L + cR * H_dir_R, H_dir_R, dt, 2)
    DR = D[1]

    return DL, DR


def _grumble(
    Hd: list,
    Hc: np.ndarray | sps.spmatrix,
    dt: int | float | np.integer | np.floating,
    cL: int | float | np.integer | np.floating,
    cR: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement."""
    if not isinstance(Hd, list):
        raise ValueError('Hd must be a list of matrices.')
    if len(Hd) != 2:
        raise ValueError('Hd must contain exactly two drift generators.')
    for n in range(len(Hd)):
        if not hasattr(Hd[n], 'shape') or Hd[n].shape[0] != Hd[n].shape[1] or Hd[n].shape[0] != Hd[0].shape[0]:
            raise ValueError('all elements of Hd list must be square matrices of the same size.')
    if not hasattr(Hc, 'shape') or Hc.shape[0] != Hc.shape[1] or Hc.shape[0] != Hd[0].shape[0]:
        raise ValueError('Hc must have the same size as drift generators.')
    if not np.isreal(dt) or not np.isscalar(dt) or dt <= 0:
        raise ValueError('dt must be a positive real scalar.')
    if np.size(cL) != 1 or np.size(cR) != 1 or not np.isreal(cL) or not np.isreal(cR):
        raise ValueError('cL and cR must be real scalars.')
