"""
Distortion kernel of the QxSPEN experiment and its derivatives.

Syntax:

    K, dK_dgam, dK_ddel = qxspen_kernel(FOVy, NSR, Nyacq, alp, bet, gam, del_)

Parameters:

    FOVy    - field of view along Y, mm

    NSR     - number of points in the reconstruction
              by regularisation

    Nyacq   - number of points that is acquired
              by the instrument

    alp     - an uncertain magic number that IK does
              not understand, ask Ke Dai

    bet     - an uncertain magic number that IK does
              not understand, ask Ke Dai

    gam     - slope of the linear phase, rad/mm

    del_    - constant phase, radians

Outputs:

    K       - QxSPEN kernel matrix

    dK_dgam - derivative of K with respect to gam

    dK_ddel - derivative of K with respect to del

Note: a dangerous numerical integration stage with a fixed point count
      is used - must be replaced with an analytical expression!

Translated from qxspen_kernel.m

MATLAB implementation author(s):

    ke.dai@weizmann.ac.il
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=qxspen_kernel.m

"""

from __future__ import annotations

import numpy as np

from spintropy import mlinspace


def qxspen_kernel(
    FOVy: int | float | np.integer | np.floating,
    NSR: int,
    Nyacq: int,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
    del_: int | float | np.integer | np.floating,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distortion kernel of the QxSPEN experiment and its derivatives."""

    # Check consistency
    _grumble(FOVy, NSR, Nyacq, alp, bet, gam, del_)

    # Location grid in the [...] dimension
    yacq = mlinspace(-FOVy / 2, FOVy / 2, Nyacq).reshape(-1, 1)

    # Location grid and step in the [...] dimension
    ySR = np.linspace(-FOVy / 2, FOVy / 2, NSR)
    deltaySR = ySR[1] - ySR[0]

    # Preallocate the answers
    K = np.zeros((Nyacq, NSR), dtype=complex)

    # Loop over [...]
    for m in range(NSR):
        # Location grid in the integration dimension (to do: adaptive accuracy control)
        yint = np.linspace(ySR[m] - deltaySR / 2, ySR[m] + deltaySR / 2, 100).reshape(1, -1)

        # Compute kernel element
        K[:, m] = (
            np.trapezoid(np.sinc(alp * (yint - yacq)) * np.exp(1j * bet * (yint - yacq) ** 2), axis=1)
            * np.exp(1j * bet * yacq.flatten() ** 2)
            * np.exp(1j * gam * yacq.flatten())
            * np.exp(1j * del_)
        )

    # Compute the derivatives
    dK_dgam = 1j * yacq.flatten()[:, np.newaxis] * K
    dK_ddel = 1j * K

    # Normalise the outputs
    nfactor = np.linalg.norm(K, 2)
    K = K / nfactor
    dK_dgam = dK_dgam / nfactor
    dK_ddel = dK_ddel / nfactor

    return K, dK_dgam, dK_ddel


def _grumble(
    FOVy: int | float | np.integer | np.floating,
    NSR: int,
    Nyacq: int,
    alp: int | float | np.integer | np.floating,
    bet: int | float | np.integer | np.floating,
    gam: int | float | np.integer | np.floating,
    del_: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement."""
    if (
        not np.issubdtype(np.asarray(FOVy).dtype, np.number)
        or not np.isrealobj(FOVy)
        or not (np.size(FOVy) == 1)
        or not np.issubdtype(np.asarray(NSR).dtype, np.number)
        or not np.isrealobj(NSR)
        or not (np.size(NSR) == 1)
        or not np.issubdtype(np.asarray(Nyacq).dtype, np.number)
        or not np.isrealobj(Nyacq)
        or not (np.size(Nyacq) == 1)
        or not np.issubdtype(np.asarray(alp).dtype, np.number)
        or not np.isrealobj(alp)
        or not (np.size(alp) == 1)
        or not np.issubdtype(np.asarray(bet).dtype, np.number)
        or not np.isrealobj(bet)
        or not (np.size(bet) == 1)
        or not np.issubdtype(np.asarray(gam).dtype, np.number)
        or not np.isrealobj(gam)
        or not (np.size(gam) == 1)
        or not np.issubdtype(np.asarray(del_).dtype, np.number)
        or not np.isrealobj(del_)
        or not (np.size(del_) == 1)
    ):
        raise ValueError('all arguments must be real scalars.')
    if not np.isfinite(NSR) or np.asarray(NSR) < 2 or np.mod(NSR, 1) != 0:
        raise ValueError('NSR must be a finite real integer greater than or equal to 2.')
    if not np.isfinite(Nyacq) or np.asarray(Nyacq) < 1 or np.mod(Nyacq, 1) != 0:
        raise ValueError('Nyacq must be a finite positive real integer.')
