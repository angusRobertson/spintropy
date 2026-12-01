"""
M2S sequence of Pileio and Levitt. Syntax:

    rho = m2s(spin_system, L, Hx, Hy, rho, J, delta_v)

Parameters:

    L       - background Liouvillian

    Hx      - X spin operator

    Hy      - Y spin operator

    rho     - initial state vector

    J       - J-coupling (Hz), the phase of the 90-degree pulse
              next to the lone tau delay follows its sign

    delta_v - Zeeman frequency difference (Hz)

Outputs:

    rho     - final state vector

Translated from m2s.m

MATLAB implementation author(s):

    a.j.allami@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=m2s.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import step


def m2s(
    spin_system: dict,
    L: np.ndarray | sps.spmatrix,
    Hx: np.ndarray | sps.spmatrix,
    Hy: np.ndarray | sps.spmatrix,
    rho: np.ndarray,
    J: int | float | np.integer | np.floating,
    delta_v: int | float | np.integer | np.floating,
) -> np.ndarray:
    """M2S (magnetisation to singlet) pulse sequence.

    Parameters
    ----------
    spin_system : dict
        Spin system specification dictionary.
    L : array_like
        Background Liouvillian matrix.
    Hx : array_like
        X spin operator matrix.
    Hy : array_like
        Y spin operator matrix.
    rho : np.ndarray
        Initial state vector.
    J : float
        J-coupling in Hz. The phase of the 90-degree pulse next to the
        lone tau delay follows its sign.
    delta_v : float
        Zeeman frequency difference in Hz.

    Returns
    -------
    rho : np.ndarray
        Final state vector.
    """

    # Check consistency
    _grumble(L, Hx, Hy, rho, J, delta_v)

    # Evolution time
    t = 1.0 / (4.0 * np.sqrt(J**2 + delta_v**2))

    # Repetition count
    # KEEP: 7f76a3977c363dfe7056b9
    m1 = int(np.floor(np.pi * abs(J) / (2 * abs(delta_v))))
    if m1 % 2 != 0:
        m1 += 1

    # Pulse sequence
    rho = step(spin_system, Hy, rho, np.pi / 2)
    for _ in range(m1):
        rho = step(spin_system, L, rho, t)
        rho = step(spin_system, Hx, rho, np.pi)
        rho = step(spin_system, L, rho, t)
    # KEEP: 6175a0a99202a6d72f5231
    rho = step(spin_system, Hx, rho, np.sign(J) * np.pi / 2)
    rho = step(spin_system, L, rho, t)
    for _ in range(m1 // 2):
        rho = step(spin_system, L, rho, t)
        rho = step(spin_system, Hx, rho, np.pi)
        rho = step(spin_system, L, rho, t)

    return rho


def _grumble(
    L: np.ndarray | sps.spmatrix,
    Hx: np.ndarray | sps.spmatrix,
    Hy: np.ndarray | sps.spmatrix,
    rho: np.ndarray,
    J: int | float | np.integer | np.floating,
    delta_v: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for m2s."""
    for name, mat in [('L', L), ('Hx', Hx), ('Hy', Hy)]:
        if not (isinstance(mat, np.ndarray) or sps.issparse(mat)):
            raise ValueError(f'{name} must be a matrix.')
        if hasattr(mat, 'ndim') and mat.ndim != 2:
            raise ValueError(f'{name} must be a matrix.')
    if L.shape != Hx.shape or Hx.shape != Hy.shape:
        raise ValueError('L, Hx and Hy matrices must have the same dimension.')
    rho_arr = np.asarray(rho) if not sps.issparse(rho) else rho
    if rho_arr.shape[0] != L.shape[1]:
        raise ValueError('dimensions of rho and L must be consistent.')
    if (
        isinstance(J, (bool, np.bool_))
        or (not np.isreal(J))
        or (not np.isscalar(J))
        or (not np.isfinite(J))
        or (J == 0)
    ):
        raise ValueError('J must be a non-zero finite real scalar.')
    if (
        isinstance(delta_v, (bool, np.bool_))
        or (not np.isreal(delta_v))
        or (not np.isscalar(delta_v))
        or (not np.isfinite(delta_v))
        or (delta_v == 0)
    ):
        raise ValueError('delta_v must be a non-zero finite real scalar.')
