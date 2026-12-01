"""
Analytical approximation to a spin locking process. This function oblite-
rates all spin-spin correlations and all magnetization components other
than those along the indicated direction. Syntax:

    rho = spinlock(spin_system, Lx, Ly, rho, direction)

Parameters:

    Lx         - X magnetization operator on the spins that
                 should be locked

    Ly         - Y magnetization operator on the spins that
                 should be locked

    rho        - state vector or a bookshelf stack thereof

    direction  - direction in which the spins should be lo-
                 cked, 'X' or 'Y'.

Outputs:

    rho        - state vector or a bookshelf stack thereof

Note: this is an approximation to what happens during a real spin locking
      process. If you need a very accurate simulation, you would need to
      model the spin locking explicitly by adding RF terms to the system
      Hamiltonian.

Translated from spinlock.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spinlock.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import step, homospoil
from spintropy.kernel.backend import is_gpu, issparse_any


def spinlock(
    spin_system: dict,
    Lx: np.ndarray | sps.spmatrix,
    Ly: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    direction: str,
) -> np.ndarray | sps.spmatrix:
    """Analytical approximation to a spin locking process."""

    # Check consistency
    _grumble(Lx, Ly, rho, direction)

    # Decide the direction
    if direction == 'X':
        # Destroy everything except for X magnetization
        rho = step(spin_system, Ly, rho, np.pi / 2)
        rho = homospoil(spin_system, rho, 'destroy')
        rho = step(spin_system, Ly, rho, -np.pi / 2)

    elif direction == 'Y':
        # Destroy everything except for Y magnetization
        rho = step(spin_system, Lx, rho, np.pi / 2)
        rho = homospoil(spin_system, rho, 'destroy')
        rho = step(spin_system, Lx, rho, -np.pi / 2)

    else:
        # Complain and bomb out
        raise ValueError('unrecognized spin locking direction.')

    return rho


def _grumble(
    Lx: np.ndarray | sps.spmatrix, Ly: np.ndarray | sps.spmatrix, rho: np.ndarray | sps.spmatrix, direction: str
) -> None:
    """Consistency enforcement for spinlock."""

    if not isinstance(direction, str) or direction not in ('X', 'Y'):
        raise ValueError("direction argument can be 'X' or 'Y'.")

    if Lx.shape[0] != Lx.shape[1] or Ly.shape[0] != Ly.shape[1]:
        raise ValueError('Lx and Ly must be square matrices.')

    # Exact Hermiticity test, keeping a sparse operand sparse
    for operand in (Lx, Ly):
        if sps.issparse(operand):
            is_hermitian = (operand != operand.conj().T).nnz == 0
        else:
            is_hermitian = np.array_equal(operand, operand.conj().T)
        if not is_hermitian:
            raise ValueError('Lx and Ly must be Hermitian square matrices.')

    if Lx.shape != Ly.shape:
        raise ValueError('Lx and Ly must have the same dimension.')

    if not (isinstance(rho, np.ndarray) or issparse_any(rho) or is_gpu(rho)) or rho.shape[0] != Lx.shape[0]:
        raise ValueError('rho must have the same number of rows as Lx and Ly.')


# To every dog - his bone and cage,
# To every wolf - his teeth and rage.
#
# Victor Tsoy
