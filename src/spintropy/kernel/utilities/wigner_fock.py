"""
Wigner function of a bosonic mode state given as a density matrix
in a truncated Fock basis, evaluated at the specified points of the
phase space through the displaced parity operator (Royer, Phys.
Rev. A 15, 449, 1977):

         W(alpha)=(2/pi)*trace(rho*D(alpha)*P*D(alpha)')

where D(alpha)=expm(alpha*a'-conj(alpha)*a) is the displacement
operator and P=expm(1i*pi*a'*a) is the photon number parity ope-
rator, both built from the ladder operators truncated to the di-
mension of the density matrix. Syntax:

    W = wigner_fock(rho, alpha)

Parameters:

    rho    - density matrix of the mode in the Fock basis
             with the levels in ascending order, [n x n]

    alpha  - complex phase space coordinates, an array of
             any size; the real part is the position qua-
             drature and the imaginary part is the momen-
             tum quadrature in the units where a coherent
             state |beta> has W=(2/pi)*exp(-2*|alpha-beta|^2)

Outputs:

    W      - Wigner function values, a real array of the
             same size as alpha, normalised to a unit in-
             tegral over the complex plane

Note: the Fock basis must be large enough for the displaced
      states to fit: with the highest occupied level m of rho,
      n must be well above (sqrt(m)+|alpha|)^2 at every point,
      otherwise the truncated displacement operator distorts
      the values; pad the density matrix with zero rows and
      columns when the state itself lives in a smaller space,
      and check the unit integral on the grid in use.

Translated from wigner_fock.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=wigner_fock.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from spintropy import add_citation


@add_citation('Royer1977', 'Wigner function as displaced parity expectation')
def wigner_fock(
    rho: np.ndarray | sps.spmatrix,
    alpha: np.ndarray | sps.spmatrix | float | complex | np.floating | np.complexfloating,
) -> np.ndarray:
    """Wigner function of a bosonic mode density matrix in a truncated Fock basis.

    Parameters
    ----------
    rho : np.ndarray or sparse matrix
        Density matrix of the mode in the Fock basis, levels in ascending
        order, square of dimension at least 2.
    alpha : np.ndarray or sparse matrix or float or complex
        Complex phase space coordinates, an array of any size.

    Returns
    -------
    W : np.ndarray
        Real Wigner function values, same shape as alpha.
    """

    # Check consistency
    _grumble(rho, alpha)

    # Phase space coordinates as a dense array
    # DIV: ede9eabbf0356889e212bd
    alpha = alpha.toarray() if sps.issparse(alpha) else np.asarray(alpha)

    # Annihilation and parity operators in the truncated Fock basis
    nlevels = rho.shape[0]
    an_op = np.diag(np.sqrt(np.arange(1, nlevels, dtype=np.float64)), 1)
    parity = np.diag((-1.0) ** np.arange(nlevels))

    # Displaced parity expectation values at the grid points
    # DIV: 5e2bd3d48f77546d6db5f0
    W = np.zeros(alpha.shape)
    for n in range(alpha.size):
        disp_op = sla.expm(alpha.flat[n] * an_op.conj().T - np.conj(alpha.flat[n]) * an_op)
        W.flat[n] = (2 / np.pi) * np.real(np.trace(rho @ (disp_op @ parity @ disp_op.conj().T)))

    return W


def _grumble(
    rho: np.ndarray | sps.spmatrix,
    alpha: np.ndarray | sps.spmatrix | float | complex | np.floating | np.complexfloating,
) -> None:
    """Consistency enforcement for wigner_fock inputs."""

    if (
        (not _isfloat(rho))
        or (np.ndim(rho) != 2)
        or (rho.shape[0] != rho.shape[1])
        or (rho.shape[0] < 2)
        or (not np.all(np.isfinite(rho.tocoo().data if sps.issparse(rho) else rho)))
    ):
        raise ValueError('rho must be a square floating-point matrix of dimension at least 2 with finite elements.')
    tol = np.sqrt(np.finfo(rho.dtype).eps)
    norm_one = spla.norm if sps.issparse(rho) else np.linalg.norm
    if norm_one(rho - rho.conj().T, 1) > tol * norm_one(rho, 1):
        raise ValueError('rho must be Hermitian.')
    if abs(rho.diagonal().sum() - 1) > tol:
        raise ValueError('rho must have unit trace.')
    rho_herm = (rho + rho.conj().T) / 2
    if np.min(np.linalg.eigvalsh(rho_herm.toarray() if sps.issparse(rho_herm) else rho_herm)) < -tol:
        raise ValueError('rho must be positive semidefinite.')
    if (not _isfloat(alpha)) or (not np.all(np.isfinite(alpha.tocoo().data if sps.issparse(alpha) else alpha))):
        raise ValueError('alpha must be a floating-point array with finite elements.')


def _isfloat(value: object) -> bool:
    """True for a single- or double-precision value, real or complex, judged by its dtype alone."""

    if isinstance(value, np.ndarray) or sps.issparse(value):
        dtype = value.dtype
    elif isinstance(value, (float, complex, np.floating, np.complexfloating)):
        dtype = np.asarray(value).dtype
    else:
        return False
    # DIV: 288891525a2a4af6c197d5
    return dtype in (np.dtype(np.float32), np.dtype(np.float64), np.dtype(np.complex64), np.dtype(np.complex128))
