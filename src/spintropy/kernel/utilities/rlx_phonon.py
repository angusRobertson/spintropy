"""
Spin-phonon relaxation in the generalised Lindblad form of Saito,
Miyashita, and De Raedt (Phys. Rev. B 60, 14553 (1999)), as used by
Nakano and Miyashita (J. Phys. Soc. Jpn. 70, 2151 (2001)) for the
magnetisation dynamics of molecular magnets. A phonon bath with the
spectral density I(w)=I0*w^alpha*theta(w) couples to the spin system
through a Hermitian operator X; the dissipator is

               d(rho)/dt = -pi*([X,R*rho]+[X,R*rho]')

where the thermally dressed coupling operator R is built in the ei-
genbasis of the current Hamiltonian from the transition frequencies
w_kn=(E_k-E_n):

      <k|R|n> = <k|X|n> * (I(w_kn)-I(-w_kn))/(exp(hbar*w_kn/kT)-1)

and the square of the coupling constant lambda of the original
papers is absorbed into the prefactor I0 of the spectral density.

The function returns either the dressed operator R in the basis in
which H and X are supplied, for dissipators applied as Hilbert space
matrix products, or the Liouville space superoperator of the dissi-
pator: the Hermitian conjugate term is linear in rho for Hermitian
rho, and so the dissipator is an ordinary superoperator acting on
the column-stretched density matrix. Syntax:

    R = rlx_phonon(spin_system, H, X, I0, alpha, T, form)

Parameters:

    H     - Hilbert space Hamiltonian, rad/s, at the current
            magnetic field and orientation

    X     - Hilbert space spin-phonon coupling operator; the
            coupling constant lambda is absorbed into I0

    I0    - phonon spectral density prefactor times lambda^2,
            such that lambda^2*I(w)=I0*w^alpha; the units are
            (rad/s)^(1-alpha)

    alpha - spectral density exponent, 1 (Ohmic) or above
            (super-Ohmic); sub-Ohmic baths make the zero
            frequency limit diverge and are not supported

    T     - phonon bath temperature, Kelvin

    form  - 'hilb' returns the dressed coupling operator R,
            'liouv' returns the relaxation superoperator

Outputs:

    R     - for 'hilb', the dressed coupling operator in the
            basis in which H and X are given, such that the
            dissipator is -pi*([X,R*rho]+[X,R*rho]'); for
            'liouv', the relaxation superoperator in the
            Liouville space of that basis, to be added to
            the Liouvillian as L=H_comm+1i*R

Note: the dissipator depends on the Hamiltonian and must be re-
      built whenever the field changes; pulsed_field.py does this
      at every stair of the field profile, supplying H as the
      diagonal matrix of its eigenvalues and X in the same eigen-
      basis, in which case the diagonalisation is skipped and
      the dressed operator is returned in that eigenbasis.

Note: the thermal factor has a finite limit at zero frequency for
      alpha>=1, which is taken analytically when hbar*w/kT is below
      1e-3; Boltzmann exponents above 700 are treated as infinite.

Note: the trace is conserved (the unit state is a left null vector
      of the superoperator) because X is Hermitian; the unit state
      itself is not stationary, the relaxation destination is the
      thermal equilibrium state of H at temperature T.

Translated from rlx_phonon.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rlx_phonon.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from spintropy import add_citation


@add_citation('Saito1999', 'Generalised Lindblad spin-phonon dissipator')
@add_citation('Nakano2001', 'Spin-phonon dissipator for molecular magnets')
def rlx_phonon(
    spin_system: dict,
    H: np.ndarray | sps.spmatrix,
    X: np.ndarray | sps.spmatrix,
    I0: int | float | np.integer | np.floating,
    alpha: int | float | np.integer | np.floating,
    T: int | float | np.integer | np.floating,
    form: str,
) -> np.ndarray | sps.spmatrix:
    """Spin-phonon dressed coupling operator or relaxation superoperator."""

    # Check consistency
    _grumble(H, X, I0, alpha, T, form)

    # Eigensystem of the Hamiltonian and the coupling operator in the eigenbasis
    if _isdiag(H):
        V = sps.eye(H.shape[0], format='csc')
        # DIV: 59fe49acbdbf28207d360c
        E = np.real(H.diagonal()) if sps.issparse(H) else np.real(np.diagonal(H))
        XE = X
    else:
        # DIV: 44735a3368229306348612
        E, V = np.linalg.eigh(H.toarray() if sps.issparse(H) else np.asarray(H))
        XE = V.conj().T @ X @ V
        XE = (XE + XE.conj().T) / 2

    # Transition frequencies and Boltzmann exponents
    w = E[:, None] - E[None, :]
    beta_w = spin_system['tols']['hbar'] * w / (spin_system['tols']['kbol'] * T)

    # Thermal spectral density difference, with the small and large exponent limits
    num = I0 * (np.maximum(w, 0) ** alpha - np.maximum(-w, 0) ** alpha)
    phi = np.zeros(w.shape)
    normal = (np.abs(beta_w) >= 1e-3) & (beta_w <= 700)
    small = np.abs(beta_w) < 1e-3
    phi[normal] = num[normal] / np.expm1(beta_w[normal])
    phi[small] = (
        I0 * np.abs(w[small]) ** (alpha - 1) * (spin_system['tols']['kbol'] * T / spin_system['tols']['hbar'])
        - I0 * np.sign(w[small]) * np.abs(w[small]) ** alpha / 2
    )

    # Dressed coupling operator back in the basis of the Hamiltonian
    # DIV: bb062123933b782ce5c461
    R = V @ (XE.multiply(phi) if sps.issparse(XE) else XE * phi) @ V.conj().T

    # Liouville space dissipator, column-stretched density matrix convention
    if form == 'liouv':
        unit = sps.eye(H.shape[0], format='csc')
        # KEEP: 2c3238db3eed05983bb49f
        # DIV: cea9a32dab7192068425db
        R = -np.pi * (
            sps.kron(unit, X @ R, format='csc')
            - sps.kron(X.T, R, format='csc')
            + sps.kron((R.conj().T @ X).T, unit, format='csc')
            - sps.kron(R.conj(), X, format='csc')
        )

    return R


def _isdiag(matrix: np.ndarray | sps.spmatrix) -> bool:
    """True when every element off the main diagonal is zero."""

    # Stored entries off the diagonal must all be zeros
    if sps.issparse(matrix):
        coo = matrix.tocoo()
        return bool(np.all((coo.row == coo.col) | (coo.data == 0)))

    # Both triangles strictly away from the diagonal must be empty
    return bool(np.count_nonzero(np.triu(matrix, 1)) == 0 and np.count_nonzero(np.tril(matrix, -1)) == 0)


def _isnumeric(value: object) -> bool:
    """True for numeric arrays, sparse matrices and numbers, booleans excluded."""

    # Sparse matrices carry their type in the dtype
    if sps.issparse(value):
        return bool(np.issubdtype(value.dtype, np.number))

    # Numbers and numeric arrays, and nothing else
    if isinstance(value, (int, float, complex, np.number, np.ndarray)):
        return bool(np.issubdtype(np.asarray(value).dtype, np.number))
    return False


def _ishermitian(matrix: np.ndarray | sps.spmatrix) -> bool:
    """True for a square matrix exactly equal to its conjugate transpose."""

    # Only square two-dimensional arrays qualify
    if np.ndim(matrix) != 2 or matrix.shape[0] != matrix.shape[1]:
        return False

    # Exact element-wise equality, so that a NaN anywhere fails the test
    if sps.issparse(matrix):
        return bool((matrix != matrix.conj().T).nnz == 0)
    return bool(np.array_equal(matrix, matrix.conj().T))


def _isfinite(matrix: np.ndarray | sps.spmatrix) -> bool:
    """True when every element of a dense or sparse array is finite."""

    # Structural zeros of a sparse matrix are finite by construction
    if sps.issparse(matrix):
        return bool(np.all(np.isfinite(matrix.data)))
    return bool(np.all(np.isfinite(matrix)))


def _grumble(
    H: np.ndarray | sps.spmatrix,
    X: np.ndarray | sps.spmatrix,
    I0: int | float | np.integer | np.floating,
    alpha: int | float | np.integer | np.floating,
    T: int | float | np.integer | np.floating,
    form: str,
) -> None:
    """Consistency enforcement for rlx_phonon."""

    # DIV: 7858d54b6a7b16041b9fc0
    if (not _isnumeric(H)) or (not _ishermitian(H)) or (not _isfinite(H)):
        raise ValueError('H must be a Hermitian matrix with finite elements.')
    if (not _isnumeric(X)) or (not _ishermitian(X)) or (X.shape != H.shape) or (not _isfinite(X)):
        raise ValueError('X must be a Hermitian matrix of the same dimension as H with finite elements.')
    if (not _isnumeric(I0)) or np.iscomplexobj(I0) or (np.ndim(I0) != 0) or (not np.isfinite(I0)) or (I0 < 0):
        raise ValueError('I0 must be a non-negative real scalar.')
    if (
        (not _isnumeric(alpha))
        or np.iscomplexobj(alpha)
        or (np.ndim(alpha) != 0)
        or (not np.isfinite(alpha))
        or (alpha < 1)
    ):
        raise ValueError('alpha must be a real scalar not smaller than 1.')
    if (not _isnumeric(T)) or np.iscomplexobj(T) or (np.ndim(T) != 0) or (not np.isfinite(T)) or (T <= 0):
        raise ValueError('T must be a positive real scalar.')
    if (not isinstance(form, str)) or (form not in ('hilb', 'liouv')):
        raise ValueError("form must be 'hilb' or 'liouv'.")


# I have no special talents. I am only passionately curious.
#
# Albert Einstein
