"""
Fluxonium Hamiltonian in the truncated basis of the harmonic
oscillator formed by the charging and the inductive energies
of the circuit (Y. Lu, Optimal Control and Coherence Engine-
ering for Superconducting Qubits, PhD thesis, Northwestern
University, 2026, Eq. 2.30):

    H = 4*ec*n^2 - ej*cos(phi-phi_e) + (el/2)*phi^2,   [phi,n] = 1i

where ec is the charging energy, ej is the Josephson energy,
el=(Phi_0/2*pi)^2/L is the inductive energy of the shunt in-
ductance L (Eq. 2.31, the factor 1/2 is explicit in the po-
tential and is not absorbed into el), and phi_e=2*pi*Phi_e/
Phi_0 is the reduced external flux (Eq. 2.32). Eq. 2.30 has
the inductive term as (el/2)*(phi+phi_e)^2 and the Josephson
term as -ej*cos(phi); the form above is its image under the
translation of the phase origin to the minimum of the induc-
tive potential, which does not change the spectrum. The off-
set charge of Eq. 2.30 is dropped because the unbounded phase
variable makes it removable by a gauge transformation. Phase
and charge are built from the ladder operators of the linear
oscillator 4*ec*n^2+(el/2)*phi^2 with the plasma frequency
sqrt(8*ec*el) as

    phi = phi_zpf*(b'+b),   n = 1i*n_zpf*(b'-b)

    phi_zpf = (2*ec/el)^(1/4),   n_zpf = (el/(32*ec))^(1/4)

and the cosine is computed as a matrix function of the Her-
mitian phase operator using the matrix exponential.

Syntax:

    H, n_op, phi_op = fluxonium(ec, ej, el, phi_e, nlevels)

Parameters:

    ec      - charging energy in Hz (energy over the
              Planck constant), a positive real number

    ej      - Josephson energy in Hz (energy over the
              Planck constant), a positive real number

    el      - inductive energy in Hz (energy over the
              Planck constant), a positive real number

    phi_e   - reduced external flux 2*pi*Phi_e/Phi_0
              in radians, a real number

    nlevels - number of oscillator basis states, a
              positive integer

Outputs:

    H       - fluxonium Hamiltonian in rad/s (2*pi times
              the energy in Hz), a real symmetric matrix
              of dimension nlevels

    n_op    - charge operator (Cooper pair number) in the
              oscillator basis, a Hermitian matrix of di-
              mension nlevels

    phi_op  - phase operator in radians in the oscillator
              basis, a real symmetric matrix of dimension
              nlevels

Note: the oscillator basis must be large enough for the lowest
      eigenstates to be converged; nlevels of the order of 30
      to 60 is sufficient for ej/el=5 and ec/el=1, larger ej/el
      ratios need more states. Check the convergence by repeat-
      ing the calculation with a bigger nlevels.

Translated from fluxonium.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fluxonium.m

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from spintropy import add_citation, weyl


@add_citation('Lu2026', 'Superconducting qubit control and coherence engineering')
def fluxonium(
    ec: int | float | np.integer | np.floating | np.ndarray,
    ej: int | float | np.integer | np.floating | np.ndarray,
    el: int | float | np.integer | np.floating | np.ndarray,
    phi_e: int | float | np.integer | np.floating | np.ndarray,
    nlevels: int | float | np.integer | np.floating | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fluxonium Hamiltonian, charge operator and phase operator in
    the truncated harmonic oscillator basis.

    Parameters
    ----------
    ec : float
        Charging energy in Hz, a finite positive real number.
    ej : float
        Josephson energy in Hz, a finite positive real number.
    el : float
        Inductive energy in Hz, a finite positive real number.
    phi_e : float
        Reduced external flux in radians, a finite real number.
    nlevels : int
        Number of oscillator basis states, a positive integer.
        Size-one arrays are accepted for every argument.

    Returns
    -------
    H : ndarray
        Real symmetric Hamiltonian in rad/s, nlevels x nlevels.
    n_op : ndarray
        Complex Hermitian charge operator, nlevels x nlevels.
    phi_op : ndarray
        Real symmetric phase operator in radians, nlevels x nlevels.
    """

    # Check consistency
    _grumble(ec, ej, el, phi_e, nlevels)

    # Take the arguments as plain doubles and the level count as an integer
    # DIV: e91692b5411cb885f87ea3
    ec = float(np.asarray(ec).item())
    ej = float(np.asarray(ej).item())
    el = float(np.asarray(el).item())
    phi_e = float(np.asarray(phi_e).item())
    nlevels = int(np.asarray(nlevels).item())

    # Ladder operators of the linear oscillator
    A = weyl(nlevels)

    # Zero-point amplitudes of the phase and the charge
    phi_zpf = (2 * ec / el) ** (1 / 4)
    n_zpf = (el / (32 * ec)) ** (1 / 4)

    # Phase and charge operators
    # DIV: 544dc8ffd9508448018e50
    phi_op = (phi_zpf * (A['c'] + A['a'])).toarray().real.copy(order='K')
    n_op = (1j * n_zpf * (A['c'] - A['a'])).toarray()

    # Cosine of the flux-shifted phase, real part drops round-off
    U = sla.expm(1j * (phi_op - phi_e * np.eye(nlevels)))
    cos_op = np.real(U + U.conj().T) / 2

    # Hamiltonian in rad/s
    # DIV: 7a1d9ea22f51c652b49419
    H = 2 * np.pi * (4 * ec * (n_op @ n_op) - ej * cos_op + (el / 2) * (phi_op @ phi_op))
    H = H.real.copy(order='K')

    return H, n_op, phi_op


def _grumble(
    ec: int | float | np.integer | np.floating | np.ndarray,
    ej: int | float | np.integer | np.floating | np.ndarray,
    el: int | float | np.integer | np.floating | np.ndarray,
    phi_e: int | float | np.integer | np.floating | np.ndarray,
    nlevels: int | float | np.integer | np.floating | np.ndarray,
) -> None:
    """Consistency enforcement for fluxonium inputs."""

    # Charging energy must be a finite positive real scalar
    if (not _is_finite_real_scalar(ec)) or (_scalar_value(ec) <= 0):
        raise ValueError('ec must be a positive real number.')

    # Josephson energy must be a finite positive real scalar
    if (not _is_finite_real_scalar(ej)) or (_scalar_value(ej) <= 0):
        raise ValueError('ej must be a positive real number.')

    # Inductive energy must be a finite positive real scalar
    if (not _is_finite_real_scalar(el)) or (_scalar_value(el) <= 0):
        raise ValueError('el must be a positive real number.')

    # External flux must be a finite real scalar
    if not _is_finite_real_scalar(phi_e):
        raise ValueError('phi_e must be a real number.')

    # Level count must be a finite whole number of at least one
    if (
        (not _is_real_scalar(nlevels))
        or (not np.isfinite(_scalar_value(nlevels)))
        or (_scalar_value(nlevels) != int(_scalar_value(nlevels)))
        or (_scalar_value(nlevels) < 1)
    ):
        raise ValueError('nlevels must be a positive real integer.')


def _is_real_scalar(value: object) -> bool:
    """True for a numeric, non-complex value with exactly one element."""

    # The admitted type set is what stands in for isnumeric
    if not isinstance(value, (int, float, np.integer, np.floating, np.ndarray)):
        return False

    # isnumeric and isreal are properties of the type, and isscalar is numel==1
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        return False
    return array.size == 1


def _is_finite_real_scalar(value: object) -> bool:
    """True for a real numeric scalar that is neither infinite nor NaN."""

    # Scalar and real first, then finite
    return _is_real_scalar(value) and bool(np.isfinite(_scalar_value(value)))


def _scalar_value(value: object) -> float:
    """The single element of a real numeric scalar, as a double."""

    # Unwrap a size-one array into a Python number
    return float(np.asarray(value).ravel()[0])


# The first draft of anything is shit.
#
# Ernest Hemingway
