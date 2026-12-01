"""
Converts Cartesian derivatives of spin Hamiltonian parameters,
as produced by electronic structure theory packages, into the derivatives
with respect to dimensionless mode coordinates that the bosonic mode
specification interface of create expects in inter.modes.coupling_mod and
inter.modes.zeeman_mod fields. The dimensionless coordinate of each mode
is (a+a')/sqrt(2), and the Cartesian displacement that it produces on a
degree of freedom with mass m is scaled by sqrt(hbar/(m*omega)), where
omega is the angular frequency of the mode.

Syntax:

    mode_derivs = cart2mode(cart_derivs, eigvecs, masses, frqs)

Parameters:

    cart_derivs - first derivatives of an interaction with
                  respect to Cartesian displacements, in Hz
                  per Angstrom, an array of dimension
                  [d1 d2 3N] where N is the number of atoms
                  and the Cartesian degrees of freedom are
                  ordered [x1 y1 z1 x2 y2 z2 ...]; or second
                  derivatives in Hz per Angstrom squared, an
                  array of dimension [d1 d2 3N 3N]

    eigvecs     - orthonormal mass-weighted normal mode
                  eigenvector, a [3N 1] column vector for
                  the first order case; two such vectors
                  as a [3N 2] array for the second order
                  case

    masses      - atomic masses in unified atomic mass
                  units, an [N 1] column vector

    frqs        - mode frequency in Hz, a positive scalar
                  for the first order case; a [1 2] vector
                  for the second order case

Outputs:

    mode_derivs - derivatives with respect to dimensionless
                  mode coordinates, in Hz, a [d1 d2] array
                  to be placed into the corresponding cell
                  of inter.modes.coupling_mod (d1=3, d2=3)
                  or inter.modes.zeeman_mod (d1=1, d2=3)

Note: raw Taylor derivatives are returned; the 1/2 factors of
      the Taylor expansion are applied by Spinach internally.
      Derivative data in wavenumbers or meV should be conver-
      ted into Hz with icm2hz or mev2hz beforehand. Zero
      and negative frequency modes are rejected because their
      zero-point scaling is undefined.

Translated from cart2mode.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cart2mode.m

"""

from __future__ import annotations

import numpy as np


def cart2mode(
    cart_derivs: np.ndarray,
    eigvecs: np.ndarray,
    masses: np.ndarray,
    frqs: int | float | np.integer | np.floating | np.ndarray,
) -> np.ndarray:
    """Converts Cartesian derivatives of spin Hamiltonian parameters into
    derivatives with respect to dimensionless bosonic mode coordinates."""

    cart_derivs = np.asarray(cart_derivs)
    eigvecs = np.asarray(eigvecs)
    masses = np.asarray(masses)
    frqs = np.asarray(frqs)

    # Check consistency
    _grumble(cart_derivs, eigvecs, masses, frqs)

    # Put the eigenvectors into columns, and the masses and frequencies into flat vectors
    # DIV: 7b542596e40f7a1e88becf
    eigvecs = eigvecs.reshape(eigvecs.shape[0], -1)
    masses = masses.reshape(-1)
    frqs = frqs.reshape(-1)

    # Expand atomic masses over Cartesian degrees of freedom
    dof_masses = np.kron(masses, np.ones(3)) * 1.66053906892e-27

    # Zero-point displacement scale vectors in Angstrom
    scales = 1e10 * eigvecs * np.sqrt((6.62607015e-34 / (2 * np.pi)) / (dof_masses[:, None] * (2 * np.pi * frqs)))

    # Contract the derivatives with the scale vectors
    # DIV: 1866fc89ab27b2bcb9a1b8
    if cart_derivs.ndim == 3:
        mode_derivs = np.sum(cart_derivs * scales.reshape(1, 1, -1), axis=2)
    else:
        # DIV: cb10fcc51cec0a3b4d2c23
        mode_derivs = np.sum(
            np.sum(cart_derivs * scales[:, 0].reshape(1, 1, -1, 1) * scales[:, 1].reshape(1, 1, 1, -1), axis=3), axis=2
        )

    return mode_derivs


def _grumble(cart_derivs: np.ndarray, eigvecs: np.ndarray, masses: np.ndarray, frqs: np.ndarray) -> None:
    """Consistency enforcement for cart2mode inputs."""

    cart_derivs = np.asarray(cart_derivs)
    eigvecs = np.asarray(eigvecs)
    masses = np.asarray(masses)
    frqs = np.asarray(frqs)

    # Cartesian derivatives must be finite and real
    if (
        not np.issubdtype(cart_derivs.dtype, np.number)
        or not np.isrealobj(cart_derivs)
        or not np.all(np.isfinite(cart_derivs))
    ):
        raise ValueError('cart_derivs must be an array of finite real numbers.')

    # Only the first and second order cases exist
    if cart_derivs.ndim not in (3, 4):
        raise ValueError('cart_derivs must have three (first order) or four (second order) dimensions.')

    # Masses must be a positive column vector
    if (
        not np.issubdtype(masses.dtype, np.number)
        or not np.isrealobj(masses)
        or not np.all(np.isfinite(masses))
        or np.any(masses <= 0)
        or masses.ndim > 2
        or (masses.ndim == 2 and masses.shape[1] != 1)
    ):
        raise ValueError('masses must be a column vector of positive real numbers.')

    # Eigenvectors must be finite and real
    if not np.issubdtype(eigvecs.dtype, np.number) or not np.isrealobj(eigvecs) or not np.all(np.isfinite(eigvecs)):
        raise ValueError('eigvecs must be an array of finite real numbers.')

    # Eigenvectors are one or two columns, never a higher-rank array
    # DIV: 1e1cff4eaece79460c0f6b
    if eigvecs.ndim not in (1, 2):
        raise ValueError('eigvecs must be a column vector or a two-column array.')

    # One eigenvector element per Cartesian degree of freedom
    if eigvecs.shape[0] != 3 * masses.size:
        raise ValueError('the number of rows in eigvecs must be three times the number of masses.')

    # Frequencies must be positive, finite and real
    if (
        not np.issubdtype(frqs.dtype, np.number)
        or not np.isrealobj(frqs)
        or not np.all(np.isfinite(frqs))
        or np.any(frqs <= 0)
    ):
        raise ValueError('frqs must be an array of positive real numbers.')

    # Number of eigenvector columns, a flat vector counting as one column
    n_eigcols = eigvecs.shape[1] if eigvecs.ndim == 2 else 1

    if cart_derivs.ndim == 3:
        # First order: one contraction index, one eigenvector, one frequency
        if cart_derivs.shape[2] != eigvecs.shape[0]:
            raise ValueError('the third dimension of cart_derivs must match the number of rows in eigvecs.')
        if n_eigcols != 1:
            raise ValueError('first order conversion requires eigvecs with one column.')
        if frqs.size != 1:
            raise ValueError('first order conversion requires a scalar frqs.')
    else:
        # Second order: two contraction indices, two eigenvectors, two frequencies
        if (cart_derivs.shape[2] != eigvecs.shape[0]) or (cart_derivs.shape[3] != eigvecs.shape[0]):
            raise ValueError('the last two dimensions of cart_derivs must match the number of rows in eigvecs.')
        if n_eigcols != 2:
            raise ValueError('second order conversion requires eigvecs with two columns.')
        # DIV: 3247a1bc1264b89ee3b059
        if frqs.shape not in ((2,), (1, 2)):
            raise ValueError('second order conversion requires frqs to be a 1x2 vector.')

    # Zero-point scaling assumes mass-weighted eigenvectors of unit 2-norm
    if np.any(np.abs(np.sqrt(np.sum(eigvecs**2, axis=0)) - 1) > 1e-3):
        raise ValueError('eigvecs columns must be normalised mass-weighted eigenvectors with unit 2-norm.')


# The career of a young theoretical physicist consists
# of treating the harmonic oscillator in ever-increasing
# levels of abstraction.
#
# Sidney Coleman
