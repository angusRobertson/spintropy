"""
Converts hyperfine coupling tensors and susceptibility tensors into
pseudocontact shifts (contact component is not included) using Equation
10 from http://dx.doi.org/10.1039/C4CP03106G. Syntax:

    pcs, pcs_tensor = hfc2pcs(A, chi, isotope)

Parameters:

    A          - hyperfine coupling tensor, Gauss, a real
                 symmetric 3x3 array

    chi        - magnetic susceptibility tensor, Angstrom^3,
                 a real symmetric 3x3 array

    isotope    - isotope, i.e. '1H'

Outputs:

    pcs        - isotropic pseudocontact shift, ppm

    pcs_tensor - pseudocontact shift tensor, ppm, a real
                 3x3 array

Note: Gauss units are used for hyperfine couplings because they do
      not depend on the electron g-tensor.

Note: the hyperfine tensor must be normalised per unpaired electron,
      i.e. supplied in the convention where it enters the spin Hamil-
      tonian as S*A*I; this is the convention returned by gparse

Translated from hfc2pcs.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hfc2pcs.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, spin, mat2sphten, sphten2mat


@add_citation('Charnock2014', 'Pseudocontact shift partial differential equation')
def hfc2pcs(A: np.ndarray, chi: np.ndarray, isotope: str) -> tuple[float, np.ndarray]:
    """Converts HFC and chi tensors into pseudocontact shift.

    Parameters
    ----------
    A : np.ndarray
        3x3 hyperfine coupling tensor in Gauss.
    chi : np.ndarray
        3x3 magnetic susceptibility tensor in cubic Angstroms.
    isotope : str
        Isotope specification, e.g. '1H'.

    Returns
    -------
    pcs : float
        Isotropic pseudocontact shift in ppm.
    pcs_tensor : np.ndarray
        3x3 pseudocontact shift tensor in ppm.
    """

    # Check consistency
    _grumble(A, chi, isotope)

    # Keep rank 2 of the hyperfine tensor to drop the contact part
    _, _, rank2 = mat2sphten(A)
    A = sphten2mat(0.0, np.zeros(3), rank2)

    # Fundamental constants
    _, gamma_n, _ = spin(isotope)
    hbar = 1.05457173e-34
    mu0 = 4 * np.pi * 1e-7

    # Collect fundamental constants
    C = 1e4 * gamma_n * hbar * mu0 / (4 * np.pi * (1e-10) ** 3)

    # Compute the pseudocontact shift tensor
    pcs_tensor = 1e6 * (1.0 / (4 * np.pi)) * A @ chi / C

    # Compute the isotropic part
    pcs = float(np.real(np.trace(pcs_tensor)) / 3.0)

    return pcs, np.real(pcs_tensor)


def _grumble(A: np.ndarray, chi: np.ndarray, isotope: str) -> None:
    """Consistency enforcement for hfc2pcs."""
    if (not np.isrealobj(A)) or (A.shape != (3, 3)):
        raise ValueError('A must be a real symmetric 3x3 matrix.')
    if not np.allclose(A, A.T):
        raise ValueError('A must be a real symmetric 3x3 matrix.')
    if (not np.isrealobj(chi)) or (chi.shape != (3, 3)):
        raise ValueError('chi must be a real symmetric 3x3 matrix.')
    if not np.allclose(chi, chi.T):
        raise ValueError('chi must be a real symmetric 3x3 matrix.')
    if not isinstance(isotope, str):
        raise ValueError('isotope must be a character string.')
