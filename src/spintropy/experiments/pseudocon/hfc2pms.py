"""
Converts hyperfine coupling tensors and susceptibility tensors into
paramagnetic shifts (contact + pseudocontact component) using Equation
10 from http://dx.doi.org/10.1039/C4CP03106G. Syntax:

    pms, pms_tensor = hfc2pms(A, chi, isotope)

Parameters:

    A       - hyperfine coupling tensor, Gauss (3x3)

    chi     - magnetic susceptibility tensor, Angstrom^3 (3x3)

    isotope - isotope, i.e. '1H'

Outputs:

    pms        - isotropic paramagnetic shift, ppm

    pms_tensor - paramagnetic shift tensor, ppm (3x3)

Note: Gauss units are used for hyperfine couplings because they do
      not depend on the electron g-tensor.

Translated from hfc2pms.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    e.suturina@bath.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hfc2pms.m

"""

from __future__ import annotations

import numpy as np

from spintropy import add_citation, spin


@add_citation('Charnock2014', 'Pseudocontact shift partial differential equation')
def hfc2pms(A: np.ndarray, chi: np.ndarray, isotope: str) -> tuple[float, np.ndarray]:
    """Converts HFC and chi tensors into paramagnetic shift.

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
    pms : float
        Isotropic paramagnetic shift in ppm.
    pms_tensor : np.ndarray
        3x3 paramagnetic shift tensor in ppm.
    """

    # Check consistency
    _grumble(A, chi, isotope)

    # Fundamental constants
    _, gamma_n, _ = spin(isotope)
    hbar = 1.05457173e-34
    mu0 = 4 * np.pi * 1e-7

    # Collect fundamental constants
    C = 1e4 * gamma_n * hbar * mu0 / (4 * np.pi * (1e-10) ** 3)

    # Compute the full paramagnetic shift tensor
    pms_tensor = 1e6 * (1.0 / (4 * np.pi)) * A @ chi / C

    # Compute the isotropic part
    pms = float(np.trace(pms_tensor) / 3.0)

    return pms, pms_tensor


def _grumble(A: np.ndarray, chi: np.ndarray, isotope: str) -> None:
    """Consistency enforcement for hfc2pms."""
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
