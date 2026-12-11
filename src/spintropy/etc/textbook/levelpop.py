"""
Equilibrium populations of the energy levels of a user-specified
spin at the user-specified temperature. Energies are reported as
fractions of kT at the temperature specified. Syntax:

    E, P, dP = levelpop(isotope, field, temperature)

Parameters:

    isotope      - character string specifying the isotope,
                   e.g. '1H', '13C', 'E', etc.

    field        - primary magnet field in Tesla

    temperature  - spin temperature, Kelvin

Outputs:

    E            - vector of level energies, fractions of kT
                   at the temperature specified

    P            - vector of level populations

    dP           - vector of population differences for
                   adjacent levels

Notes: the function is sensitive to the sign of the magnetogyric
       ratio - negative for electrons, positive for protons, etc.

Translated from levelpop.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=levelpop.m

"""

from __future__ import annotations

import numpy as np

from spintropy import spin, pauli


def levelpop(
    isotope: str, field: int | float | np.integer | np.floating, temperature: int | float | np.integer | np.floating
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Equilibrium populations of the energy levels of a user-specified
    spin at the user-specified temperature.

    Parameters
    ----------
    isotope : str
        Isotope specification, e.g. '1H', '13C', 'E'.

    field : float
        Primary magnet field in Tesla.

    temperature : float
        Spin temperature in Kelvin.

    Returns
    -------
    E : np.ndarray
        Level energies as fractions of kT.

    P : np.ndarray
        Level populations (normalised).

    dP : np.ndarray
        Population differences for adjacent levels.
    """

    # Check consistency
    _grumble(isotope, field, temperature)

    # Fundamental constants, exact numbers in J*s and J/K
    h_bar = 6.62607015e-34 / (2 * np.pi)
    k_bol = 1.380649e-23

    # Get the spin data
    multipl, mg_ratio, _ = spin(isotope)

    # Get Pauli matrices
    S = pauli(multipl)

    # Build Zeeman Hamiltonian
    H = -mg_ratio * field * S['z']
    H = H.toarray()

    # Get fractional energies
    E = h_bar * np.diag(H) / (k_bol * temperature)

    # Preconditioned exp
    P = np.exp(-E + np.min(E))

    # Normalise and diff
    P = P / np.sum(P)
    dP = -np.diff(P)

    return E, P, dP


def _grumble(
    isotope: str, field: int | float | np.integer | np.floating, temperature: int | float | np.integer | np.floating
) -> None:
    """Consistency enforcement for levelpop inputs."""
    if not isinstance(isotope, str):
        raise ValueError('isotope must be a character string.')
    if not isinstance(field, (int, float, np.integer, np.floating)):
        raise ValueError('field must be a real scalar.')
    if np.iscomplex(field):
        raise ValueError('field must be a real scalar.')
    if not isinstance(temperature, (int, float, np.integer, np.floating)):
        raise ValueError('temperature must be a non-zero real scalar.')
    if np.iscomplex(temperature):
        raise ValueError('temperature must be a non-zero real scalar.')
    if temperature == 0:
        raise ValueError('temperature must be a non-zero real scalar.')


# We are not hypocrites in our sleep.
#
# William Hazlitt
