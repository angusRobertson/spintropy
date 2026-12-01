"""
Converts the Josephson and charging energies of a
transmon into the Duffing oscillator frequency and anharmonicity
expected by the bosonic mode specification interface of create()
using the asymptotic transmon expressions (Koch et al.,
https://doi.org/10.1103/PhysRevA.76.042319):

    frq = sqrt(8*ej*ec) - ec,     anharm = -ec

Syntax:

    frq, anharm = ejec2duffing(ej, ec)

Parameters:

    ej      - Josephson energies in Hz (energy over the
              Planck constant), an array of positive
              real numbers

    ec      - charging energies in Hz (energy over the
              Planck constant), an array of positive
              real numbers of the same size as ej

Outputs:

    frq     - transition frequencies in Hz, to be placed
              into inter.modes.frqs

    anharm  - Duffing anharmonicities in Hz, to be placed
              into inter.modes.anharms

Note: the asymptotic expressions are only accurate deep in the
      transmon regime ej/ec>>1; a warning is issued when the
      ratio is smaller than 20.

Translated from ejec2duffing.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ejec2duffing.m

"""

from __future__ import annotations

import warnings

import numpy as np
from spintropy import add_citation


@add_citation('Koch2007', 'Transmon qubit model')
def ejec2duffing(
    ej: int | float | np.integer | np.floating | list | tuple | np.ndarray,
    ec: int | float | np.integer | np.floating | list | tuple | np.ndarray,
) -> tuple[np.floating | np.ndarray, np.floating | np.ndarray]:
    """Converts transmon Josephson and charging energies into the Duffing
    oscillator frequency and anharmonicity, both in Hz.

    Parameters
    ----------
    ej : array_like
        Josephson energies in Hz (energy over the Planck constant),
        finite positive real numbers.
    ec : array_like
        Charging energies in Hz (energy over the Planck constant),
        finite positive real numbers, of the same shape as ej.

    Returns
    -------
    frq : np.floating or ndarray
        Transition frequencies in Hz, for inter.modes.frqs.
    anharm : np.floating or ndarray
        Duffing anharmonicities in Hz, for inter.modes.anharms.
    """

    # Check consistency
    _grumble(ej, ec)

    # Both inputs become float arrays, so that a list scales and an integer widens
    ej = np.asarray(ej, dtype=float)
    ec = np.asarray(ec, dtype=float)

    # Warn outside the transmon regime
    # KEEP: 54729b0b45c8e1108f5a26
    if np.any(ej / ec < 20):
        warnings.warn('ej/ec ratio below 20, asymptotic transmon expressions are inaccurate.')

    # Run the conversion
    frq = np.sqrt(8 * ej * ec) - ec
    anharm = -ec

    return frq, anharm


def _grumble(
    ej: int | float | np.integer | np.floating | list | tuple | np.ndarray,
    ec: int | float | np.integer | np.floating | list | tuple | np.ndarray,
) -> None:
    """Input validation for ejec2duffing."""

    # Josephson energies must be positive real numbers
    if not _is_positive_real(ej):
        raise ValueError('ej must be an array of positive real numbers.')

    # Charging energies must be positive real numbers
    if not _is_positive_real(ec):
        raise ValueError('ec must be an array of positive real numbers.')

    # The two arrays must have the same size
    # DIV: 610f5d76103012a4478437
    if np.shape(ej) != np.shape(ec):
        raise ValueError('ej and ec must have the same size.')


def _is_positive_real(value: object) -> bool:
    """True when every element is a finite, strictly positive real number."""

    # islogical is not isnumeric, so booleans are refused
    if isinstance(value, bool):
        return False

    # The admitted type set is what stands in for isnumeric
    # DIV: 4d298a67a00408f49925bf
    # DIV: 5e0d178f5a6a70e9d54dc5
    if not isinstance(value, (int, float, np.integer, np.floating, np.ndarray, list, tuple)):
        return False

    # isnumeric and isreal are properties of the type, not of the values
    arr = np.asarray(value)
    if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        return False

    # Every element must be finite and strictly positive
    return bool(np.all(np.isfinite(arr)) and np.all(arr > 0))
