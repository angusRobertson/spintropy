"""
Reduces streak artefacts in 2D and 3D NMR spectra. Edges of the
input spectrum must be free of genuine signals. Lists and dicts
are processed recursively. Syntax:

    spectrum = destreak(spectrum)

Parameters:

    spectrum - a 2D or a 3D array, or a list,
               or a dict thereof

Outputs:

    spectrum - a 2D or a 3D array, or a list,
               or a dict thereof

The function works by subtracting the kronecker product of edge
lines from the spectrum matrix.

Translated from destreak.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=Destreak.m

"""

from __future__ import annotations

import numpy as np


def _grumble(spectrum: np.ndarray) -> None:
    """Consistency enforcement."""
    if not isinstance(spectrum, np.ndarray) or not np.issubdtype(spectrum.dtype, np.number):
        raise ValueError(
            'spectrum must be a numeric array, a list of numeric arrays or a dict with numeric arrays inside.'
        )
    extents = _matlab_extents(spectrum)
    if len(extents) < 2 or (len(extents) == 2 and 1 in extents):
        raise ValueError('destreaking is not applicable to one-dimensional spectra.')


def _matlab_extents(spectrum: np.ndarray) -> tuple[int, ...]:
    """The array's extents without trailing singleton dimensions beyond the second."""
    extents = spectrum.shape
    while len(extents) > 2 and extents[-1] == 1:
        extents = extents[:-1]
    return extents


def destreak(spectrum: np.ndarray | list | dict) -> np.ndarray | list | dict:
    """Reduces streak artefacts in 2D and 3D NMR spectra. Edges of the
    input spectrum must be free of genuine signals. Lists and dicts are
    processed recursively.

    The function works by subtracting the kronecker product of edge
    lines from the spectrum matrix.

    Parameters
    ----------
    spectrum : np.ndarray or list or dict
        The spectrum to destreak.

    Returns
    -------
    spectrum : np.ndarray or list or dict
        The destreaked spectrum.

    References
    ----------
    ilya.kuprov@weizmann.ac.il
    https://spindynamics.org/wiki/index.php?title=Destreak.m
    """
    # Process dicts recursively
    if isinstance(spectrum, dict):
        return {k: destreak(v) for k, v in spectrum.items()}

    # Process lists recursively
    if isinstance(spectrum, list):
        return [destreak(item) for item in spectrum]

    # Check consistency
    _grumble(spectrum)

    # Trailing singletons do not count towards the dimensionality
    spectrum = spectrum.reshape(_matlab_extents(spectrum))

    # Decide problem dimensionality
    if spectrum.ndim == 2:
        # Destreak the spectrum
        spectrum = spectrum - np.outer(spectrum[:, 0], np.ones(spectrum.shape[1]))
        spectrum = spectrum - np.outer(np.ones(spectrum.shape[0]), spectrum[0, :])

    elif spectrum.ndim == 3:
        # Destreak the spectrum
        spectrum = spectrum - np.tile(spectrum[:, 0:1, :], (1, spectrum.shape[1], 1))
        spectrum = spectrum - np.tile(spectrum[0:1, :, :], (spectrum.shape[0], 1, 1))
        spectrum = spectrum - np.tile(spectrum[:, :, 0:1], (1, 1, spectrum.shape[2]))

    else:
        # Complain and bomb out
        raise ValueError('unsupported spectrum dimensionality.')

    return spectrum
