"""
Creates a periodic volume-centered cubic lattice with user-supplied
parameters. Syntax:

    sys, inter = cubic_lattice(isotope, spacing, n_periods)

Parameters:

    isotope   - character string specifying the isotope,
                for example, '13C'

    spacing   - lattice spacing in Angstroms

    n_periods - number of lattice periods in each of the
                three spatial dimensions

Outputs:

    sys, inter - Spinach input data structures (dicts) with the
                 following fields set:

                 sys['isotopes'], inter['coordinates'], inter['pbc']

Translated from cubic_lattice.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cubic_lattice.m

"""

from __future__ import annotations

import numpy as np


def cubic_lattice(
    isotope: str,
    spacing: int | float | np.integer | np.floating,
    n_periods: int | float | np.integer | np.floating,
) -> tuple[dict, dict]:
    """Creates a periodic volume-centered cubic lattice.

    Parameters
    ----------
    isotope : str
        Isotope specification string, e.g. '13C'.
    spacing : float
        Lattice spacing in Angstroms.
    n_periods : int or integer-valued float
        Number of lattice periods in each spatial dimension.

    Returns
    -------
    sys : dict
        Dict with 'isotopes' key containing a list of isotope strings.
    inter : dict
        Dict with 'coordinates' and 'pbc' keys.
    """

    # Check consistency
    _grumble(isotope, spacing, n_periods)

    # Take the period count as a Python integer, which list repetition and range require
    n_periods = int(n_periods)

    # Total number of spins
    n_total = n_periods**3

    # Generate the isotope list
    sys = {'isotopes': [isotope] * n_total}

    # Generate coordinates in column-major (Fortran) order
    inter: dict = {'coordinates': [None] * n_total}
    for ni in range(n_periods):
        for ki in range(n_periods):
            for mi in range(n_periods):
                # Column-major linear index of the lattice point (mi, ki, ni)
                idx = mi + ki * n_periods + ni * n_periods * n_periods
                inter['coordinates'][idx] = np.array([spacing * ni, spacing * ki, spacing * mi])

    # Generate lattice translation vectors
    inter['pbc'] = [
        spacing * n_periods * np.array([1.0, 0.0, 0.0]),
        spacing * n_periods * np.array([0.0, 1.0, 0.0]),
        spacing * n_periods * np.array([0.0, 0.0, 1.0]),
    ]

    return sys, inter


def _grumble(
    isotope: str,
    spacing: int | float | np.integer | np.floating,
    n_periods: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for cubic_lattice inputs."""
    if not isinstance(isotope, str):
        raise ValueError('isotope must be a character string.')
    if (
        not isinstance(spacing, (int, float, np.integer, np.floating))
        or not np.isreal(spacing)
        or not np.isfinite(spacing)
        or spacing <= 0
    ):
        raise ValueError('spacing must be a positive real number.')
    if (
        not isinstance(n_periods, (int, float, np.integer, np.floating))
        or not np.isreal(n_periods)
        or not np.isfinite(n_periods)
        or n_periods < 1
        or n_periods != int(n_periods)
    ):
        raise ValueError('n_periods must be a positive real integer.')
