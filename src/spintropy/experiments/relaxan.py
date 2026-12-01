"""
Automated relaxation theory analysis. Prints longitudinal and
transverse relaxation rates and times for all spins in the system.

Syntax:

    r1, r2, t1, t2, R = relaxan(spin_system, euler_angles=None)

Parameters:

    euler_angles - optional euler angles for situations when
                   relaxation properties are orientation-dependent

Outputs:

    r1 - a 1D array of longitudinal relaxation rates for each spin

    r2 - a 1D array of transverse relaxation rates for each spin

    t1 - a 1D array of longitudinal relaxation times for each spin

    t2 - a 1D array of transverse relaxation times for each spin

    R  - complete relaxation superoperator

Note: dynamic frequency shifts are dropped.

Translated from relaxan.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=relaxan.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import num2str, parfor, relaxation, report, sim2liouv, state


def _relaxan_algorithm(n, spin_system, R):
    """One spin."""

    # Longitudinal relaxation rate and time
    Lz = state(spin_system, ['Lz'], [n], 'cheap')
    Lz_conj = Lz.conj()
    r1 = -np.real((Lz_conj.T @ R @ Lz)[0, 0] / (Lz_conj.T @ Lz)[0, 0])
    t1 = 1.0 / r1

    # Transverse relaxation rate and time
    Lp = state(spin_system, ['L+'], [n], 'cheap')
    Lp_conj = Lp.conj()
    r2 = -np.real((Lp_conj.T @ R @ Lp)[0, 0] / (Lp_conj.T @ Lp)[0, 0])
    t2 = 1.0 / r2

    return r1, r2, t1, t2


def relaxan(
    spin_system: dict, euler_angles: np.ndarray | list | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | sps.spmatrix]:
    """Automated relaxation theory analysis.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.
    euler_angles : ndarray or list or None, optional
        Euler angles for orientation-dependent relaxation.

    Returns
    -------
    r1 : ndarray
        Longitudinal relaxation rates for each spin.
    r2 : ndarray
        Transverse relaxation rates for each spin.
    t1 : ndarray
        Longitudinal relaxation times for each spin.
    t2 : ndarray
        Transverse relaxation times for each spin.
    R : ndarray or sparse matrix
        Complete relaxation superoperator.
    """
    # Move into adjoint representation if needed
    spin_system = sim2liouv(spin_system, {}, np.array([]), np.array([]), np.array([]))[0]

    # Check consistency
    _grumble(spin_system, euler_angles)

    # Compute the relaxation superoperator
    if euler_angles is not None:
        R = relaxation(spin_system, euler_angles)
    else:
        R = relaxation(spin_system)

    # Get the number of spins
    nspins = spin_system['comp']['nspins']

    # Fill the arrays
    rates = parfor(_relaxan_algorithm, range(nspins), (spin_system, R))

    # Split the sliced output variables
    r1 = np.array([rate[0] for rate in rates], dtype=float)
    r2 = np.array([rate[1] for rate in rates], dtype=float)
    t1 = np.array([rate[2] for rate in rates], dtype=float)
    t2 = np.array([rate[3] for rate in rates], dtype=float)

    # Do the printing
    report(spin_system, '=' * 63)
    report(spin_system, ' Number  Isotope  R1(Hz)      R2(Hz)      T1(s)       T2(s)    ')
    report(spin_system, '=' * 63)
    for n in range(nspins):
        isotope = spin_system['comp']['isotopes'][n]
        label = spin_system['comp']['labels'][n] if 'labels' in spin_system['comp'] else ''

        # A spin with no label prints nothing in its place
        if label is None:
            label = ''

        # One table row, headed by the spin's one-based number
        line = f' {num2str(n + 1):<8s}{isotope:<9s}{r1[n]:<12.3e}{r2[n]:<12.3e}{t1[n]:<12.3e}{t2[n]:<12.3e}{label}'
        report(spin_system, line)
    report(spin_system, '=' * 63)

    return r1, r2, t1, t2, R


def _grumble(spin_system: dict, euler_angles: np.ndarray | list | None) -> None:
    """Input validation for relaxan."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available in Liouville space.')

    # Only a supplied and non-empty orientation is checked
    if euler_angles is not None and np.size(euler_angles) > 0:
        angles = np.asarray(euler_angles)
        if not np.issubdtype(angles.dtype, np.number) or not np.isrealobj(angles) or angles.size != 3:
            raise ValueError('euler_angles must be a three-element real vector.')
