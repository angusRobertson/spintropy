"""
Redfield theory expressions for some relaxation and cross-
relaxation rates in a CSA-DD-CSA system with two spin-1/2
particles. Syntax:

    A, B, X = rlx_dd_csa(B0, tau_c, isotopes, deltas, coords)

Parameters:

    B0       - magnet field, Tesla

    tau_c    - rotational correlation time, seconds

    isotopes - the spins involved, e.g. ['13C', '19F']

    deltas   - a list with two symmetric 3x3
               chemical shift tensors in ppm

    coords   - a list with two 1x3 Cartesian
               coordinate vectors in Angstrom

Outputs:

    (A,B)['r1','r2']['csa']   - CSA contribution to R1 and R2
                                rates of spins A and B

    (A,B)['r1','r2']['dd']    - dipolar contribution to R1 and
                                R2 rates of spins A and B

    (A,B)['r1','r2']['total'] - total R1 and R2 rates

    (A,B)['trosy']['dd']      - dipole contribution to the
                                transverse relaxation rate
                                of TROSY doublet components
                                of spins A and B

    (A,B)['trosy']['csa']     - CSA contribution to the
                                transverse relaxation rate
                                of TROSY doublet components
                                of spins A and B

    (A,B)['trosy']['xc']      - cross-correlation contribu-
                                tion to the transverse rela-
                                xation rate of TROSY doublet
                                components of spins A and B

    (A,B)['trosy']['total_bro'] - transverse relaxation rate of
                                  the broad TROSY doublet com-
                                  ponent of spins A and B

    (A,B)['trosy']['total_nar'] - transverse relaxation rate of
                                  the narrow TROSY doublet com-
                                  ponent of spins A and B

    X - longitudinal cross-relaxation rate between
        spins A and B

Translated from rlx_dd_csa.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rlx_dd_csa.m

"""

from __future__ import annotations

import numpy as np

from spintropy import spin, blinv, blprod, xyz2dd


def rlx_dd_csa(
    B0: int | float | np.integer | np.floating,
    tau_c: int | float | np.integer | np.floating,
    isotopes: list[str],
    deltas: list[np.ndarray],
    coords: list[np.ndarray],
) -> tuple[dict, dict, float]:
    """Redfield theory for CSA-DD-CSA relaxation in a two-spin system."""

    # Check consistency
    _grumble(B0, tau_c, isotopes, deltas, coords)

    # Carrier frequencies
    _, gamma_A, _ = spin(isotopes[0])
    _, gamma_B, _ = spin(isotopes[1])
    omegaA = B0 * (1 + np.trace(1e-6 * deltas[0]) / 3) * gamma_A
    omegaB = B0 * (1 + np.trace(1e-6 * deltas[1]) / 3) * gamma_B

    # Spectral power density function
    def J(omega: int | float | np.integer | np.floating) -> float:
        return tau_c / (1 + omega**2 * tau_c**2)

    # Aniso parts of Zeeman tensors
    ZA = 1e-6 * B0 * (deltas[0] - np.eye(3) * np.trace(deltas[0]) / 3) * gamma_A
    ZB = 1e-6 * B0 * (deltas[1] - np.eye(3) * np.trace(deltas[1]) / 3) * gamma_B

    # Dipole-dipole coupling tensor
    _, _, _, _, DD = xyz2dd(coords[0], coords[1], isotopes[0], isotopes[1], compute_matrix=True)

    # Blicharski invariants and products
    _, DsqZA = blinv(ZA)
    _, DsqZB = blinv(ZB)
    _, DsqDD = blinv(DD)
    _, X_DD_ZA = blprod(DD, ZA)
    _, X_DD_ZB = blprod(DD, ZB)

    # Spin A relaxation rates
    A: dict = {'r1': {}, 'r2': {}, 'trosy': {}}

    # Longitudinal relaxation rates
    A['r1']['csa'] = (2 / 15) * DsqZA * J(omegaA)
    A['r1']['dd'] = (1 / 90) * DsqDD * (3 * J(omegaA) + J(omegaA - omegaB) + 6 * J(omegaA + omegaB))
    A['r1']['total'] = A['r1']['csa'] + A['r1']['dd']

    # Transverse relaxation rates
    A['r2']['csa'] = (1 / 45) * DsqZA * (4 * J(0) + 3 * J(omegaA))
    A['r2']['dd'] = (
        (1 / 180) * DsqDD * (4 * J(0) + 3 * J(omegaA) + J(omegaA - omegaB) + 6 * J(omegaB) + 6 * J(omegaA + omegaB))
    )
    A['r2']['total'] = A['r2']['csa'] + A['r2']['dd']

    # TROSY component relaxation rates
    A['trosy']['dd'] = (
        (1 / 180) * DsqDD * (4 * J(0) + 3 * J(omegaA) + J(omegaA - omegaB) + 3 * J(omegaB) + 6 * J(omegaA + omegaB))
    )
    A['trosy']['csa'] = (1 / 45) * DsqZA * (4 * J(0) + 3 * J(omegaA)) + (1 / 15) * DsqZB * J(omegaB)
    A['trosy']['xc'] = (1 / 45) * X_DD_ZA * (4 * J(0) + 3 * J(omegaA))
    A['trosy']['total_bro'] = A['trosy']['dd'] + A['trosy']['csa'] + abs(A['trosy']['xc'])
    A['trosy']['total_nar'] = A['trosy']['dd'] + A['trosy']['csa'] - abs(A['trosy']['xc'])

    # Spin B relaxation rates
    B: dict = {'r1': {}, 'r2': {}, 'trosy': {}}

    # Longitudinal relaxation rates
    B['r1']['csa'] = (2 / 15) * DsqZB * J(omegaB)
    B['r1']['dd'] = (1 / 90) * DsqDD * (3 * J(omegaB) + J(omegaB - omegaA) + 6 * J(omegaB + omegaA))
    B['r1']['total'] = B['r1']['csa'] + B['r1']['dd']

    # Transverse relaxation rates
    B['r2']['csa'] = (1 / 45) * DsqZB * (4 * J(0) + 3 * J(omegaB))
    B['r2']['dd'] = (
        (1 / 180) * DsqDD * (4 * J(0) + 3 * J(omegaB) + J(omegaB - omegaA) + 6 * J(omegaA) + 6 * J(omegaB + omegaA))
    )
    B['r2']['total'] = B['r2']['csa'] + B['r2']['dd']

    # TROSY component relaxation rates
    B['trosy']['dd'] = (
        (1 / 180) * DsqDD * (4 * J(0) + 3 * J(omegaB) + J(omegaB - omegaA) + 3 * J(omegaA) + 6 * J(omegaB + omegaA))
    )
    B['trosy']['csa'] = (1 / 45) * DsqZB * (4 * J(0) + 3 * J(omegaB)) + (1 / 15) * DsqZA * J(omegaA)
    B['trosy']['xc'] = (1 / 45) * X_DD_ZB * (4 * J(0) + 3 * J(omegaB))
    B['trosy']['total_bro'] = B['trosy']['dd'] + B['trosy']['csa'] + abs(B['trosy']['xc'])
    B['trosy']['total_nar'] = B['trosy']['dd'] + B['trosy']['csa'] - abs(B['trosy']['xc'])

    # Cross-relaxation rate
    X = (1 / 90) * DsqDD * (6 * J(omegaA + omegaB) - J(omegaA - omegaB))

    return A, B, X


def _grumble(
    B0: int | float | np.integer | np.floating,
    tau_c: int | float | np.integer | np.floating,
    isotopes: list[str],
    deltas: list[np.ndarray],
    coords: list[np.ndarray],
) -> None:
    """Consistency enforcement."""
    if not isinstance(B0, (int, float, np.integer, np.floating)):
        raise ValueError('B0 must be a finite real number.')
    if not np.isreal(B0) or not np.isfinite(B0):
        raise ValueError('B0 must be a finite real number.')
    if not isinstance(tau_c, (int, float, np.integer, np.floating)):
        raise ValueError('tau_c must be a finite positive real number.')
    if not np.isreal(tau_c) or not np.isfinite(tau_c) or tau_c <= 0:
        raise ValueError('tau_c must be a finite positive real number.')
    if not isinstance(isotopes, list) or len(isotopes) != 2 or not all(isinstance(i, str) for i in isotopes):
        raise ValueError('isotopes must be a two-element list of character strings.')

    if not isinstance(deltas, list) or len(deltas) != 2:
        raise ValueError('deltas must be a two-element list of 3x3 matrices.')
    for d in deltas:
        d = np.asarray(d)
        if not np.isrealobj(d) or d.shape != (3, 3) or not np.all(np.isfinite(d)) or not np.allclose(d, d.T):
            raise ValueError('shift tensors must be finite real symmetric 3x3 matrices.')

    if not isinstance(coords, list) or len(coords) != 2:
        raise ValueError('coords must be a two-element list of finite real 1x3 vectors.')
    for c in coords:
        c = np.asarray(c)
        if not np.isrealobj(c) or c.ndim > 1 or c.size != 3 or not np.all(np.isfinite(c)):
            raise ValueError('coords must be a two-element list of finite real 1x3 vectors.')
    mult_a, _, _ = spin(isotopes[0])
    mult_b, _, _ = spin(isotopes[1])
    if mult_a != 2 or mult_b != 2:
        raise ValueError('this function only supports spin-1/2 particles.')


# "We show that LaTeX users were slower than Word users,
#  wrote less text in the same amount of time, and pro-
#  duced more typesetting, orthographical, grammatical,
#  and formatting errors. On most measures, expert LaTeX
#  users performed even worse than novice Word users."
#
# https://doi.org/10.1371/journal.pone.0125830
