"""
Redfield theory expressions for dipolar relaxation and cross-
relaxation rates, isotropic tumbling in liquid phase. Syntax:

    r1, r2, rx = rlx_dip(B0, spins, dist, tau_c)

Parameters:

    B0     - magnet field, Tesla

    spins  - the spins involved, e.g. ['1H', '15N']

    dist   - inter-spin distance, Angstrom

    tau_c  - rotational correlation time, seconds

Outputs:

    r1     - two longitudinal relaxation rates, Hz

    r2     - two transverse relaxation rates, Hz

    rx     - longitudinal cross-relaxation rate, Hz

Translated from rlx_dip.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rlx_dip.m

"""

from __future__ import annotations

import numpy as np

from spintropy import spin, blinv, spden, xyz2dd


def rlx_dip(
    B0: int | float | np.integer | np.floating,
    spins: list[str],
    dist: int | float | np.integer | np.floating,
    tau_c: int | float | np.integer | np.floating,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Redfield theory expressions for dipolar relaxation rates."""

    # Check consistency
    _grumble(B0, spins, dist, tau_c)

    # Blicharski invariant and rotational diffusion coefficient
    _, _, _, _, DD = xyz2dd(
        np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, dist]), spins[0], spins[1], compute_matrix=True
    )
    _, DSqDD = blinv(DD)
    r_dif_c = 1 / (6 * tau_c)

    # Multiplicities and spin-squares
    m_a, _, _ = spin(spins[0])
    s_a = (m_a - 1) / 2
    Ssq_a = s_a * (s_a + 1)
    m_b, _, _ = spin(spins[1])
    s_b = (m_b - 1) / 2
    Ssq_b = s_b * (s_b + 1)

    # Zeeman frequencies
    _, gamma_a, _ = spin(spins[0])
    _, gamma_b, _ = spin(spins[1])
    omega_a = gamma_a * B0
    omega_b = gamma_b * B0

    # Longitudinal relaxation rates
    r1 = np.zeros(2)

    # Textbook equation, R1 first spin
    r1[0] = (
        (2 / 27)
        * Ssq_b
        * DSqDD
        * (
            3 * spden(2, r_dif_c, omega_a)
            + 6 * spden(2, r_dif_c, omega_a + omega_b)
            + 1 * spden(2, r_dif_c, omega_a - omega_b)
        )
    )

    # Textbook equation, R1 second spin
    r1[1] = (
        (2 / 27)
        * Ssq_a
        * DSqDD
        * (
            3 * spden(2, r_dif_c, omega_b)
            + 6 * spden(2, r_dif_c, omega_a + omega_b)
            + 1 * spden(2, r_dif_c, omega_a - omega_b)
        )
    )

    # Transverse relaxation rates
    r2 = np.zeros(2)

    # Textbook equation, R2 first spin
    r2[0] = (
        (1 / 27)
        * Ssq_b
        * DSqDD
        * (
            4 * spden(2, r_dif_c, 0)
            + 3 * spden(2, r_dif_c, omega_a)
            + 6 * spden(2, r_dif_c, omega_b)
            + 6 * spden(2, r_dif_c, omega_a + omega_b)
            + 1 * spden(2, r_dif_c, omega_a - omega_b)
        )
    )

    # Textbook equation, R2 second spin
    r2[1] = (
        (1 / 27)
        * Ssq_a
        * DSqDD
        * (
            4 * spden(2, r_dif_c, 0)
            + 3 * spden(2, r_dif_c, omega_b)
            + 6 * spden(2, r_dif_c, omega_a)
            + 6 * spden(2, r_dif_c, omega_a + omega_b)
            + 1 * spden(2, r_dif_c, omega_a - omega_b)
        )
    )

    # Textbook equation, longitudinal cross-relaxation rate
    rx = (
        (2 / 27)
        * np.sqrt(Ssq_a * Ssq_b)
        * DSqDD
        * (6 * spden(2, r_dif_c, omega_a + omega_b) - 1 * spden(2, r_dif_c, omega_a - omega_b))
    )

    return r1, r2, rx


def _grumble(
    B0: int | float | np.integer | np.floating,
    spins: list[str],
    dist: int | float | np.integer | np.floating,
    tau_c: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement."""
    if not isinstance(B0, (int, float, np.integer, np.floating)):
        raise ValueError('B0 must be a real number.')
    if not np.isreal(B0):
        raise ValueError('B0 must be a real number.')
    if not isinstance(tau_c, (int, float, np.integer, np.floating)):
        raise ValueError('tau_c must be a positive real number.')
    if not np.isreal(tau_c) or tau_c <= 0:
        raise ValueError('tau_c must be a positive real number.')
    if not isinstance(dist, (int, float, np.integer, np.floating)):
        raise ValueError('dist must be a positive real number.')
    if not np.isreal(dist) or dist <= 0:
        raise ValueError('dist must be a positive real number.')
    if not isinstance(spins, list) or len(spins) != 2 or not all(isinstance(s, str) for s in spins):
        raise ValueError('spins must be a list containing two character strings.')


# Provost Phelps [of Oriel College] was in the habit of taking a cold bath
# each morning. His butler would hear him saying, before he stepped into
# the icy waters: "Be a man, Phelps!" He was also the first Oxford head of
# house to entertain a puritanical new head of the nonconformist Mansfield
# College. When the port came round, this prig remarked: "I'd rather commit
# adultery". "Wouldn't we all?" - asked Phelps, before liberally refilling
# his own glass.
#
# A.N. Wilson
