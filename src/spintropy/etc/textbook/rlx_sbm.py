"""
Solomon-Bloembergen-Morgan nuclear relaxation rates due to a
paramagnetic centre. Syntax:

    r1, r2 = rlx_sbm(B0, nucleus, dist, a_iso, e_spin, g_eff, t1e, t2e, tau_r)

Parameters:

    B0       - magnet field, Tesla

    nucleus  - nuclear isotope, e.g. '1H' or '13C'

    dist     - electron-nucleus distance, Angstrom

    a_iso    - isotropic hyperfine coupling, rad/s

    e_spin   - effective electron spin quantum number

    g_eff    - effective electron g-factor

    t1e      - longitudinal electron relaxation time, seconds

    t2e      - transverse electron relaxation time, seconds

    tau_r    - rotational correlation time, seconds

Outputs:

    r1       - longitudinal rates [dipolar contact], Hz

    r2       - transverse rates [dipolar contact], Hz

The spectral density convention is J(omega,tau)=tau/(1+omega^2*tau^2).

Translated from rlx_sbm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rlx_sbm.m

"""

from __future__ import annotations

import re

import numpy as np

from spintropy import spin


def rlx_sbm(
    B0: int | float | np.integer | np.floating,
    nucleus: str,
    dist: int | float | np.integer | np.floating,
    a_iso: int | float | np.integer | np.floating,
    e_spin: int | float | np.integer | np.floating,
    g_eff: int | float | np.integer | np.floating,
    t1e: int | float | np.integer | np.floating,
    t2e: int | float | np.integer | np.floating,
    tau_r: int | float | np.integer | np.floating,
) -> tuple[np.ndarray, np.ndarray]:
    """Solomon-Bloembergen-Morgan relaxation rates due to a paramagnetic centre."""

    # Check consistency
    _grumble(B0, nucleus, dist, a_iso, e_spin, g_eff, t1e, t2e, tau_r)

    # Take the two arguments squared before they meet a float as floats, so that an integer square cannot wrap
    # DIV: 8222e0386bfadb042f5211
    a_iso = float(a_iso) if isinstance(a_iso, (int, np.integer)) else a_iso
    e_spin = float(e_spin) if isinstance(e_spin, (int, np.integer)) else e_spin

    # Physical constants
    mu0 = 1.25663706127e-6
    muB = 9.2740100657e-24
    hbar = 6.62607015e-34 / (2 * np.pi)

    # Magnetogyric ratio of the nucleus
    # DIV: c269b8cbd14184199a66c2
    _, gamma_n, _ = spin(nucleus)

    # Larmor frequencies
    omega_i = abs(gamma_n * B0)
    omega_s = abs(g_eff * muB * B0 / hbar)

    # Effective dipolar correlation times
    tau_c1 = 1 / (1 / tau_r + 1 / t1e)
    tau_c2 = 1 / (1 / tau_r + 1 / t2e)

    # Dipolar relaxation prefactor
    spin_sq = e_spin * (e_spin + 1)
    dist = dist * 1e-10
    pref_dd = (mu0 / (4 * np.pi)) ** 2 * (gamma_n * g_eff * muB) ** 2 * spin_sq / dist**6

    # Dipolar longitudinal relaxation rate
    r1_dd = (
        (2 / 15)
        * pref_dd
        * (
            3 * tau_c1 / (1 + (omega_i * tau_c1) ** 2)
            + 6 * tau_c2 / (1 + ((omega_i + omega_s) * tau_c2) ** 2)
            + tau_c2 / (1 + ((omega_i - omega_s) * tau_c2) ** 2)
        )
    )

    # Dipolar transverse relaxation rate
    r2_dd = (
        (1 / 15)
        * pref_dd
        * (
            4 * tau_c1
            + 3 * tau_c1 / (1 + (omega_i * tau_c1) ** 2)
            + 6 * tau_c2 / (1 + (omega_s * tau_c2) ** 2)
            + 6 * tau_c2 / (1 + ((omega_i + omega_s) * tau_c2) ** 2)
            + tau_c2 / (1 + ((omega_i - omega_s) * tau_c2) ** 2)
        )
    )

    # Contact longitudinal relaxation rate
    r1_sc = (2 / 3) * a_iso**2 * spin_sq * t2e / (1 + ((omega_i - omega_s) * t2e) ** 2)

    # Contact transverse relaxation rate
    r2_sc = (1 / 3) * a_iso**2 * spin_sq * (t1e + t2e / (1 + ((omega_i - omega_s) * t2e) ** 2))

    # Package contributions by mechanism
    r1 = np.array([r1_dd, r1_sc])
    r2 = np.array([r2_dd, r2_sc])

    return r1, r2


def _grumble(
    B0: int | float | np.integer | np.floating,
    nucleus: str,
    dist: int | float | np.integer | np.floating,
    a_iso: int | float | np.integer | np.floating,
    e_spin: int | float | np.integer | np.floating,
    g_eff: int | float | np.integer | np.floating,
    t1e: int | float | np.integer | np.floating,
    t2e: int | float | np.integer | np.floating,
    tau_r: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for rlx_sbm inputs."""

    # Magnet field
    if not _is_real_scalar(B0) or not np.isfinite(B0) or B0 <= 0:
        raise ValueError('B0 must be a positive real finite scalar.')

    # Nuclear isotope specification
    # DIV: 80aa76deee9c29793c06d2
    if not isinstance(nucleus, str) or re.fullmatch(r'\d+[A-Z][a-z]?\d*', nucleus, re.ASCII) is None:
        raise ValueError('nucleus must be a character string specifying a nuclear isotope.')

    # The isotope must also be present in the spin database
    # KEEP: bf8e133d142524ae4a05e9
    spin(nucleus)

    # Electron-nucleus distance
    if not _is_real_scalar(dist) or not np.isfinite(dist) or dist <= 0:
        raise ValueError('dist must be a positive real finite scalar.')

    # Isotropic hyperfine coupling
    if not _is_real_scalar(a_iso) or not np.isfinite(a_iso):
        raise ValueError('a_iso must be a real finite scalar.')

    # Effective electron spin quantum number
    if not _is_real_scalar(e_spin) or not np.isfinite(e_spin) or e_spin <= 0 or (2 * e_spin) % 1 != 0:
        raise ValueError('e_spin must be a positive integer or half-integer scalar.')

    # Effective electron g-factor
    if not _is_real_scalar(g_eff) or not np.isfinite(g_eff) or g_eff <= 0:
        raise ValueError('g_eff must be a positive real finite scalar.')

    # Longitudinal electron relaxation time
    if not _is_real_scalar(t1e) or not np.isfinite(t1e) or t1e <= 0:
        raise ValueError('t1e must be a positive real finite scalar.')

    # Transverse electron relaxation time
    if not _is_real_scalar(t2e) or not np.isfinite(t2e) or t2e <= 0:
        raise ValueError('t2e must be a positive real finite scalar.')

    # Rotational correlation time
    if not _is_real_scalar(tau_r) or not np.isfinite(tau_r) or tau_r <= 0:
        raise ValueError('tau_r must be a positive real finite scalar.')


def _is_real_scalar(value: object) -> bool:
    """True for a single real number: numeric, real and scalar.

    The test reads the type, not the value, so a bool is not numeric and
    complex(4, 0) is not real.
    """

    # DIV: f7cecb1de93ea8fe7835b5
    if isinstance(value, bool):
        return False

    # Accept every other Python or NumPy real number type
    return isinstance(value, (int, float, np.integer, np.floating))


# Any sufficiently advanced incompetence is indistinguishable from malice.
#
# Grey's law
