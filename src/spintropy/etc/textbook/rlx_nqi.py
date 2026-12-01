"""
Redfield theory expressions for quadrupolar relaxation rates,
isotropic tumbling in liquid phase. Syntax:

    r1, r2, t1, t2 = rlx_nqi(I, omega, C_q, eta_q, tau_c)

Parameters:

    I      - nuclear spin quantum number

    omega  - nuclear Zeeman frequency, rad/s

    C_q    - quadrupolar coupling constant,
             e^2*q*Q/h in Hz

    eta_q  - quadrupolar tensor asymmetry

    tau_c  - rotational correlation time, seconds

Outputs:

    r1     - longitudinal relaxation rate, Hz

    r2     - transverse relaxation rate, Hz

    t1     - longitudinal relaxation time, seconds

    t2     - transverse relaxation time, seconds

Translated from rlx_nqi.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rlx_nqi.m

"""

from __future__ import annotations

import numpy as np

from spintropy import eeqq2nqi, blinv, spden


def rlx_nqi(
    I: int | float | np.integer | np.floating,
    omega: int | float | np.integer | np.floating,
    C_q: int | float | np.integer | np.floating,
    eta_q: int | float | np.integer | np.floating,
    tau_c: int | float | np.integer | np.floating,
) -> tuple[float, float, float, float]:
    """Redfield theory expressions for quadrupolar relaxation rates."""

    # Check consistency
    _grumble(I, omega, C_q, eta_q, tau_c)

    # Get the quadrupolar tensor in rad/s
    Q = 2 * np.pi * eeqq2nqi(C_q, eta_q, I, np.array([0.0, 0.0, 0.0]))

    # Blicharski invariant and diffusion coefficient
    _, DSqQ = blinv(Q)
    D = 1 / (6 * tau_c)

    # Longitudinal relaxation rate
    r1 = (2 / 15) * (2 * I - 1) * (2 * I + 3) * DSqQ * (1 * spden(2, D, omega) + 4 * spden(2, D, 2 * omega))

    # Transverse relaxation rate
    r2 = (
        (1 / 15)
        * (2 * I - 1)
        * (2 * I + 3)
        * DSqQ
        * (3 * spden(2, D, 0) + 5 * spden(2, D, omega) + 2 * spden(2, D, 2 * omega))
    )

    # Convert rates to times
    t1 = 1 / r1
    t2 = 1 / r2

    return r1, r2, t1, t2


def _grumble(
    I: int | float | np.integer | np.floating,
    omega: int | float | np.integer | np.floating,
    C_q: int | float | np.integer | np.floating,
    eta_q: int | float | np.integer | np.floating,
    tau_c: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement."""
    for name, val in [('I', I), ('omega', omega), ('C_q', C_q), ('eta_q', eta_q), ('tau_c', tau_c)]:
        if not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValueError('all inputs must be numeric.')
        if not np.isreal(val):
            raise ValueError('all inputs must be real.')
    if I < 1 or (2 * I + 1) % 1 != 0:
        raise ValueError('I must be an integer or half-integer greater or equal to 1.')
    if tau_c <= 0:
        raise ValueError('tau_c must be positive.')


# The problem with today's world is that everyone believes they
# have the right to express their opinion AND have others listen
# to it. The correct statement of individual rights is that every-
# one has the right to an opinion, but crucially, that opinion
# can be roundly ignored and even made fun of, particularly if it
# is demonstrably nonsense!
#
# Brian Cox
