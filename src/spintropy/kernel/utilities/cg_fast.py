"""
Clebsch-Gordan coefficient: the coefficient in front of Y(L,M) spheri-
cal harmonic in the expansion of the product of Y(L1,M1) and Y(L2,M2)
spherical harmonics. In the more general sense, the coefficient refers
to the expansion coefficient of |L,M> angular momentum or spin state
in the product basis of |L1,M1>|L2,M2> states. Syntax:

    cg = cg_fast(L, M, L1, M1, L2, M2)

Parameters:

    L,M,L1,M1,L2,M2  - integer or half-integer indices of
                       the angular momentum or spin states

Outputs:

    cg               - floating-point (double precision)
                       Clebsch-Gordan coefficient

Note: only some combinations of L,M,L1,M1,L2,M2 are allowed by the pro-
      perties of spherical harmonics and spin states. If inadmissible
      indices are supplied, zero is returned.

Note: CG coefficient calculation in double-precision arithmetic is not
      a trivial matter for high ranks. This function produces fast ans-
      wers with an accuracy of about 1e-3 up to about L=20. A slower
      machine precision implementation for higher ranks is available
      in clebsch_gordan function.

Translated from cg_fast.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cg_fast.m

"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def _logfactorial(n: int | float | np.integer | np.floating) -> float:
    """Logarithm of the factorial function using gammaln.

    Parameters
    ----------
    n : int or float
        Non-negative whole number.

    Returns
    -------
    float
        log(n!)
    """
    # Refuse what logfactorial refuses: anything but a finite non-negative whole number
    if not (n >= 0 and np.isfinite(n) and n % 1 == 0):
        raise ValueError('elements of n must be non-negative integers.')

    return gammaln(n + 1)


def cg_fast(
    L: int | float | np.integer | np.floating,
    M: int | float | np.integer | np.floating,
    L1: int | float | np.integer | np.floating,
    M1: int | float | np.integer | np.floating,
    L2: int | float | np.integer | np.floating,
    M2: int | float | np.integer | np.floating,
) -> float:
    """Fast Clebsch-Gordan coefficient computation.

    Parameters
    ----------
    L, M, L1, M1, L2, M2 : int or float
        Integer or half-integer indices of the angular
        momentum or spin states.

    Returns
    -------
    cg : float
        The Clebsch-Gordan coefficient.
    """

    # Check consistency
    _grumble(L, M, L1, M1, L2, M2)

    # Match the notation to Varshalovich, Section 8.2.1
    cg = 0.0
    c = L
    gam = M
    a = L1
    alp = M1
    b = L2
    bet = M2

    # Run zero tests (Stage I)
    prefactor_is_nonzero = (
        (a + alp >= 0)
        and (a - alp >= 0)
        and (b + bet >= 0)
        and (b - bet >= 0)
        and (c + gam >= 0)
        and (c - gam >= 0)
        and (gam == alp + bet)
    )

    # Proceed if appropriate
    if prefactor_is_nonzero:
        # Run zero tests (Stage II)
        delta_is_nonzero = (a + b - c >= 0) and (a - b + c >= 0) and (-a + b + c >= 0) and (a + b + c + 1 >= 0)

        # Proceed if appropriate
        if delta_is_nonzero:
            # Run zero tests (Stage III)
            lower_sum_limit = max(alp - a, b + gam - a, 0)
            upper_sum_limit = min(c + b + alp, c + b - a, c + gam)
            sum_is_nonzero = upper_sum_limit >= lower_sum_limit

            # Proceed if appropriate
            if sum_is_nonzero:
                # Compute Equation 8.2.1(5) using log-factorials
                # z ranges are integer or half-integer steps
                z = lower_sum_limit
                while z <= upper_sum_limit:
                    cg = cg + ((-1) ** (b + bet + z)) * np.sqrt(2 * c + 1) * np.exp(
                        _logfactorial(c + b + alp - z)
                        + _logfactorial(a - alp + z)
                        - _logfactorial(z)
                        - _logfactorial(c - a + b - z)
                        - _logfactorial(c + gam - z)
                        - _logfactorial(a - b - gam + z)
                        + (
                            _logfactorial(a + b - c)
                            + _logfactorial(a - b + c)
                            + _logfactorial(-a + b + c)
                            + _logfactorial(c + gam)
                            + _logfactorial(c - gam)
                            - _logfactorial(a + b + c + 1)
                            - _logfactorial(a + alp)
                            - _logfactorial(a - alp)
                            - _logfactorial(b + bet)
                            - _logfactorial(b - bet)
                        )
                        / 2
                    )
                    z = z + 1

    return cg


def _grumble(
    L: int | float | np.integer | np.floating,
    M: int | float | np.integer | np.floating,
    L1: int | float | np.integer | np.floating,
    M1: int | float | np.integer | np.floating,
    L2: int | float | np.integer | np.floating,
    M2: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for cg_fast inputs."""

    for name, val in [('L', L), ('M', M), ('L1', L1), ('M1', M1), ('L2', L2), ('M2', M2)]:
        if not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValueError('all arguments must be numeric.')
        if not np.isreal(val):
            raise ValueError('all arguments must be real.')

    for name, val in [('L', L), ('M', M), ('L1', L1), ('M1', M1), ('L2', L2), ('M2', M2)]:
        if (2 * val + 1) % 1 != 0:
            raise ValueError('all arguments must be integer or half-integer.')

    if L > 20 or L1 > 20 or L2 > 20:
        raise ValueError('the answer will not be accurate, use clebsch_gordan() instead.')


# If you follow the trodden path, you may find
# that all the grass has been eaten.
#
# Andre Geim
