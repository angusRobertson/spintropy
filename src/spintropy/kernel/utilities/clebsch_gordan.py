"""
Clebsch-Gordan coefficient: the coefficient in front of
Y(L,M) spherical harmonic in the expansion of the product of Y(L1,M1) and
Y(L2,M2) spherical harmonics. In the more general sense, the coefficient
refers to the expansion coefficient of |L,M> angular momentum or spin
state in the product basis of |L1,M1>|L2,M2> states.

Syntax:

    cg = clebsch_gordan(L, M, L1, M1, L2, M2)

Parameters:

    L, M, L1, M1, L2, M2  - integer or half-integer indices of
                            the angular momentum or spin states

Outputs:

    cg                    - floating-point (double precision)
                            Clebsch-Gordan coefficient

Note: only some combinations of L, M, L1, M1, L2, M2 are allowed by the
      properties of spherical harmonics and spin states. If inadmissible
      indices are supplied, zero is returned.

Note: CG coefficient calculation in double-precision arithmetic is not
      a trivial matter for high ranks. This function produces machine
      precision answers up to about L=1e4. A faster implementation for
      low ranks is available in cg_fast.py.

Translated from clebsch_gordan.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=clebsch_gordan.m

"""

from __future__ import annotations

import numpy as np
from decimal import Decimal, localcontext


def clebsch_gordan(
    L: int | float | np.integer | np.floating,
    M: int | float | np.integer | np.floating,
    L1: int | float | np.integer | np.floating,
    M1: int | float | np.integer | np.floating,
    L2: int | float | np.integer | np.floating,
    M2: int | float | np.integer | np.floating,
) -> float:
    """Machine-precision Clebsch-Gordan coefficient computation.

    Uses Python's arbitrary-precision Decimal arithmetic to achieve
    machine-precision results up to about L=1e4.

    Parameters
    ----------
    L, M, L1, M1, L2, M2 : int or float
        Integer or half-integer indices of the angular
        momentum or spin states.

    Returns
    -------
    cg : float
        The Clebsch-Gordan coefficient in double precision.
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
            lower_sum_limit = int(max(alp - a, b + gam - a, 0))
            upper_sum_limit = int(min(c + b + alp, c + b - a, c + gam))
            sum_is_nonzero = upper_sum_limit >= lower_sum_limit

            # Proceed if appropriate
            if sum_is_nonzero:
                # Reject incompatible angular-momentum and projection parities
                # DIV: bdf6653498b5141ca3b867
                if np.any(np.mod([a + b + c, a + alp, b + bet, c + gam], 1)):
                    return cg

                # Convert all indices to integers for factorial computation
                # (all indices should be non-negative integers at this point)
                def _int(x):
                    return int(round(x))

                # Set high precision for Decimal arithmetic, in a context of this call's own
                max_idx = _int(a + b + c + 2)
                accur = max_idx + 64
                with localcontext() as high_precision:
                    high_precision.prec = accur

                    # Compile a look-up table of factorial values as Decimals, from 0! = 1! = 1
                    gamma_table = [Decimal(0)] * (max_idx + 1)
                    gamma_table[0] = Decimal(1)
                    gamma_table[1] = Decimal(1)
                    for k in range(2, max_idx + 1):
                        gamma_table[k] = gamma_table[k - 1] * Decimal(k)

                    def _fact(n):
                        """Look up factorial from table."""
                        return gamma_table[_int(n)]

                    # Compute prefactor numerator
                    numer = Decimal(_int(2 * c + 1))
                    numer *= _fact(a - b + c)
                    numer *= _fact(-a + b + c)
                    numer *= _fact(c + gam)
                    numer *= _fact(c - gam)
                    numer *= _fact(a + b - c)

                    # Compute prefactor denominator
                    denom = _fact(a + b + c + 1)
                    denom *= _fact(a + alp)
                    denom *= _fact(a - alp)
                    denom *= _fact(b + bet)
                    denom *= _fact(b - bet)

                    # Perform arbitrary-precision division
                    prefactor = numer / denom

                    # Compute the sum
                    z_sum = Decimal(0)
                    for z in range(lower_sum_limit, upper_sum_limit + 1):
                        # Compute term numerator
                        term_numer = Decimal((-1) ** _int(b + bet + z))
                        term_numer *= _fact(c + b + alp - z)
                        term_numer *= _fact(a - alp + z)

                        # Compute term denominator
                        term_denom = _fact(z)
                        term_denom *= _fact(c - a + b - z)
                        term_denom *= _fact(c + gam - z)
                        term_denom *= _fact(a - b - gam + z)

                        # Perform arbitrary-precision division
                        sum_term = term_numer / term_denom

                        # Add the term to the total
                        z_sum += sum_term

                    # Return to double precision
                    cg_sq = z_sum * z_sum * prefactor
                    sign = 1 if z_sum > 0 else (-1 if z_sum < 0 else 0)
                    cg = sign * float(abs(cg_sq).sqrt())

    return cg


def _grumble(
    L: int | float | np.integer | np.floating,
    M: int | float | np.integer | np.floating,
    L1: int | float | np.integer | np.floating,
    M1: int | float | np.integer | np.floating,
    L2: int | float | np.integer | np.floating,
    M2: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for clebsch_gordan inputs."""

    for name, val in [('L', L), ('M', M), ('L1', L1), ('M1', M1), ('L2', L2), ('M2', M2)]:
        if not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValueError('all arguments must be numeric.')
        if not np.isreal(val):
            raise ValueError('all arguments must be real.')

    for name, val in [('L', L), ('M', M), ('L1', L1), ('M1', M1), ('L2', L2), ('M2', M2)]:
        if (2 * val + 1) % 1 != 0:
            raise ValueError('all arguments must be integer or half-integer.')

    if L > 1e4 or L1 > 1e4 or L2 > 1e4:
        raise ValueError('you must be joking.')


# The miracle of the appropriateness of the language of mathematics for the
# formulation of the laws of physics is a wonderful gift which we neither
# understand nor deserve. We should be grateful for it and hope that it will
# remain valid in future research and that it will extend, for better or for
# worse, to our pleasure, even though perhaps also to our bafflement, to
# wide branches of learning.
#
# Eugene Wigner, http://dx.doi.org/10.1002/cpa.3160130102
