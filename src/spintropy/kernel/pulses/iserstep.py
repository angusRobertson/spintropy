"""
Lie-group and Runge-Kutta-Munthe-Kaas solvers for the Lie equa-
tion. LG methods are implementations of Equation A.1, with mi-
nor typos fixed, from

         http://dx.doi.org/10.1088/0305-4470/39/19/S07

The key difference from step() function is that the Liouvillian
can depend on the density matrix.

Syntax:

    rho_b = iserstep(spin_system, [L, t, method], rho_a, dt)

Parameters:

    spin_system - Spinach data structure (nested dict)

    L - a callable L(t, rho) that must take time and state
        vector, and return the evolution generator (in rad/s)
        of the Lie equation:

                  d_rho/d_t = -i*L(t,rho)*rho

    rho_a - state vector at the start of the evolution
            period

    t   - time at the start of the evolution, seconds

    dt  - evolution time step, seconds

    method - 'PWCL', 'LG2', 'LG4', 'LG4A', 'RKMK4',
             'RKMK-DP5', 'RKMK-DP8', or 'RKMK-RKF45';
             'LG4' has a good balance of efficiency
              and numerical accuracy

Outputs:

    rho_b - state vector at the end of the evolution
            time step

Translated from iserstep.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    a.graham@soton.ac.uk
    a.acharya@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=iserstep.m

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import scipy.sparse as sps
from spintropy import add_citation, step, comm
from spintropy.kernel.backend import to_cpu

# Method names accepted by the switch below
_METHODS = ('PWCL', 'LG2', 'LG4', 'LG4A', 'RKMK4', 'RKMK-DP5', 'RKMK-DP8', 'RKMK-RKF45')


@add_citation('Casas2006', 'Magnus expansion integrator')
def iserstep(
    spin_system: dict,
    ltm: Sequence[Any],
    rho_a: np.ndarray | sps.spmatrix,
    dt: int | float | np.integer | np.floating,
) -> np.ndarray | sps.spmatrix:
    """Lie-group / RKMK propagation step for state-dependent generators."""

    # Check consistency
    _grumble(ltm, rho_a, dt)

    # Dereference input pointers
    user_generator = ltm[0]
    t = ltm[1]
    method = ltm[2]

    # The generator is the user's host code, so every state it is handed is gathered from the device
    # DIV: 507595d56c6ebe11afc793
    def L(time, state):
        return user_generator(time, to_cpu(state))

    # Decide method
    if method == 'PWCL':
        # Piecewise-constant method

        # Left generator from left state
        LL = L(t, rho_a)

        # Assume the generator stays constant
        rho_b = step(spin_system, LL, rho_a, dt)

    elif method == 'LG2':
        # Second order Lie-group method

        # Left generator from left state
        LL = L(t, rho_a)

        # Estimate midpoint state and generator
        rho_mid = step(spin_system, LL, rho_a, dt / 2.0)
        LM = L(t + 0.5 * dt, rho_mid)

        # Assume the generator stays constant
        rho_b = step(spin_system, LM, rho_a, dt)

    elif method == 'LG4':
        # Fourth order Lie-group method

        # Left generator from left state
        LL = L(t, rho_a)

        # Estimate midpoint state and generator
        rho_mid = step(spin_system, LL, rho_a, dt / 2.0)
        LM = L(t + 0.5 * dt, rho_mid)

        # Estimate endpoint using midpoint generator
        rho_b = step(spin_system, LM, rho_a, dt)

        # Take the step using fourth-order Lie method
        rho_b = step(
            spin_system,
            [LL, LM, L(t + dt, rho_b)],
            rho_a,
            dt,
        )

    elif method == 'LG4A':
        # https://doi.org/10.1088/0305-4470/39/19/S07

        # Return the input state for zero time step
        if dt == 0:
            return rho_a

        # Match the paper notation
        def a_fun(time, state):
            return -1j * L(time, state)

        # Convert Lie algebra elements into generators for step()
        h = dt
        t_n = t
        prop_scale = 1j / dt

        # Stage 1
        k1 = h * a_fun(t_n, rho_a)
        Q1 = k1

        # Stage 2
        u2 = 0.5 * Q1
        rho_u2 = step(spin_system, prop_scale * u2, rho_a, dt)
        k2 = h * a_fun(t_n + h / 2.0, rho_u2)
        Q2 = k2 - k1

        # Stage 3
        u3 = 0.5 * Q1 + 0.25 * Q2
        rho_u3 = step(spin_system, prop_scale * u3, rho_a, dt)
        k3 = h * a_fun(t_n + h / 2.0, rho_u3)
        Q3 = k3 - k2

        # Stage 4
        u4 = Q1 + Q2
        rho_u4 = step(spin_system, prop_scale * u4, rho_a, dt)
        k4 = h * a_fun(t_n + h, rho_u4)
        Q4 = k4 - 2.0 * k2 + k1

        # Stage 5 (comm is the commutator A@B - B@A)
        u5 = 0.5 * Q1 + 0.25 * Q2 + (1.0 / 3.0) * Q3 - (1.0 / 24.0) * Q4 - (1.0 / 48.0) * comm(Q1, Q2)
        rho_u5 = step(spin_system, prop_scale * u5, rho_a, dt)
        k5 = h * a_fun(t_n + h / 2.0, rho_u5)
        Q5 = k5 - k2

        # Stage 6
        u6 = Q1 + Q2 + (2.0 / 3.0) * Q3 + (1.0 / 6.0) * Q4 - (1.0 / 6.0) * comm(Q1, Q2)
        rho_u6 = step(spin_system, prop_scale * u6, rho_a, dt)
        k6 = h * a_fun(t_n + h, rho_u6)
        Q6 = k6 - 2.0 * k2 + k1

        # Final exponent with the complete Appendix A.1 commutator
        v = (
            Q1
            + Q2
            + (2.0 / 3.0) * Q5
            + (1.0 / 6.0) * Q6
            - (1.0 / 6.0) * (Q1 @ (Q2 - Q3 + Q5 + 0.5 * Q6) - (Q2 - Q3 + Q5 + 0.5 * Q6) @ Q1)
        )

        # Step update
        rho_b = step(spin_system, prop_scale * v, rho_a, dt)

    elif method == 'RKMK4':
        # Fourth order RKMK method

        # Left generator from left state
        LL = L(t, rho_a)

        # Estimate midpoint state and generator
        rho_mid = step(spin_system, LL, rho_a, dt / 2.0)
        LMA = L(t + 0.5 * dt, rho_mid)

        # Re-estimate midpoint state and generator
        rho_mid = step(spin_system, LMA + 1j * dt * (1.0 / 6.0) * (LL @ LMA - LMA @ LL), rho_a, dt / 2.0)
        LMB = L(t + 0.5 * dt, rho_mid)

        # Estimate right point state and generator
        rho_right = step(spin_system, LMB + 1j * dt * (1.0 / 6.0) * (LL @ LMB - LMB @ LL), rho_a, dt)
        LR = L(t + dt, rho_right)

        # Get the average generator and the commutator correction
        LA = (1.0 / 6.0) * (LL + 2.0 * LMA + 2.0 * LMB + LR)
        LC = comm(LL - LR, LMA + LMB) + comm(LL, LR)

        # Take the step under RKMK4 generator
        rho_b = step(spin_system, LA + 1j * dt * (1.0 / 36.0) * LC, rho_a, dt)

    elif method == 'RKMK-DP5':
        # Fifth order Dormand-Prince RKMK

        # Take the step under DP5 tableau
        rho_b = _rkmk('DP5', spin_system, L, t, rho_a, dt)

    elif method == 'RKMK-DP8':
        # Eighth order Dormand-Prince RKMK

        # Take the step under DP8 tableau
        rho_b = _rkmk('DP8', spin_system, L, t, rho_a, dt)

    elif method == 'RKMK-RKF45':
        # Fifth order Fehlberg RKMK

        # Take the step under RKF45 tableau
        rho_b = _rkmk('RKF45', spin_system, L, t, rho_a, dt)

    else:
        # Complain and bomb out
        raise ValueError('unknown propagation method')

    return rho_b


def _rkmk(
    name: str,
    spin_system: dict,
    L: Callable[..., Any],
    t: int | float | np.integer | np.floating,
    rho_a: np.ndarray | sps.spmatrix,
    dt: int | float | np.integer | np.floating,
) -> np.ndarray | sps.spmatrix:
    """Explicit Runge-Kutta-Munthe-Kaas step under a named tableau."""

    # Process built-in method names
    # GAP: 2f6ac0b2d5eb1749803c4e
    A, b, c, q = _rk_tableau(name)
    q_dexp = q - 1

    # Get the number of stages
    n_stages = len(b)

    # Build scaling factor
    prop_scale = 1j / dt

    # Get Bernoulli coefficients
    bern_coeffs = _bernoulli_b(q_dexp)

    # Preallocate stage generators
    K: list[Any] = [None] * n_stages

    # Run stage loop
    for n in range(n_stages):
        # Build Lie algebra element for this stage
        u_n = None
        if n > 0:
            for m in range(n):
                if A[n, m] != 0:
                    u_n = dt * A[n, m] * K[m] if u_n is None else u_n + dt * A[n, m] * K[m]

        # Propagate to stage state
        rho_n = rho_a if u_n is None else step(spin_system, prop_scale * u_n, rho_a, dt)

        # Evaluate algebra field at stage node
        k_raw = -1j * L(t + c[n] * dt, rho_n)

        # Apply truncated dexp^{-1} map
        if (u_n is None) or (q_dexp == 0):
            K[n] = k_raw
        else:
            K[n] = _dexpinv(u_n, k_raw, q_dexp, bern_coeffs)

    # Accumulate final algebra element
    v = None
    for n in range(n_stages):
        if b[n] != 0:
            v = dt * b[n] * K[n] if v is None else v + dt * b[n] * K[n]

    # Propagate final state
    if v is None:
        return rho_a

    return step(spin_system, prop_scale * v, rho_a, dt)


def _dexpinv(u: Any, v: Any, q_dexp: int, bern_coeffs: np.ndarray) -> Any:
    """Truncated Bernoulli series for the inverse of the dexp map."""

    # Initialise the series and first adjoint
    w = v
    ad_term = v

    # Build the truncated series
    for n in range(1, q_dexp + 1):
        ad_term = comm(u, ad_term)
        b_n = bern_coeffs[n]
        if b_n != 0:
            w = w + (b_n / math.factorial(n)) * ad_term

    return w


def _bernoulli_b(n: int) -> np.ndarray:
    """Bernoulli numbers B_0..B_n for the dexp^{-1} series."""

    # Set available Bernoulli numbers
    # fmt: off
    b_all = np.array([1.0, -1.0 / 2.0, 1.0 / 6.0, 0.0, -1.0 / 30.0, 0.0,
                      1.0 / 42.0, 0.0, -1.0 / 30.0, 0.0, 5.0 / 66.0])
    # fmt: on

    # Make sure the requested order is available
    if n > 10:
        raise ValueError('extend _bernoulli_b for n=%d.' % n)

    # Return requested prefix
    return b_all[: n + 1]


def _rk_tableau(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Explicit Runge-Kutta tableaux for the named RKMK methods."""

    # Standardise method name
    name = name.strip().upper()

    # Select tableau
    if name in ('DP5', 'DORMANDPRINCE54', 'DOPRI5'):
        # Set global order
        q = 5

        # Set stage nodes
        c = np.array([0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0])

        # Set stage matrix
        A = np.zeros((7, 7))
        # fmt: off
        A[1, 0] = 1 / 5
        A[2, 0] = 3 / 40;       A[2, 1] = 9 / 40
        A[3, 0] = 44 / 45;      A[3, 1] = -56 / 15;      A[3, 2] = 32 / 9
        A[4, 0] = 19372 / 6561; A[4, 1] = -25360 / 2187; A[4, 2] = 64448 / 6561; A[4, 3] = -212 / 729
        A[5, 0] = 9017 / 3168;  A[5, 1] = -355 / 33;     A[5, 2] = 46732 / 5247; A[5, 3] = 49 / 176
        A[5, 4] = -5103 / 18656
        A[6, 0] = 35 / 384;     A[6, 2] = 500 / 1113;    A[6, 3] = 125 / 192;    A[6, 4] = -2187 / 6784
        A[6, 5] = 11 / 84
        # fmt: on

        # Set output weights
        b = np.array([35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0])

    elif name in ('RKF45', 'FEHLBERG45', 'FEHLBERG4(5)'):
        # Set global order
        q = 5

        # Set stage nodes
        c = np.array([0.0, 1 / 4, 3 / 8, 12 / 13, 1.0, 1 / 2])

        # Set stage matrix
        A = np.zeros((6, 6))
        # fmt: off
        A[1, 0] = 1 / 4
        A[2, 0] = 3 / 32;       A[2, 1] = 9 / 32
        A[3, 0] = 1932 / 2197;  A[3, 1] = -7200 / 2197;  A[3, 2] = 7296 / 2197
        A[4, 0] = 439 / 216;    A[4, 1] = -8.0;          A[4, 2] = 3680 / 513;   A[4, 3] = -845 / 4104
        A[5, 0] = -8 / 27;      A[5, 1] = 2.0;           A[5, 2] = -3544 / 2565; A[5, 3] = 1859 / 4104
        A[5, 4] = -11 / 40
        # fmt: on

        # Set output weights
        b = np.array([16 / 135, 0.0, 6656 / 12825, 28561 / 56430, -9 / 50, 2 / 55])

    elif name in ('DP8', 'DORMANDPRINCE87', 'DOPRI8'):
        # Set global order
        q = 8

        # Set stage nodes
        # fmt: off
        c = np.array([0.0, 1 / 18, 1 / 12, 1 / 8, 5 / 16, 3 / 8, 59 / 400, 93 / 200,
                      5490023248 / 9719169821, 13 / 20, 1201146811 / 1299019798, 1.0, 1.0])
        # fmt: on

        # Set stage matrix
        A = np.zeros((13, 13))
        # fmt: off
        A[1, 0] = 1 / 18
        A[2, 0] = 1 / 48; A[2, 1] = 1 / 16
        A[3, 0] = 1 / 32; A[3, 2] = 3 / 32
        A[4, 0] = 5 / 16; A[4, 2] = -75 / 64; A[4, 3] = 75 / 64
        A[5, 0] = 3 / 80; A[5, 3] = 3 / 16; A[5, 4] = 3 / 20
        A[6, 0] = 29443841 / 614563906
        A[6, 3] = 77736538 / 692538347
        A[6, 4] = -28693883 / 1125000000
        A[6, 5] = 23124283 / 1800000000
        A[7, 0] = 16016141 / 946692911
        A[7, 3] = 61564180 / 158732637
        A[7, 4] = 22789713 / 633445777
        A[7, 5] = 545815736 / 2771057229
        A[7, 6] = -180193667 / 1043307555
        A[8, 0] = 39632708 / 573591083
        A[8, 3] = -433636366 / 683701615
        A[8, 4] = -421739975 / 2616292301
        A[8, 5] = 100302831 / 723423059
        A[8, 6] = 790204164 / 839813087
        A[8, 7] = 800635310 / 3783071287
        A[9, 0] = 246121993 / 1340847787
        A[9, 3] = -37695042795 / 15268766246
        A[9, 4] = -309121744 / 1061227803
        A[9, 5] = -12992083 / 490766935
        A[9, 6] = 6005943493 / 2108947869
        A[9, 7] = 393006217 / 1396673457
        A[9, 8] = 123872331 / 1001029789
        A[10, 0] = -1028468189 / 846180014
        A[10, 3] = 8478235783 / 508512852
        A[10, 4] = 1311729495 / 1432422823
        A[10, 5] = -10304129995 / 1701304382
        A[10, 6] = -48777925059 / 3047939560
        A[10, 7] = 15336726248 / 1032824649
        A[10, 8] = -45442868181 / 3398467696
        A[10, 9] = 3065993473 / 597172653
        A[11, 0] = 185892177 / 718116043
        A[11, 3] = -3185094517 / 667107341
        A[11, 4] = -477755414 / 1098053517
        A[11, 5] = -703635378 / 230739211
        A[11, 6] = 5731566787 / 1027545527
        A[11, 7] = 5232866602 / 850066563
        A[11, 8] = -4093664535 / 808688257
        A[11, 9] = 3962137247 / 1805957418
        A[11, 10] = 65686358 / 487910083
        A[12, 0] = 403863854 / 491063109
        A[12, 3] = -5068492393 / 434740067
        A[12, 4] = -411421997 / 543043805
        A[12, 5] = 652783627 / 914296604
        A[12, 6] = 11173962825 / 925320556
        A[12, 7] = -13158990841 / 6184727034
        A[12, 8] = 3936647629 / 1978049680
        A[12, 9] = -160528059 / 685178525
        A[12, 10] = 248638103 / 1413531060
        A[12, 11] = 0.0
        # fmt: on

        # Set output weights
        # fmt: off
        b = np.array([14005451 / 335480064, 0.0, 0.0, 0.0, 0.0,
                      -59238493 / 1068277825, 181606767 / 758867731,
                      561292985 / 797845732, -1041891430 / 1371343529,
                      760417239 / 1151165299, 118820643 / 751138087,
                      -528747749 / 2220607170, 1 / 4])
        # fmt: on

    else:
        # Complain and bomb out
        raise ValueError('unknown method "%s".' % name)

    return A, b, c, q


def _grumble(
    ltm: Sequence[Any],
    rho_a: np.ndarray | sps.spmatrix,
    dt: int | float | np.integer | np.floating,
) -> None:
    """Input validation for iserstep."""

    if not isinstance(ltm, (list, tuple)):
        raise ValueError('second input must be a cell array.')

    if len(ltm) != 3:
        raise ValueError('second input must contain a generator, a time, and a method.')

    if not callable(ltm[0]):
        raise ValueError('evolution generator must be a function handle.')

    if not np.isscalar(ltm[1]) or isinstance(ltm[1], str):
        raise ValueError('current time must be a numeric scalar.')

    if not isinstance(ltm[2], str):
        raise ValueError('method must be a character string.')

    if ltm[2] not in _METHODS:
        raise ValueError('method is not supported.')

    if not hasattr(rho_a, 'shape') or not np.issubdtype(np.asarray(dt).dtype, np.number):
        raise ValueError('rho_a and dt must be numeric.')

    if not np.isscalar(dt):
        raise ValueError('dt must be a scalar.')
