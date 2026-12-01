"""
Samples the spin echo in the three-pulse DEER experiment to determine
its precise location - in simulations, DEER spin echoes can be narrow
and easy to miss. For high-spin electrons the echo may not be in the
expected place. Ideal hard pulses are used, each pulse only hits its
specific electron or transition, depending on the pulse operator
supplied.

Syntax:

    echo = deer_3p_hard_echo(spin_system, parameters, H, R, K)

Parameters:

    parameters['ex_prob']   - probe pulse operator

    parameters['ex_pump']   - pump pulse operator

    parameters['ta']        - time between first and third pulse, s

    parameters['tb']        - time between first and second pulse, s

    parameters['tc']        - time interval to sample around the
                              echo, s

    parameters['rho0']      - initial condition

    parameters['nsteps']    - number of sampling steps in the tc
                              interval

    parameters['coil']      - detection state

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    echo - the signal detected during the parameters['tc'] interval
           with parameters['nsteps'] points in it

Translated from deer_3p_hard_echo.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il
    nurit.manukovsky@weizmann.ac.il
    daniella.goldfarb@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=deer_3p_hard_echo.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import step, evolution


def deer_3p_hard_echo(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Samples the spin echo in the three-pulse DEER experiment."""

    # Check consistency
    _grumble(parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # First pulse
    rho = step(spin_system, parameters['ex_prob'], parameters['rho0'], np.pi / 2)

    # Evolution
    rho = evolution(spin_system, L, None, rho, parameters['tb'], 1, 'final')

    # Second pulse
    rho = step(spin_system, parameters['ex_pump'], rho, np.pi)

    # Evolution
    rho = evolution(spin_system, L, None, rho, parameters['ta'] - parameters['tb'], 1, 'final')

    # Third pulse
    rho = step(spin_system, parameters['ex_prob'], rho, np.pi)

    # Evolution
    rho = evolution(spin_system, L, None, rho, parameters['ta'] - 0.5 * parameters['tc'], 1, 'final')

    # Evolution (detect echo)
    echo = evolution(
        spin_system,
        L,
        parameters['coil'],
        rho,
        parameters['tc'] / parameters['nsteps'],
        parameters['nsteps'],
        'observable',
    )

    return echo


def _grumble(
    parameters: dict, H: np.ndarray | sps.spmatrix, R: np.ndarray | sps.spmatrix, K: np.ndarray | sps.spmatrix
) -> None:
    """Consistency enforcement."""

    # Validate H, R, K
    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if H.shape != R.shape or R.shape != K.shape:
        raise ValueError('H, R and K matrices must have the same dimension.')

    if 'nsteps' not in parameters:
        raise ValueError("number of steps must be specified in parameters['nsteps'] variable.")
    nsteps = parameters['nsteps']
    if not np.isreal(nsteps) or not np.isscalar(nsteps) or nsteps < 1 or nsteps % 1 != 0:
        raise ValueError("parameters['nsteps'] must be a positive integer.")

    if 'ta' not in parameters:
        raise ValueError("time between first and third pulse must be specified in parameters['ta'] variable.")
    ta = parameters['ta']
    if not np.isreal(ta) or not np.isscalar(ta) or ta <= 0:
        raise ValueError("parameters['ta'] must be a positive number.")

    if 'tb' not in parameters:
        raise ValueError("time between first and second pulse must be specified in parameters['tb'] variable.")
    tb = parameters['tb']
    if not np.isreal(tb) or not np.isscalar(tb) or tb <= 0:
        raise ValueError("parameters['tb'] must be a positive number.")

    if 'tc' not in parameters:
        raise ValueError("time to sample around the echo must be specified in parameters['tc'] variable.")
    tc = parameters['tc']
    if not np.isreal(tc) or not np.isscalar(tc) or tc <= 0:
        raise ValueError("parameters['tc'] must be a positive number.")

    if 'rho0' not in parameters:
        raise ValueError("the initial state must be provided in parameters['rho0'].")
    if 'coil' not in parameters:
        raise ValueError("the detection state must be provided in parameters['coil'].")
    if 'ex_prob' not in parameters:
        raise ValueError("probe pulse operator must be provided in parameters['ex_prob'].")
    if 'ex_pump' not in parameters:
        raise ValueError("pump pulse operator must be provided in parameters['ex_pump'].")

    if 0.5 * parameters['tc'] > parameters['ta'] or parameters['tb'] > parameters['ta']:
        raise ValueError('incorrect timing settings.')
