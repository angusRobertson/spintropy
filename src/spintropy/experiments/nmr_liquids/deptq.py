"""
DEPTQ pulse sequence from:

    https://doi.org/10.1006/jmre.1998.1595

Syntax:

    fid = deptq(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']        sweep width in Hz

    parameters['npoints']      number of points

    parameters['spins']        {F1, F2} nuclei, e.g. ['13C', '1H']

    parameters['J']            working J-coupling in Hz

    parameters['beta']         the angle used in the selection
                               pulse, radians

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - free induction decay

Note: this implementation is the DEPTQ135-style fixed first
      proton pulse variant. The beta parameter controls the
      last proton editing pulse.

Note: use dilute to generate carbon isotopomers.

Note: the sequence differs from dept in that quaternary carbons
      do appear.

Translated from deptq.m

MATLAB implementation author(s):

    a.porter@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=deptq.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, equilibrium, decouple


@add_citation('Burger1998', 'DEPTQ pulse sequence')
def deptq(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """DEPTQ pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Get timing parameters
    tau_j = abs(1 / (2 * parameters['J']))
    timestep = 1 / parameters['sweep']

    # Isotropic thermal equilibrium
    rho = equilibrium(spin_system)

    # Detection state
    coil = state(spin_system, 'L+', parameters['spins'][0], 'cheap')

    # Pulse operators
    Cx = operator(spin_system, 'Lx', parameters['spins'][0])
    Cy = operator(spin_system, 'Ly', parameters['spins'][0])
    Hx = operator(spin_system, 'Lx', parameters['spins'][1])
    Hy = operator(spin_system, 'Ly', parameters['spins'][1])

    # Carbon pulse
    rho = step(spin_system, Cy, rho, -np.pi / 2)

    # J-coupling evolution
    rho = step(spin_system, L, rho, tau_j)

    # Proton and carbon pulses
    rho = step(spin_system, Hx, rho, +np.pi / 2)
    rho_a = step(spin_system, Cx, rho, +np.pi)
    rho_b = step(spin_system, Cx, rho, -np.pi)
    rho_c = step(spin_system, Cy, rho, +np.pi)
    rho_d = step(spin_system, Cy, rho, -np.pi)

    # J-coupling evolution
    rho_a = step(spin_system, L, rho_a, tau_j)
    rho_b = step(spin_system, L, rho_b, tau_j)
    rho_c = step(spin_system, L, rho_c, tau_j)
    rho_d = step(spin_system, L, rho_d, tau_j)

    # Proton and carbon pulses
    rho_a = +step(spin_system, Hx, rho_a, +np.pi) - step(spin_system, Hy, rho_c, +np.pi)
    rho_b = +step(spin_system, Hx, rho_b, -np.pi) - step(spin_system, Hy, rho_d, -np.pi)
    rho_a = step(spin_system, Cx, rho_a, +np.pi / 2)
    rho_b = step(spin_system, Cx, rho_b, +np.pi / 2)

    # J-coupling evolution
    rho_a = step(spin_system, L, rho_a, tau_j)
    rho_b = step(spin_system, L, rho_b, tau_j)

    # Proton and carbon pulses
    rho = step(spin_system, Cx, rho_a, +np.pi) + step(spin_system, Cx, rho_b, -np.pi)
    rho = step(spin_system, Hy, rho, parameters['beta'])

    # J-coupling evolution
    rho = step(spin_system, L, rho, tau_j)

    # Detection pulse
    rho = step(spin_system, Cx, rho, -np.pi / 2)

    # Proton decoupling
    L, rho = decouple(spin_system, L, rho, parameters['spins'][1:2])

    # Phase cycled detection
    fid = evolution(spin_system, L, coil, rho, timestep, parameters['npoints'] - 1, 'observable')

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available for sphten-liouv formalism.')
    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if not (H.shape == R.shape == K.shape):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'sweep' not in parameters:
        raise ValueError('deptq: sweep width should be specified in parameters["sweep"] variable.')
    elif np.size(parameters['sweep']) != 1:
        raise ValueError('deptq: parameters["sweep"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not np.all(np.isfinite(parameters['sweep']))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('deptq: parameters["sweep"] must be a positive real scalar.')
    if 'spins' not in parameters:
        raise ValueError('deptq: working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 2:
        raise ValueError('deptq: parameters["spins"] cell array should have exactly two elements.')
    elif (
        not isinstance(parameters['spins'], list)
        or not isinstance(parameters['spins'][0], str)
        or not isinstance(parameters['spins'][1], str)
    ):
        raise ValueError('deptq: parameters["spins"] must be a two-element cell array of character strings.')
    elif parameters['spins'][0] == parameters['spins'][1]:
        raise ValueError('deptq: parameters["spins"] must specify two different isotopes.')
    elif any(iso not in spin_system['comp']['isotopes'] for iso in parameters['spins']):
        raise ValueError('deptq: parameters["spins"] contains isotopes that are not present in the system.')
    if 'npoints' not in parameters:
        raise ValueError('deptq: number of points should be specified in parameters["npoints"] variable.')
    elif np.size(parameters['npoints']) != 1:
        raise ValueError('deptq: parameters["npoints"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError('deptq: parameters["npoints"] must be a positive integer.')
    if 'J' not in parameters:
        raise ValueError('deptq: scalar coupling should be specified in parameters["J"] variable.')
    elif np.size(parameters['J']) != 1:
        raise ValueError('deptq: parameters["J"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['J']).dtype, np.number)
        or not np.isrealobj(parameters['J'])
        or not np.all(np.isfinite(parameters['J']))
        or np.any(np.asarray(parameters['J']) == 0)
    ):
        raise ValueError('deptq: parameters["J"] must be a non-zero real scalar.')
    if 'beta' not in parameters:
        raise ValueError('deptq: beta angle should be specified in parameters["beta"] variable.')
    elif np.size(parameters['beta']) != 1:
        raise ValueError('deptq: parameters["beta"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['beta']).dtype, np.number)
        or not np.isrealobj(parameters['beta'])
        or not np.all(np.isfinite(parameters['beta']))
    ):
        raise ValueError('deptq: parameters["beta"] must be a finite real scalar.')
