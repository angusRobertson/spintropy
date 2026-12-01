"""
Phase-sensitive homonuclear ROESY pulse sequence, assuming ideal
spin-lock.

Syntax:

    fid = roesy(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']        a list with sweep widths
                               in F1 and F2 directions, Hz

    parameters['npoints']      a list with point count
                               in F1 and F2 directions

    parameters['spins']        nuclei on which the sequence
                               runs, e.g. ['1H']

    parameters['tmix']         mixing time, seconds

    parameters['rho0']         initial state

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid['cos'], fid['sin']  - components of the free induction
                              decay for hypercomplex processing

Translated from roesy.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=roesy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import state, operator, step, evolution, spinlock


def roesy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Phase-sensitive homonuclear ROESY pulse sequence."""

    # Consistency check
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Coherent evolution timestep
    timestep = 1.0 / np.asarray(parameters['sweep'])

    # Detection state
    coil = state(spin_system, 'L+', parameters['spins'][0], 'cheap')

    # Pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    Lx = (Lp + Lp.conj().T) / 2
    Ly = (Lp - Lp.conj().T) / 2j

    # First pulse
    rho = step(spin_system, Lx, parameters['rho0'], np.pi / 2)

    # F1 evolution
    rho_stack = evolution(spin_system, L, None, rho, timestep[0], parameters['npoints'][0] - 1, 'trajectory')

    # Analytical spin lock
    rho_stack_cos = spinlock(spin_system, Lx, Ly, rho_stack, 'Y')
    rho_stack_sin = spinlock(spin_system, Lx, Ly, rho_stack, 'X')

    # Mixing time
    rho_stack_cos = evolution(spin_system, 1j * R + 1j * K, None, rho_stack_cos, parameters['tmix'], 1, 'final')
    rho_stack_sin = evolution(spin_system, 1j * R + 1j * K, None, rho_stack_sin, parameters['tmix'], 1, 'final')

    # F2 evolution
    fid = {}
    fid['cos'] = evolution(spin_system, L, coil, rho_stack_cos, timestep[1], parameters['npoints'][1] - 1, 'observable')
    fid['sin'] = evolution(spin_system, L, coil, rho_stack_sin, timestep[1], parameters['npoints'][1] - 1, 'observable')

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available for sphten-liouv and zeeman-liouv formalisms.')
    for mat in [H, R, K]:
        if not isinstance(mat, (np.ndarray, sps.spmatrix)):
            raise ValueError('H, R and K arguments must be matrices.')
    if not (H.shape == R.shape == K.shape):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'sweep' not in parameters:
        raise ValueError('sweep width should be specified in parameters["sweep"] variable.')
    elif len(parameters['sweep']) != 2:
        raise ValueError('parameters["sweep"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not np.all(np.isfinite(parameters['sweep']))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('parameters["sweep"] must contain two positive real numbers.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 1:
        raise ValueError('parameters["spins"] cell array should have exactly one element.')
    elif not isinstance(parameters['spins'], list) or not isinstance(parameters['spins'][0], str):
        raise ValueError('parameters["spins"] must be a single-element cell array of character strings.')
    elif parameters['spins'][0] not in spin_system['comp']['isotopes']:
        raise ValueError('parameters["spins"] refers to an isotope that is not present in the system.')
    if 'npoints' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints"] variable.')
    elif len(parameters['npoints']) != 2:
        raise ValueError('parameters["npoints"] array should have exactly two elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError('parameters["npoints"] must contain two positive integers.')
    if 'tmix' not in parameters:
        raise ValueError('mixing time should be specified in parameters["tmix"] variable.')
    elif np.size(parameters['tmix']) != 1:
        raise ValueError('parameters["tmix"] array should have exactly one element.')
    elif (
        not np.issubdtype(np.asarray(parameters['tmix']).dtype, np.number)
        or not np.isrealobj(parameters['tmix'])
        or not np.all(np.isfinite(parameters['tmix']))
        or np.any(np.asarray(parameters['tmix']) < 0)
    ):
        raise ValueError('parameters["tmix"] must be a non-negative real scalar.')
    if 'rho0' not in parameters:
        raise ValueError('initial state should be specified in parameters["rho0"] variable.')
    elif not (sps.issparse(parameters['rho0']) or np.issubdtype(np.asarray(parameters['rho0']).dtype, np.number)):
        raise ValueError('parameters["rho0"] must be a numeric array.')
    elif np.shape(parameters['rho0'])[0] != np.shape(H)[0]:
        raise ValueError('parameters["rho0"] dimension must match the Liouville space dimension.')


# If you have always believed that everyone should play by the
# same rules and be judged by the same standards, that would
# have gotten you labeled a radical 60 years ago, a liberal 30
# years ago and a racist today.
#
# Thomas Sowell
