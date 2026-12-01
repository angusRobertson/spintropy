"""
Triple-channel PANSY pulse sequence from Figure 1 in the
paper by Kupce, Freeman, and John:

           https://dx.doi.org/10.1021/ja0634876

Syntax:

    fid = pansy_triple(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']      three nuclei on which the sequence
                             runs, e.g. ['1H', '13C', '15N']

    parameters['sweep']      a list with three sweep widths
                             in Hz

    parameters['npoints']    a list of three integers specifying
                             point count in each dimension

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid['aa']  - COSY FID on F1 nuclei

    fid['ab']  - COSY FID on F1,F2 nuclei

    fid['ac']  - COSY FID on F1,F3 nuclei

Note: decoupling with respect to any of the working nuclei is
      impossible in this pulse sequence.

Translated from pansy_triple.m

MATLAB implementation author(s):

    Andrew Porter
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=pansy_triple.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, coherence


@add_citation('Kupce2006', 'PANSY parallel multi-nuclear 2D acquisition')
def pansy_triple(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Triple-channel PANSY pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Timestep
    timesteps = 1.0 / np.asarray(parameters['sweep'])

    # Initial state
    rho = state(spin_system, 'Lz', parameters['spins'][0], 'cheap')

    # Detection state
    coil_h = state(spin_system, 'L+', parameters['spins'][0], 'cheap')
    coil_x1 = state(spin_system, 'L+', parameters['spins'][1], 'cheap')
    coil_x2 = state(spin_system, 'L+', parameters['spins'][2], 'cheap')

    # Get pulse operators
    Hp = operator(spin_system, 'L+', parameters['spins'][0])
    x1p = operator(spin_system, 'L+', parameters['spins'][1])
    x2p = operator(spin_system, 'L+', parameters['spins'][2])
    Hx = (Hp + Hp.conj().T) / 2
    Hy = (Hp - Hp.conj().T) / 2j
    x1y = (x1p - x1p.conj().T) / 2j
    x2y = (x2p - x2p.conj().T) / 2j

    # Apply the first pulse
    rho_p = step(spin_system, Hx, rho, +np.pi / 2)
    rho_m = step(spin_system, Hx, rho, -np.pi / 2)

    # Select "+1" coherence
    rho_p = coherence(spin_system, rho_p, [[parameters['spins'][0], +1]])
    rho_m = coherence(spin_system, rho_m, [[parameters['spins'][0], +1]])

    # Run F1 evolution
    rho_stack_p = evolution(spin_system, L, None, rho_p, timesteps[0], parameters['npoints'][0] - 1, 'trajectory')
    rho_stack_m = evolution(spin_system, L, None, rho_m, timesteps[0], parameters['npoints'][0] - 1, 'trajectory')

    # Apply the second pulse pair
    rho_stack_p = step(spin_system, Hy + x1y + x2y, rho_stack_p, np.pi / 2)
    rho_stack_m = step(spin_system, Hy + x1y + x2y, rho_stack_m, np.pi / 2)

    # Perform axial peak elimination
    rho_stack = rho_stack_p - rho_stack_m

    # Run F2 evolution
    fid = {}
    fid['aa'] = evolution(spin_system, L, coil_h, rho_stack, timesteps[0], parameters['npoints'][0] - 1, 'observable')
    fid['ab'] = evolution(spin_system, L, coil_x1, rho_stack, timesteps[1], parameters['npoints'][1] - 1, 'observable')
    fid['ac'] = evolution(spin_system, L, coil_x2, rho_stack, timesteps[2], parameters['npoints'][2] - 1, 'observable')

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
        raise ValueError('sweep width should be specified in parameters["sweep"] variable.')
    elif len(parameters['sweep']) != 3:
        raise ValueError('parameters["sweep"] array should have exactly three elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not np.all(np.isfinite(parameters['sweep']))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('parameters["sweep"] must contain three positive real numbers.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 3:
        raise ValueError('parameters["spins"] cell array should have exactly three elements.')
    elif (
        not isinstance(parameters['spins'], list)
        or not isinstance(parameters['spins'][0], str)
        or not isinstance(parameters['spins'][1], str)
        or not isinstance(parameters['spins'][2], str)
    ):
        raise ValueError('parameters["spins"] must be a three-element cell array of character strings.')
    elif any(iso not in spin_system['comp']['isotopes'] for iso in parameters['spins']):
        raise ValueError('parameters["spins"] contains isotopes that are not present in the system.')
    if 'npoints' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints"] variable.')
    elif len(parameters['npoints']) != 3:
        raise ValueError('parameters["npoints"] array should have exactly three elements.')
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError('parameters["npoints"] must contain three positive integers.')


# Eternal war. We only dream of peace;
# May nothing stir us from the reverie.
# The hoary night, the icy cobalt bliss
# Of sleepy crows swaying in a tree.
#
# Joseph Brodsky, translated by IK
