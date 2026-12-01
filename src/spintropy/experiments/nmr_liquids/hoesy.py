"""
Phase-sensitive heteronuclear NOESY pulse sequence from:

           https://doi.org/10.1021/ja00353a071
           https://doi.org/10.1039/C8CP00911B

Syntax:

    fid = hoesy(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']     two sweep widths, Hz

    parameters['npoints']   number of FID points for both
                            dimensions

    parameters['spins']     nuclei on which the sequence runs,
                            e.g. ['15N', '13C']

    parameters['decouple_f1'] nuclei to decouple in F1, e.g.
                              ['1H', '13C']

    parameters['tmix']      mixing time, seconds

    parameters['rho0']      initial state

    parameters['needs']     should be set to ['rho_eq'], this
                            sequence needs the thermal equili-
                            brium state

    H - Hamiltonian matrix, received from context function

    R - relaxation superoperator, received from context function

    K - kinetics superoperator, received from context function

Outputs:

    fid['cos'], fid['sin'] - two components of the FID for F1 hyper-
                             complex processing

Note: this is an ideal heteronuclear NOESY model. Gradient and
      diffusion attenuation, finite-pulse losses, and experimental
      normalisation are outside this pulse sequence function.

Translated from hoesy.m

MATLAB implementation author(s):

    z.elmachachi@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hoesy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, state, operator, step, evolution, decouple, homospoil


@add_citation('Rinaldi1983', 'Heteronuclear 2D NOE spectroscopy')
@add_citation('Martin2018', 'Heteronuclear cross relaxation rate measurement')
def hoesy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Phase-sensitive heteronuclear NOESY pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Coherent evolution timestep
    timestep = 1.0 / np.asarray(parameters['sweep'])

    # Detection state
    coil = state(spin_system, 'L+', parameters['spins'][1], 'cheap')

    # Pulse operators
    Hp = operator(spin_system, 'L+', parameters['spins'][0])
    Hx = (Hp + Hp.conj().T) / 2
    Hy = (Hp - Hp.conj().T) / 2j
    Cp = operator(spin_system, 'L+', parameters['spins'][1])
    Cy = (Cp - Cp.conj().T) / 2j

    # First pulse on F1
    rho = step(spin_system, Hx, parameters['rho0'], np.pi / 2)

    # First half of F1 evolution
    rho_stack = evolution(spin_system, L, None, rho, timestep[0] / 2, parameters['npoints'][0] - 1, 'trajectory')

    # F1 dimension decoupling
    for n in range(len(parameters['decouple_f1'])):
        Lp = operator(spin_system, 'L+', parameters['decouple_f1'][n])
        rho_stack = step(spin_system, (Lp + Lp.conj().T) / 2, rho_stack, np.pi)

    # Second half of F1 evolution
    rho_stack = evolution(spin_system, L, None, rho_stack, timestep[0] / 2, parameters['npoints'][0] - 1, 'refocus')

    # Second pulse on F1
    rho_stack_cos_p = step(spin_system, Hx, rho_stack, +np.pi / 2)
    rho_stack_sin_p = step(spin_system, Hy, rho_stack, +np.pi / 2)
    rho_stack_cos_m = step(spin_system, Hx, rho_stack, -np.pi / 2)
    rho_stack_sin_m = step(spin_system, Hy, rho_stack, -np.pi / 2)

    # Homospoil
    rho_stack_cos_p = homospoil(spin_system, rho_stack_cos_p, 'destroy')
    rho_stack_sin_p = homospoil(spin_system, rho_stack_sin_p, 'destroy')
    rho_stack_cos_m = homospoil(spin_system, rho_stack_cos_m, 'destroy')
    rho_stack_sin_m = homospoil(spin_system, rho_stack_sin_m, 'destroy')

    # Mixing time
    rho_stack_cos_p = evolution(spin_system, 1j * R + 1j * K, None, rho_stack_cos_p, parameters['tmix'], 1, 'final')
    rho_stack_sin_p = evolution(spin_system, 1j * R + 1j * K, None, rho_stack_sin_p, parameters['tmix'], 1, 'final')
    rho_stack_cos_m = evolution(spin_system, 1j * R + 1j * K, None, rho_stack_cos_m, parameters['tmix'], 1, 'final')
    rho_stack_sin_m = evolution(spin_system, 1j * R + 1j * K, None, rho_stack_sin_m, parameters['tmix'], 1, 'final')

    # Homospoil
    rho_stack_cos_p = homospoil(spin_system, rho_stack_cos_p, 'destroy')
    rho_stack_sin_p = homospoil(spin_system, rho_stack_sin_p, 'destroy')
    rho_stack_cos_m = homospoil(spin_system, rho_stack_cos_m, 'destroy')
    rho_stack_sin_m = homospoil(spin_system, rho_stack_sin_m, 'destroy')

    # Pulse on F2
    rho_stack_cos_p = step(spin_system, Cy, rho_stack_cos_p, np.pi / 2)
    rho_stack_sin_p = step(spin_system, Cy, rho_stack_sin_p, np.pi / 2)
    rho_stack_cos_m = step(spin_system, Cy, rho_stack_cos_m, np.pi / 2)
    rho_stack_sin_m = step(spin_system, Cy, rho_stack_sin_m, np.pi / 2)

    # Axial peak elimination in F2
    rho_stack_cos = rho_stack_cos_p - rho_stack_cos_m
    rho_stack_sin = rho_stack_sin_p - rho_stack_sin_m

    # Decouple protons
    L, rho_stack_cos = decouple(spin_system, L, rho_stack_cos, parameters['spins'][0:1])
    L, rho_stack_sin = decouple(spin_system, L, rho_stack_sin, parameters['spins'][0:1])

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
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available for sphten-liouv formalism.')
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
        or np.any(~np.isfinite(parameters['sweep']))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError('parameters["sweep"] must contain two positive real numbers.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 2:
        raise ValueError('parameters["spins"] cell array should have exactly two elements.')
    elif (
        not isinstance(parameters['spins'], (list, tuple))
        or not isinstance(parameters['spins'][0], str)
        or not isinstance(parameters['spins'][1], str)
    ):
        raise ValueError('parameters["spins"] must be a two-element cell array of character strings.')
    elif parameters['spins'][0] == parameters['spins'][1]:
        raise ValueError('parameters["spins"] must specify two different isotopes.')
    elif any(spin not in spin_system['comp']['isotopes'] for spin in parameters['spins']):
        raise ValueError('parameters["spins"] contains isotopes that are not present in the system.')
    if 'decouple_f1' not in parameters:
        raise ValueError('decoupling channel list should be specified in parameters["decouple_f1"] variable.')
    elif not isinstance(parameters['decouple_f1'], (list, tuple)):
        raise ValueError('parameters["decouple_f1"] must be a cell array.')
    elif any(spin not in spin_system['comp']['isotopes'] for spin in parameters['decouple_f1']):
        raise ValueError('parameters["decouple_f1"] contains isotopes that are not present in the system.')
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
        or np.asarray(parameters['tmix']) < 0
    ):
        raise ValueError('parameters["tmix"] must be a non-negative real scalar.')
    if 'rho0' not in parameters:
        raise ValueError('initial state should be specified in parameters["rho0"] variable.')
    elif not (isinstance(parameters['rho0'], np.ndarray) or sps.issparse(parameters['rho0'])):
        raise ValueError('parameters["rho0"] must be a numeric array.')
    elif np.shape(parameters['rho0'])[0] != np.shape(H)[0]:
        raise ValueError('parameters["rho0"] dimension must match the Liouville space dimension.')
