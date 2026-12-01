"""
Phase-sensitive homonuclear NOESY pulse sequence.

Syntax:

    fid = noesy(spin_system, parameters, H, R, K)

Parameters:

    parameters['sweep']        sweep widths, Hz

    parameters['npoints']      number of points for both dimensions

    parameters['spins']        nuclei on which the sequence runs,
                               specified as ['1H'], ['13C'], etc.

    parameters['tmix']         mixing time, seconds

    parameters['decouple']     spins to be decoupled, specified either
                               by name, e.g. ['13C', '1H'], or by a list
                               of numbers, e.g. [1, 2]

    parameters['rho0']         initial state; skip this and specify
                               parameters['needs'] = ['rho_eq'] to start
                               from exact thermal equilibrium

    parameters['oldschool']    set to True to disable homospoil gradient
                               before the mixing time

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid  - dict with 'cos' and 'sin' fields containing the two
           components of the FID for F1 hypercomplex processing

Note: this function is used for extreme simulations (proteins
      and nucleic acids) - its layout is optimised for minimum
      memory footprint rather than CPU time.

Translated from noesy.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de
    hannah.hogben@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=noesy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import state, operator, step, evolution, decouple, homospoil


def noesy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> dict:
    """Phase-sensitive homonuclear NOESY pulse sequence."""

    # Consistency check
    _grumble(spin_system, parameters, H, R, K)

    # Work on a copy so that the caller's parameters are never written to
    parameters = dict(parameters)

    # Default version includes homospoil
    if 'oldschool' not in parameters:
        parameters['oldschool'] = False

    # Coherent evolution timestep
    timestep = 1.0 / np.asarray(parameters['sweep'])

    # Detection state
    coil = state(spin_system, 'L+', parameters['spins'][0], 'cheap')

    # Pulse operators
    Lx = operator(spin_system, 'Lx', parameters['spins'][0])
    Ly = operator(spin_system, 'Ly', parameters['spins'][0])

    # Decoupling
    if 'decouple' in parameters:
        H, parameters['rho0'] = decouple(spin_system, H, parameters['rho0'], parameters['decouple'])

    # First pulse
    rho = step(spin_system, Lx, parameters['rho0'], np.pi / 2)

    # Phase cycle specification
    Op2 = [Lx, Ly, Lx, Ly]
    An2 = [+np.pi / 2, +np.pi / 2, -np.pi / 2, -np.pi / 2]
    Op3 = [Ly, Ly, Ly, Ly]
    An3 = [+np.pi / 2, +np.pi / 2, +np.pi / 2, +np.pi / 2]

    # FID phase cycle
    fids = [None] * 4

    # Phase cycle loop
    for n in range(4):
        # F1 evolution
        rho_stack = evolution(
            spin_system, H + 1j * R + 1j * K, None, rho, timestep[0], parameters['npoints'][0] - 1, 'trajectory'
        )

        # Second pulse
        rho_stack = step(spin_system, Op2[n], rho_stack, An2[n])

        # Gradient purification
        if parameters['oldschool']:
            # Mixing time under full evolution generator,
            # thus including ZQ artefacts and other mess
            rho_stack = evolution(spin_system, H + 1j * R + 1j * K, None, rho_stack, parameters['tmix'], 1, 'final')

        else:
            # Destroy everything except longitudinal magnetisation
            rho_stack = homospoil(spin_system, rho_stack, 'destroy')

            # Mixing time under relaxation and kinetics
            rho_stack = evolution(spin_system, 1j * R + 1j * K, None, rho_stack, parameters['tmix'], 1, 'final')

        # Third pulse
        rho_stack = step(spin_system, Op3[n], rho_stack, An3[n])

        # F2 evolution and detection
        fids[n] = evolution(
            spin_system,
            H + 1j * R + 1j * K,
            coil,
            rho_stack,
            timestep[1],
            parameters['npoints'][1] - 1,
            'observable',
        )

    # Axial peak elimination
    fid = {}
    fid['cos'] = fids[0] - fids[2]
    fid['sin'] = fids[1] - fids[3]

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
    if (
        not (isinstance(H, np.ndarray) or sps.issparse(H))
        or not (isinstance(R, np.ndarray) or sps.issparse(R))
        or not (isinstance(K, np.ndarray) or sps.issparse(K))
        or not (np.ndim(H) <= 2)
        or not (np.ndim(R) <= 2)
        or not (np.ndim(K) <= 2)
    ):
        raise ValueError('H, R and K arguments must be matrices.')
    if not np.all(np.shape(H) == np.shape(R)) or not np.all(np.shape(R) == np.shape(K)):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    elif np.size(parameters['sweep']) != 2:
        raise ValueError("parameters['sweep'] array should have exactly two elements.")
    elif (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or np.any(np.logical_not(np.isfinite(parameters['sweep'])))
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError("parameters['sweep'] must contain two positive real numbers.")
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    elif len(parameters['spins']) != 1:
        raise ValueError("parameters['spins'] list should have exactly one element.")
    elif not isinstance(parameters['spins'], list) or not isinstance(parameters['spins'][0], str):
        raise ValueError("parameters['spins'] must be a single-element list of character strings.")
    elif parameters['spins'][0] not in spin_system['comp']['isotopes']:
        raise ValueError("parameters['spins'] refers to an isotope that is not present in the system.")
    if (
        'decouple' in parameters
        and not isinstance(parameters['decouple'], list)
        and not np.issubdtype(np.asarray(parameters['decouple']).dtype, np.number)
    ):
        raise ValueError("parameters['decouple'] must be a list or a numeric array.")
    elif (
        'decouple' in parameters
        and isinstance(parameters['decouple'], list)
        and np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['decouple']]))
    ):
        raise ValueError("parameters['decouple'] contains isotopes that are not present in the system.")
    elif (
        'decouple' in parameters
        and not (len(parameters['decouple']) == 0)
        and spin_system['bas']['formalism'] not in ('sphten-liouv',)
    ):
        raise ValueError('analytical decoupling is only available for sphten-liouv formalism.')
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    elif np.size(parameters['npoints']) != 2:
        raise ValueError("parameters['npoints'] array should have exactly two elements.")
    elif (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError("parameters['npoints'] must contain two positive integers.")
    if 'tmix' not in parameters:
        raise ValueError("mixing time should be specified in parameters['tmix'] variable.")
    elif np.size(parameters['tmix']) != 1:
        raise ValueError("parameters['tmix'] array should have exactly one element.")
    elif (
        not np.issubdtype(np.asarray(parameters['tmix']).dtype, np.number)
        or not np.isrealobj(parameters['tmix'])
        or not np.isfinite(parameters['tmix'])
        or np.asarray(parameters['tmix']) < 0
    ):
        raise ValueError("parameters['tmix'] must be a non-negative real scalar.")
    if 'rho0' not in parameters:
        raise ValueError("initial state should be specified in parameters['rho0'] variable.")
    elif not (isinstance(parameters['rho0'], np.ndarray) or sps.issparse(parameters['rho0'])):
        raise ValueError("parameters['rho0'] must be a numeric array.")
    elif np.shape(parameters['rho0'])[0] != np.shape(H)[0]:
        raise ValueError("parameters['rho0'] dimension must match the Liouville space dimension.")
    if 'oldschool' in parameters and (
        not isinstance(parameters['oldschool'], (bool, np.bool_)) or not (np.size(parameters['oldschool']) == 1)
    ):
        raise ValueError("parameters['oldschool'] must be a logical scalar.")


# According to a trade legend, Anil Kumar had to run the very first
# NOESY experiment on a Saturday -- his supervisors viewed it as a
# waste of valuable spectrometer time.
