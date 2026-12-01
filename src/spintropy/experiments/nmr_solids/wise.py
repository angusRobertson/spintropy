"""
WISE (WIdeline SEparation) is a powder MAS heteronuclear correlation
experiment. In the common 1H-13C implementation, molecular dynamics
information is contained in 1H line shapes that are separated in the
second dimension by 13C chemical shifts. Further information in:

                https://doi.org/10.1021/ma00038a037

Syntax:

    fid = wise(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']        - working spins, e.g. ['1H', '13C']

    parameters['hi_pwr']       - amplitude of high power pulses
                                 on the high-gamma channel, Hz

    parameters['cp_pwr']       - amplitude of CP pulse on each
                                 channel during the CP contact
                                 time, Hz

    parameters['cp_dur']       - CP contact time duration, s

    parameters['rho0']         - initial state

    parameters['coil']         - detection state

    parameters['sweep']        - sweep width, Hz for F1, F2

    parameters['npoints']      - number of points in F1, F2

    H  - Hamiltonian matrix, received from context function

    R  - relaxation superoperator, received from context function

    K  - kinetics superoperator, received from context function

Outputs:

    fid['sin'], fid['cos']     - sine and cosine components
                                 of the States quadrature

Translated from wise.m

MATLAB implementation author(s):

    guinevere.mathies@uni-konstanz.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=wise.m

"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, step, evolution, decouple


@add_citation('SchmidtRohr1992', 'WISE wideline separation 2D NMR')
def wise(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> dict:
    """WISE MAS heteronuclear correlation experiment.

    Returns a dict with 'cos' and 'sin' keys for States quadrature.
    """

    # Consistency enforcement
    _grumble(spin_system, parameters, H, R, K)

    # Wipe the state of the low-gamma spin (pre-saturation)
    _, rho0 = decouple(spin_system, None, parameters['rho0'], [parameters['spins'][1]])

    # Build 1H and 13C control operators
    Hp = operator(spin_system, 'L+', parameters['spins'][0])
    Cp = operator(spin_system, 'L+', parameters['spins'][1])
    Hp = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Hp)
    Cp = sps.kron(sps.eye(parameters['spc_dim'], format='csc'), Cp)
    Hx = (Hp + Hp.conj().T) / 2
    Hy = (Hp - Hp.conj().T) / 2j
    Cx = (Cp + Cp.conj().T) / 2

    # Compose the Liouvillian
    L = H + 1j * R + 1j * K

    # High-power 90-degree pulses on 1H along X (cos) and Y (sin)
    L_hp_cos = L + 2 * np.pi * parameters['hi_pwr'] * Hx
    L_hp_sin = L + 2 * np.pi * parameters['hi_pwr'] * Hy
    rho_cos = step(spin_system, L_hp_cos, rho0, 1.0 / (4 * parameters['hi_pwr']))
    rho_sin = step(spin_system, L_hp_sin, rho0, 1.0 / (4 * parameters['hi_pwr']))

    # Get dwell times
    dw = [1.0 / s for s in parameters['sweep']]

    # Run the F1 evolution
    rho_stack_cos = evolution(spin_system, L, None, rho_cos, dw[0], parameters['npoints'][0] - 1, 'trajectory')
    rho_stack_sin = evolution(spin_system, L, None, rho_sin, dw[0], parameters['npoints'][0] - 1, 'trajectory')

    # CP contact time evolution generator (-Y on 1H, +X on 13C)
    L_cp = L - 2 * np.pi * parameters['cp_pwr'][0] * Hy + 2 * np.pi * parameters['cp_pwr'][1] * Cx

    # Run CP contact time evolution
    rho_stack_cos = evolution(spin_system, L_cp, None, rho_stack_cos, parameters['cp_dur'], 1, 'final')
    rho_stack_sin = evolution(spin_system, L_cp, None, rho_stack_sin, parameters['cp_dur'], 1, 'final')

    # Wipe and decouple protons for acquisition
    L_dec, rho_stack_cos = decouple(spin_system, L, rho_stack_cos, [parameters['spins'][0]])
    _, rho_stack_sin = decouple(spin_system, None, rho_stack_sin, [parameters['spins'][0]])

    # Run the F2 evolution
    fid = {}
    fid['cos'] = evolution(
        spin_system, L_dec, parameters['coil'], rho_stack_cos, dw[1], parameters['npoints'][1] - 1, 'observable'
    )
    fid['sin'] = evolution(
        spin_system, L_dec, parameters['coil'], rho_stack_sin, dw[1], parameters['npoints'][1] - 1, 'observable'
    )

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: sps.spmatrix | np.ndarray,
    R: sps.spmatrix | np.ndarray,
    K: sps.spmatrix | np.ndarray,
) -> None:
    """Input validation for wise."""
    if spin_system['bas']['formalism'] not in ('sphten-liouv',):
        raise ValueError('this function is only available for sphten-liouv formalism.')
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
    if 'hi_pwr' not in parameters:
        raise ValueError("high RF amplitude must be specified in parameters['hi_pwr'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['hi_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['hi_pwr'])
        or not (np.size(parameters['hi_pwr']) == 1)
        or np.asarray(parameters['hi_pwr']) <= 0
    ):
        raise ValueError("parameters['hi_pwr'] must be a positive real scalar.")
    if 'cp_pwr' not in parameters:
        raise ValueError("RF amplitude during CP must be specified in parameters['cp_pwr'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['cp_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['cp_pwr'])
        or not (np.ndim(parameters['cp_pwr']) <= 1)
        or np.size(parameters['cp_pwr']) != 2
        or np.any(np.asarray(parameters['cp_pwr']) <= 0)
    ):
        raise ValueError("parameters['cp_pwr'] must be a row vector with two positive elements.")
    if 'cp_dur' not in parameters:
        raise ValueError("CP contact duration must be specified in parameters['cp_dur'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['cp_dur']).dtype, np.number)
        or not np.isrealobj(parameters['cp_dur'])
        or not (np.size(parameters['cp_dur']) == 1)
        or np.asarray(parameters['cp_dur']) <= 0
    ):
        raise ValueError("parameters['cp_dur'] must be a positive real scalar.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'sweep' not in parameters:
        raise ValueError("sweep width should be specified in parameters['sweep'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['sweep']).dtype, np.number)
        or not np.isrealobj(parameters['sweep'])
        or not (np.ndim(parameters['sweep']) <= 1)
        or np.size(parameters['sweep']) != 2
        or np.any(np.asarray(parameters['sweep']) <= 0)
    ):
        raise ValueError("parameters['sweep'] must be a row vector with two positive elements.")
    if 'spins' not in parameters:
        raise ValueError("working spins should be specified in parameters['spins'] variable.")
    if not isinstance(parameters['spins'], list) or len(parameters['spins']) != 2:
        raise ValueError("parameters['spins'] list should have exactly two elements.")
    if np.any(np.logical_not([isinstance(x, str) for x in parameters['spins']])):
        raise ValueError("elements of parameters['spins'] list must be strings.")
    if np.any(np.logical_not([x in spin_system['comp']['isotopes'] for x in parameters['spins']])):
        raise ValueError("parameters['spins'] contains isotopes that are not present in the system.")
    if 'npoints' not in parameters:
        raise ValueError("number of points should be specified in parameters['npoints'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or not (np.ndim(parameters['npoints']) <= 1)
        or np.size(parameters['npoints']) != 2
        or np.any(np.asarray(parameters['npoints']) < 1)
        or np.any(np.mod(parameters['npoints'], 1) != 0)
    ):
        raise ValueError("parameters['npoints'] must be a row vector with two positive integers.")


# [...] but all that pales next to the fundamental source of
# opposition: our resentment of being pushed around by people
# who tell us it's for our own good.
#
# Peter Wood
