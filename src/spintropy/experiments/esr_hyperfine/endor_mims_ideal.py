"""
Mims ENDOR sequence with ideal electron pulses.

Syntax:

    endor_spec = endor_mims_ideal(spin_system, parameters, H, R, K)

Parameters:

    parameters['spins']        - working spins, normally ['E']; specify
                                 multiplicity if electron spin is not 1/2,
                                 for example ['7E'] for gadolinium

    parameters['electrons']    - a list of integers specifying which spins
                                 in spin_system isotopes are electrons
                                 (0-based indices)

    parameters['nuclei']       - a list of integers specifying which spins
                                 in spin_system isotopes are nuclei
                                 (0-based indices)

    parameters['tau']          - the delay between the first two 90-degree
                                 pulses of the Mims ENDOR sequence, seconds;
                                 200e-9 is typical

    parameters['n_dur']        - duration of the nuclear pulse, seconds;
                                 50e-6 is typical

    parameters['n_frq']        - array of nuclear pulse frequencies, Hz

    parameters['n_rnk']        - Fokker-Planck cut-off rank for the nuclear
                                 pulse

    parameters['rf_b1_field']  - RF B1 field amplitude, Tesla

    parameters['nsteps']       - number of time steps to make in the
                                 detection period

    H  - Hamiltonian matrix, received from context function
    R  - relaxation superoperator, received from context function
    K  - kinetics superoperator, received from context function

Outputs:

    endor_spec - Mims ENDOR spectrum, a vector of the same size as
                 parameters['n_frq']

Translated from endor_mims_ideal.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=endor_mims_ideal.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, parfor, shaped_pulse_af, sim2liouv, state, step
from spintropy.kernel.backend import is_gpu, to_cpu, to_gpu


def _endor_mims_ideal_algorithm(radiofrequency, spin_system, parameters, L, Nx, Ny):
    """One radiofrequency: its column of the state stack and its frequency."""

    # Unpack this radiofrequency's copy of the state and its frequency
    col, rf_frq = radiofrequency

    # Make the copy a column vector, where the stack lives
    if sps.issparse(col):
        col = col.toarray().ravel()
    col_2d = col.ravel().reshape(-1, 1) if is_gpu(col) else np.asarray(col).ravel().reshape(-1, 1)

    # Blast the nuclei
    rho_on, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Nx,
        Ny,
        col_2d,
        rf_frq,
        1,
        parameters['n_dur'],
        0,
        parameters['n_rnk'],
        'expm',
    )

    # Repeat with the radiofrequency amplitude off to get the background
    rho_off, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Nx,
        Ny,
        col_2d,
        rf_frq,
        0,
        parameters['n_dur'],
        0,
        parameters['n_rnk'],
        'expm',
    )

    # Subtract the background
    diff = rho_on - rho_off
    if sps.issparse(diff):
        diff = diff.toarray()
    return np.asarray(diff).ravel()


def endor_mims_ideal(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Mims ENDOR sequence with ideal electron pulses."""

    # Move into adjoint representation if needed
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Ideal pulse operators on all electrons
    Ex = operator(spin_system, 'Lx', parameters['electrons'])
    Ey = operator(spin_system, 'Ly', parameters['electrons'])

    # Ideal initial and detection states
    rho0 = state(spin_system, 'Lz', parameters['electrons'])
    coil = state(spin_system, 'L+', parameters['electrons'])

    # Nutation frequencies at the specified RF B1 field
    gammas = spin_system['inter']['gammas']
    nut_freqs = -np.array(gammas) * parameters['rf_b1_field']

    # Nuclear pulse operators
    dim = L.shape[0]
    Nx = sps.csc_matrix((dim, dim), dtype=complex)
    Ny = sps.csc_matrix((dim, dim), dtype=complex)
    for n in np.atleast_1d(parameters['nuclei']).astype(int).tolist():
        # Gamma-weighted because isotopes may differ
        Nx = Nx + nut_freqs[n] * operator(spin_system, 'Lx', n)
        Ny = Ny + nut_freqs[n] * operator(spin_system, 'Ly', n)

    # Ideal pi/2 pulse on the electrons
    rho = step(spin_system, Ex, rho0, np.pi / 2)

    # Run stimulated echo delay
    rho = step(spin_system, L, rho, parameters['tau'])

    # Ideal pi/2 pulse on the electrons
    rho = step(spin_system, Ex, rho, np.pi / 2)

    # Replicate state across radiofrequencies
    n_frq = np.asarray(parameters['n_frq']).ravel()
    rho = np.column_stack([rho] * len(n_frq)) if rho.ndim == 1 else np.hstack([rho] * len(n_frq))

    # Loop over the radiofrequency array, each with its column of the stack and its frequency
    # KEEP: 5324a2c8a12294253f98eb
    blasted_columns = parfor(
        _endor_mims_ideal_algorithm,
        list(zip([rho[:, n] for n in range(len(n_frq))], n_frq, strict=True)),
        (spin_system, parameters, L, Nx, Ny),
    )

    # Collect the blasted columns back into the state stack, on the device when the stack is there
    # DIV: 7c522886a7bbd45fb6bd4f
    for n in range(len(n_frq)):
        rho[:, n] = to_gpu(blasted_columns[n]) if is_gpu(rho) else blasted_columns[n]

    # Ideal pi/2 pulse on the electrons
    rho = step(spin_system, Ey, rho, -np.pi / 2)

    # Run stimulated echo delay
    rho = step(spin_system, L, rho, parameters['tau'])

    # The coil follows the state onto the device, and only the spectrum is gathered
    # DIV: 9fb540b00bd5ad822d36ed
    if is_gpu(rho):
        coil = to_gpu(coil)

    # Detect echo tips
    endor_spec = to_cpu(coil.conj().T @ rho)
    if sps.issparse(endor_spec):
        endor_spec = endor_spec.toarray()

    return np.asarray(endor_spec).ravel()


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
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
    if spin_system['bas']['formalism'] not in ('sphten-liouv', 'zeeman-liouv'):
        raise ValueError('this function is only available in Liouville space.')
    if 'spins' not in parameters:
        raise ValueError("working spins must be specified in parameters['spins'] field.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 1
        or not isinstance(parameters['spins'][0], str)
    ):
        raise ValueError("parameters['spins'] must be a one-element list of character strings.")
    if 'n_dur' not in parameters:
        raise ValueError("nuclear pulse duration must be specified in parameters['n_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['n_dur']).dtype, np.number)
        or not np.isrealobj(parameters['n_dur'])
        or not (np.size(parameters['n_dur']) == 1)
        or np.asarray(parameters['n_dur']) <= 0
    ):
        raise ValueError("parameters['n_dur'] must be a positive real scalar.")
    if 'n_frq' not in parameters:
        raise ValueError("nuclear pulse frequencies must be specified in parameters['n_frq'] field.")
    if not np.issubdtype(np.asarray(parameters['n_frq']).dtype, np.number) or not np.isrealobj(parameters['n_frq']):
        raise ValueError("parameters['n_frq'] must be an array of real numbers.")
    if 'rf_b1_field' not in parameters:
        raise ValueError("RF B1 field must be specified in parameters['rf_b1_field'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['rf_b1_field']).dtype, np.number)
        or not np.isrealobj(parameters['rf_b1_field'])
        or not (np.size(parameters['rf_b1_field']) == 1)
    ):
        raise ValueError("parameters['rf_b1_field'] must be a real scalar.")
    if 'n_rnk' not in parameters:
        raise ValueError("nuclear pulse grid rank must be specified in parameters['n_rnk'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['n_rnk']).dtype, np.number)
        or not np.isrealobj(parameters['n_rnk'])
        or not (np.size(parameters['n_rnk']) == 1)
        or np.mod(parameters['n_rnk'], 1) != 0
        or np.asarray(parameters['n_rnk']) < 1
    ):
        raise ValueError("parameters['n_rnk'] must be a positive real integer.")
    if 'tau' not in parameters:
        raise ValueError("echo delay must be specified in parameters['tau'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['tau']).dtype, np.number)
        or not np.isrealobj(parameters['tau'])
        or not (np.size(parameters['tau']) == 1)
        or np.asarray(parameters['tau']) <= 0
    ):
        raise ValueError("parameters['tau'] must be a positive real scalar.")
    if 'electrons' not in parameters:
        raise ValueError("electrons must be enumerated in parameters['electrons'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['electrons']).dtype, np.number)
        or not np.isrealobj(parameters['electrons'])
        or not (np.ndim(parameters['electrons']) <= 1)
        or np.size(parameters['electrons']) < 1
        or np.any(np.mod(parameters['electrons'], 1) != 0)
    ):
        raise ValueError("parameters['electrons'] must be a row vector of positive integers.")
    if 'nuclei' not in parameters:
        raise ValueError("nuclei must be enumerated in parameters['nuclei'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['nuclei']).dtype, np.number)
        or not np.isrealobj(parameters['nuclei'])
        or not (np.ndim(parameters['nuclei']) <= 1)
        or np.size(parameters['nuclei']) < 1
        or np.any(np.mod(parameters['nuclei'], 1) != 0)
    ):
        raise ValueError("parameters['nuclei'] must be a row vector of positive integers.")
