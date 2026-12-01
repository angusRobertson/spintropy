"""
Ultrafast DOSY pulse sequence. Syntax:

    fid = spendosy(spin_system, parameters, H, R, K, G, F)

Parameters:

    parameters['dims']           size of the sample in m

    parameters['npts']           number of spin packets

    parameters['spins']          nuclei on which the sequence runs

    parameters['deltat']         timestep for acquisition

    parameters['npoints']        number of acquired points for each
                                 gradient readout

    parameters['nloops']         number of loop, where each loop consists of
                                 a positive and a negative readout

    parameters['offset']         offset

    parameters['cond']           bondary conditions

    parameters['Ga']             acquisition gradient in T/m

    parameters['pulsenpoints']   number of points in the pulse shape

    parameters['smfactor']       smoothing factor for the pulse

    parameters['Te']             duration of the pulse

    parameters['Tau']            duration extra dephasing gradient

    parameters['BW']             bandwidth of the pulse

    parameters['Ge']             encoding gradient in T/m

    parameters['chirptype']      can be 'wurst' or 'smoothed'

    parameters['td']             diffusion delay, at least
                                 parameters['Tau']+parameters['Te']

    H                            Fokker-Planck Hamiltonian

    R                            Fokker-Planck relaxation superoperator

    K                            Fokker-Planck kinetics superoperator

    G                            Fokker-Planck gradient superoperators

    F                            Fokker-Planck diffusion and flow superoperator

Outputs:

    fid - free induction decay

Note: the last five parameters are built automatically by the imaging
      context function.

Translated from spendosy.m

MATLAB implementation author(s):

    jeannicolas.dumez@cnrs.fr
    ilya.kuprov@weizmann.ac.il
    ludmilla.guduff@cnrs.fr

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spendosy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, coherence, report, propagator, clean_up, chirp_pulse, shaped_pulse_xy, parfor
from spintropy.kernel.backend import to_gpu, to_cpu, issparse_any, is_gpu


def _spendosy_algorithm(rho, coil, P, parameters):
    """One acquisition loop. Its item is the loop's own start, one slice of
    the state stack."""

    # Move this loop's start to the GPU when the propagator is there
    # DIV: 11a850c964f76fc923e383
    if is_gpu(P):
        rho = to_gpu(rho)

    # Preallocate the local fid
    local_fid = np.zeros(parameters['npoints'], dtype=complex)

    # Detect, then propagate by one acquisition step
    for n in range(parameters['npoints']):
        det = to_cpu(coil.conj().T @ rho)
        det = det.toarray() if hasattr(det, 'toarray') else np.asarray(det)
        local_fid[n] = det.flat[0]
        rho = P @ rho

    return local_fid


def spendosy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Ultrafast DOSY pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), (Lp + Lp.conj().T) / 2)
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)

    # Get the chirp pulse
    Cx, Cy, _, _, _, _, _ = chirp_pulse(
        parameters['pulsenpoints'], parameters['Te'], parameters['BW'], parameters['smfactor'], parameters['chirptype']
    )

    # Get the gradient amplitude list
    gradient_amplitudes = parameters['Ge'] * np.ones(parameters['pulsenpoints'])

    # Apply the first pulse
    rho = step(spin_system, Lx, parameters['rho0'], np.pi / 2)

    # Select "+1" coherence
    rho = coherence(spin_system, rho, [[parameters['spins'][0], +1]])

    # Apply chirp pulse with a positive gradient
    time_grid = parameters['Te'] * np.ones(parameters['pulsenpoints']) / parameters['pulsenpoints']
    rho, _, _ = shaped_pulse_xy(
        spin_system, L, [Lx, Ly, G[0]], [Cx, Cy, +gradient_amplitudes], time_grid, rho, 'expv-pwc'
    )

    # Select "-1" coherence
    rho = coherence(spin_system, rho, [[parameters['spins'][0], -1]])

    # Evolve under a positive gradient
    rho = step(spin_system, L + parameters['Ge'] * G[0], rho, parameters['Tau'])

    # Apply the second pulse
    rho = step(spin_system, Lx, rho, np.pi / 2)

    # Select "0" coherence
    rho = coherence(spin_system, rho, [[parameters['spins'][0], 0]])

    # Run the diffusion time evolution
    rho = step(spin_system, L, rho, parameters['td'] - parameters['Tau'] - parameters['Te'])

    # Apply the third pulse
    rho = step(spin_system, Lx, rho, np.pi / 2)

    # Select "-1" coherence
    rho = coherence(spin_system, rho, [[parameters['spins'][0], -1]])

    # Apply chirp pulse with a positive gradient
    rho, _, _ = shaped_pulse_xy(
        spin_system, L, [Lx, Ly, G[0]], [Cx, Cy, +gradient_amplitudes], time_grid, rho, 'expv-pwc'
    )

    # Select "+1" coherence
    rho = coherence(spin_system, rho, [[parameters['spins'][0], +1]])

    # Evolve under a positive gradient
    rho = step(spin_system, L + parameters['Ge'] * G[0], rho, parameters['Tau'])

    # Apply prephasing
    Taq = parameters['npoints'] * parameters['deltat']
    rho = step(spin_system, L - parameters['Ga'] * G[0], rho, Taq / 2)

    # Build whole-loop propagators
    P1L = propagator(spin_system, L + parameters['Ga'] * G[0], parameters['npoints'] * parameters['deltat'])
    P2L = propagator(spin_system, L - parameters['Ga'] * G[0], parameters['npoints'] * parameters['deltat'])
    PL = clean_up(spin_system, P2L @ P1L, spin_system['tols']['prop_chop'])

    # Build the intra-loop propagator
    P = propagator(spin_system, L + parameters['Ga'] * G[0], parameters['deltat'])

    # Move to the GPU if necessary
    if 'gpu' in spin_system['sys']['enable']:
        P = to_gpu(P)
        PL = to_gpu(PL)
        rho = to_gpu(rho.toarray() if issparse_any(rho) else rho)
        coil = to_gpu(np.asarray(parameters['coil']))
    else:
        if sps.issparse(rho):
            rho = rho.toarray()
        coil = parameters['coil']

    # Generate loop starts
    report(spin_system, 'computing loop starts...')
    rho_stack = []
    for m in range(parameters['nloops']):
        rho_stack.append(to_cpu(rho).copy())
        rho = PL @ rho

    # Preallocate the fid
    fid = np.zeros((parameters['npoints'], parameters['nloops']), dtype=complex)

    # Propagate the system
    report(spin_system, 'computing loop bodies...')

    # Each loop start is its own item, so a worker receives only its own slice
    # KEEP: 0c54757f6ea3479d09dc4b
    loop_fids = parfor(_spendosy_algorithm, rho_stack, (coil, P, parameters))

    # Collect the acquisition loops into the fid
    for m in range(parameters['nloops']):
        fid[:, m] = loop_fids[m]
    report(spin_system, 'propagation finished.')

    return fid


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement."""
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available for sphten-liouv formalism.')
    for mat in [H, R, K, F]:
        if not _is_numeric_matrix(mat):
            raise ValueError('H, R, K and F must be matrices.')
    if (
        not np.array_equal(np.shape(H), np.shape(R))
        or not np.array_equal(np.shape(R), np.shape(K))
        or not np.array_equal(np.shape(K), np.shape(F))
    ):
        raise ValueError('H, R, K and F matrices must have the same dimension.')
    if not isinstance(G, list):
        raise ValueError('the G must be a 1x3 cell array.')
    if 'rho0' not in parameters:
        raise ValueError('the initial state should be specified in parameters["rho0"] variable.')
    if 'coil' not in parameters:
        raise ValueError('the detection state should be specified in parameters["coil"] variable.')
    if 'dims' not in parameters:
        raise ValueError('sample dimension should be specified in parameters["dims"] variable.')
    elif np.size(parameters['dims']) != 1:
        raise ValueError('parameters["dims"] array should have exactly one element.')
    if 'npts' not in parameters:
        raise ValueError('number of spin packets should be specified in parameters["npts"] variable.')
    elif np.size(parameters['npts']) != 1:
        raise ValueError('parameters["npts"] array should have exactly one element.')
    if 'spins' not in parameters:
        raise ValueError('working spins should be specified in parameters["spins"] variable.')
    elif len(parameters['spins']) != 1:
        raise ValueError('parameters["spins"] cell array should have exactly one element.')
    if 'npoints' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints"] variable.')
    elif np.size(parameters['npoints']) != 1:
        raise ValueError('parameters["npoints"] array should have exactly one element.')
    if 'deltat' not in parameters:
        raise ValueError('timestep should be specified in parameters["deltat"] variable.')
    elif np.size(parameters['deltat']) != 1:
        raise ValueError('parameters["deltat"] array should have exactly one element.')
    if 'nloops' not in parameters:
        raise ValueError('number of loops should be specified in parameters["nloops"] variable.')
    elif np.size(parameters['nloops']) != 1:
        raise ValueError('parameters["nloops"] array should have exactly one element.')
    if 'Ga' not in parameters:
        raise ValueError('acquisition gradient should be specified in parameters["Ga"] variable.')
    elif np.size(parameters['Ga']) != 1:
        raise ValueError('parameters["Ga"] array should have exactly one element.')
    if 'pulsenpoints' not in parameters:
        raise ValueError(
            'number of points in the pulse shape should be specified in parameters["pulsenpoints"] variable.'
        )
    elif np.size(parameters['pulsenpoints']) != 1:
        raise ValueError('parameters["pulsenpoints"] array should have exactly one element.')
    if 'smfactor' not in parameters:
        raise ValueError('smoothing factor should be specified in parameters["smfactor"] variable.')
    elif np.size(parameters['smfactor']) != 1:
        raise ValueError('parameters["smfactor"] array should have exactly one element.')
    if 'Te' not in parameters:
        raise ValueError('pulse duration should be specified in parameters["Te"] variable.')
    elif (not _is_float_scalar(parameters['Te'])) or (parameters['Te'] <= 0):
        raise ValueError('parameters["Te"] must be a positive finite real floating-point scalar.')
    if 'Tau' not in parameters:
        raise ValueError('extra dephasing gradient duration should be specified in parameters["Tau"] variable.')
    elif (not _is_float_scalar(parameters['Tau'])) or (parameters['Tau'] < 0):
        raise ValueError('parameters["Tau"] must be a non-negative finite real floating-point scalar.')
    if 'BW' not in parameters:
        raise ValueError('pulse bandwidth should be specified in parameters["BW"] variable.')
    elif np.size(parameters['BW']) != 1:
        raise ValueError('parameters["BW"] array should have exactly one element.')
    if 'Ge' not in parameters:
        raise ValueError('encoding gradient should be specified in parameters["Ge"] variable.')
    elif np.size(parameters['Ge']) != 1:
        raise ValueError('parameters["Ge"] array should have exactly one element.')
    if 'chirptype' not in parameters:
        raise ValueError('chirptype, smoothed or wurst, should be specified in parameters["chirptype"] variable.')
    elif not isinstance(parameters['chirptype'], str):
        raise ValueError('parameters["chirptype"] must be a character string.')
    if 'td' not in parameters:
        raise ValueError('the diffusion delay should be specified in parameters["td"] variable.')
    elif not _is_float_scalar(parameters['td']):
        raise ValueError('parameters["td"] must be a finite real floating-point scalar.')
    elif parameters['td'] < (
        parameters['Tau'] + parameters['Te'] - 4 * np.spacing(parameters['Tau'] + parameters['Te'])
    ):
        raise ValueError('parameters["td"] must not be smaller than parameters["Tau"]+parameters["Te"].')


def _is_float_scalar(a: object) -> bool:
    """True for a single finite value of real floating-point dtype."""

    # One element, of real floating-point dtype
    # DIV: b2e27556462b34b3844ab0
    arr = np.asarray(a)
    if (arr.size != 1) or (not np.issubdtype(arr.dtype, np.floating)):
        return False

    # Finiteness is a property of the value
    return bool(np.isfinite(arr).all())


def _is_numeric_matrix(a: object) -> bool:
    """True for a numeric scalar, sparse matrix or array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: a86ca6fcaec4d08696fe02
    if hasattr(a, 'isnumeric') and hasattr(a, 'ismatrix'):
        return bool(a.isnumeric()) and bool(a.ismatrix())

    # Sparse matrices are numeric and are always two-dimensional
    if sps.issparse(a):
        return bool(np.issubdtype(a.dtype, np.number))

    # Numeric scalars are 1x1 matrices, strings and booleans are neither
    if np.isscalar(a):
        return not isinstance(a, (str, bytes, bool, np.bool_))

    # Dense arrays must carry a numeric dtype and at most two dimensions
    return isinstance(a, np.ndarray) and bool(np.issubdtype(a.dtype, np.number)) and a.ndim <= 2
