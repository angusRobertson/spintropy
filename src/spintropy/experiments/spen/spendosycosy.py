"""
Ultrafast 3D DOSY-COSY pulse sequence. Syntax:

    fid = spendosycosy(spin_system, parameters, H, R, K, G, F)

Parameters:

    parameters['dims']           size of the sample in m

    parameters['npts']           number of spin packets

    parameters['spins']          nuclei on which the sequence runs

    parameters['deltat']         timestep for acquisition

    parameters['npoints1']       number of acquired points for each
                                 gradient readout

    parameters['npoints2']       number of points in the COSY dimension

    parameters['nloops']         number of loop, where each loop consists of
                                 a positive and a negative readout

    parameters['Ga']             acquisition gradient in T/m

    parameters['pulsenpoints']   number of points in the pulse shape

    parameters['smfactor']       smoothing factor for the pulse

    parameters['Te']             duration of the pulse

    parameters['Tau']            duration extra dephasing gradient

    parameters['td']             diffusion delay, at least
                                 parameters['Tau']+parameters['Te']

    parameters['BW']             bandwidth of the pulse

    parameters['Ge']             encoding gradient in T/m

    parameters['Gp']             coherence selection gradient in T/m

    parameters['Tp']             duration of the coherence selection gradient

    parameters['chirptype']      can be 'wurst' or 'smoothed'

    H                            Fokker-Planck Hamiltonian

    R                            Fokker-Planck relaxation superoperator

    K                            Fokker-Planck kinetics superoperator

    G                            Fokker-Planck gradient superoperators

    F                            Fokker-Planck diffusion and flow superoperator

Outputs:

    fid - SPENDOSYCOSY free induction decay as a 3D array

Note: the last five parameters are built automatically by the imaging
      context function.

Translated from spendosycosy.m

MATLAB implementation author(s):

    jeannicolas.dumez@cnrs.fr
    ilya.kuprov@weizmann.ac.il
    ludmilla.guduff@cnrs.fr

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spendosycosy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import (
    operator,
    step,
    evolution,
    coherence,
    report,
    propagator,
    clean_up,
    chirp_pulse,
    shaped_pulse_xy,
    parfor,
)
from spintropy.kernel.backend import to_gpu, to_cpu, is_gpu, issparse_any


def _spendosycosy_algorithm(cosy_stack, spin_system, parameters, P):
    """One readout loop. Its item is the loop's own start, one slice of the
    loop stack."""

    # Move to GPU if appropriate
    if 'gpu' in spin_system['sys']['enable']:
        cosy_stack = to_gpu(cosy_stack)
        coil = to_gpu(parameters['coil'])
    else:
        coil = parameters['coil']

    # Compute the local fid slice
    local_fid = np.zeros((parameters['npoints1'], parameters['npoints2']), dtype=complex)
    for n in range(parameters['npoints1']):
        # Detect the current stack, then advance it by one acquisition step
        det = to_cpu(coil.conj().T @ cosy_stack)
        det = det.toarray() if hasattr(det, 'toarray') else np.asarray(det)
        local_fid[n, :] = det.ravel()
        cosy_stack = P @ cosy_stack

    # Hand the local fid slice back to the caller
    return local_fid


def spendosycosy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Ultrafast 3D DOSY-COSY pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), (Lp + Lp.conj().T) / 2)
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)

    # Timestep for COSY
    timestep = 1 / parameters['sweep']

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

    # Generate COSY stack
    cosy_stack = evolution(spin_system, L, None, rho, timestep, parameters['npoints2'] - 1, 'trajectory')

    # Apply COSY pulse
    cosy_stack = step(spin_system, Lx, cosy_stack, np.pi / 2)

    # Select "+1" coherence
    cosy_stack = coherence(spin_system, cosy_stack, [[parameters['spins'][0], +1]])

    # Apply prephasing
    Taq = parameters['npoints1'] * parameters['deltat']
    cosy_stack = step(spin_system, L - parameters['Ga'] * G[0], cosy_stack, Taq / 2)

    # Build whole-loop propagators
    P1L = propagator(spin_system, L + parameters['Ga'] * G[0], parameters['npoints1'] * parameters['deltat'])
    P2L = propagator(spin_system, L - parameters['Ga'] * G[0], parameters['npoints1'] * parameters['deltat'])
    PL = clean_up(spin_system, P2L @ P1L, spin_system['tols']['prop_chop'])

    # Build the intra-loop propagator
    P = propagator(spin_system, L + parameters['Ga'] * G[0], parameters['deltat'])

    # Densify the state matrix for propagation loop
    if issparse_any(cosy_stack):
        cosy_stack = cosy_stack.toarray()
    if not is_gpu(cosy_stack):
        cosy_stack = np.asarray(cosy_stack, dtype=complex)
    elif cosy_stack.dtype != complex:
        cosy_stack = cosy_stack.astype(complex)

    # Move to GPU if appropriate
    if 'gpu' in spin_system['sys']['enable']:
        PL = to_gpu(PL)
        P = to_gpu(P)

    # Generate loop starts
    report(spin_system, 'computing loop starts...')
    loop_stack = []
    for m in range(parameters['nloops']):
        loop_stack.append(to_cpu(cosy_stack).copy())
        cosy_stack = PL @ cosy_stack

    # Preallocate the fid
    fid = np.zeros((parameters['npoints1'], parameters['npoints2'], parameters['nloops']), dtype=complex)

    # Propagate the system
    report(spin_system, 'computing loop bodies...')

    # Each loop start is its own item, so a worker receives only its own slice
    # KEEP: e001ccf64f0f798814e1e9
    fid_slices = parfor(_spendosycosy_algorithm, loop_stack, (spin_system, parameters, P))

    # Store the loop slices in the global fid
    for m in range(parameters['nloops']):
        fid[:, :, m] = fid_slices[m]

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
    if 'npoints1' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints1"] variable.')
    elif np.size(parameters['npoints1']) != 1:
        raise ValueError('parameters["npoints1"] array should have exactly one element.')
    if 'npoints2' not in parameters:
        raise ValueError('number of points should be specified in parameters["npoints2"] variable.')
    elif np.size(parameters['npoints2']) != 1:
        raise ValueError('parameters["npoints2"] array should have exactly one element.')
    if 'sweep' not in parameters:
        raise ValueError('sweep width should be specified in parameters["sweep"] variable.')
    elif np.size(parameters['sweep']) != 1:
        raise ValueError('parameters["sweep"] array should have exactly one element.')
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
    if 'td' not in parameters:
        raise ValueError('the diffusion delay should be specified in parameters["td"] variable.')
    elif not _is_float_scalar(parameters['td']):
        raise ValueError('parameters["td"] must be a finite real floating-point scalar.')
    elif parameters['td'] < (
        parameters['Tau'] + parameters['Te'] - 4 * np.spacing(parameters['Tau'] + parameters['Te'])
    ):
        raise ValueError('parameters["td"] must not be smaller than parameters["Tau"]+parameters["Te"].')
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


def _is_float_scalar(a: object) -> bool:
    """True for a single finite value of real floating-point dtype."""

    # One element, of real floating-point dtype
    # DIV: 53247587e05b1c2551cf2e
    arr = np.asarray(a)
    if (arr.size != 1) or (not np.issubdtype(arr.dtype, np.floating)):
        return False

    # Finiteness is a property of the value
    return bool(np.isfinite(arr).all())


def _is_numeric_matrix(a: object) -> bool:
    """True for a numeric scalar, sparse matrix or array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: d8dd81d0f7cac8dc35cd63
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
