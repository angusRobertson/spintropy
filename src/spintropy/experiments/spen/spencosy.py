"""
Ultrafast COSY pulse sequence. Syntax:

    fid = spencosy(spin_system, parameters, H, R, K, G, F)

Parameters:

    parameters['dims']           size of the sample in m

    parameters['npts']           number of spin packets

    parameters['spins']          nuclei on which the sequence runs

    parameters['deltat']         timestep for acquisition

    parameters['npoints']        number of acquired points for each
                                 gradient readout

    parameters['nloops']         number of loop, where each loop consists of
                                 a positive and a negative readout

    parameters['Ga']             acquisition gradient in T/m

    parameters['pulsenpoints']   number of points in the pulse shape

    parameters['nWURST']         smoothing factor for the pulse

    parameters['Te']             duration of the pulse

    parameters['BW']             bandwidth of the pulse

    parameters['Ge']             encoding gradient in T/m

    parameters['Gp']             coherence selection gradient in T/m

    parameters['Tp']             duration of the coherence selection gradient

    parameters['D']              diffusion constant, m^2/s

    H                            Fokker-Planck Hamiltonian

    R                            Fokker-Planck relaxation superoperator

    K                            Fokker-Planck kinetics superoperator

    G                            Fokker-Planck gradient superoperators

    F                            Fokker-Planck diffusion and flow superoperator

Outputs:

    fid                          UFCOSY free induction decay

Note: the last five parameters are built automatically by the imaging
      context function.

Translated from spencosy.m

MATLAB implementation author(s):

    jeannicolas.dumez@cnrs.fr
    ilya.kuprov@weizmann.ac.il
    ludmilla.guduff@cnrs.fr

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spencosy.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import operator, step, report, propagator, clean_up, chirp_pulse, shaped_pulse_xy, parfor
from spintropy.kernel.backend import to_gpu, to_cpu, issparse_any


def _spencosy_algorithm(rho, coil, P, parameters):
    """One acquisition loop. Its item is the loop's own start, one slice of
    the state stack."""

    # Preallocate the loop fid
    local_fid = np.zeros(parameters['npoints'], dtype=complex)

    # Detect and propagate across the readout
    for n in range(parameters['npoints']):
        # Gather the detection overlap as a scalar
        det = to_cpu(coil.conj().T @ rho)
        det = det.toarray() if hasattr(det, 'toarray') else np.asarray(det)
        local_fid[n] = det.flat[0]
        rho = P @ rho

    return local_fid


def spencosy(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Ultrafast COSY pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Lx = sps.kron(sps.eye(npts_prod, format='csc'), (Lp + Lp.conj().T) / 2)
    Ly = sps.kron(sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j)

    # Get chirp pulse waveform
    Cx, Cy, _, _, _, _, _ = chirp_pulse(
        parameters['pulsenpoints'], parameters['Te'], parameters['BW'], parameters['nWURST'], 'wurst'
    )

    # Get the gradient pulse waveform
    gradient_amplitudes = parameters['Ge'] * np.ones(parameters['pulsenpoints'])

    # Apply the first pulse
    rho = step(spin_system, Lx, parameters['rho0'], np.pi / 2)

    # Apply the pair of chirp pulses with opposite gradients
    report(spin_system, 'running chirps...')
    time_grid = parameters['Te'] * np.ones(parameters['pulsenpoints']) / parameters['pulsenpoints']
    rho, _, _ = shaped_pulse_xy(
        spin_system, L, [Lx, Ly, G[0]], [Cx, Cy, +gradient_amplitudes], time_grid, rho, 'expv-pwc'
    )
    rho, _, _ = shaped_pulse_xy(
        spin_system, L, [Lx, Ly, G[0]], [Cx, Cy, -gradient_amplitudes], time_grid, rho, 'expv-pwc'
    )

    # Apply the second pulse with coherence selection
    rho = step(spin_system, parameters['Gp'] * G[0], rho, parameters['Tp'])
    rho = step(spin_system, Lx, rho, np.pi / 2)
    rho = step(spin_system, parameters['Gp'] * G[0], rho, parameters['Tp'])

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
        rho_stack.append(rho.copy())
        rho = PL @ rho

    # Preallocate the fid
    fid = np.zeros((parameters['npoints'], parameters['nloops']), dtype=complex)

    # Propagate the system
    report(spin_system, 'computing loop bodies...')

    # Each loop start is its own item, so a worker receives only its own slice
    # KEEP: 5f07f79ef292112e9c1ad5
    loop_fids = parfor(_spencosy_algorithm, rho_stack, (coil, P, parameters))

    # Collect the loop fids into the fid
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
    if 'nWURST' not in parameters:
        raise ValueError('smoothing factor should be specified in parameters["nWURST"] variable.')
    elif np.size(parameters['nWURST']) != 1:
        raise ValueError('parameters["nWURST"] array should have exactly one element.')
    if 'Te' not in parameters:
        raise ValueError('pulse duration should be specified in parameters["Te"] variable.')
    elif np.size(parameters['Te']) != 1:
        raise ValueError('parameters["Te"] array should have exactly one element.')
    if 'BW' not in parameters:
        raise ValueError('pulse bandwidth should be specified in parameters["BW"] variable.')
    elif np.size(parameters['BW']) != 1:
        raise ValueError('parameters["BW"] array should have exactly one element.')
    if 'Ge' not in parameters:
        raise ValueError('encoding gradient should be specified in parameters["Ge"] variable.')
    elif np.size(parameters['Ge']) != 1:
        raise ValueError('parameters["Ge"] array should have exactly one element.')
    if 'Gp' not in parameters:
        raise ValueError('coherence selection gradient should be specified in parameters["Gp"] variable.')
    elif np.size(parameters['Gp']) != 1:
        raise ValueError('parameters["Gp"] array should have exactly one element.')
    if 'Tp' not in parameters:
        raise ValueError('duration of coherence selection gradient should be specified in parameters["Tp"] variable.')
    elif np.size(parameters['Tp']) != 1:
        raise ValueError('parameters["Tp"] array should have exactly one element.')


def _is_numeric_matrix(a: object) -> bool:
    """True for a numeric scalar, sparse matrix or array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: b34e25d8f40159f4bf47a7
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
