"""
Ultrafast multiple-quantum NMR, a literal implementation of Figure 1A
from (http://dx.doi.org/10.1002/cphc.201800667).

Syntax:

    fid = ufmq(spin_system, parameters, H, R, K, G, F)

This sequence must be called from the imaging() context, which
would provide H, R, K, G, and F.

Parameters:

    parameters['spins']          nuclei on which the sequence runs

    parameters['dims']           size of the sample, m

    parameters['npts']           number of grid points

    parameters['npoints']        number of acquired points for each
                                 gradient readout

    parameters['nloops']         number of loops, where each loop consists
                                 of a positive and a negative readout

    parameters['offset']         offset, Hz

    parameters['Ga']             acquisition gradient in T/m

    parameters['deltat']         timestep for acquisition, s

    parameters['pulsenpoints']   number of points in the pulse shape

    parameters['BW']             bandwidth of the pulse, Hz

    parameters['Ge']             encoding gradient, T/m

    parameters['Te']             duration of the pulse, s

    parameters['chirptype']      can be 'wurst' or 'smoothed'

    parameters['nWURST']         chirp pulse smoothing parameter

Outputs:

    fid  - free induction decay of the ultrafast NMR spectrum.

Translated from ufmq.m

MATLAB implementation author(s):

    mariagrazia.concilio@sjtu.edu.cn
    jean-nicolas.dumez@univ-nantes.fr
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ufmq.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, operator, step, evolution, coherence, report, Polyadic, num2str
from spintropy.kernel.overloads.polyadic.inflate import inflate
from spintropy import chirp_pulse, shaped_pulse_xy
from spintropy.kernel.backend import to_gpu, to_cpu


@add_citation('Concilio2018', 'Ultrafast maximum-quantum NMR')
def ufmq(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
    G: list,
    F: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Ultrafast multiple-quantum NMR pulse sequence."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K, G, F)

    # Compose Liouvillian
    L = H + F + 1j * R + 1j * K

    # Get pulse operators
    Lp = operator(spin_system, 'L+', parameters['spins'][0])
    npts_prod = int(np.prod(parameters['npts']))
    Lx = Polyadic([[sps.eye(npts_prod, format='csc'), (Lp + Lp.conj().T) / 2]])
    Ly = Polyadic([[sps.eye(npts_prod, format='csc'), (Lp - Lp.conj().T) / 2j]])
    if 'polyadic' not in spin_system.get('sys', {}).get('enable', []):
        Lx = inflate(Lx)
        Ly = inflate(Ly)

    # Get chirp pulse waveform
    Cx, Cy, _, _, _, _, _ = chirp_pulse(
        parameters['pulsenpoints'], parameters['Te'], parameters['BW'], parameters['nWURST'], parameters['chirptype']
    )
    time_grid = parameters['Te'] * np.ones(parameters['pulsenpoints']) / parameters['pulsenpoints']

    # Get the gradient pulse waveform for spatial encoding
    gradient_amplitudes = np.atleast_1d(parameters['Ge'])[0] * np.ones(parameters['pulsenpoints'])

    # Apply the first pulse
    rho = step(spin_system, Lx, parameters['rho0'], np.pi / 2)

    # Apply first delay
    rho = evolution(spin_system, L, None, rho, parameters['delay'], 1, 'final')

    # Apply 180 deg pulse
    rho = step(spin_system, Lx, rho, np.pi)

    # Apply second delay
    rho = evolution(spin_system, L, None, rho, parameters['delay'], 1, 'final')

    # Select operator for the second 90 deg pulse
    if parameters['mqorder'] % 2 == 0:
        # Apply the second 90 deg pulse on x
        rho = step(spin_system, Lx, rho, np.pi / 2)

    else:
        # Apply the second 90 deg pulse on y
        rho = step(spin_system, Ly, rho, np.pi / 2)

    # Apply the pair of chirp pulses with opposite gradients
    rho = coherence(spin_system, rho, [[parameters['spins'][0], +parameters['mqorder']]])
    rho, _, _ = shaped_pulse_xy(
        spin_system, L, [Lx, Ly, G[0]], [Cx, Cy, +gradient_amplitudes], time_grid, rho, 'expv-pwc'
    )
    rho = coherence(spin_system, rho, [[parameters['spins'][0], -parameters['mqorder']]])
    rho, _, _ = shaped_pulse_xy(
        spin_system, L, [Lx, Ly, G[0]], [Cx, Cy, -gradient_amplitudes], time_grid, rho, 'expv-pwc'
    )
    rho = coherence(spin_system, rho, [[parameters['spins'][0], +parameters['mqorder']]])

    # Apply third 90 deg pulse
    rho = step(spin_system, Lx, rho, np.pi / 2)

    # Coherence selection
    rho = coherence(spin_system, rho, [[parameters['spins'][0], +1]])

    # Apply prephasing (to set the echo in the right position)
    Taq = parameters['npoints'] * parameters['deltat']
    rho = step(spin_system, L - parameters['Ga'] * G[0], rho, Taq / 2)

    # Preallocate the fid
    fid = np.zeros((parameters['npoints'], parameters['nloops']), dtype=complex)

    # Upload to GPU
    if 'gpu' in spin_system['sys']['enable']:
        L = to_gpu(L)
        G = list(G)
        G[0] = to_gpu(G[0])
        rho = to_gpu(rho)
        coil = to_gpu(parameters['coil'])
    else:
        coil = parameters['coil']

    # Build evolution generators
    EGp = L + parameters['Ga'] * G[0]
    EGm = L - parameters['Ga'] * G[0]

    # SPEN readout loop
    for m in range(parameters['nloops']):
        # Tell the user
        report(spin_system, 'readout loop ' + num2str(m + 1) + '/' + num2str(parameters['nloops']) + '...')

        # Evolution under positive grad
        rho = step(spin_system, EGp, rho, Taq)

        # Detection under negative grad
        for k in range(parameters['npoints']):
            # Record magnetisation
            det = to_cpu(coil.conj().T @ rho)
            det = det.toarray() if hasattr(det, 'toarray') else np.asarray(det)
            fid[k, m] = det.flat[0]

            # Make a time step
            rho = step(spin_system, EGm, rho, parameters['deltat'])

    # Retrieve from GPU
    if 'gpu' in spin_system['sys']['enable']:
        fid = to_cpu(fid)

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
    if 'nloops' not in parameters:
        raise ValueError('number of loops should be specified in parameters["nloops"] variable.')
    elif np.size(parameters['nloops']) != 1:
        raise ValueError('parameters["nloops"] array should have exactly one element.')
    if 'Ga' not in parameters:
        raise ValueError('acquisition gradient should be specified in parameters["Ga"] variable.')
    elif np.size(parameters['Ga']) != 1:
        raise ValueError('parameters["Ga"] array should have exactly one element.')
    if 'deltat' not in parameters:
        raise ValueError('timestep should be specified in parameters["deltat"] variable.')
    elif np.size(parameters['deltat']) != 1:
        raise ValueError('parameters["deltat"] array should have exactly one element.')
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
    if 'delay' not in parameters:
        raise ValueError('the interpulse delay should be specified in parameters["delay"] variable.')
    elif np.size(parameters['delay']) != 1:
        raise ValueError('parameters["delay"] array should have exactly one element.')
    if 'chirptype' not in parameters:
        raise ValueError('chirptype, smoothed or wurst, should be specified in parameters["chirptype"] variable.')
    elif not isinstance(parameters['chirptype'], str):
        raise ValueError('parameters["chirptype"] must be a character string.')
    if 'mqorder' not in parameters:
        raise ValueError('the multiple quantum coherence order should be specified in parameters["mqorder"] variable.')
    elif np.size(parameters['mqorder']) != 1:
        raise ValueError('parameters["mqorder"] array should have exactly one element.')


def _is_numeric_matrix(a: object) -> bool:
    """True for a numeric scalar, sparse matrix or array of at most two dimensions."""

    # Polyadic and opium objects overload both predicates to true
    # KEEP: feb1189624559c46f9e866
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
