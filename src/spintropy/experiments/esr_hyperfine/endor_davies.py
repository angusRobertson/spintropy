"""
Davies ENDOR sequence with explicit soft pulses and all of the atten-
dant effects, such as orientation selection. Soft pulses are simula-
ted using the Fokker-Planck formalism.

Syntax:

    answer = endor_davies(spin_system, parameters, H, R, K)

Parameters:

The following parameters refer to the electron pi pulse. The duration
of the electron pi/2 pulse is obtained by halving parameters['e_dur']:

    parameters['e_frq']  - frequency of the electron pulse, Hz
    parameters['e_phi']  - phase of the electron pulse, rad
    parameters['e_pwr']  - power of the electron pulse, rad/s
    parameters['e_dur']  - duration of the electron pulse, s
    parameters['e_rnk']  - Fokker-Planck cut-off rank for the electron pulse

The following parameters refer to the nuclei pulse:

    parameters['n_frq']  - vector of frequencies for the nuclei pulse,
                           in Hz. The answer is returned as a vector of
                           the same dimension.
    parameters['n_phi']  - phase of the nuclei pulse, rad
    parameters['n_pwr']  - power of the nuclei pulse, rad/s
    parameters['n_dur']  - duration of the nuclei pulse, s
    parameters['n_rnk']  - Fokker-Planck cut-off rank for the nuclei pulse
    parameters['method'] - method to use during the call to shaped_pulse_af()

    parameters['rho0']   - initial state
    parameters['coil']   - detection state
    parameters['spins']  - list of spin labels, e.g. ['E', '1H']
    parameters['offset'] - list of offsets, Hz

    parameters['tau']    - (optional) spin echo delay, seconds. If
                           present and nonzero, a spin echo is run.

    H  - Hamiltonian matrix, received from context function
    R  - relaxation superoperator, received from context function
    K  - kinetics superoperator, received from context function

Outputs:

    answer - amplitude detected on the coil state for each
             frequency of the nuclear pulse

Note: Fokker-Planck ranks should be increased until convergence is
      achieved in the output. The same applies to the size of the
      spherical grid.

Translated from endor_davies.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=endor_davies.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import evolution, operator, parfor, shaped_pulse_af, sim2liouv, spin


def _endor_davies_algorithm(n, n_frq, spin_system, parameters, L, Ex, Ey, Nx, Ny, rho0, e_frq):
    """One radiofrequency offset."""

    # Either pi pulse on the nuclei or a delay of the same length for reference
    rho_a, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Nx,
        Ny,
        rho0,
        n_frq.ravel()[n],
        parameters['n_pwr'],
        parameters['n_dur'],
        parameters['n_phi'],
        parameters['n_rnk'],
        parameters['method'],
    )
    rho_b, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Nx,
        Ny,
        rho0,
        n_frq.ravel()[n],
        0 * parameters['n_pwr'],
        parameters['n_dur'],
        parameters['n_phi'],
        parameters['n_rnk'],
        parameters['method'],
    )

    # Pi/2 pulse on the electron
    rho_a, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        rho_a,
        e_frq,
        parameters['e_pwr'],
        parameters['e_dur'] / 2,
        parameters['e_phi'],
        parameters['e_rnk'],
        parameters['method'],
    )
    rho_b, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        rho_b,
        e_frq,
        parameters['e_pwr'],
        parameters['e_dur'] / 2,
        parameters['e_phi'],
        parameters['e_rnk'],
        parameters['method'],
    )

    # Optionally, run the spin echo stage
    if 'tau' in parameters and parameters['tau'] != 0:
        # First evolution period
        rho_a = evolution(
            spin_system,
            L,
            None,
            rho_a,
            parameters['tau'],
            1,
            'final',
        )
        rho_b = evolution(
            spin_system,
            L,
            None,
            rho_b,
            parameters['tau'],
            1,
            'final',
        )

        # Pi pulse on the electron
        rho_a, _, _ = shaped_pulse_af(
            spin_system,
            L,
            Ex,
            Ey,
            rho_a,
            e_frq,
            parameters['e_pwr'],
            parameters['e_dur'],
            parameters['e_phi'],
            parameters['e_rnk'],
            parameters['method'],
        )
        rho_b, _, _ = shaped_pulse_af(
            spin_system,
            L,
            Ex,
            Ey,
            rho_b,
            e_frq,
            parameters['e_pwr'],
            parameters['e_dur'],
            parameters['e_phi'],
            parameters['e_rnk'],
            parameters['method'],
        )

        # Second evolution period
        rho_a = evolution(
            spin_system,
            L,
            None,
            rho_a,
            parameters['tau'],
            1,
            'final',
        )
        rho_b = evolution(
            spin_system,
            L,
            None,
            rho_b,
            parameters['tau'],
            1,
            'final',
        )

    # Densify state vectors for detection
    if sps.issparse(rho_a):
        rho_a = rho_a.toarray()
    rho_a = np.asarray(rho_a, dtype=complex)
    if sps.issparse(rho_b):
        rho_b = rho_b.toarray()
    rho_b = np.asarray(rho_b, dtype=complex)

    # Return the ratio of RF-on and RF-off
    coil = parameters['coil']
    return (coil.conj().T @ rho_a).item() / (coil.conj().T @ rho_b).item()


def endor_davies(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Davies ENDOR sequence with explicit soft pulses."""

    # Move into adjoint representation if needed
    spin_system, parameters, H, R, K = sim2liouv(spin_system, parameters, H, R, K)

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Electron pulse operators
    Ep = operator(spin_system, 'L+', parameters['spins'][0])
    Ex = (Ep + Ep.conj().T) / 2
    Ey = (Ep - Ep.conj().T) / 2j

    # Nuclear pulse operators
    Np = operator(spin_system, 'L+', parameters['spins'][1])
    Nx = (Np + Np.conj().T) / 2
    Ny = (Np - Np.conj().T) / 2j

    # Nuclei are in the lab frame; also apply the offsets
    e_frq = parameters['e_frq'] - parameters['offset'][0]
    n_frq = (
        np.array(parameters['n_frq'])
        - parameters['offset'][1]
        + spin(parameters['spins'][1])[1] * spin_system['inter']['magnet'] / (2 * np.pi)
    )

    # Pi pulse on the electron
    rho0, _, _ = shaped_pulse_af(
        spin_system,
        L,
        Ex,
        Ey,
        parameters['rho0'],
        e_frq,
        parameters['e_pwr'],
        parameters['e_dur'],
        parameters['e_phi'],
        parameters['e_rnk'],
        parameters['method'],
    )

    # Loop over radiofrequency offsets
    ratios = parfor(
        _endor_davies_algorithm,
        range(np.size(n_frq)),
        (n_frq, spin_system, parameters, L, Ex, Ey, Nx, Ny, rho0, e_frq),
    )

    # Collect the ratios into an array shaped like the frequency list
    answer = np.array(ratios, dtype=complex).reshape(np.shape(n_frq))

    return answer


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
    if 'method' not in parameters:
        raise ValueError("shaped pulse simulation method must be specified in parameters['method'] field.")
    if not isinstance(parameters['method'], str):
        raise ValueError("parameters['method'] must be a character string.")
    if 'spins' not in parameters:
        raise ValueError("irradiated spins must be specified in parameters['spins'] field.")
    if (
        not isinstance(parameters['spins'], list)
        or len(parameters['spins']) != 2
        or not np.all([isinstance(x, str) for x in parameters['spins']])
    ):
        raise ValueError("parameters['spins'] must be a two-element list of character strings.")
    if 'offset' not in parameters:
        raise ValueError("transmitter offsets must be specified in parameters['offset'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['offset']).dtype, np.number)
        or not np.isrealobj(parameters['offset'])
        or not (np.ndim(parameters['offset']) <= 1)
        or np.size(parameters['offset']) != 2
    ):
        raise ValueError("parameters['offset'] must be a row vector with two real elements.")
    if 'rho0' not in parameters:
        raise ValueError("initial state must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("detection state must be specified in parameters['coil'] variable.")
    if 'e_frq' not in parameters:
        raise ValueError("electron pulse frequency must be specified in parameters['e_frq'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['e_frq']).dtype, np.number)
        or not np.isrealobj(parameters['e_frq'])
        or not (np.size(parameters['e_frq']) == 1)
    ):
        raise ValueError("parameters['e_frq'] must be a real scalar.")
    if 'e_phi' not in parameters:
        raise ValueError("electron pulse phase must be specified in parameters['e_phi'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['e_phi']).dtype, np.number)
        or not np.isrealobj(parameters['e_phi'])
        or not (np.size(parameters['e_phi']) == 1)
    ):
        raise ValueError("parameters['e_phi'] must be a real scalar.")
    if 'e_pwr' not in parameters:
        raise ValueError("electron pulse power must be specified in parameters['e_pwr'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['e_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['e_pwr'])
        or not (np.size(parameters['e_pwr']) == 1)
        or np.asarray(parameters['e_pwr']) <= 0
    ):
        raise ValueError("parameters['e_pwr'] must be a positive real scalar.")
    if 'e_dur' not in parameters:
        raise ValueError("electron pulse duration must be specified in parameters['e_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['e_dur']).dtype, np.number)
        or not np.isrealobj(parameters['e_dur'])
        or not (np.size(parameters['e_dur']) == 1)
        or np.asarray(parameters['e_dur']) <= 0
    ):
        raise ValueError("parameters['e_dur'] must be a positive real scalar.")
    if 'e_rnk' not in parameters:
        raise ValueError("electron pulse grid rank must be specified in parameters['e_rnk'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['e_rnk']).dtype, np.number)
        or not np.isrealobj(parameters['e_rnk'])
        or not (np.size(parameters['e_rnk']) == 1)
        or np.mod(parameters['e_rnk'], 1) != 0
        or np.asarray(parameters['e_rnk']) < 1
    ):
        raise ValueError("parameters['e_rnk'] must be a positive real integer.")
    if 'n_frq' not in parameters:
        raise ValueError("nuclear pulse frequencies must be specified in parameters['n_frq'] field.")
    if not np.issubdtype(np.asarray(parameters['n_frq']).dtype, np.number) or not np.isrealobj(parameters['n_frq']):
        raise ValueError("parameters['n_frq'] must be an array of real numbers.")
    if 'n_phi' not in parameters:
        raise ValueError("nuclear pulse phase must be specified in parameters['n_phi'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['n_phi']).dtype, np.number)
        or not np.isrealobj(parameters['n_phi'])
        or not (np.size(parameters['n_phi']) == 1)
    ):
        raise ValueError("parameters['n_phi'] must be a real scalar.")
    if 'n_pwr' not in parameters:
        raise ValueError("nuclear pulse power must be specified in parameters['n_pwr'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['n_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['n_pwr'])
        or not (np.size(parameters['n_pwr']) == 1)
        or np.asarray(parameters['n_pwr']) <= 0
    ):
        raise ValueError("parameters['n_pwr'] must be a positive real scalar.")
    if 'n_dur' not in parameters:
        raise ValueError("nuclear pulse duration must be specified in parameters['n_dur'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['n_dur']).dtype, np.number)
        or not np.isrealobj(parameters['n_dur'])
        or not (np.size(parameters['n_dur']) == 1)
        or np.asarray(parameters['n_dur']) <= 0
    ):
        raise ValueError("parameters['n_dur'] must be a positive real scalar.")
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
    if 'tau' in parameters:
        if (
            not np.issubdtype(np.asarray(parameters['tau']).dtype, np.number)
            or not np.isrealobj(parameters['tau'])
            or not (np.size(parameters['tau']) == 1)
            or np.asarray(parameters['tau']) < 0
        ):
            raise ValueError("parameters['tau'] must be a non-negative real scalar.")
