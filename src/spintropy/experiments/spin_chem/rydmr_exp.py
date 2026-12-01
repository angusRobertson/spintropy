"""
Singlet-singlet RYDMR experiment with exponential recombination
function (http://dx.doi.org/10.1080/00268979809483134). Syntax:

    answer = rydmr_exp(spin_system, parameters, H, R, K)

where H is the Hamiltonian commutation superoperator in zero
external field, R is the relaxation superoperator and K is the
chemical kinetics superoperator.

Parameters:

    parameters['fields']  -  row vector of field values, Tesla; the
                             primary magnet field should be set to
                             sys['magnet']=1 for normalisation purposes

    parameters['rates']  -   row vector of singlet recombination
                             rate constants, Hz

    parameters['electrons'] - numbers identifying the two electrons
                              in the isotope list, e.g. [0, 1]

    parameters['needs']  -  must contain 'zeeman_op', this is an
                            instruction to the kernel to provide a
                            separate Zeeman operator for field sweep
                            purposes

Outputs:

       answer - a matrix of singlet yields with dimensions
                matching the sizes of parameters['rates'] and
                parameters['fields']

Note: exponential recombination kinetics is built into this func-
      tion, do not combine with inter['chem']['rp_rates'] parameter.

Note: in Hilbert space, R must be a multiple of the unit matrix
      (this is what the kernel builds for damp relaxation); as in
      Liouville space, the unit state component of the density
      matrix is exempt from the damping.

Translated from rydmr_exp.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    h.j.hogben@chem.ox.ac.uk
    peter.hore@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rydmr_exp.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, singlet, unit_state, evolution, expmint, hdot, parfor


def _rydmr_exp_liouv_algorithm(nm, rates, fields, N, spin_system, L, Z, S):
    """One rate-field pair in Liouville space."""

    # Extract indices
    n = nm % N
    m = nm // N

    # Assemble Liouvillian
    L_current = L + fields[m] * Z - 1j * rates[n] * sps.eye(L.shape[0], format='csr')

    # Compute RYDMR
    total = evolution(spin_system, L_current, S, S, None, None, 'total')
    return rates[n] * np.asarray(total).ravel()[0]


def _rydmr_exp_hilb_algorithm(nm, rates, fields, N, spin_system, H, R, Z, S, S_unit, Id):
    """One rate-field pair in Hilbert space."""

    # Extract indices
    n = nm % N
    m = nm // N

    # Assemble and tidy up Hamiltonian
    H_curr = H + fields[m] * Z
    H_curr = (H_curr + H_curr.conj().T) / 2

    # Compute integration endpoint
    t_end = 10.0 / rates[n]

    # Compute RYDMR (rates inside for roundoff reasons, R damps both sides of the traceless part)
    return hdot(
        S, expmint(spin_system, H_curr, (S - S_unit) * rates[n], H_curr + 1j * rates[n] * Id - 2j * R, t_end)
    ) + hdot(S, S_unit) * (1 - np.exp(-rates[n] * t_end))


@add_citation('Timmel1998', 'Radical pair magnetic field effects')
def rydmr_exp(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Computes singlet-singlet RYDMR with exponential recombination.

    Parameters
    ----------
    spin_system : dict
        Spin system specification dictionary.
    parameters : dict
        Problem parameters (see module docstring for required fields).
    H : array_like
        Hamiltonian commutation superoperator.
    R : array_like
        Relaxation superoperator.
    K : array_like
        Chemical kinetics superoperator.

    Returns
    -------
    answer : np.ndarray
        Matrix of singlet yields, shape (n_rates, n_fields).
    """

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Isolate the Zeeman operator
    Z = parameters['hzeeman']
    H = H - Z

    # Get the two-electron singlet state
    electrons = parameters['electrons']
    S = singlet(spin_system, electrons[0], electrons[1])

    # Localize input arrays
    rates = np.asarray(parameters['rates']).ravel(order='F')
    fields = np.asarray(parameters['fields']).ravel(order='F')

    # Get the sweep dimensions
    N = len(rates)
    M = len(fields)

    # Decide the formalism
    formalism = spin_system['bas']['formalism']

    if formalism in ('sphten-liouv', 'zeeman-liouv'):
        # Compose Liouvillian
        L = H + 1j * R + 1j * K

        # Normalise the singlet
        if sps.issparse(S):
            S_norm = np.linalg.norm(S.toarray().ravel(), 2)
        else:
            S_norm = np.linalg.norm(S.ravel(), 2)
        S = S / S_norm

        # Merged parfor loop
        answer = parfor(_rydmr_exp_liouv_algorithm, range(N * M), (rates, fields, N, spin_system, L, Z, S))

    elif formalism == 'zeeman-hilb':
        # Normalize the singlet
        if sps.issparse(S):
            S_norm = np.linalg.norm(S.toarray(), 'fro')
        else:
            S_norm = np.linalg.norm(S, 'fro')
        S = S / S_norm

        # Get the unit operator
        Id = unit_state(spin_system)

        # Unit state component of the singlet, exempt from damping
        S_unit = (S.trace() / S.shape[0]) * Id

        # Merged parfor loop
        answer = parfor(
            _rydmr_exp_hilb_algorithm, range(N * M), (rates, fields, N, spin_system, H, R, Z, S, S_unit, Id)
        )

    else:
        raise ValueError('unknown formalism specification.')

    # Return the answer
    answer = np.real(np.asarray(answer, dtype=complex)).reshape((N, M), order='F')

    return answer


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement for rydmr_exp."""
    for mat in (H, R, K):
        if not (isinstance(mat, np.ndarray) or sps.issparse(mat)):
            raise ValueError('H, R and K arguments must be matrices.')
    if H.shape != R.shape or R.shape != K.shape:
        raise ValueError('H, R and K matrices must have the same dimension.')
    # KEEP: 5c11750afa13c684d3b6d8
    if spin_system['bas']['formalism'] == 'zeeman-hilb':
        # DIV: 0ac78f235026bc00021301
        R_csc = sps.csc_matrix(R)
        if (R_csc - R_csc[0, 0] * sps.eye(R.shape[0], R.shape[1], format='csc')).count_nonzero() > 0:
            raise ValueError('in Hilbert space, R must be a multiple of the unit matrix.')
    if spin_system['inter']['magnet'] != 1:
        raise ValueError('unit magnet specification (sys.magnet=1) is required for field sweep experiments.')
    if 'needs' not in parameters:
        raise ValueError("parameters['needs'] must be specified.")
    if not isinstance(parameters['needs'], list) or not all(isinstance(x, str) for x in parameters['needs']):
        raise ValueError("parameters['needs'] must be a list of character strings.")

    if 'zeeman_op' not in parameters.get('needs', []):
        raise ValueError("this function requires a separate Zeeman operator, add 'zeeman_op' to parameters['needs'].")
    if 'fields' not in parameters:
        raise ValueError("magnetic field values must be supplied in parameters['fields'] variable.")
    fields = np.asarray(parameters['fields'])
    if not np.isrealobj(fields):
        raise ValueError("parameters['fields'] must be a vector of real numbers.")
    if 'rates' not in parameters:
        raise ValueError("singlet recombination rates must be supplied in parameters['rates'] variable.")
    rates = np.asarray(parameters['rates'])
    # DIV: 4a857896795f375ba6b6f2
    if (not np.isrealobj(rates)) or np.any(rates <= 0) or (np.count_nonzero(np.array(rates.shape) > 1) > 1):
        raise ValueError("parameters['rates'] must be a vector of positive real numbers.")
    if 'electrons' not in parameters:
        raise ValueError("electrons must be identified in parameters['electrons'] variable.")
    electrons = np.asarray(parameters['electrons'])
    # The numeric-dtype term leads, so that a string array gets this ValueError and not a TypeError from np.mod
    if (
        (not np.issubdtype(electrons.dtype, np.number))
        or (not np.isrealobj(electrons))
        or np.any(electrons < 0)
        or (electrons.size != 2)
        or np.any(np.mod(electrons, 1) != 0)
    ):
        raise ValueError("parameters['electrons'] must contain two positive integers.")
    if np.any(electrons >= spin_system['comp']['nspins']):
        raise ValueError('an electron number supplied is greater than the number of spins in the system.')
    if any(spin_system['comp']['isotopes'][int(e)][0] != 'E' for e in electrons.ravel()):
        raise ValueError("a spin appearing on parameters['electrons'] is not an electron.")
