"""
Magnetic field scan steady-state DNP experiment. Returns the
steady-state population of the user-specified state as a fun-
ction of magnetic field.

Syntax:

    dnp = dnp_field_scan(spin_system, parameters, H, R, K)

Parameters:

    parameters['mw_pwr']    - microwave power, Hz
    parameters['mw_frq']    - microwave frequency offset from the free
                              electron frequency at the reference B0
                              field, Hz
    parameters['fields']    - a vector of magnetic field offsets from the
                              reference B0 field, Tesla
    parameters['rho0']      - equilibrium state at the reference B0 field
    parameters['coil']      - coil state vector or a horizontal stack thereof
    parameters['mw_oper']   - microwave irradiation operator
    parameters['ez_oper']   - Lz operator on the electrons
    parameters['method']    - 'backslash' to use scipy's sparse solver,
                              'gmres' to use ILU-preconditioned GMRES

    H - Hamiltonian matrix, received from context function
    R - relaxation superoperator, received from context function
    K - kinetics superoperator, received from context function

Output:

    dnp - an array of steady state expectation values for the
          states specified in parameters['coil'] at each of the
          fields supplied

Note: the relaxation superoperator should NOT be thermalized
      for this type of calculation.

Note: thermal equilibrium state and relaxation superoperator are
      assumed to be the same at all fields in the sweep - DO NOT
      USE with broad magnetic field sweep experiments.

Translated from dnp_field_scan.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dnp_field_scan.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import condest, parfor, spin


def _dnp_field_scan_algorithm(n, fields, L, b, coil, parameters):
    """One magnetic field offset."""

    # Calculate electron offset frequency
    omega = -fields[n] * spin('E')[1]

    # Add electron offset terms to the Liouvillian
    L_current = L + omega * parameters['ez_oper']

    # Get the steady state DNP
    if parameters['method'] == 'gmres':
        # Make sure L is sparse
        L_current = sps.csc_matrix(L_current)

        # Update the preconditioner
        ilu = spla.spilu(-1j * L_current, drop_tol=1e-6)
        M = spla.LinearOperator(L_current.shape, ilu.solve)

        # Run using preconditioned GMRES
        rho_ss, _ = spla.gmres(-1j * L_current, b, restart=10, rtol=1e-10, maxiter=len(parameters['rho0']), M=M)
        return coil.conj().T @ rho_ss

    elif parameters['method'] == 'backslash':
        if sps.issparse(L_current):
            # Run using scipy's sparse solver, ordering the columns on the pattern of A+A'
            # DIV: c2608cd69b90c675d913de
            rho_ss = spla.spsolve(-1j * sps.csc_matrix(L_current), b, permc_spec='MMD_AT_PLUS_A')

        else:
            # Run using scipy's sparse solver, with its default ordering, on a full Liouvillian
            rho_ss = spla.spsolve(-1j * sps.csc_matrix(L_current), b)
        return coil.conj().T @ rho_ss

    else:
        # Complain and bomb out
        raise ValueError('unknown solver.')


def dnp_field_scan(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> np.ndarray:
    """Magnetic field scan steady-state DNP experiment."""

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Damp the trace direction and check
    R_diag = R.diagonal() if sps.issparse(R) else np.diag(R)
    R = R.copy()
    if spin_system['bas']['formalism'] == 'sphten-liouv':
        # Unit state carries the trace
        R[0, 0] = -np.mean(np.abs(R_diag))

    elif spin_system['bas']['formalism'] == 'zeeman-liouv':
        # Trace direction is the stretched unit matrix
        dim = int(np.sqrt(R.shape[0]))
        u0 = sps.eye(dim, format='csc').reshape((dim**2, 1), order='F')
        R = R - (np.mean(np.abs(R_diag)) / dim) * (u0 @ u0.conj().T)

    # Refuse a Liouvillian the solvers below cannot be trusted on
    Rc = condest(R)
    if Rc > 1e9:
        raise ValueError('R must be non-singular.')
    if any(theory in spin_system['rlx']['theories'] for theory in ('redfield', 'naka-zwan')) and (
        Rc > 1 / spin_system['tols']['rlx_integration']
    ):
        raise ValueError('R acuracy too low, reduce spin_system.tols.rlx_integration')

    # Compose the Liouvillian
    L = H + 1j * R + 1j * K

    # Get coil dimensions
    coil = parameters['coil']
    if coil.ndim == 1:
        n_coils = 1
    else:
        n_coils = coil.shape[1]

    # Get the field offsets
    fields = np.asarray(parameters['fields']).ravel()

    # Preallocate the answer
    dnp = np.zeros((len(fields), n_coils), dtype=complex)

    # Add microwave terms to the Liouvillian
    L = L + 2 * np.pi * parameters['mw_pwr'] * parameters['mw_oper']

    # Add offset terms to the Liouvillian
    L = L - 2 * np.pi * parameters['mw_frq'] * parameters['ez_oper']

    # Precompute the right hand side
    b = R @ parameters['rho0']
    if sps.issparse(b):
        b = b.toarray()
    b = np.asarray(b).ravel()

    # Loop over the fields
    dnp_rows = parfor(_dnp_field_scan_algorithm, range(len(fields)), (fields, L, b, coil, parameters))

    # Collect the field rows into the answer
    for n in range(len(fields)):
        dnp[n, :] = dnp_rows[n]

    return dnp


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
    if 'mw_pwr' not in parameters:
        raise ValueError("microwave power should be specified in parameters['mw_pwr'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['mw_pwr']).dtype, np.number)
        or not np.isrealobj(parameters['mw_pwr'])
        or np.size(parameters['mw_pwr']) != 1
    ):
        raise ValueError("parameters['mw_pwr'] should be a real number.")
    if 'mw_frq' not in parameters:
        raise ValueError("microwave frequency should be specified in parameters['mw_frq'] variable.")
    elif (
        not np.issubdtype(np.asarray(parameters['mw_frq']).dtype, np.number)
        or not np.isrealobj(parameters['mw_frq'])
        or np.size(parameters['mw_frq']) != 1
    ):
        raise ValueError("parameters['mw_freq'] must be a real number.")
    if 'rho0' not in parameters:
        raise ValueError("thermal equilibrium state vector must be specified in parameters['rho0'] variable.")
    if 'coil' not in parameters:
        raise ValueError("one or more detection states must be specified in parameters['coil'] variable.")
    if 'mw_oper' not in parameters:
        raise ValueError("microwave irradiation operator must be specified in parameters['mw_oper'] variable.")
    if 'ez_oper' not in parameters:
        raise ValueError("electron Lz operator must be specified in parameters['ez_oper'] variable.")
    if 'fields' not in parameters:
        raise ValueError("magnetic field offsets must be specified in parameters['fields'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['fields']).dtype, np.number)
        or not np.isrealobj(parameters['fields'])
        or not (np.ndim(parameters['fields']) <= 1)
    ):
        raise ValueError("parameters['fields'] should be a vector of real numbers.")
    if 'method' not in parameters:
        raise ValueError("solver method must be specified in parameters['method'] variable.")
    if not isinstance(parameters['method'], str):
        raise ValueError("parameters['method'] should be a character string.")
