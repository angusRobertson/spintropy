"""
Z magnetization of the sample as a function of magnetic field in a
finite-speed magnetic field sweep experiment.

Syntax:

    fields, z_magn = fieldscan_magn(spin_system, parameters)

Parameters:

    parameters['fields']       - two-element list in Tesla,
                                 ordered as [from, to]

    parameters['npoints']      - number of points in the scan

    parameters['orientation']  - system orientation, three-element
                                 list containing Euler angles in
                                 radians, ordered as [alp, bet, gam]

    parameters['sweep_time']   - sweep time, seconds

    parameters['nstates']      - (optional) number of lowest energy
                                 states to use for the effective
                                 Hamiltonian in the time domain

Outputs:

    fields - magnetic fields in Tesla at each point in time

    z_magn - total sample magnetisation at each point in time

Note: this function requires Hilbert space formalism.

Translated from fieldscan_magn.m

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fieldscan_magn.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import hamiltonian, assume, orientation, gtensorof, operator, hdot, equilibrium, propagator, euler2dcm


def fieldscan_magn(spin_system: dict, parameters: dict) -> tuple[np.ndarray, np.ndarray]:
    """Z magnetization as a function of magnetic field in a sweep experiment.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.
    parameters : dict
        Experiment parameters dictionary (see module docstring).

    Returns
    -------
    fields : ndarray
        Magnetic field values in Tesla, shape (npoints,).
    z_magn : ndarray
        Total sample Z magnetization at each point, shape (npoints,).
    """
    # Check consistency
    _grumble(spin_system, parameters)

    # Take the point and state counts as integers, which whole-number floats pass the check as
    npoints = int(parameters['npoints'])
    nstates = int(parameters['nstates']) if 'nstates' in parameters else None

    # Get the rotation matrix
    R = euler2dcm(np.asarray(parameters['orientation']))

    # Get total magnetic moment operator
    nspins = spin_system['comp']['nspins']
    problem_dim = int(np.prod(spin_system['comp']['mults']))
    mz = sps.csc_matrix((problem_dim, problem_dim))
    for n in range(nspins):
        # Get the rotated g-tensor
        g = R @ gtensorof(spin_system, n) @ R.T

        # Build elementary operators
        Sp = operator(spin_system, ['L+'], [n])
        Sm = Sp.conj().T
        Sx_op = (Sp + Sm) / 2
        Sy_op = (Sp - Sm) / 2j
        Sz_op = -1j * (Sx_op @ Sy_op - Sy_op @ Sx_op)

        # Build magnetic moment operator
        mz = mz - g[2, 0] * Sx_op - g[2, 1] * Sy_op - g[2, 2] * Sz_op

    # Generate the field grid
    fields = np.linspace(parameters['fields'][0], parameters['fields'][1], npoints)

    # Zeeman Hamiltonian
    spin_system_z = assume(spin_system, 'labframe', 'zeeman')
    Hz, Qz = hamiltonian(spin_system_z, compute_aniso=True)

    # Coupling Hamiltonian
    spin_system_c = assume(spin_system, 'labframe', 'couplings')
    Hc, Qc = hamiltonian(spin_system_c, compute_aniso=True)

    # Thermal equilibrium at the starting field
    rho = equilibrium(
        spin_system,
        parameters['fields'][0] * Hz + Hc,
        _scale_and_add(parameters['fields'][0], Qz, Qc),
        parameters['orientation'],
    )
    if sps.issparse(rho):
        rho_trace = rho.diagonal().sum()
    else:
        rho_trace = np.trace(rho)
    rho = rho / rho_trace

    # Preallocate the answer
    z_magn = np.zeros(len(fields), dtype=complex)

    # Hamiltonians at the current orientation
    Hz = Hz + orientation(Qz, parameters['orientation'])
    Hc = Hc + orientation(Qc, parameters['orientation'])

    # Project into the active space
    if nstates is not None:
        H_mean = np.mean(fields) * Hz + Hc
        if sps.issparse(H_mean):
            _, V = spla.eigsh(H_mean, k=nstates, which='SA')
        else:
            eigvals, eigvecs = np.linalg.eigh(H_mean if isinstance(H_mean, np.ndarray) else H_mean.toarray())
            V = eigvecs[:, :nstates]
        Hz = V.conj().T @ Hz @ V
        Hc = V.conj().T @ Hc @ V
        rho = V.conj().T @ rho @ V
        mz = V.conj().T @ mz @ V

    # Time stepping
    dt = parameters['sweep_time'] / (npoints - 1)

    # Evolution and acquisition
    for n in range(npoints):
        # Compute the observable
        z_magn[n] = hdot(rho, mz)

        # Compute the propagator
        P = propagator(spin_system, fields[n] * Hz + Hc, dt)

        # Apply the propagator
        rho = P @ rho @ P.conj().T

    # Discard the imaginaries
    z_magn = np.real(z_magn)

    return fields, z_magn


def _scale_and_add(
    a: int | float | np.integer | np.floating,
    X: list | np.ndarray | sps.spmatrix,
    Y: list | np.ndarray | sps.spmatrix,
) -> list | np.ndarray | sps.spmatrix:
    """Computes a*X+Y one matrix at a time for nested lists of identical topology."""

    # Recurse into the nested lists
    if isinstance(X, list) and isinstance(Y, list):
        if len(X) != len(Y):
            raise ValueError('cell arrays must have the same topology.')
        return [_scale_and_add(a, x, y) for x, y in zip(X, Y)]

    # Refuse a list paired with a matrix
    if isinstance(X, list) or isinstance(Y, list):
        raise ValueError('cell arrays must have the same topology.')

    # Scale and add the matrices
    return a * X + Y


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Input validation for fieldscan_magn."""
    if spin_system['bas']['formalism'] != 'zeeman-hilb':
        raise ValueError('this function is only available in zeeman-hilb formalism.')
    if 'fields' not in parameters:
        raise ValueError("magnetic field ranges must be specified in parameters['fields'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['fields']).dtype, np.number)
        or not np.isrealobj(parameters['fields'])
        or not (np.ndim(parameters['fields']) <= 1)
        or np.size(parameters['fields']) != 2
        or np.ravel(parameters['fields'])[0] >= np.ravel(parameters['fields'])[1]
    ):
        raise ValueError("parameters['fields'] must be a row vector with two elements in ascending order.")
    if 'npoints' not in parameters:
        raise ValueError("the number of points must be specified in parameters['npoints'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['npoints']).dtype, np.number)
        or not np.isrealobj(parameters['npoints'])
        or np.size(parameters['npoints']) != 1
        or np.mod(parameters['npoints'], 1) != 0
        or np.asarray(parameters['npoints']) < 2
    ):
        raise ValueError("parameters['npoints'] must be a real integer greater than 1.")
    if 'orientation' not in parameters:
        raise ValueError("system orientation must be specified in parameters['orientation'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['orientation']).dtype, np.number)
        or not np.isrealobj(parameters['orientation'])
        or not (np.ndim(parameters['orientation']) <= 1)
        or np.size(parameters['orientation']) != 3
    ):
        raise ValueError("parameters['field'] must be a row vector with three elements.")
    if 'sweep_time' not in parameters:
        raise ValueError("sweep time must be specified in parameters['sweep_time'] field.")
    if (
        not np.issubdtype(np.asarray(parameters['sweep_time']).dtype, np.number)
        or not np.isrealobj(parameters['sweep_time'])
        or np.size(parameters['sweep_time']) != 1
        or np.asarray(parameters['sweep_time']) <= 0
    ):
        raise ValueError("parameters['sweep_time'] must be a positive real number.")
    if 'nstates' in parameters:
        if (
            not np.issubdtype(np.asarray(parameters['nstates']).dtype, np.number)
            or not np.isrealobj(parameters['nstates'])
            or np.size(parameters['nstates']) != 1
            or np.mod(parameters['nstates'], 1) != 0
            or np.asarray(parameters['nstates']) < 1
        ):
            raise ValueError("parameters['nstates'] must be a positive real integer.")
