"""
Plots a user-specified number of the lowest energy levels of the system
as a function of the applied magnetic field. The energies are obtained
using the Arnoldi method.

Syntax:

    E, B0 = fieldscan_enlev(spin_system, parameters)

Parameters:

    parameters['fields']       - two-element list in Tesla,
                                 ordered as [from, to]

    parameters['npoints']      - number of points in the scan

    parameters['orientation']  - system orientation, three-element
                                 list containing Euler angles in
                                 radians, ordered as [alp, bet, gam]

    parameters['nstates']      - number of lowest energy states to
                                 solve for

Translated from fieldscan_enlev.m

MATLAB implementation author(s):

    e.suturina@bath.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fieldscan_enlev.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import (
    hamiltonian,
    assume,
    orientation,
    hz2icm,
    isnumeric,
    mlinspace,
    parfor,
    kfigure,
    kgrid,
    kxlabel,
    kylabel,
)


def _fieldscan_enlev_algorithm(n, B0, Hz, Hc, parameters):
    """One magnetic field point."""

    # Build the Hamiltonian
    H = B0[n] * Hz + Hc
    if sps.issparse(H):
        H = H.toarray()

    # Get level energies
    nstates = parameters['nstates']
    if nstates < H.shape[0]:
        # Use sparse eigenvalue solver for subset of eigenvalues
        H_sparse = sps.csc_matrix(H) if not sps.issparse(H) else H
        eigenvalues = spla.eigsh(H_sparse, k=nstates, which='SA', return_eigenvectors=False)
    else:
        eigenvalues = np.linalg.eigvalsh(H)[:nstates]

    # Sort level energies
    return np.sort(np.real(eigenvalues))


def fieldscan_enlev(spin_system: dict, parameters: dict) -> tuple[np.ndarray, np.ndarray]:
    """Compute energy levels as a function of applied magnetic field.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system dictionary.
    parameters : dict
        Experiment parameters dictionary (see module docstring).

    Returns
    -------
    E : ndarray
        Energy levels in cm^-1, shape (nstates, npoints).
    B0 : ndarray
        Magnetic field values in Tesla, shape (npoints,).
    """
    # Check consistency
    _grumble(spin_system, parameters)

    # Generate the field grid
    B0 = mlinspace(parameters['fields'][0], parameters['fields'][1], parameters['npoints'])

    # Zeeman Hamiltonian at the current orientation
    spin_system_z = assume(spin_system, 'labframe', 'zeeman')
    Hz, Qz = hamiltonian(spin_system_z, compute_aniso=True)
    Hz = Hz + orientation(Qz, parameters['orientation'])

    # Coupling Hamiltonian at the current orientation
    spin_system_c = assume(spin_system, 'labframe', 'couplings')
    Hc, Qc = hamiltonian(spin_system_c, compute_aniso=True)
    Hc = Hc + orientation(Qc, parameters['orientation'])

    # Preallocate energy level array
    nstates = parameters['nstates']
    E = np.zeros((nstates, len(B0)))

    # Loop over the fields
    E_columns = parfor(_fieldscan_enlev_algorithm, range(len(B0)), (B0, Hz, Hc, parameters))

    # Collect the level energies into the array
    for n in range(len(B0)):
        E[:, n] = E_columns[n]

    # Convert the energies to cm^-1
    E = hz2icm(E / (2 * np.pi))

    # Plot the energy levels
    energy_axes = kfigure().add_subplot(111)
    energy_axes.plot(B0, E.T, 'r-')
    kgrid(energy_axes)
    kxlabel('Magnetic field, Tesla', ax=energy_axes)
    kylabel('Energy, cm$^{-1}$', ax=energy_axes)

    return E, B0


def _grumble(spin_system: dict, parameters: dict) -> None:
    """Input validation for fieldscan_enlev."""
    if spin_system['bas']['formalism'] != 'zeeman-hilb':
        raise ValueError('this function is only available in zeeman-hilb formalism.')

    if 'fields' not in parameters:
        raise ValueError("magnetic field ranges must be specified in parameters['fields'] variable.")
    fields = parameters['fields']
    if (
        not isinstance(fields, (list, np.ndarray))
        or len(fields) != 2
        or not isnumeric(fields)
        or not np.isrealobj(fields)
        or np.ndim(fields) != 1
        or fields[0] >= fields[1]
    ):
        raise ValueError("parameters['fields'] must be a list with two elements in ascending order.")

    if spin_system['inter']['magnet'] != 1.0:
        raise ValueError('sys.magnet must be set to exactly 1 Tesla for this function to work.')

    if 'npoints' not in parameters:
        raise ValueError("the number of points must be specified in parameters['npoints'] field.")
    npoints = parameters['npoints']
    if not (isinstance(npoints, (int, np.integer)) and int(npoints) >= 1 and int(npoints) == npoints):
        raise ValueError("parameters['npoints'] must be a positive real integer.")

    if 'orientation' not in parameters:
        raise ValueError("system orientation must be specified in parameters['orientation'] field.")
    orient = parameters['orientation']
    if (
        not isinstance(orient, (list, np.ndarray))
        or len(orient) != 3
        or not isnumeric(orient)
        or not np.isrealobj(orient)
        or np.ndim(orient) != 1
    ):
        raise ValueError("parameters['orientation'] must be a list with three elements.")

    if 'nstates' not in parameters:
        raise ValueError("the number of states must be specified in parameters['nstates'] field.")
    nstates = parameters['nstates']
    if not (isinstance(nstates, (int, np.integer)) and int(nstates) >= 1 and int(nstates) == nstates):
        raise ValueError("parameters['nstates'] must be a positive real integer.")
