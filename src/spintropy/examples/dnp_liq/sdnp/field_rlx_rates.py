"""
The nuclear and cross-relaxation rates at one magnet field: the parfor loop
body of the field scan in scalar_dnp.

The examples cannot hold this function themselves. A runner may exec an
example into a bare dict that never enters sys.modules, so a def in it has
no importable qualified name and parfor() cannot pickle it out to a worker.

The loop fills two arrays per iteration, R1n[n] and Rx[n], so the body
returns a two-element tuple in that order and the call site splits the
collected list into the two arrays it preallocates. There is no fold here
and no reduction variable.

The body reads matrix elements of the relaxation superoperator directly. It
builds no Hamiltonian, no thermal equilibrium state and runs no evolution,
which is what separates it from every other dnp_liq loop body.

Syntax:

    r1n_n, rx_n = field_rlx_rates(n, sys, b_vector, inter, bas)

Parameters:

    n        - index of the magnet field in
               b_vector

    sys      - spin system specification;
               shallow-copied before the mag-
               net field is set

    b_vector - magnet field grid, Tesla

    inter    - interaction specification

    bas      - basis specification

Outputs:

    r1n_n    - nuclear relaxation rate at this
               field, Hz

    rx_n     - cross-relaxation rate at this
               field, Hz

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import basis, create, relaxation, state


def field_rlx_rates(n, sys, b_vector, inter, bas):
    """
    Nuclear and cross-relaxation rates at one magnet field.

    Parameters
    ----------
    n : int
        Index of the magnet field in ``b_vector``.

    sys : dict
        Spin system specification. It is shallow-copied here and
        never modified in place.

    b_vector : ndarray
        Magnet field grid in Tesla.

    inter : dict
        Interaction specification.

    bas : dict
        Basis specification.

    Returns
    -------
    r1n_n : float
        Nuclear relaxation rate at this field, in Hz.

    rx_n : float
        Cross-relaxation rate at this field, in Hz.
    """

    # Localise and set the magnet field
    # KEEP: 42c8db56f25cba205a55ab
    locsys = dict(sys)
    locsys['magnet'] = b_vector[n]

    # Run Spinach housekeeping
    spin_system = create(locsys, inter)
    spin_system = basis(spin_system, bas)

    # Get the relaxation superoperator
    R = relaxation(spin_system)

    # Get and normalise the states of interest
    # KEEP: fc8816e8d4d526a3092608
    Nz = state(spin_system, 'Lz', '13C')
    Nz_dense = Nz.toarray() if sps.issparse(Nz) else np.asarray(Nz)
    Nz = Nz / np.linalg.norm(Nz_dense, 2)
    Ez = state(spin_system, 'Lz', 'E')
    Ez_dense = Ez.toarray() if sps.issparse(Ez) else np.asarray(Ez)
    Ez = Ez / np.linalg.norm(Ez_dense, 2)

    # Extract the relaxation rates
    # KEEP: 897adf7afecd68f50fc9a4
    result_Nz = Nz.conj().T @ R @ Nz
    if sps.issparse(result_Nz):
        result_Nz = result_Nz.toarray()
    r1n_n = np.real(np.asarray(result_Nz).item())

    result_Ez = Nz.conj().T @ R @ Ez
    if sps.issparse(result_Ez):
        result_Ez = result_Ez.toarray()
    rx_n = np.real(np.asarray(result_Ez).item())

    return r1n_n, rx_n
