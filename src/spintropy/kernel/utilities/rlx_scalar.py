"""
Scalar relaxation superoperator using Redfield theory. Syntax:

    R = rlx_scalar(spin_system, H0, H1, tau_c_array)

Parameters:

    H0 - background Hamiltonian

    H1 - the stochastically modulated interaction operator
         multiplied by its root mean square modulation depth

    tau_c_array - a list of [weight, tau_c] pairs giving weights
                  of the exponential components of the correlation
                  function and the associated correlation times,
                  e.g. [[1.0, 1e-12]]

Outputs:

    R  - relaxation superoperator, a negative definite matrix

Note: if H1(t) has a non-zero time or ensemble average value,
      that average must be subtracted out and placed into H0

Translated from rlx_scalar.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rlx_scalar.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import clean_up, expmint


def rlx_scalar(
    spin_system: dict, H0: np.ndarray | sps.spmatrix, H1: np.ndarray | sps.spmatrix, tau_c_array: list
) -> np.ndarray | sps.spmatrix:
    """Scalar relaxation superoperator using Redfield theory."""

    # Check consistency
    _grumble(H0, H1, tau_c_array)

    # Get the output started
    # DIV: 60dc5ac70289a0bce7aded
    R = sps.csc_matrix(H0.shape) if sps.issparse(H0) else np.zeros(H0.shape, dtype=complex)

    # Loop over correlation function components
    for component in tau_c_array:
        # Read integer or complex storage as the doubles a caller wrote
        component_array = np.asarray(component)
        if component_array.dtype.kind in 'iuc':
            component = component_array.real.astype(float).tolist()

        # Extract component weight and correlation time
        weight = component[0]
        tau_c = component[1]

        # Ignore insignificant components
        if weight != 0 and tau_c != 0:
            # Set the upper integration limit according
            # to the accuracy goal
            upper_limit = 2 * tau_c * np.log(1 / spin_system['tols']['rlx_integration'])

            # Remove inconsequential non-zeroes from a copy of H0
            h0_clean = clean_up(spin_system, H0, 1e-2 / upper_limit)

            # Take the integral using the auxiliary matrix
            # exponential technique
            if sps.issparse(h0_clean):
                shift = (1j / tau_c) * sps.eye(
                    h0_clean.shape[0],
                    format='csc',
                )
            else:
                shift = (1j / tau_c) * np.eye(h0_clean.shape[0])

            H1_dag = H1.conj().T
            R = R - weight * H1 @ expmint(spin_system, h0_clean, H1_dag, h0_clean + shift, upper_limit)

    # A sparse matrix minus a dense array is an np.matrix, and the result is a plain array
    if isinstance(R, np.matrix):
        R = np.asarray(R)

    return R


def _grumble(H0: np.ndarray | sps.spmatrix, H1: np.ndarray | sps.spmatrix, tau_c_array: list) -> None:
    """Consistency enforcement for rlx_scalar."""

    for name, mat in [('H0', H0), ('H1', H1)]:
        # Check that the operand is a numeric matrix
        if not (isinstance(mat, np.ndarray) or sps.issparse(mat)) or not np.issubdtype(mat.dtype, np.number):
            raise ValueError('H0 and H1 must be Hermitian square matrices.')
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError('H0 and H1 must be Hermitian square matrices.')
        # Check that the matrix is exactly Hermitian, keeping a sparse matrix sparse
        if sps.issparse(mat):
            is_hermitian = (mat != mat.conj().T).nnz == 0
        else:
            is_hermitian = np.array_equal(mat, mat.conj().T)
        if not is_hermitian:
            raise ValueError('H0 and H1 must be Hermitian square matrices.')

    if H0.shape != H1.shape:
        raise ValueError('H0 and H1 must have the same dimension.')

    # DIV: eabb25170a17e30909dfb0
    if not isinstance(tau_c_array, list):
        raise ValueError('tau_c_array must be a list of [weight, tau_c] pairs.')

    for component in tau_c_array:
        if not isinstance(component, (list, np.ndarray)):
            raise ValueError('tau_c_array must be a list of [weight, tau_c] pairs.')
        # Read the component as the array a caller wrote
        try:
            component_array = np.asarray(component)
        except ValueError as refusal:
            raise ValueError('tau_c_array must be a list of [weight, tau_c] pairs.') from refusal
        # Check that the component is a numeric vector of two elements
        # DIV: d5b1ee96b4b959daceaff6
        if component_array.dtype.kind not in 'iufc' or component_array.ndim != 1 or component_array.size != 2:
            raise ValueError('tau_c_array must be a list of [weight, tau_c] pairs.')
        # DIV: db010df248c087d7b5f526
        if not np.all(np.isreal(component_array)):
            raise ValueError('tau_c_array must be a list of [weight, tau_c] pairs.')
        if component_array.real[1] < 0:
            raise ValueError('correlation times in tau_c_array must be non-negative.')


# The dumbest rabbit is the one who thinks that, if he
# behaves himself, the wolves would not eat him.
#
# A Russian saying
