"""
Generates Hilbert space operators or Liouville space
superoperators from their human-readable descriptions.

This function supports three types of calls:

1. If operators is a string and spins is a string

                    operators='Lz'; spins='13C';

   the function returns the sum of the corresponding single-spin
   operators (Hilbert space) or superoperators (Liouville space)
   on all spins of that type. Valid labels for states in this
   type of call are 'E' (identity), 'Lz', 'Lx', 'Ly', 'L+', 'L-',
   'Tl,m' (irreducible spherical tensor, l and m are integers),
   'CTx', 'CTy', 'CTz', 'CT+', 'CT-' (central transition opera-
   tors in the Zeeman basis). Valid labels for spins are standard
   isotope names, as well as 'electrons', 'nuclei', and 'all'.

2. If operators is a string and spins is a list of integers

                    operators='Lz'; spins=[0, 1, 3];

   the function returns the sum of all single-spin operators
   (Hilbert space) or superoperators (Liouville space) for all
   spins with the specified numbers (0-based). Valid labels for
   operators are the same as in Item 1 above.

3. If operators is a list of strings and spins is a list of
   integers

                    operators=['Lz','L+']; spins=[0, 1];

   then a product operator (Hilbert space) or its superoperator
   (Liouville space) is produced. Valid labels for operators are
   the same as in Item 1 above.

In Liouville space calculations, operator_type can be set to:

            'left'  - produces left side product superoperator
            'right' - produces right side product superoperator
            'comm'  - produces commutation superoperator (default)
            'acomm' - produces anticommutation superoperator

In Hilbert space calculations operator_type parameter is ignored,
and the operator itself is always returned.

The fmt parameter refers to the format of the output: 'csc' returns
a scipy sparse matrix, 'xyz' returns a numpy array [rows, cols, vals].

Syntax:

    A = operator(spin_system, operators, spins, operator_type, fmt)

Parameters:

    spin_system   - Spinach spin system dictionary
    operators     - operator specification (str, list of str)
    spins         - spin specification (str, int list, list of int)
    operator_type - 'left', 'right', 'comm' (default), 'acomm'
    fmt           - 'csc' (default) or 'xyz'

Outputs:

    A - a CSC sparse matrix (default) or a numpy array with
        [rows, cols, vals] columns.

Notes: WARNING - a product of two commutation superoperators is NOT
       a commutation superoperator of a product. In Liouville space,
       you cannot generate single-spin superoperators and multiply
       them up.

Note: operator caching is supported, add 'op_cache' to
      sys['enable'] list to enable; make sure your scratch
      storage is fast.

Translated from operator.m

MATLAB implementation author(s):

    ledwards@cbs.mpg.de
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=operator.m

"""

from __future__ import annotations

import os
import time
import pickle
import numpy as np
import scipy.sparse as sps

from spintropy import human2opspec, superop, irr_sph_ten, hilb2liouv, lin2lm, md5_hash


def operator(
    spin_system: dict, operators: str | list[str], spins: str | list[int], operator_type: str = 'comm', fmt: str = 'csc'
) -> np.ndarray | sps.spmatrix:
    """Generates spin operators or superoperators from human-readable
    descriptions."""

    # Wrap a bare scalar spin index into a list
    if isinstance(spins, (int, np.integer)):
        spins = [int(spins)]

    # Check consistency
    _grumble(spin_system, operators, spins, operator_type, fmt)

    # Start the timer for caching decisions
    t_start = time.time()

    # Load the cache record if one exists
    # DIV: 2ade14a7727dfdba237f58
    filename = None
    if 'op_cache' in spin_system['sys'].get('enable', []):
        # Combine specification, isotopes, and basis hash
        op_hash = md5_hash(
            [operators, spins, operator_type, fmt, spin_system['comp']['iso_hash'], spin_system['bas']['basis_hash']]
        )

        # Generate the cache record name in the scratch directory
        filename = os.path.join(spin_system['sys']['scratch'], 'spinach_op_' + op_hash + '.pkl')

        # Check if the file exists
        if os.path.isfile(filename):
            # Try to use
            try:
                # Try to load
                with open(filename, 'rb') as fh:
                    A = pickle.load(fh)

                # Return on success
                return A

            except Exception:
                # Do not make a fuss on fail
                pass

    # Parse the human specification into Spinach notation
    opspecs, coeffs = human2opspec(spin_system, operators, spins)

    # Start a list for accumulation
    A_parts = [None] * len(opspecs)

    # Decide how to proceed
    formalism = spin_system['bas']['formalism']

    if formalism == 'sphten-liouv':
        # Build summation terms
        for n in range(len(opspecs)):
            # Get the superoperator
            A_parts[n] = superop(spin_system, opspecs[n], operator_type)

            # Promote to complex before a complex coefficient is applied
            # DIV: 2762bcbd2f185dce84220c
            if np.iscomplexobj(coeffs[n]) and A_parts[n].dtype != complex:
                A_parts[n] = A_parts[n].astype(complex)

            # Apply the coefficient
            A_parts[n][:, 2] = coeffs[n] * A_parts[n][:, 2]

    elif formalism in ('zeeman-wavef', 'zeeman-hilb', 'zeeman-liouv'):
        # Extract multiplicities for efficiency
        mults = spin_system['comp']['mults']

        # Build summation terms
        for n in range(len(opspecs)):
            # Start the Kronecker product with the coefficient
            B = sps.csc_matrix(np.array([[complex(coeffs[n])]]), dtype=complex)

            # Over particles
            for k in range(len(opspecs[n])):
                # Get state indices
                L, M = lin2lm(opspecs[n][k])

                # Get irreducible spherical tensors
                ist = irr_sph_ten(mults[k], int(L))

                # Update the Kronecker product
                B = sps.kron(B, ist[int(L - M)], format='csc')

            # Move to Liouville space if necessary
            if formalism == 'zeeman-liouv':
                B = hilb2liouv(B, operator_type)

            # Convert sparse array to XYZ indexing
            B_coo = B.tocoo()
            if B_coo.nnz > 0:
                rows = B_coo.row.astype(float)
                cols = B_coo.col.astype(float)
                vals = B_coo.data
                A_parts[n] = np.column_stack([rows, cols, vals])
            else:
                A_parts[n] = np.empty((0, 3), dtype=complex)

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism.')

    # XYZ format sum
    A = np.vstack(A_parts)

    # Convert to CSC format
    if fmt == 'csc':
        # Decide operator dimension
        if formalism == 'sphten-liouv':
            # As per the basis set specification
            matrix_dim = spin_system['bas']['basis'].shape[0]

        elif formalism in ('zeeman-wavef', 'zeeman-hilb'):
            # Entire Hilbert space
            matrix_dim = int(np.prod(spin_system['comp']['mults']))

        elif formalism == 'zeeman-liouv':
            # Entire Liouville space
            matrix_dim = int(np.prod(spin_system['comp']['mults'])) ** 2

        else:
            # Complain and bomb out
            raise ValueError('unknown formalism.')

        # Make a sparse matrix, making sure it is complex for later
        # DIV: 66dd5fee48f6beaa2f4d27
        A = sps.csc_matrix(
            (A[:, 2].astype(complex), (np.real(A[:, 0]).astype(int), np.real(A[:, 1]).astype(int))),
            shape=(matrix_dim, matrix_dim),
        )

    # Write the cache record if caching is beneficial
    # DIV: 9ff6dc2cf349286046cdeb
    elapsed = time.time() - t_start
    if 'op_cache' in spin_system['sys'].get('enable', []) and elapsed > 0.1:
        # Do not fight other workers
        if filename is not None and not os.path.isfile(filename):
            # Try to save
            try:
                with open(filename, 'wb') as fh:
                    pickle.dump(A, fh, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                # Do not make a fuss on fail
                pass

    return A


def _grumble(
    spin_system: dict, operators: str | list[str], spins: str | list[int], operator_type: str, fmt: str
) -> None:
    """Input validation for operator."""

    if 'bas' not in spin_system:
        raise ValueError('basis set information is missing, run basis() before calling this function.')

    # Check that operator/spin combination is valid
    is_str_str = isinstance(operators, str) and isinstance(spins, str)
    is_list_list = isinstance(operators, list) and isinstance(spins, list)
    is_str_numeric = isinstance(operators, str) and isinstance(spins, (list, np.ndarray)) and not isinstance(spins, str)
    if not (is_str_str or is_list_list or is_str_numeric):
        raise ValueError('invalid operator specification.')

    if isinstance(operators, list) and isinstance(spins, list):
        if len(operators) != len(spins):
            raise ValueError('spins and operators cell arrays should have the same number of elements.')

    if isinstance(operators, list):
        if not all(isinstance(op, str) for op in operators):
            raise ValueError('all elements of the operators cell array should be strings.')

    if isinstance(spins, (list, np.ndarray)) and not isinstance(spins, str):
        # Flatten for checking if it is a list of ints
        # from product operator call
        spin_vals = []
        if isinstance(spins, np.ndarray):
            flat = spins.ravel().tolist()
        else:
            flat = list(spins)

        for s in flat:
            if isinstance(s, (int, np.integer)):
                if s < 0:
                    raise ValueError('when numeric, spins must be a row of non-negative integers.')
                spin_vals.append(int(s))
            elif isinstance(s, float) and s == int(s) and s >= 0:
                spin_vals.append(int(s))
            else:
                raise ValueError('when numeric, spins must be a row of non-negative integers.')

        if len(spin_vals) != len(set(spin_vals)):
            raise ValueError('spin list must not have any repetitions.')

    if isinstance(spins, (list, tuple)) and len(spins) == 0:
        raise ValueError('spin list cannot be empty.')
    if isinstance(spins, str) and len(spins) == 0:
        raise ValueError('spin list cannot be empty.')
    if isinstance(spins, np.ndarray) and spins.size == 0:
        raise ValueError('spin list cannot be empty.')

    if not isinstance(operator_type, str):
        raise ValueError('operator_type must be a character string.')

    if not isinstance(fmt, str):
        raise ValueError('format must be a character string.')

    if fmt not in ('csc', 'xyz'):
        raise ValueError("format can be either 'csc' or 'xyz'.")


# It is nice to know that the computer understands the
# problem. But I would like to understand it too.
#
# Eugene Wigner
