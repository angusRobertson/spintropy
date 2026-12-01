"""
Generates Hilbert space density matrices and Liouville space state
vectors from their human-readable descriptions. Syntax:

    rho = state(spin_system, states, spins, method)

Parameters:

1. If states is a string and spins is a string

                     states='Lz'; spins='13C';

the function returns the sum of the corresponding single-spin densi-
ty matrices (Hilbert space) or state vectors (Liouville space) on
all spins of that type. Valid labels for states in this type of call
are 'E' (identity), 'Lz', 'Lx', 'Ly', 'L+', 'L-', 'Tl,m' (irreduci-
ble spherical tensor, l and m are integers), 'CTx', 'CTy', 'CTz',
'CT+','CT-' (central transition operators in the Zeeman basis). Va-
lid labels for spins are standard isotope names, as well as 'elect-
rons', 'nuclei', and 'all'.

2. If states is a string and spins is a list of integers

                     states='Lz'; spins=[0, 1, 3];

the function returns the sum of all single-spin density matrices
(Hilbert space) or state vectors (Liouville space) for all spins
with the specified numbers (0-based). Valid labels for states are
the same as in Item 1 above.

3. If states is a list of strings and spins is a list of integers:

                   states=['Lz', 'L+']; spins=[0, 1];

then a product state density matrix (Hilbert space) or state vector
(Liouville space) is produced. In the case above, Spinach will gene-
rate LzS+ density matrix in Hilbert space or its state vector in Li-
ouville space. Valid labels for operators are the same as in Item 1
above.

4. For wavefunction formalism, states must be specified as an array
   of projection quantum numbers on all spins; in that case only two
   arguments are needed, for example, in a ['1H', '1H', '14N'] system:

                  psi = state(spin_system, [-1/2, 1/2, 0])

Method argument has the following effect in sphten-liouv formalism:

   'cheap'  - the state vector is generated without
              normalisation. For very large spin sys-
              tems this is much faster

   'exact'  - exact state vector with correct normalisation,
              this is the default when the last argument is
              skipped in the function call

   'chem'   - the exact state vector weighted with the
              concentrations specified in inter['chem']['concs']
              field under chemical kinetics parameters

This option is ignored in zeeman-hilb and zeeman-liouv formalisms
because there are no cheap shortcuts and kinetics is not available.

Outputs:

    rho     - a Hilbert space density matrix or a Liouville
              space state vector

Translated from state.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    luke.edwards@ucl.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=state.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import human2opspec, isnumeric, operator, superop


def state(
    spin_system: dict,
    states: str | list[str] | np.ndarray | list | int | float | np.integer | np.floating,
    spins: str | list[int] | None = None,
    method: str = 'exact',
) -> np.ndarray | sps.spmatrix:
    """Generates Hilbert space density matrices and Liouville space
    state vectors from their human-readable descriptions."""

    # Normalize a bare integer spin to a list, so that state(sys, 'Lz', 1) works
    if isinstance(spins, (int, np.integer)):
        spins = [spins]

    # With a string state, a numeric row of spin indices is a list of them
    if (
        isinstance(states, str)
        and isinstance(spins, np.ndarray)
        and isnumeric(spins)
        and (spins.size == 1 or spins.ndim == 1 or (spins.ndim == 2 and spins.shape[0] == 1))
    ):
        spins = spins.ravel(order='F').tolist()

    # Check consistency
    _grumble(spin_system, states, spins, method)

    # Get the unit state
    formalism = spin_system['bas']['formalism']

    if formalism == 'sphten-liouv':
        # Unit population of T(0,0) state, normalisation is
        # such because prod(spin_system['comp']['mults']) can
        # become too large for double precision arithmetic
        basis_dim = spin_system['bas']['basis'].shape[0]
        unit = sps.csc_matrix(([1.0], ([0], [0])), shape=(basis_dim, 1))

    elif formalism == 'zeeman-liouv':
        # Stretched unit matrix, normalisation matched to
        # the Hilbert space because systems are small
        dim = np.prod(spin_system['comp']['mults']).item()
        unit = sps.eye(dim, format='csc')
        unit = unit.toarray().flatten(order='F').reshape(-1, 1)
        unit = sps.csc_matrix(unit)

    # Decide how to proceed
    if formalism == 'sphten-liouv':
        # Choose the state vector generation method
        if method == 'cheap':
            # Parse the specification
            opspecs, coeffs = human2opspec(spin_system, states, spins)

            # Compute correlation orders
            basis = spin_system['bas']['basis']
            correlation_orders = np.asarray(np.sum(basis.astype(bool), axis=1)).ravel()

            # Locate each operator in the basis
            indices = np.zeros(len(coeffs), dtype=int)
            for n in range(len(opspecs)):
                # Find states with the same correlation order
                possibilities = correlation_orders == np.count_nonzero(opspecs[n])

                # Pin down the required state
                for k in np.nonzero(opspecs[n])[0]:
                    col_k = np.asarray(basis[:, k].toarray()).ravel() if sps.issparse(basis) else basis[:, k]
                    possibilities = np.logical_and(possibilities, col_k == opspecs[n][k])

                # Double-check
                if np.count_nonzero(possibilities) > 1:
                    raise ValueError('basis descriptor ambiguity detected.')
                elif np.count_nonzero(possibilities) < 1:
                    raise ValueError('the requested state is not present in the basis.')

                # Locate the state
                indices[n] = np.nonzero(possibilities)[0][0]

            # Assemble the state vector
            nrows = basis.shape[0]
            rho = sps.csc_matrix((coeffs, (indices, np.zeros(len(indices), dtype=int))), shape=(nrows, 1))

        elif method == 'exact':
            # Apply a left side product superoperator to the unit state
            rho = operator(spin_system, states, spins, 'left') * unit

        elif method == 'chem':
            # Parse the specification
            opspecs, coeffs = human2opspec(spin_system, states, spins)

            # Preallocate the state vector
            basis_dim = spin_system['bas']['basis'].shape[0]
            rho = sps.csc_matrix((basis_dim, 1))

            # Get the basis dimension
            matrix_dim = basis_dim

            # Sum the states with concentrations
            for n in range(len(opspecs)):
                # Identify active spins
                active_spins = np.nonzero(opspecs[n])[0]

                # Find out which chemical species they are in
                n_species = len(spin_system['chem']['parts'])
                species = np.ones(n_species, dtype=bool)
                for k in range(len(active_spins)):
                    for s in range(n_species):
                        if active_spins[k] not in spin_system['chem']['parts'][s]:
                            species[s] = False

                # Check state validity
                if np.count_nonzero(species) != 1:
                    raise ValueError('the spin state requested crosses chemical species boundaries.')

                # Adjust the coefficient
                species_idx = np.nonzero(species)[0][0]
                conc = np.asarray(spin_system['chem']['concs']).ravel(order='F')[species_idx]
                coeffs[n] = coeffs[n] * conc

                # Get the operator
                A_xyz = superop(spin_system, opspecs[n], 'left')
                A = sps.csc_matrix(
                    (A_xyz[:, 2], (A_xyz[:, 0].astype(int), A_xyz[:, 1].astype(int))), shape=(matrix_dim, matrix_dim)
                )

                # Get the state vector
                rho = rho + coeffs[n] * A * unit

        else:
            # Complain and bomb out
            raise ValueError('unknown state generation method.')

    elif formalism == 'zeeman-liouv':
        # Apply a left side product superoperator to the unit state
        rho = operator(spin_system, states, spins, 'left') * unit

    elif formalism == 'zeeman-hilb':
        # Generate a Hilbert space operator
        rho = operator(spin_system, states, spins)

    elif formalism == 'zeeman-wavef':
        # Start the wavefunction
        psi = np.array([1.0])

        # Read the states by linear index, down the columns
        states_arr = np.asarray(states, dtype=float).ravel(order='F')

        # Loop over spins
        for n in range(spin_system['comp']['nspins']):
            # Find out the multiplicity and spin
            current_mult = spin_system['comp']['mults'][n]
            current_spin = (current_mult - 1) / 2.0

            # Find out which level we are in
            levels = np.arange(-current_spin, current_spin + 1)[::-1]
            current_psi = (levels == states_arr[n]).astype(float)

            # Kronecker the spin in
            psi = np.kron(psi, current_psi)

        # Adapt to the output
        rho = psi.reshape(-1, 1)

    else:
        # Complain and bomb out
        raise ValueError('unknown formalism specification.')

    return rho


def _grumble(
    spin_system: dict,
    states: str | list[str] | np.ndarray | list | int | float | np.integer | np.floating,
    spins: str | list[int] | None,
    method: str,
) -> None:
    """Input validation for state."""

    # Check the formalism
    if ('bas' not in spin_system) or ('formalism' not in spin_system['bas']):
        raise ValueError('basis set information is missing, run basis() before calling this function.')
    if not isinstance(spin_system['bas']['formalism'], str):
        raise ValueError('formalism specification must be a character string.')
    if spin_system['bas']['formalism'] not in ('zeeman-hilb', 'zeeman-liouv', 'sphten-liouv', 'zeeman-wavef'):
        raise ValueError('unknown formalism specification.')

    # Check method
    if not isinstance(method, str):
        raise ValueError('method must be a character string.')
    elif method not in ('cheap', 'exact', 'chem'):
        raise ValueError('unknown method specification.')

    # Determine input types
    states_is_str = isinstance(states, str)
    states_is_list = isinstance(states, list)
    states_is_numeric = isinstance(states, (np.ndarray, int, float, np.integer, np.floating)) and not isinstance(
        states, bool
    )

    spins_is_str = isinstance(spins, str)
    spins_is_list = isinstance(spins, list)
    spins_is_none = spins is None

    # For numeric states (wavefunction case), check if it is a numeric array
    if states_is_list and len(states) > 0 and not isinstance(states[0], str):
        states_is_numeric = True
        states_is_list = False

    # Make sure state specification is valid
    valid = False
    # Case 1: both strings
    if states_is_str and spins_is_str:
        valid = True
    # Case 2: string states, list of int spins
    if states_is_str and spins_is_list:
        valid = True
    # Case 3: list of string states, list of int spins
    if states_is_list and spins_is_list:
        valid = True
    # Case 4: numeric states, no spins (wavefunction)
    if states_is_numeric and spins_is_none:
        valid = True

    if not valid:
        raise ValueError('invalid state specification.')

    # Check numeric states (wavefunction case)
    if states_is_numeric:
        states_arr = np.asarray(states, dtype=float)
        if states_arr.size != spin_system['comp']['nspins']:
            raise ValueError('len(states) must match number of spins in the system.')
        if np.any(np.mod(states_arr, 0.5) != 0):
            raise ValueError('spin projection numbers must be integer or half-integer.')
        spin_qn = (np.asarray(spin_system['comp']['mults'], dtype=float).ravel(order='F') - 1) / 2
        states_flat = states_arr.ravel(order='F')
        if np.any(np.abs(states_flat) > spin_qn) or np.any(np.mod(states_flat + spin_qn, 1) != 0):
            raise ValueError('each projection quantum number must be an allowed level of its spin.')

    # Check list-of-strings states with list spins
    if states_is_list and spins_is_list:
        if len(states) != len(spins):
            raise ValueError('spins and operators lists should have the same number of elements.')

    # Check all elements in list-of-strings are strings
    if states_is_list and not states_is_numeric:
        if not all(isinstance(s, str) for s in states):
            raise ValueError('all elements of the operators list should be strings.')

    # Check numeric spins list
    if spins_is_list:
        if len(spins) == 0:
            raise ValueError('when a list, spin list cannot be empty.')
        for s in spins:
            if not isinstance(s, (int, np.integer)) or s < 0:
                raise ValueError('when a list, spins must contain non-negative integers.')
        if len(spins) != len(set(spins)):
            raise ValueError('spin list must not have any repetitions.')


# Aggressive public displays of virtue are where
# the morally deplorable hide.
#
# Milo Yiannopoulos
