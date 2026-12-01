"""
Converts user-friendly descriptions of spin states and operators into the
formal description (opspec) used by the Spinach kernel. Syntax:

      opspecs, coeffs = human2opspec(spin_system, operators, spins)

Parameters:

1. If both inputs are strings

      opspecs, coeffs = human2opspec(spin_system, 'Lz', '13C')

   the function returns a list of single-spin opspecs for all spins with the
   specified name. In the example above, the list of Lz operator specifica-
   tions for all 13C nuclei in the system would be returned. Valid labels for
   states in this type of call are 'E' (identity), 'Lz', 'Lx', 'Ly', 'L+',
   'L-', 'Tl,m' (irreducible spherical tensor, l and m are integers), 'CTx',
   'CTy', 'CTz', 'CT+','CT-' (central transition operators in the Zeeman ba-
   sis). Valid labels for spins are standard isotope names, as well as 'elec-
   trons', 'nuclei', and 'all'.

2. If one input is a string and the other is a list of integers

      opspecs, coeffs = human2opspec(spin_system, 'Lz', [0, 1, 3])

   the function returns a list of single-spin opspecs for all spins with the
   specified number (0-based). Valid labels for operators are the same as in
   Item 1 above.

3. If the two inputs are a list of strings and a list of integers, a product
   operator specification is produced

      opspecs, coeffs = human2opspec(spin_system, ['Lz', 'Ly'], [0, 1])

   would return the Lz(x)Ly product operator specification with Lz on spin 0
   and Ly on spin 1. Valid labels for operators are the same as in Item 1.

   Cavities, lattices and transmons take a different set of labels: 'E'
   (identity), 'BL<n>' (bosonic energy level projector, n counting up from
   the vacuum) and any product of 'C' (creation), 'A' (annihilation) and
   'N' (population number), for example 'CCAA'.

Outputs:

   opspecs    - Spinach operator specification: a list of numpy arrays
                specifying which operator enters the Kronecker product
                for which spin.

   coeffs     - numpy array of coefficients with which each of the
                Kronecker products enters the overall sum.

Notes: direct calls to this function are not necessary, use operator() and
       state() functions instead.

Translated from human2opspec.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=human2opspec.m

"""

from __future__ import annotations

import re
import numpy as np

from spintropy import lm2lin, ct2ist, enlev2ist, bos2ist


def human2opspec(
    spin_system: dict,
    operators: str | list[str],
    spins: str | list[int] | np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Converts human-readable operator/state descriptions into formal
    opspec arrays used by the Spinach kernel.

    Parameters
    ----------
    spin_system : dict
        Spinach system description dictionary containing at minimum
        spin_system['comp']['nspins'], spin_system['comp']['isotopes'],
        spin_system['comp']['types'] and spin_system['comp']['mults'].

    operators : str or list of str
        Operator label(s). When a string, specifies a single operator
        type. When a list, specifies one operator per spin in a product
        operator.

    spins : str or list/numpy.ndarray of int or list of int
        Spin specification. When a string, specifies a spin type name
        (e.g. '1H', '13C', 'electrons', 'nuclei', 'all'). When a
        list/array of integers, specifies 0-based spin numbers. When
        a list in the product operator call, each element is a 0-based
        spin number.

    Returns
    -------
    opspecs : list of numpy.ndarray
        List of integer row vectors, each specifying which operator
        enters the Kronecker product for which spin.

    coeffs : numpy.ndarray
        Array of coefficients with which each Kronecker product enters
        the overall sum.
    """

    # Wrap a bare scalar spin index into a list, so that it takes the list branch
    # DIV: 0daba04cb2e53e1b9e0bee
    if isinstance(spins, (int, np.integer)):
        spins = [int(spins)]

    # Check input validity
    _grumble(operators, spins)

    # String operator, string spin specification -- returns a sum
    if isinstance(operators, str) and isinstance(spins, str):
        # Parse the specification
        if spins == 'all':
            # Use all spins in the system
            spin_numbers = list(range(spin_system['comp']['nspins']))

        elif spins == 'electrons':
            # Include electrons of any multiplicity
            spin_numbers = [i for i, iso in enumerate(spin_system['comp']['isotopes']) if iso.startswith('E')]

        elif spins == 'nuclei':
            # Include non-electrons
            spin_numbers = [i for i, iso in enumerate(spin_system['comp']['isotopes']) if not iso.startswith('E')]

        else:
            # Count specific spins
            spin_numbers = [i for i, iso in enumerate(spin_system['comp']['isotopes']) if iso == spins]

        # Bomb out if the list of spins is empty
        if len(spin_numbers) == 0:
            raise ValueError('no such spins in the system.')

        # Preallocate descriptor arrays
        all_opspecs = []
        all_coeffs = []

        # Run recursive calls
        for sn in spin_numbers:
            os, cf = human2opspec(spin_system, [operators], [sn])
            all_opspecs.extend(os)
            all_coeffs.append(cf)

        # Concatenate descriptor arrays and return
        coeffs = np.concatenate(all_coeffs)

        return all_opspecs, coeffs

    # String operator, numeric spin list -- returns a sum
    elif isinstance(operators, str) and _is_numeric_list(spins):
        # Preallocate descriptor arrays
        all_opspecs = []
        all_coeffs = []

        # Run recursive calls
        for sn in spins:
            os, cf = human2opspec(spin_system, [operators], [sn])
            all_opspecs.extend(os)
            all_coeffs.append(cf)

        # Concatenate descriptor arrays and return
        coeffs = np.concatenate(all_coeffs)

        return all_opspecs, coeffs

    # List operator, list spin specification -- returns a product operator
    elif isinstance(operators, list) and isinstance(spins, list):
        nspins = spin_system['comp']['nspins']

        # Start with an empty opspec and a unit coefficient
        opspecs = np.zeros((1, nspins), dtype=int)
        coeffs = np.array([1.0], dtype=complex)

        # Parse operator type
        for n in range(len(operators)):
            # Current spin index and operator label
            spin_idx = spins[n]
            op = operators[n]

            # Different for spins and bosons
            particle_type = spin_system['comp']['types'][spin_idx]

            if particle_type == 'S':
                # Operator type
                if op == 'E':
                    # Unit operator
                    opspecs[:, spin_idx] = 0

                elif op == 'L+':
                    # Raising operator
                    opspecs[:, spin_idx] = 1

                    # T(1,+1) coefficient
                    coeffs = -np.sqrt(2) * coeffs

                elif op == 'L-':
                    # Lowering operator
                    opspecs[:, spin_idx] = 3

                    # T(1,-1) coefficient
                    coeffs = np.sqrt(2) * coeffs

                elif op == 'Lx':
                    # X projection operator: (Lp+Lm)/2
                    opspecs_a = opspecs.copy()
                    opspecs_a[:, spin_idx] = 1
                    opspecs_b = opspecs.copy()
                    opspecs_b[:, spin_idx] = 3
                    opspecs = np.vstack([opspecs_a, opspecs_b])
                    coeffs = np.kron(np.array([-np.sqrt(2), np.sqrt(2)]) / 2, coeffs)

                elif op == 'Ly':
                    # Y projection operator: (Lp-Lm)/2i
                    opspecs_a = opspecs.copy()
                    opspecs_a[:, spin_idx] = 1
                    opspecs_b = opspecs.copy()
                    opspecs_b[:, spin_idx] = 3
                    opspecs = np.vstack([opspecs_a, opspecs_b])
                    coeffs = np.kron(np.array([-np.sqrt(2), -np.sqrt(2)]) / 2j, coeffs)

                elif op == 'Lz':
                    # Z projection operator
                    opspecs[:, spin_idx] = 2

                elif op == 'CTx':
                    # Sx generator for the central transition in the Zeeman basis
                    ct_states, ct_coeffs = ct2ist(spin_system['comp']['mults'][spin_idx], 'x')
                    opspecs, coeffs = _expand_ist(opspecs, coeffs, ct_states, ct_coeffs, spin_idx)

                elif op == 'CTy':
                    # Sy generator for the central transition in the Zeeman basis
                    ct_states, ct_coeffs = ct2ist(spin_system['comp']['mults'][spin_idx], 'y')
                    opspecs, coeffs = _expand_ist(opspecs, coeffs, ct_states, ct_coeffs, spin_idx)

                elif op == 'CTz':
                    # Sy generator for the central transition in the Zeeman basis
                    ct_states, ct_coeffs = ct2ist(spin_system['comp']['mults'][spin_idx], 'z')
                    opspecs, coeffs = _expand_ist(opspecs, coeffs, ct_states, ct_coeffs, spin_idx)

                elif op == 'CT+':
                    # Raising operator for the central transition in the Zeeman basis
                    ct_states, ct_coeffs = ct2ist(spin_system['comp']['mults'][spin_idx], '+')
                    opspecs, coeffs = _expand_ist(opspecs, coeffs, ct_states, ct_coeffs, spin_idx)

                elif op == 'CT-':
                    # Lowering operator for the central transition in the Zeeman basis
                    ct_states, ct_coeffs = ct2ist(spin_system['comp']['mults'][spin_idx], '-')
                    opspecs, coeffs = _expand_ist(opspecs, coeffs, ct_states, ct_coeffs, spin_idx)

                else:
                    # Irreducible spherical tensor
                    if op.startswith('T'):
                        # Validate the irreducible spherical tensor specification
                        if not re.match(r'^T[+\-]?\d+,[+\-]?\d+$', op):
                            raise ValueError('unrecognized operator or state specification.')

                        # Extract the IST quantum numbers
                        match = re.match(r'^T([+\-]?\d+),([+\-]?\d+)$', op)
                        l_val = int(match.group(1))
                        m_val = int(match.group(2))

                        # Validate the IST quantum numbers
                        mult = spin_system['comp']['mults'][spin_idx]
                        if (
                            l_val < 0
                            or abs(m_val) > l_val
                            or l_val % 1 != 0
                            or m_val % 1 != 0
                            or lm2lin(l_val, m_val) + 1 > mult**2
                        ):
                            raise ValueError('invalid irreducible spherical tensor indices.')

                        # Write the specification
                        opspecs[:, spin_idx] = lm2lin(l_val, m_val)
                        coeffs = 1 * coeffs

                    # Specific Zeeman energy level
                    elif len(op) > 1 and op[:2] == 'ZL':
                        # Validate Zeeman energy level specification
                        if not re.match(r'^ZL[1-9]\d*$', op):
                            raise ValueError('unrecognized operator or state specification.')

                        # Extract Zeeman energy level number
                        level_number = int(op[2:])

                        # Validate the number
                        mult = spin_system['comp']['mults'][spin_idx]
                        if level_number < 1 or level_number % 1 != 0 or level_number > mult:
                            raise ValueError('invalid Zeeman energy level number.')

                        # Get the spherical tensor expansion of the specified energy level projector
                        zl_states, zl_coeffs = enlev2ist(mult, level_number, 'S')
                        opspecs, coeffs = _expand_ist(opspecs, coeffs, zl_states, zl_coeffs, spin_idx)

                    else:
                        # Complain and bomb out
                        raise ValueError('unrecognized operator or state specification.')

            elif particle_type in ('C', 'V', 'T'):
                # Get the energy level truncation
                nlevels = spin_system['comp']['mults'][spin_idx]

                # Operator type
                if op == 'E':
                    # Unit operator
                    opspecs[:, spin_idx] = 0

                elif len(op) > 1 and op[:2] == 'BL':
                    # Validate bosonic energy level specification
                    if not re.match(r'^BL[1-9]\d*$', op):
                        raise ValueError('unrecognized operator or state specification.')

                    # Extract bosonic energy level number
                    level_number = int(op[2:])

                    # Validate the number
                    if level_number < 1 or level_number % 1 != 0 or level_number > nlevels:
                        raise ValueError('invalid bosonic energy level number.')

                    # Get the spherical tensor expansion of the specified energy level projector
                    # KEEP: 5a3516dcde1340140c234a
                    b_states, b_coeffs = enlev2ist(nlevels, level_number, 'B')
                    opspecs, coeffs = _expand_ist(opspecs, coeffs, b_states, b_coeffs, spin_idx)

                else:
                    # Get the spherical tensor expansion
                    b_states, b_coeffs = bos2ist(op, nlevels)
                    opspecs, coeffs = _expand_ist(opspecs, coeffs, b_states, b_coeffs, spin_idx)

            else:
                # Complain and bomb out
                raise ValueError('unknown particle type.')

        # Convert 2D array rows to a list of row arrays
        opspecs = [opspecs[i, :] for i in range(opspecs.shape[0])]

        return opspecs, coeffs

    else:
        # Complain and bomb out
        raise ValueError('invalid operator or state specification.')


# DIV: 42a60a8a7afba0dbd99bd4
def _expand_ist(
    opspecs: np.ndarray,
    coeffs: np.ndarray,
    new_states: np.ndarray,
    new_coeffs: np.ndarray,
    spin_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Expand opspecs and coeffs arrays over an irreducible spherical
    tensor expansion of a single-particle operator. Implements the
    Kronecker product expansion pattern used by the central transition,
    Zeeman level, bosonic level and bosonic ladder branches.

    Parameters
    ----------
    opspecs : numpy.ndarray
        Current opspec array, shape (nterms, nspins).

    coeffs : numpy.ndarray
        Current coefficient array, shape (nterms,).

    new_states : numpy.ndarray
        State indices from ct2ist, enlev2ist or bos2ist.

    new_coeffs : numpy.ndarray
        Coefficients from ct2ist, enlev2ist or bos2ist.

    spin_idx : int
        0-based index of the particle being expanded.

    Returns
    -------
    opspecs : numpy.ndarray
        Expanded opspec array.

    coeffs : numpy.ndarray
        Expanded coefficient array.
    """
    nrows_op = opspecs.shape[0]
    nstates = len(new_states)

    # Kronecker product expansion of states
    states = np.kron(new_states, np.ones(nrows_op, dtype=int))

    # Kronecker product expansion of opspecs
    opspecs = np.kron(np.ones((nstates, 1), dtype=int), opspecs)
    opspecs[:, spin_idx] = states

    # Kronecker product expansion of coefficients
    coeffs = np.kron(new_coeffs, coeffs)

    return opspecs, coeffs


def _is_numeric_list(obj: object) -> bool:
    """
    Check if obj is a list or numpy array of numbers (not strings).

    Parameters
    ----------
    obj : any
        The object to check.

    Returns
    -------
    bool
        True if obj is a numeric list or numpy array.
    """
    if isinstance(obj, np.ndarray):
        return np.issubdtype(obj.dtype, np.integer) or np.issubdtype(obj.dtype, np.floating)
    if isinstance(obj, (list, tuple)):
        return len(obj) > 0 and all(isinstance(x, (int, float, np.integer)) for x in obj)
    return False


def _grumble(
    operators: str | list[str],
    spins: str | list[int] | np.ndarray,
) -> None:
    """Input validation for human2opspec."""

    # Check that the combination of types is valid
    valid_combo = (
        (isinstance(operators, str) and isinstance(spins, str))
        or (isinstance(operators, list) and isinstance(spins, list))
        or (isinstance(operators, str) and _is_numeric_list(spins))
    )
    if not valid_combo:
        raise ValueError('invalid operator specification.')

    # List operators and list spins must match in length
    if isinstance(operators, list) and isinstance(spins, list):
        if len(operators) != len(spins):
            raise ValueError('spins and operators cell arrays should have the same number of elements.')

    # All elements of operators list must be strings
    if isinstance(operators, list):
        if not all(isinstance(op, str) for op in operators):
            raise ValueError('all elements of the operators cell array should be strings.')

    # Numeric spins validation
    # DIV: 9e82f02194171be190d1be
    if _is_numeric_list(spins) and not isinstance(spins, list):
        spins_arr = np.atleast_1d(np.asarray(spins))
        if (
            not np.all(np.isreal(spins_arr))
            or spins_arr.ndim != 1
            or np.any(spins_arr % 1 != 0)
            or np.any(spins_arr < 0)
        ):
            raise ValueError('when numeric, spins must be a row of non-negative integers.')
        if len(spins_arr) != len(np.unique(spins_arr)):
            raise ValueError('spin list must not have any repetitions.')

    elif _is_numeric_list(spins) and isinstance(spins, list):
        # Could be a plain list used as numeric
        for s in spins:
            if not isinstance(s, (int, np.integer)) or s < 0:
                raise ValueError('when numeric, spins must be a row of non-negative integers.')
        if len(spins) != len(set(spins)):
            raise ValueError('spin list must not have any repetitions.')

    # List of spins validation (product operator call)
    if isinstance(spins, list) and isinstance(operators, list):
        spin_vals = []
        for s in spins:
            if isinstance(s, (int, np.integer)):
                if s < 0:
                    raise ValueError('when a list, spins must contain non-negative integers.')
                spin_vals.append(s)
            else:
                raise ValueError('when a list, spins must contain non-negative integers.')
        if len(spin_vals) != len(set(spin_vals)):
            raise ValueError('spin list must not have any repetitions.')

    # Empty spin list check
    if isinstance(spins, (list, tuple)) and len(spins) == 0:
        raise ValueError('spin list cannot be empty.')
    if isinstance(spins, str) and len(spins) == 0:
        raise ValueError('spin list cannot be empty.')
    if isinstance(spins, np.ndarray) and spins.size == 0:
        raise ValueError('spin list cannot be empty.')


# A "moral commandment" is a contradiction in terms. The moral is the
# chosen, not the forced; the understood, not the obeyed. The moral is
# the rational, and reason accepts no commandments.
#
# Ayn Rand
