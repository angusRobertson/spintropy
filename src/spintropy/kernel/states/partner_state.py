"""
Partner state expansion; a given state of the specified spins
is kroneckered with all combinations of the specified states
of specified partner spins. Syntax:

    A, descr = partner_state(spin_system, set_spin, partners)

Parameters:

    set_spin    - a list of two-element lists with the first
                  element giving the state of the spin and
                  the second its number on the isotope list
                  (0-based), for example

                                [['L+', 2]]

                  These spins will have their states set
                  immutably as specified.

    partners    - a list of partner state specifications of
                  the form

                          [ [states_a, spins_a],
                            [states_b, spins_b], ... ]

                  where states_a,b are lists of states that
                  the partner spins can have and spins_a,b
                  are lists of numbers (0-based) of those
                  spins on the main isotope list, e.g.

                          [ [['E',  'Lz'], [0, 4]],
                            [['L+', 'L-'], [1, 6]] ]

                  These spins will have their state varied
                  combinatorially as specified.

Outputs:

    A - a list of spin states (matrices in Hilbert space,
        vectors in Liouville space) with the active spin in
        the specified state and the partner spins in all
        combinations specified by the user. All spins not
        explicitly mentioned in the input will be in their
        'E' states.

    descr - a list of product structure descriptors for
            each element of A

Example: in a five-spin system, the following call

    A = partner_state(spin_system, [['L+', 1]], [[['E', 'Lz'], [0, 2]]])[0]

         will return the following state array

    A = [state(spin_system, ['E',  'L+', 'E',  'E', 'E'], [0, 1, 2, 3, 4]),
         state(spin_system, ['Lz', 'L+', 'E',  'E', 'E'], [0, 1, 2, 3, 4]),
         state(spin_system, ['E',  'L+', 'Lz', 'E', 'E'], [0, 1, 2, 3, 4]),
         state(spin_system, ['Lz', 'L+', 'Lz', 'E', 'E'], [0, 1, 2, 3, 4])]

         and the following descriptor array

    descr = [['E',  'L+', 'E',  'E', 'E'],
             ['Lz', 'L+', 'E',  'E', 'E'],
             ['E',  'L+', 'Lz', 'E', 'E'],
             ['Lz', 'L+', 'Lz', 'E', 'E']]

Translated from partner_state.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=partner_state.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import parfor, state


def _partner_state_algorithm(
    n: int,
    spin_system: dict,
    descr: list,
    full_spin_list: list,
) -> np.ndarray | sps.spmatrix:
    """One descriptor line."""

    # Build the state that this descriptor line specifies
    return state(spin_system, descr[n], full_spin_list)


def partner_state(spin_system: dict, set_spin: list, partners: list) -> tuple[list, list]:
    """Partner state expansion over all combinations of the partner states.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object. Only ``comp.nspins`` is read here;
        everything else is passed through to ``state()``.
    set_spin : list
        List of two-element ``[label, spin_number]`` lists naming the spins
        whose state is held fixed. Spin numbers are 0-based.
    partners : list
        List of two-element ``[state_labels, spin_numbers]`` lists naming the
        spins whose state is varied combinatorially. Spin numbers are 0-based.

    Returns
    -------
    A : list
        One spin state per descriptor line, in descriptor order.
    descr : list
        One product structure descriptor per element of ``A``, each of them a
        list of ``nspins`` state labels.
    """

    # Check consistency
    _grumble(spin_system, set_spin, partners)

    # Take the spin count as a plain integer, whatever numeric type holds it
    nspins = _as_index(spin_system['comp']['nspins'])

    # Write the states of the spins that stay unchanged
    # DIV: ed59283a84b49976b29b84
    base_state = ['E'] * nspins
    for n in range(len(set_spin)):
        base_state[_as_index(set_spin[n][1])] = set_spin[n][0]

    # Pull out partner spin lists and partner state sets
    partner_spin_lists = [_as_index_list(spec[1]) for spec in partners]
    partner_state_sets = [spec[0] for spec in partners]

    # Compile the active partner list
    # DIV: 796ff5e55797df524f39eb
    active_partners = [partner for spin_list in partner_spin_lists for partner in spin_list]

    # Compile state lists for each partner
    replicated_state_sets = [
        [state_set] * len(spin_list) for state_set, spin_list in zip(partner_state_sets, partner_spin_lists)
    ]
    partner_state_sets = [state_set for group in replicated_state_sets for state_set in group]

    # Start descriptor
    descr = [base_state]

    # Over active partner spins
    for n in range(len(active_partners)):
        # Pull current partner
        partner = active_partners[n]

        # Expand descriptors over the partner state set
        new_descr: list = []
        for k in range(len(partner_state_sets[n])):
            for m in range(len(descr)):
                # KEEP: be79b66155bc5da55bc6bf
                current_line = list(descr[m])
                current_line[partner] = partner_state_sets[n][k]
                new_descr.append(current_line)
        descr = new_descr

    # Get the full spin list
    full_spin_list = list(range(nspins))

    # Generate the states
    A = parfor(_partner_state_algorithm, range(len(descr)), (spin_system, descr, full_spin_list))

    return A, descr


def _grumble(spin_system: dict, set_spin: list, partners: list) -> None:
    """Consistency enforcement for partner_state inputs.

    Parameters
    ----------
    spin_system : dict
        Must carry a positive whole ``comp.nspins``.
    set_spin : list
        Must be a list of two-element ``[str, spin_number]`` lists with
        distinct in-range 0-based spin numbers.
    partners : list
        Must be a list of two-element ``[state_labels, spin_numbers]`` lists
        with distinct in-range 0-based spin numbers, none of which appears in
        ``set_spin``.
    """

    # The spin count must be present, and a positive whole number
    if ('comp' not in spin_system) or ('nspins' not in spin_system['comp']):
        raise ValueError('spin_system.comp.nspins must be a positive integer.')
    if (not _is_whole_scalar(spin_system['comp']['nspins'])) or (_as_index(spin_system['comp']['nspins']) < 1):
        raise ValueError('spin_system.comp.nspins must be a positive integer.')
    nspins = _as_index(spin_system['comp']['nspins'])

    # The fixed-spin specifications must be a list
    if not isinstance(set_spin, list):
        raise ValueError('set_spin must be a cell array.')

    # Every set_spin entry is a label paired with a spin number
    set_spin_idx = []
    for n in range(len(set_spin)):
        if (not isinstance(set_spin[n], list)) or (len(set_spin[n]) != 2):
            raise ValueError('each set_spin specification must be a two-element cell array.')
        if not isinstance(set_spin[n][0], str):
            raise ValueError('state labels in set_spin must be character strings.')
        # DIV: ed59283a84b49976b29b84
        if (not _is_whole_scalar(set_spin[n][1])) or (_as_index(set_spin[n][1]) < 0):
            raise ValueError('spin numbers in set_spin must be non-negative integers.')
        set_spin_idx.append(_as_index(set_spin[n][1]))

    # Those spins must exist, and must be distinct
    if any(idx >= nspins for idx in set_spin_idx):
        raise ValueError('spin index in set_spin exceeds the number of spins in the system.')
    if len(set(set_spin_idx)) != len(set_spin_idx):
        raise ValueError('set_spin must not contain duplicate spin indices.')

    # The partner specifications must be a list
    if not isinstance(partners, list):
        raise ValueError('partners must be a cell array.')

    # Every partner entry is a state list paired with a spin list
    partner_idx: list[int] = []
    for n in range(len(partners)):
        if (not isinstance(partners[n], list)) or (len(partners[n]) != 2):
            raise ValueError('each partner specification must be a two-element cell array.')
        if (
            (not isinstance(partners[n][0], list))
            or (len(partners[n][0]) == 0)
            or any(not isinstance(label, str) for label in partners[n][0])
        ):
            raise ValueError('partner state lists must be non-empty cell arrays of character strings.')
        # DIV: ed59283a84b49976b29b84
        if not _is_index_vector(partners[n][1]):
            raise ValueError('partner spin lists must be non-empty vectors of non-negative integers.')
        spin_list = _as_index_list(partners[n][1])
        if len(set(spin_list)) != len(spin_list):
            raise ValueError('partner spin lists must not contain duplicate indices.')
        partner_idx.extend(spin_list)

    # Partner spins must exist, must be distinct across the lists, and must
    # not collide with the spins whose state is held fixed
    if any(idx >= nspins for idx in partner_idx):
        raise ValueError('partner spin index exceeds the number of spins in the system.')
    if len(set(partner_idx)) != len(partner_idx):
        raise ValueError('partner spin lists must not contain duplicate indices.')
    if any(idx in set(set_spin_idx) for idx in partner_idx):
        raise ValueError('spins in set_spin must not appear in partners.')


def _as_index(value: int | float | np.integer | np.floating | np.ndarray) -> int:
    """A size-one numeric value as a Python int; the value is known to be whole.

    Parameters
    ----------
    value : int
        Size-one numeric quantity that has already passed ``_is_whole_scalar``.
    """

    return int(np.asarray(value).item())


def _as_index_list(spins: int | float | np.integer | np.floating | np.ndarray | list) -> list[int]:
    """A numeric vector as a list of Python ints, flattened column-major.

    The values are known to be whole.

    Parameters
    ----------
    spins : list
        Numeric quantity that has already passed ``_is_index_vector``.
    """

    flat: list = np.reshape(np.asarray(spins), -1, order='F').tolist()
    return [int(value) for value in flat]


def _is_real_numeric(array: np.ndarray) -> bool:
    """True for a numeric array whose dtype is not complex.

    Both tests read the dtype, so a boolean array is not numeric and a complex
    array is not real even when every imaginary part is zero.
    """

    return bool(np.issubdtype(array.dtype, np.number)) and not np.issubdtype(array.dtype, np.complexfloating)


def _is_whole_scalar(value: int | float | np.integer | np.floating | np.ndarray) -> bool:
    """True for a real numeric scalar that holds a whole number.

    Any size-one array qualifies, whatever its number of dimensions; Inf and
    NaN are not whole numbers.
    """

    if not isinstance(value, (int, float, np.integer, np.floating, np.ndarray)):
        return False
    array = np.asarray(value)
    if (not _is_real_numeric(array)) or (array.size != 1):
        return False
    scalar = array.reshape(-1, order='F')[0]
    return bool(np.isfinite(scalar)) and bool(scalar == np.floor(scalar))


def _is_index_vector(value: int | float | np.integer | np.floating | np.ndarray | list) -> bool:
    """True for a non-empty real numeric vector of non-negative whole numbers.

    A vector is a 1-D array, or a 2-D array of shape 1xN, Nx1 or 1x1; any other
    shape is rejected.
    """

    if not isinstance(value, (int, float, np.integer, np.floating, np.ndarray, list)):
        return False
    array = np.asarray(value)
    if not _is_real_numeric(array):
        return False
    if (array.ndim > 2) or ((array.ndim == 2) and (1 not in array.shape)):
        return False
    if array.size == 0:
        return False
    flat = array.reshape(-1, order='F')
    return bool(np.all(np.isfinite(flat)) and np.all(flat >= 0) and np.all(flat == np.floor(flat)))


# Challenges improve those who survive.
#
# Frank Herbert
