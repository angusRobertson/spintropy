"""
Test of internal consistency for state and operator
generation across the three formalisms supported by
Spinach. Two- and four-spin states are tested.

Translated from state_consistency_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from itertools import permutations

from spintropy import basis, create, parfor, spinach_capture, state
from spintropy.examples.fundamentals.state_tests.four_spin_state_deviation import four_spin_state_deviation
from spintropy.examples.fundamentals.state_tests.singlet_triplet_deviation import singlet_triplet_deviation


def state_consistency_1():
    """State construction consistency test across formalisms."""

    # Magnet field
    sys = {}
    sys['magnet'] = 14.1

    # Set the spin system
    sys['isotopes'] = ['1H', '1H', '1H', '1H']

    inter = {}
    inter['zeeman'] = {'scalar': [0, 0, 0, 0]}

    # Loop over the formalisms
    formalisms = ['zeeman-hilb', 'zeeman-liouv', 'sphten-liouv']
    for formalism in formalisms:
        # Basis set
        bas = {}
        bas['formalism'] = formalism
        bas['approximation'] = 'none'

        # Hush the logs
        sys['output'] = 'hush'
        sys['disable'] = ['hygiene']

        # Spinach housekeeping
        spin_system = create(sys, inter)
        spin_system = basis(spin_system, bas)

        # Unit state from Spinach
        U = state(spin_system, ['E', 'E', 'E', 'E'], [0, 1, 2, 3])

        # Two-spin singlet-triplet state sum test
        combos = [[0, 1], [0, 2], [0, 3], [1, 0], [1, 2], [1, 3], [2, 0], [2, 1], [2, 3], [3, 0], [3, 1], [3, 2]]
        for nrm in parfor(singlet_triplet_deviation, range(len(combos)), (spin_system, combos, U)):
            if nrm > 1e-6:
                raise RuntimeError(f'{formalism}: state construction test FAILED.')

        # Four-spin singlet-triplet state sum test
        combos = list(permutations([0, 1, 2, 3]))
        for nrm in parfor(four_spin_state_deviation, range(len(combos)), (spin_system, combos, U)):
            if nrm > 1e-6:
                raise RuntimeError(f'{formalism}: state construction test FAILED.')

        # Good news to the user
        print(f'{formalism}: state construction test PASSED.')

    spinach_capture(U=U)


if __name__ == '__main__':
    state_consistency_1()
