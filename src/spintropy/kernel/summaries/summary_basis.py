"""
Prints basis-set state summary for a Spinach system.

Syntax:

    summary_basis(spin_system)

Parameters:

    spin_system  - Spinach spin system description object

Outputs:

    this function prints to the console or to the user-specified
    output via the report() function

Translated from summary_basis.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_basis.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import lin2lm, num2str, report


def summary_basis(spin_system: dict) -> None:
    """Prints the basis set state table and the state space dimension."""

    # Check consistency
    _grumble(spin_system)

    # Get the basis dimension
    nstates = spin_system['bas']['basis'].shape[0]

    # Basis sets above the hush threshold are not printed at all
    if nstates > spin_system['tols']['basis_hush']:
        report(
            spin_system,
            'over ' + num2str(spin_system['tols']['basis_hush']) + ' states in the basis - printing suppressed.',
        )
    else:
        # Announce the table
        report(spin_system, 'final basis set summary (L,M quantum numbers in irreducible spherical tensor products).')

        # The printed width of the spin count sets both of the header paddings
        nspins = spin_system['comp']['nspins']
        nspins_width = len(num2str(nspins))

        # Every spin number is printed as its own digits followed by the
        # literal blanks that the format string carries
        # DIV: a1cd3bb8e9ea5db36552cd
        field_tail = ' ' * (1 + max(0, 7 - nspins_width))
        fields = ['%d' % k + field_tail for k in range(1, nspins + 1)]

        # The fields are then left-padded to the widest of them and trimmed
        field_width = max((len(field) for field in fields), default=0)
        spin_numbers = ''.join(field.rjust(field_width) for field in fields).strip()

        # Print the spin number header
        report(spin_system, 'N       ' + ' ' * nspins_width + spin_numbers)

        # Element access needs a dense basis, and the hush test above has
        # already capped the row count at basis_hush
        # DIV: d25765d3a746ab3abefbb7
        basis = spin_system['bas']['basis']
        if sps.issparse(basis):
            basis = basis.toarray()
        basis = np.asarray(basis)

        # Print one line per basis state
        for n in range(nstates):
            # Seven blank columns for the state number, then eight per spin
            # DIV: 8ae11da975b7837b64eb78
            current_line = [' '] * (7 + 8 * nspins)
            spin_number = num2str(n + 1)
            current_line[0 : len(spin_number)] = list(spin_number)

            # Write the (L,M) pair of every spin into its own eight columns
            for k in range(nspins):
                ang_mom, proj = lin2lm(int(basis[n, k]))

                # Format the state label and place it in the line
                state_token = '(' + num2str(int(ang_mom)) + ',' + num2str(int(proj)) + ')'
                offset = 7 + 8 * k
                current_line[offset : offset + len(state_token)] = list(state_token)

            # Print the line for this state
            report(spin_system, ''.join(current_line))

        # Close the table with a blank line
        report(spin_system, ' ')

    # Report the state space dimension as a fraction of the full state space
    mults = np.asarray(spin_system['comp']['mults'], dtype=float)
    full_dimension = np.prod(mults) ** 2
    report(
        spin_system,
        'state space dimension '
        + num2str(nstates)
        + ' ('
        + num2str(100 * nstates / full_dimension)
        + '% of the full state space).',
    )


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for summary_basis inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')
