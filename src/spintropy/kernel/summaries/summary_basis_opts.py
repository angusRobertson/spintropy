"""
Prints basis-set option summary for a Spinach
system.

Syntax:

    summary_basis_opts(spin_system)

Parameters:

    spin_system  - Spinach spin system description object

Outputs:

    this function prints to the console or to the user-specified
    output via the report() function

Translated from summary_basis_opts.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=summary_basis_opts.m

"""

from __future__ import annotations


from spintropy import int2str, num2str, report


def summary_basis_opts(spin_system: dict) -> None:
    """Prints the basis set formalism and approximation settings."""

    # Check consistency
    _grumble(spin_system)

    # Report the formalism
    formalism = spin_system['bas']['formalism']
    if formalism == 'zeeman-wavef':
        report(spin_system, 'Zeeman basis set using wavefunction formalism.')

    elif formalism == 'zeeman-hilb':
        report(spin_system, 'Zeeman basis set using Hilbert space matrix formalism.')

    elif formalism == 'zeeman-liouv':
        report(spin_system, 'Zeeman basis set using Liouville space matrix formalism.')

    elif formalism == 'sphten-liouv':
        report(spin_system, 'spherical tensor basis set using Liouville space matrix formalism.')

    else:
        raise ValueError('unrecognized formalism - see the basis preparation section of the manual.')

    # Report the approximation
    if formalism == 'sphten-liouv':
        approximation = spin_system['bas']['approximation']

        if approximation == 'IK-0':
            report(
                spin_system,
                'IK-0 approximation - all correlations of all spins up to order '
                + int2str(spin_system['bas']['inter_level'])
                + ' within each chemical substance.',
            )

        elif approximation == 'IK-1':
            report(
                spin_system,
                'IK-1 approximation - spin correlations up to order '
                + int2str(spin_system['bas']['inter_level'])
                + ' between directly coupled spins.',
            )
            report(
                spin_system,
                'IK-1 approximation - spin correlations up to order '
                + int2str(spin_system['bas']['prox_level'])
                + ' between all spins within '
                + num2str(spin_system['tols']['prox_cutoff'])
                + ' Angstrom of each other.',
            )
            report(
                spin_system,
                'IK-1 approximation - coupling graph from '
                + spin_system['bas']['connectivity'].replace('_', ' ')
                + ', tensors with 2-norm below '
                + num2str(spin_system['tols']['inter_cutoff'])
                + ' Hz dropped.',
            )

        elif approximation == 'IK-2':
            report(
                spin_system,
                'IK-2 approximation - spin correlations involving all nearest '
                'neighbours of each spin on the coupling graph.',
            )
            report(
                spin_system,
                'IK-2 approximation - spin correlations up to order '
                + int2str(spin_system['bas']['prox_level'])
                + ' between all spins within '
                + num2str(spin_system['tols']['prox_cutoff'])
                + ' Angstrom of each other.',
            )
            report(
                spin_system,
                'IK-2 approximation - coupling graph from '
                + spin_system['bas']['connectivity'].replace('_', ' ')
                + ', tensors with 2-norm below '
                + num2str(spin_system['tols']['inter_cutoff'])
                + ' Hz dropped.',
            )

        elif approximation == 'IK-DNP':
            # The three correlation levels
            # DIV: cc2325c579f73b56b5dcc2
            inter_level = spin_system['bas']['inter_level']
            report(
                spin_system,
                'IK-DNP approximation | Max inter-electron correlation level:   ' + int2str(inter_level[0]),
            )
            report(
                spin_system,
                'IK-DNP approximation | max electron-nuclear correlation level: ' + int2str(inter_level[1]),
            )
            report(
                spin_system,
                'IK-DNP approximation | max inter-nuclear correlation level:    ' + int2str(inter_level[2]),
            )
            report(spin_system, 'IK-DNP approximation | with nearest neighbours on the coupling graph.')
            report(
                spin_system,
                'IK-DNP approximation | tensors with 2-norm below '
                + num2str(spin_system['tols']['inter_cutoff'])
                + ' Hz dropped.',
            )

        elif approximation == 'IK-SBS':
            # The three correlation levels
            # DIV: 0f62e7edcb7bcc5f8c3061
            inter_level = spin_system['bas']['inter_level']
            report(
                spin_system,
                'IK-SBS approximation | max boson-boson correlation level: ' + int2str(inter_level[0]),
            )
            report(
                spin_system,
                'IK-SBS approximation | max spin-boson correlation level:  ' + int2str(inter_level[1]),
            )
            report(
                spin_system,
                'IK-SBS approximation | max spin-spin correlation level:   ' + int2str(inter_level[2]),
            )
            report(
                spin_system,
                'IK-SBS approximation | coupling graph from '
                + spin_system['bas']['connectivity'].replace('_', ' ')
                + ', tensors with 2-norm below '
                + num2str(spin_system['tols']['inter_cutoff'])
                + ' Hz dropped.',
            )

        elif approximation == 'none':
            report(spin_system, 'starting with complete basis set on all spins...')

        else:
            raise ValueError('unrecognized approximation level - see the basis set preparation manual.')


def _grumble(spin_system: dict) -> None:
    """Consistency enforcement for summary_basis_opts inputs."""

    # The spin system must be a dict
    if not isinstance(spin_system, dict):
        raise ValueError('spin_system must be a structure.')
