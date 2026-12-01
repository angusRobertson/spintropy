"""
Overrides default assumptions about interaction terms surviving
rotating frame transformations. Syntax:

    spin_system = dictum(spin_system, spins, strength)

Parameters:

    spin_system   - Spinach spin system information dict
                    coming out of assume()

    spins         - a list with one or two numbers or a list
                    with one or two strings, e.g. [2, 4] or
                    ['1H'], where one element would cause
                    Zeeman interaction assumptions to be
                    modified, and two elements would cause
                    coupling assumptions to be modified.

    strength      - new strength specification, see the
                    source code of assume() for the
                    available strength specs

Outputs:

    spin_system   - updated Spinach spin system information
                    dict that will be used by hamiltonian()
                    to build the Hamiltonian

Translated from dictum.m

MATLAB implementation author(s):

    damien.jeannerat@unige.ch
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dictum.m

"""

from __future__ import annotations

from spintropy import report, num2str


def dictum(spin_system: dict, spins: list[int] | list[str], strength: str) -> dict:
    """Overrides default assumptions about interaction terms surviving
    rotating frame transformations.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure from assume().
    spins : list of int or list of str
        Spin indices or isotope names (one or two elements).
    strength : str
        New strength specification string.

    Returns
    -------
    spin_system : dict
        Updated spin system data structure.
    """

    # Check consistency
    _grumble(spin_system, spins, strength)

    # Determine if spins are given as numbers or strings
    all_numeric = all(isinstance(s, (int, float)) for s in spins)
    all_strings = all(isinstance(s, str) for s in spins)

    # Numerical specification, coupling
    if all_numeric and len(spins) == 2:
        s1 = int(spins[0])
        s2 = int(spins[1])

        # Report previous assumption
        report(
            spin_system,
            'spins '
            + num2str(s1 + 1)
            + ' ('
            + spin_system['comp']['isotopes'][s1]
            + '), '
            + num2str(s2 + 1)
            + ' ('
            + spin_system['comp']['isotopes'][s2]
            + ') coupling assumption: '
            + spin_system['inter']['coupling']['strength'][s1][s2],
        )

        # Modify the assumption
        spin_system['inter']['coupling']['strength'][s1][s2] = strength
        spin_system['inter']['coupling']['strength'][s2][s1] = strength

        # Report the new assumption
        report(spin_system, "changed on user's request to: " + spin_system['inter']['coupling']['strength'][s1][s2])

    # Numerical specification, Zeeman
    elif all_numeric and len(spins) == 1:
        s1 = int(spins[0])

        # Report previous assumption
        report(
            spin_system,
            'spin '
            + num2str(s1 + 1)
            + ' ('
            + spin_system['comp']['isotopes'][s1]
            + '), Zeeman assumption: '
            + spin_system['inter']['zeeman']['strength'][s1],
        )

        # Modify the assumption
        spin_system['inter']['zeeman']['strength'][s1] = strength

        # Report the new assumption
        report(spin_system, "changed on user's request to: " + spin_system['inter']['zeeman']['strength'][s1])

    # Isotope specification, coupling
    elif all_strings and len(spins) == 2:
        # Find matching spin indices for first isotope
        indices_1 = [i for i, iso in enumerate(spin_system['comp']['isotopes']) if iso == spins[0]]
        # Find matching spin indices for second isotope
        indices_2 = [i for i, iso in enumerate(spin_system['comp']['isotopes']) if iso == spins[1]]

        # Loop over spin pairs
        for n in indices_1:
            for k in indices_2:
                # Report previous assumption
                report(
                    spin_system,
                    'spins '
                    + num2str(n + 1)
                    + ' ('
                    + spin_system['comp']['isotopes'][n]
                    + '), '
                    + num2str(k + 1)
                    + ' ('
                    + spin_system['comp']['isotopes'][k]
                    + ') coupling assumption: '
                    + spin_system['inter']['coupling']['strength'][n][k],
                )

                # Modify the assumption
                spin_system['inter']['coupling']['strength'][n][k] = strength
                spin_system['inter']['coupling']['strength'][k][n] = strength

                # Report the new assumption
                report(
                    spin_system, "changed on user's request to: " + spin_system['inter']['coupling']['strength'][n][k]
                )

    # Isotope specification, Zeeman
    elif all_strings and len(spins) == 1:
        # Find matching spin indices
        indices = [i for i, iso in enumerate(spin_system['comp']['isotopes']) if iso == spins[0]]

        # Loop over spins
        for n in indices:
            # Report previous assumption
            report(
                spin_system,
                'spin '
                + num2str(n + 1)
                + ' ('
                + spin_system['comp']['isotopes'][n]
                + '), Zeeman assumption: '
                + spin_system['inter']['zeeman']['strength'][n],
            )

            # Modify the assumption
            spin_system['inter']['zeeman']['strength'][n] = strength

            # Report the new assumption
            report(spin_system, "changed on user's request to: " + spin_system['inter']['zeeman']['strength'][n])

    else:
        # Complain and bomb out
        raise ValueError('incorrect input syntax.')

    return spin_system


def _grumble(spin_system: dict, spins: list[int] | list[str], strength: str) -> None:
    """Consistency enforcement for dictum inputs."""
    if 'strength' not in spin_system['inter']['coupling'] or 'strength' not in spin_system['inter']['zeeman']:
        raise ValueError('assumption information is missing, run assume() before calling this function.')
    if not isinstance(strength, str):
        raise ValueError('strength must be a character string.')
    if not isinstance(spins, list):
        raise ValueError('spins must be either a list of integers or a list of strings.')
    all_numeric = all(isinstance(s, (int, float)) for s in spins)
    all_strings = all(isinstance(s, str) for s in spins)
    if all_numeric:
        for s in spins:
            if not float(s).is_integer() or s < 0:
                raise ValueError('if numeric, spins must have one or two non-negative integers.')
        if len(spins) > 2 or len(spins) < 1:
            raise ValueError('if numeric, spins must have one or two positive integers.')
        if any(int(s) >= spin_system['comp']['nspins'] for s in spins):
            raise ValueError('an element in spins exceeds the number of spins in the system.')
    elif all_strings:
        if len(spins) > 2 or len(spins) < 1:
            raise ValueError('spins must contain one or two elements.')
        for s in spins:
            if s not in spin_system['comp']['isotopes']:
                raise ValueError('the requested isotope is not present in the system.')
    else:
        raise ValueError('spins must be either a list of integers or a list of strings.')
