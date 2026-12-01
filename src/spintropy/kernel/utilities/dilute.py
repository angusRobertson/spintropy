"""
Splits the spin system into several independent subsystems, each
containing only one instance of a user specified isotope or isotope
tuple that is deemed "dilute". All spin system data is updated
accordingly. Basis set information, if found, is destroyed. Syntax:

    subsystems = dilute(spin_system, isotope, tuples=1)

Parameters:

    spin_system   - spin system dict obtained from create()

    isotope       - isotope specification string, for example '13C'

    tuples        - 1 returns all subsystems with a single instance
                    of the isotope, 2 returns all subsystems where
                    two instances of the isotope are present, etc.

Outputs:

    subsystems    - a list of spin system dicts, with each element
                    corresponding to one of the newly formed
                    isotopomers.

Translated from dilute.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    ledwards@cbs.mpg.de
    bud.macaulay@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dilute.m

"""

from __future__ import annotations

import numpy as np
from copy import deepcopy
from itertools import combinations

from spintropy import report, kill_spin, num2str


def dilute(spin_system: dict, isotope: str, tuples: int | float | np.integer | np.floating = 1) -> list[dict]:
    """Splits the spin system into dilute isotopomer subsystems.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure from create().
    isotope : str
        Isotope specification string, e.g. '13C'.
    tuples : int or integer-valued float, optional
        Number of instances of the dilute isotope per subsystem.
        Default is 1.

    Returns
    -------
    subsystems : list of dict
        List of spin system dicts for each isotopomer.
    """

    # Check consistency
    _grumble(isotope, tuples)

    # Take the tuple size as a Python integer, which combinations requires
    tuples = int(tuples)

    # Inform the user
    report(spin_system, 'treating ' + isotope + ' as a dilute, picking tuples of size ' + num2str(tuples))

    # Find out which spins belong to the dilute species
    dilute_spins = [i for i, iso in enumerate(spin_system['comp']['isotopes']) if iso == isotope]

    # Report the quantity
    report(spin_system, num2str(len(dilute_spins)) + ' instances of ' + isotope + ' found in the system.')

    # Disallow picking more than there is
    if len(dilute_spins) < tuples:
        raise ValueError('not enough ' + isotope + ' in the system to make the selection.')

    # Get the combinations
    combos = list(combinations(dilute_spins, tuples))

    # Remove duplicates (combinations are already sorted and unique)
    combos = sorted(set(tuple(sorted(c)) for c in combos))

    # Preallocate the answer
    subsystems = [None] * len(combos)

    # Create new spin systems (deep copy to avoid index invalidation)
    for n, combo in enumerate(combos):
        spins_to_kill = [s for s in dilute_spins if s not in combo]
        subsystems[n] = kill_spin(deepcopy(spin_system), spins_to_kill)

    # Inform the user
    report(spin_system, num2str(len(subsystems)) + ' spin subsystems returned.')

    return subsystems


def _grumble(isotope: str, tuples: int | float | np.integer | np.floating) -> None:
    """Consistency enforcement for dilute inputs."""
    if not isinstance(isotope, str):
        raise ValueError('isotope must be a character string.')
    if (
        not isinstance(tuples, (int, float, np.integer, np.floating))
        or not np.isreal(tuples)
        or not np.isscalar(tuples)
        or tuples < 1
        or tuples != int(tuples)
    ):
        raise ValueError('tuples must be a positive integer.')
