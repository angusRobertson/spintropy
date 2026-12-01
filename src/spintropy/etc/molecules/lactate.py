"""
Spin system of 13C-labelled lactate with the OH protons
assumed to be in rapid exchange with water. Syntax:

    sys, inter = lactate(spins)

Parameters:

    spins - a list containing the isotopes to
            import, e.g. ['1H','13C'] or a list of
            atom labels, e.g. ['CO','CA','HA']; the
            lists can be mixed, e.g. ['1H','CA']

Outputs:

    sys   - Spinach spin system description structure

    inter - Spinach interaction description structure

Translated from lactate.m

MATLAB implementation author(s):

    elton.montrazi@weizmann.ac.il
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lactate.m

"""

from __future__ import annotations

from spintropy import idxof


def lactate(spins: list[str]) -> tuple[dict, dict]:
    """Spin system of 13C-labelled lactate.

    The OH protons are assumed to be in rapid exchange with water and
    are therefore absent from the spin system. The seven spins are
    returned in the order CO, CA, CB, HA, HB1, HB2, HB3, pruned down to
    those selected by the caller.

    Parameters
    ----------
    spins : list of str
        Isotopes to import, e.g. ``['1H', '13C']``, or atom labels,
        e.g. ``['CO', 'CA', 'HA']``; the two kinds may be mixed,
        e.g. ``['1H', 'CA']``.

    Returns
    -------
    sys : dict
        Spinach spin system description structure, with 'isotopes'
        and 'labels' fields.
    inter : dict
        Spinach interaction description structure, with 'zeeman' and
        'coupling' fields.
    """

    # Check consistency
    _grumble(spins)

    # Isotopes
    sys: dict = {}
    sys['isotopes'] = ['13C', '13C', '13C', '1H', '1H', '1H', '1H']
    sys['labels'] = ['CO', 'CA', 'CB', 'HA', 'HB1', 'HB2', 'HB3']

    # Chemical shifts (approximate)
    inter: dict = {}
    inter['zeeman'] = {'scalar': [182.0, 68.4, 20.6, 4.0, 1.2, 1.2, 1.2]}

    # J-couplings (very approximate)
    inter['coupling'] = {'scalar': [[None] * 7 for _ in range(7)]}
    inter['coupling']['scalar'][idxof(sys, 'CO')][idxof(sys, 'HA')] = 3.9
    inter['coupling']['scalar'][idxof(sys, 'CO')][idxof(sys, 'HB1')] = 3.7
    inter['coupling']['scalar'][idxof(sys, 'CO')][idxof(sys, 'HB2')] = 3.7
    inter['coupling']['scalar'][idxof(sys, 'CO')][idxof(sys, 'HB3')] = 3.7
    inter['coupling']['scalar'][idxof(sys, 'CO')][idxof(sys, 'CA')] = 40.0
    inter['coupling']['scalar'][idxof(sys, 'CO')][idxof(sys, 'CB')] = 3.0
    inter['coupling']['scalar'][idxof(sys, 'CA')][idxof(sys, 'HA')] = 145.0
    inter['coupling']['scalar'][idxof(sys, 'CA')][idxof(sys, 'HB1')] = 4.4
    inter['coupling']['scalar'][idxof(sys, 'CA')][idxof(sys, 'HB2')] = 4.4
    inter['coupling']['scalar'][idxof(sys, 'CA')][idxof(sys, 'HB3')] = 4.4
    inter['coupling']['scalar'][idxof(sys, 'CA')][idxof(sys, 'CB')] = 40.0
    inter['coupling']['scalar'][idxof(sys, 'CB')][idxof(sys, 'HB1')] = 128.0
    inter['coupling']['scalar'][idxof(sys, 'CB')][idxof(sys, 'HB2')] = 128.0
    inter['coupling']['scalar'][idxof(sys, 'CB')][idxof(sys, 'HB3')] = 128.0
    inter['coupling']['scalar'][idxof(sys, 'CB')][idxof(sys, 'HA')] = 3.6
    inter['coupling']['scalar'][idxof(sys, 'HA')][idxof(sys, 'HB1')] = 6.9
    inter['coupling']['scalar'][idxof(sys, 'HA')][idxof(sys, 'HB2')] = 6.9
    inter['coupling']['scalar'][idxof(sys, 'HA')][idxof(sys, 'HB3')] = 6.9

    # Prune the arrays
    mask = [(iso in spins) or (lab in spins) for iso, lab in zip(sys['isotopes'], sys['labels'])]
    sys['isotopes'] = [iso for iso, keep in zip(sys['isotopes'], mask) if keep]
    sys['labels'] = [lab for lab, keep in zip(sys['labels'], mask) if keep]
    inter['zeeman']['scalar'] = [z for z, keep in zip(inter['zeeman']['scalar'], mask) if keep]

    # Prune the coupling matrix, which the mask indexes on both axes
    idx_keep = [k for k, keep in enumerate(mask) if keep]
    inter['coupling']['scalar'] = [[inter['coupling']['scalar'][i][j] for j in idx_keep] for i in idx_keep]

    return sys, inter


def _grumble(spins: list[str]) -> None:
    """Consistency enforcement for lactate inputs.

    Parameters
    ----------
    spins : list of str
        Must be a list of character strings.
    """

    # The spins must be a list of strings
    if not isinstance(spins, list) or not all(isinstance(entry, str) for entry in spins):
        raise ValueError('spins argument must be a list of character strings.')
