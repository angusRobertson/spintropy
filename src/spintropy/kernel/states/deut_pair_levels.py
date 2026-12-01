"""
The output-level enumeration of the deuteron-pair state constructor.

`deut_pair` is told how much of a spin-1 pair's state manifold the
caller wants by its `n_outputs` argument, a member of this enumeration.
Four gates on the level each switch on a block of accumulations inside
the 9x9 irreducible-spherical-tensor double loop. The four gates are a
monotone ladder -- asking for the quintet coherences implies asking for
everything below them -- so the request is one level rather than four
flags. It is an ordered type for an ordered ladder, so four booleans
admitting sixteen states of which only five are reachable never come
into existence.

    DeutPairOutputs.SINGLET_POPULATION   = 1     S
    DeutPairOutputs.TRIPLET_POPULATIONS  = 2     S, T
    DeutPairOutputs.QUINTET_POPULATIONS  = 3     S, T, Q     <- the default
    DeutPairOutputs.TRIPLET_COHERENCES   = 4     S, T, Q, Tc
    DeutPairOutputs.QUINTET_COHERENCES   = 5     S, T, Q, Tc, Qc

The number of a level is the number of outputs it fills, and the member
names are `deut_pair`'s own block comments for the blocks each level
switches on. The arity does not follow the level: `deut_pair` returns five values
on every path, and the slots the level did not fill are None.

It is an IntEnum, matching `kernel/optimcon/output_levels.py`, so the
ladder orders and the four gates read as the inequalities they are.

Usage:

    from spintropy import DeutPairOutputs, deut_pair

    S, T, Q, Tc, Qc = deut_pair(
        spin_system, 0, 1, n_outputs=DeutPairOutputs.QUINTET_COHERENCES
    )

No MATLAB counterpart.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from enum import IntEnum


class DeutPairOutputs(IntEnum):
    """How much of a deuteron pair's state manifold the caller wants.

    `deut_pair` classifies the states of a spin-1 pair by total spin and
    can report five things about it: the singlet population, the three
    triplet populations, the five quintet populations, the four triplet
    coherences and the eight quintet coherences. Each is accumulated by
    its own block inside the same double loop, and each block above the
    first is switched on by the level.

    A member is both the name of the last block a level switches on and
    the count of outputs that level fills.

    Members
    -------
    SINGLET_POPULATION
        The singlet state alone.
    TRIPLET_POPULATIONS
        The singlet, and the three triplet populations.
    QUINTET_POPULATIONS
        The singlet, the triplet populations and the five quintet
        populations. This is the default, because seven of the nine call
        sites in the tree ask for exactly this and the other two ask for
        more.
    TRIPLET_COHERENCES
        The above, and the four coherences between triplet states.
    QUINTET_COHERENCES
        Everything, including the eight coherences between quintet
        states.
    """

    SINGLET_POPULATION = 1
    TRIPLET_POPULATIONS = 2
    QUINTET_POPULATIONS = 3
    TRIPLET_COHERENCES = 4
    QUINTET_COHERENCES = 5
