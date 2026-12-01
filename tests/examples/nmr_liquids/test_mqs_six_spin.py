"""Tests for examples/nmr_liquids/mqs_six_spin.py.

``examples/nmr_liquids/mqs_six_spin.m`` sets J(5,6) to 8.77 Hz in its 3J block,
and no line of its 4J block assigns it again.

The example is in the minutes tier, so nothing is simulated here: create() is
replaced by a spy that records the spin system it is handed and stops the
run. The whole coupling table is compared, not just the one entry, so a
coupling that is dropped, added or moved elsewhere in the table fails too.

Coverage: SCOPE31-PARTIAL -- the spin-system definition handed to create().
The simulation itself is covered only by the corpus run.
"""

from __future__ import annotations

import pytest

from spintropy.examples.nmr_liquids import mqs_six_spin as module

# Every coupling the .m assigns, keyed by its Python (row, column) indices
MATLAB_COUPLINGS = {
    (0, 1): 8.77,
    (1, 2): 7.40,
    (2, 3): 7.40,
    (3, 4): 8.77,
    (4, 5): 8.77,
    (0, 2): 2.60,
    (1, 3): 2.60,
    (2, 4): 2.60,
    (0, 5): 2.60,
    (0, 3): 2.00,
    (1, 4): 2.00,
    (1, 5): 2.00,
    (3, 5): 2.00,
    (0, 4): 2.00,
    (2, 5): 2.00,
    (5, 5): 0,
}


class _StopAtCreate(Exception):
    """Raised by the create() spy once the spin system has been recorded."""


@pytest.fixture(scope='module')
def handed_to_create():
    """Run mqs_six_spin() up to create(); return the sys and inter dicts it was handed."""
    handed: dict = {}

    def spy_create(sys, inter):
        handed['sys'] = sys
        handed['inter'] = inter
        raise _StopAtCreate

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'create', spy_create)
    try:
        with pytest.raises(_StopAtCreate):
            module.mqs_six_spin()
    finally:
        patch.undo()
    return handed['sys'], handed['inter']


def _assigned(table: list[list]) -> dict[tuple[int, int], float]:
    """Every (row, column) the coupling table holds a value at."""
    return {(n, k): value for n, row in enumerate(table) for k, value in enumerate(row) if value is not None}


def test_j56_is_the_3j_value(handed_to_create):
    """The .m's inter.coupling.scalar{5,6}=8.77; with no 4J overwrite."""
    _, inter = handed_to_create

    assert inter['coupling']['scalar'][4][5] == 8.77


def test_the_coupling_table_is_the_live_one(handed_to_create):
    """The .m's coupling block: five 3J, four 4J, four 5J and two 6J couplings, plus the {6,6} placeholder."""
    _, inter = handed_to_create

    assert len(inter['coupling']['scalar']) == 6
    assert all(len(row) == 6 for row in inter['coupling']['scalar'])
    assert _assigned(inter['coupling']['scalar']) == MATLAB_COUPLINGS


def test_the_rest_of_the_spin_system_is_unchanged(handed_to_create):
    """The .m's six protons at 14.1 T with the six listed shifts."""
    sys, inter = handed_to_create

    assert sys['magnet'] == 14.1
    assert sys['isotopes'] == ['1H'] * 6
    assert inter['zeeman']['scalar'] == [-1.0, -0.5, 0.0, +0.3, +0.7, +1.1]
