"""Contract tests for src/spintropy/kernel/summaries/summary_basis.py.

`summary_basis.m` writes the `(L,M)` field of each state as one token,

    % Format the state label and place it in the line
    state_token=['(' num2str(L) ',' num2str(M) ')'];
    current_line(7+8*(k-1)+(1:length(state_token)))=state_token;

so a rank or a projection of any number of digits prints.

**A two-digit rank is reachable through ordinary use.** `L` runs `0..2I`, so a
two-digit rank needs only `I >= 5`, and `138La` has `I = 5`. One `138La` spin
gives a 121-state `sphten-liouv` basis -- under the 256-state `basis_hush`
threshold, so the table IS printed:

    basis rows: 121   basis_hush: 256   table is printed: True
    ... 121    (10,-10)

`test_a_two_digit_rank_prints_instead_of_raising` pins it. `176Lu` (I = 7) and
`50V` (I = 6) are in the same isotope table.

`test_a_reachable_table_is_unchanged` is the other half: a basis of one-digit
ranks prints its table in the eight-column pitch, column for column.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from spintropy import basis, create, lin2lm, summary_basis

# report() writes '[' + a 50-column caller field + ' ]  ' before the text
_PREFIX_SEPARATOR = ' ]  '

# summary_basis suppresses the table above this many states, 256 by default
DEFAULT_BASIS_HUSH = 256


def _printed(spin_system):
    """The lines summary_basis prints, with the report prefix stripped."""
    sink = io.StringIO()
    spin_system = dict(spin_system)
    spin_system['sys'] = dict(spin_system['sys'])
    spin_system['sys']['output'] = sink
    summary_basis(spin_system)
    return [line.split(_PREFIX_SEPARATOR, 1)[1] for line in sink.getvalue().splitlines()]


def _handmade(basis_rows, nspins, mults, basis_hush=DEFAULT_BASIS_HUSH):
    """The smallest spin_system summary_basis reads, built directly."""
    return {
        'sys': {'output': 1},
        'bas': {'basis': np.asarray(basis_rows)},
        'comp': {'nspins': nspins, 'mults': np.asarray(mults)},
        'tols': {'basis_hush': basis_hush},
    }


@pytest.fixture(scope='module')
def lanthanum_system():
    """One 138La spin: I = 5, so L reaches 10 and the rank needs two digits."""
    spin_system = create({'magnet': 14.1, 'isotopes': ['138La'], 'output': 'hush'}, {'zeeman': {'scalar': [0.0]}})
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def test_a_two_digit_rank_prints_instead_of_raising(lanthanum_system):
    """A one-spin 138La system prints its two-digit ranks."""

    # 121 states is under basis_hush, so the table is printed rather than hushed
    assert lanthanum_system['bas']['basis'].shape[0] == 121
    assert lanthanum_system['bas']['basis'].shape[0] <= lanthanum_system['tols']['basis_hush']

    # The last state of the full basis is (L,M) = (10,-10), eight characters wide
    lines = _printed(lanthanum_system)
    assert lines[-3].rstrip() == '121    (10,-10)'
    assert lines[-2] == ' '
    assert lines[-1] == 'state space dimension 121 (100% of the full state space).'


def test_a_three_character_projection_closes_its_bracket(lanthanum_system):
    """A three-character projection prints in full, so `(10,-10)` closes its bracket."""

    # Every printed pair is a complete '(L,M)' with both brackets
    body = [line for line in _printed(lanthanum_system)[2:-2]]
    assert len(body) == 121
    for line in body:
        pair = line[7:].rstrip()
        assert pair.startswith('(') and pair.endswith(')')

    # And the widest of them is exactly the eight columns the field allows
    assert max(len(line[7:].rstrip()) for line in body) == 8


def test_the_token_is_the_matlab_expression(lanthanum_system):
    """'(' num2str(L) ',' num2str(M) ')', for every state, in order."""

    # Rebuild the expected labels straight from the basis and lin2lm
    rows = lanthanum_system['bas']['basis']
    rows = rows.toarray() if hasattr(rows, 'toarray') else np.asarray(rows)
    expected = []
    for n in range(rows.shape[0]):
        ang_mom, proj = lin2lm(int(rows[n, 0]))
        expected.append('(' + str(int(ang_mom)) + ',' + str(int(proj)) + ')')

    # And compare against what the table actually printed
    printed = [line[7:].rstrip() for line in _printed(lanthanum_system)[2:-2]]
    assert printed == expected


def test_a_reachable_table_is_unchanged():
    """A basis of one-digit ranks prints this table, column for column."""

    # Two spins-1/2, so L is 0 or 1 and M never needs more than two characters
    spin_system = _handmade([[0, 0], [1, 0], [2, 3], [3, 2]], 2, [2, 2])
    assert _printed(spin_system) == [
        'final basis set summary (L,M quantum numbers in irreducible spherical tensor products).',
        'N        1       2',
        '1      (0,0)   (0,0)   ',
        '2      (1,1)   (0,0)   ',
        '3      (1,0)   (1,-1)  ',
        '4      (1,-1)  (1,0)   ',
        ' ',
        'state space dimension 4 (25% of the full state space).',
    ]


def test_the_eight_column_pitch_survives_a_wide_token():
    """The widest reachable token exactly fills its eight-column field.

    No token in this module overruns, and none can: the field is eight columns
    and the widest `(L,M)` pair a real isotope produces is also eight. In
    `kernel/spin.py`'s table the largest multiplicity is 15 (`176Lu`), giving
    `L = 14` and the token `(14,-14)`.
    This case pins the pitch at that boundary, not past it.
    """

    # (10,-10) is eight characters and exactly fills one field
    two_wide = _handmade([[120, 120]], 2, [21, 21])
    row = _printed(two_wide)[2]
    assert row[7:15] == '(10,-10)'
    assert row[15:23] == '(10,-10)'


def test_a_basis_above_the_hush_threshold_is_suppressed():
    """The table is not printed at all above tols.basis_hush."""

    # Three states with a threshold of two: only the notice and the dimension
    spin_system = _handmade([[0], [1], [2]], 1, [2], basis_hush=2)
    assert _printed(spin_system) == [
        'over 2 states in the basis - printing suppressed.',
        'state space dimension 3 (75% of the full state space).',
    ]


def test_summary_basis_has_exactly_one_error_string():
    """A list is refused with grumble's message, which is the .m's."""

    # isstruct(spin_system) has no counterpart for a list
    with pytest.raises(ValueError, match=r'^spin_system must be a structure\.$'):
        summary_basis([1, 2, 3])
