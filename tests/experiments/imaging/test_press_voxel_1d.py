"""Tests for experiments/imaging/press_voxel_1d.py.

press_voxel_1d.m accepts any nonempty cell array of character strings as parameters.spins and reads
spins{1} alone, and so must the grumbler here.

The claims pinned here, on the grumbler alone:

- **A nonempty list of strings passes the spin clause**, one name or several, and the
  grumbler goes on to the next clause.
- **Anything else is refused** with the message of the .m: an empty list, a string, a tuple,
  and a list holding a non-string at any position.

Coverage: the spin clause. The sequence itself is checked by the corpus examples that call it.
"""

from __future__ import annotations

import pytest
import scipy.sparse as sps

from spintropy.experiments.imaging.press_voxel_1d import _grumble


SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}}
MATRIX = sps.eye(2, format='csc')

# What the grumbler asks for after the spin list, which a list it accepts therefore reaches
NEXT_CLAUSE = "parameters['npts'] field must be present."


def _check(spins) -> None:
    """Call the grumbler with consistent operands and a parameter dictionary that holds the spin list."""
    parameters = {}
    parameters['spins'] = spins
    _grumble(SPIN_SYSTEM, parameters, MATRIX, MATRIX, MATRIX, [MATRIX, MATRIX], MATRIX)


@pytest.mark.parametrize(
    'spins',
    [
        pytest.param(['1H'], id='one-name'),
        pytest.param(['1H', '13C'], id='two-names'),
        pytest.param(['1H', '13C', '31P'], id='three-names'),
    ],
)
def test_a_nonempty_list_of_strings_passes_the_spin_clause(spins):
    """press_voxel_1d.m accepts any nonempty cell array of character strings, and reads spins{1} alone."""
    with pytest.raises(ValueError) as excinfo:
        _check(spins)
    assert str(excinfo.value) == NEXT_CLAUSE


@pytest.mark.parametrize(
    'spins',
    [
        pytest.param([], id='empty'),
        pytest.param('1H', id='string'),
        pytest.param(('1H',), id='tuple'),
        pytest.param(['1H', 3], id='second-not-a-string'),
        pytest.param([3, '1H'], id='first-not-a-string'),
    ],
)
def test_anything_but_a_nonempty_list_of_strings_is_refused(spins):
    with pytest.raises(ValueError, match='must be a nonempty list of character strings'):
        _check(spins)
