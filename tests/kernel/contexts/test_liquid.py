"""Tests for kernel/contexts/liquid.py.

`liquid.m` returns what the pulse sequence returns. liquid squeezes a dense one-column answer to a
1-D array, on purpose: a Python 1-D vector is what the pulse sequences and the examples read, and this
file pins the width of that exception.

What is asserted here:

- **A dense one-column answer comes back 1-D**, element for element.
- **Every other answer comes back as the sequence returned it**: a two-column array, a row, a sparse
  column, a 1-D vector and a dict.

Coverage: SCOPE31-PARTIAL -- this pins the handling of the answer. The generators are not covered here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, liquid, state


def _proton():
    spin_system = create({'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [1.0]}})
    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def _returning(answer):
    """A pulse sequence stand-in that hands back the given answer."""

    def pulse_sequence(spin_system, parameters, H, R, K):
        return answer

    return pulse_sequence


def _run(answer):
    spin_system = _proton()
    parameters = {
        'spins': ['1H'],
        'rho0': state(spin_system, 'Lz', '1H'),
        'coil': state(spin_system, 'L+', '1H'),
    }
    return liquid(spin_system, _returning(answer), parameters, 'nmr')


def test_a_dense_column_comes_back_one_dimensional():
    column = np.array([[1.0], [2.0], [3.0], [4.0]])
    answer = _run(column)
    assert answer.shape == (4,)
    np.testing.assert_array_equal(answer, [1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    'returned',
    [np.ones((4, 2)), np.ones((1, 4)), np.ones(4), sps.csc_matrix(np.ones((4, 1))), {'cos': np.ones((4, 1))}],
    ids=['two columns', 'row', '1-D', 'sparse column', 'dict'],
)
def test_every_other_answer_comes_back_as_the_sequence_returned_it(returned):
    assert _run(returned) is returned
