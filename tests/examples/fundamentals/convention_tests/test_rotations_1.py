"""Tests for examples/fundamentals/convention_tests/rotations_1.py.

Target: src/spintropy/examples/fundamentals/convention_tests/rotations_1.py

In MATLAB, matrix minus scalar is elementwise, so `A=A-trace(A)/3` subtracts the
trace third from all nine elements. MATLAB R2025b turns the symmetrised
[2 1 0; 1 2 0; 0 0 2] into [0 -1 -2; -1 0 -2; -2 -2 0]. The tests hand the
example that input and read what mat2sphten() receives.
"""

from __future__ import annotations

import numpy as np

from spintropy.examples.fundamentals.convention_tests import rotations_1 as module

# Half of the symmetrised input, because the example adds the matrix to its transpose
RANDOM_MATRIX = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]])

# rotations_1.m's first line on that input, MATLAB R2025b
MATLAB_MATRIX = np.array([[0.0, -1.0, -2.0], [-1.0, 0.0, -2.0], [-2.0, -2.0, 0.0]])


def _run_on_the_fixed_matrix(monkeypatch, fixed_matrix=RANDOM_MATRIX):
    """Run the example on fixed_matrix and return what each mat2sphten() call received."""

    # Fixed draws for everything else, and the generator put back afterwards
    state = np.random.get_state()
    np.random.seed(20261106)
    real_rand = np.random.rand

    def fixed_matrix_rand(*dimensions):
        return fixed_matrix.copy() if dimensions == (3, 3) else real_rand(*dimensions)

    # Record the argument of every mat2sphten() call
    received = []
    real_mat2sphten = module.mat2sphten

    def recording_mat2sphten(matrix):
        received.append(matrix.copy())
        return real_mat2sphten(matrix)

    monkeypatch.setattr(np.random, 'rand', fixed_matrix_rand)
    monkeypatch.setattr(module, 'mat2sphten', recording_mat2sphten)
    try:
        module.rotations_1()
    finally:
        np.random.set_state(state)
    return received


def test_the_trace_third_comes_off_all_nine_elements(monkeypatch):
    """Tests 1 and 4 receive the matrix MATLAB computes from the same input."""

    # The second call of Test 1 and the call of Test 4 take A itself
    received = _run_on_the_fixed_matrix(monkeypatch)
    assert len(received) == 3
    np.testing.assert_array_equal(received[1], MATLAB_MATRIX)
    np.testing.assert_array_equal(received[2], MATLAB_MATRIX)


def test_the_trace_third_comes_off_every_element_worked_by_hand(monkeypatch):
    """[1 2 3; 0 1 4; 5 6 1] plus its transpose has trace 6, so A-trace(A)/3 takes 2 from all nine."""

    # [2 2 8; 2 2 10; 8 10 2] less 2 in each place, on an input whose symmetrised form has no zero
    received = _run_on_the_fixed_matrix(monkeypatch, np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 1.0]]))
    np.testing.assert_array_equal(received[1], np.array([[0.0, 0.0, 6.0], [0.0, 0.0, 8.0], [6.0, 8.0, 0.0]]))


def test_the_test_matrix_stays_symmetric_and_traceless(monkeypatch):
    """The .m's own comment on the line: a symmetric traceless 3x3 matrix."""

    # What the example fed its rotation tests
    matrix = _run_on_the_fixed_matrix(monkeypatch)[1]
    np.testing.assert_array_equal(matrix, matrix.T)
    assert np.trace(matrix) == 0.0


def test_the_seven_tests_pass_on_the_m_s_input(monkeypatch, capsys):
    """The seven identities hold for the matrix the .m builds, so the lines are unchanged."""

    # Run the example on the input with off-diagonal elements in all three planes
    _run_on_the_fixed_matrix(monkeypatch)

    # Seven lines, in order
    assert capsys.readouterr().out.splitlines() == [f'Test {number} passed.' for number in range(1, 8)]
