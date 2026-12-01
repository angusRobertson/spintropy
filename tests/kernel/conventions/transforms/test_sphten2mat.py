"""Tests for kernel/conventions/transforms/sphten2mat.py.

sphten2mat.m accepts any numeric rank0 with numel 1 or 0, and so must the
grumble here: every array with exactly one element (0-d, (1,) and (1,1)) as well
as a Python or numpy scalar and a size-0 array. experiments/pseudocon/csa2racs.py
passes np.zeros(1), so a grumble that raised 'all inputs must be vectors.' on a
one-element array, before the numel test, would make csa2racs raise on every call.

Ground truth is MATLAB R2026a, running the live
kernel/conventions/transforms/sphten2mat.m directly, in a probe
that makes no create() call:

    S2  sphten2mat(1.5,[1 2 3],[1 2 3 4 5])        -> the matrix in _MATLAB_S2
    S3  column rank1/rank2 give isequal(...) == 1 with the row forms
    S4  sphten2mat(zeros(1,1),[0 0 0],zeros(1,5))  -> accepted, norm 0
    S6  sphten2mat(2,[],[])                        -> 2*eye(3)
    S8  rank0=[1 2]         -> 'the first input must either be empty or have exactly one element.'
    S9  rank0=true          -> 'all inputs must be vectors.'
    S10 rank1='abc'         -> 'all inputs must be vectors.'
    S11 rank1=[1 2]         -> 'the second input must either be empty or have exactly three elements.'
    S12 rank2=zeros(1,4)    -> 'the third input must either be empty or have exactly five elements.'
    S13 ([1 2],'abc',zeros(1,4)) -> 'all inputs must be vectors.' (isnumeric runs first)
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import mat2sphten, sphten2mat

# fmt: off
_MATLAB_S2 = (np.array([[ 3.27525512860841,  0.0,               3.0             ],
                        [ 0.0,              -2.72474487139159,  0.0             ],
                        [-1.0,               0.0,               3.94948974278318]])
              + 1j * np.array([[ 0.0,               -3.41421356237309,  0.0],
                               [-0.585786437626905,  0.0,              -4.0],
                               [ 0.0,               -2.0,               0.0]]))
# fmt: on


@pytest.mark.parametrize(
    'rank0',
    [np.zeros(1), np.array(0.0), np.zeros((1, 1)), [0.0], np.float64(0.0), 0, 0.0],
    ids=['ndarray-(1,)', 'ndarray-0d', 'ndarray-(1,1)', 'list-[0.0]', 'np.float64', 'int', 'float'],
)
def test_a_one_element_rank0_is_accepted_in_every_numeric_form(rank0):
    """MATLAB S4: numel(rank0)==1 passes grumble whatever container holds it."""

    rank2 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    M = sphten2mat(rank0, np.zeros(3), rank2)
    reference = sphten2mat(None, None, rank2)
    assert M.shape == (3, 3)
    np.testing.assert_allclose(M, reference, rtol=0, atol=1e-15)


def test_a_one_element_rank0_array_carries_its_value():
    """A size-1 array rank0 contributes rank0*eye(3), exactly as the scalar does."""

    for rank0 in (np.array([1.5]), np.array(1.5), np.array([[1.5]]), np.array([[[1.5]]])):
        M = sphten2mat(rank0, None, None)
        assert M.shape == (3, 3)
        np.testing.assert_allclose(M, 1.5 * np.eye(3), rtol=0, atol=1e-15)


def test_matches_the_matlab_transcript():
    """MATLAB S2, all three ranks at once, full real and imaginary parts."""

    M = sphten2mat(1.5, np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    np.testing.assert_allclose(M, _MATLAB_S2, rtol=0, atol=1e-13)


def test_rank0_alone_is_a_multiple_of_the_identity():
    """MATLAB S6: sphten2mat(2,[],[]) is 2*eye(3)."""

    np.testing.assert_allclose(sphten2mat(2, None, None), 2 * np.eye(3), rtol=0, atol=0)
    np.testing.assert_allclose(sphten2mat(2, np.zeros(0), np.zeros(0)), 2 * np.eye(3), rtol=0, atol=0)


@pytest.mark.parametrize(
    'rank1, rank2',
    [
        (np.array([[1.0], [2.0], [3.0]]), np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])),
        (np.array([[1.0, 2.0, 3.0]]), np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])),
    ],
    ids=['columns', 'rows'],
)
def test_two_dimensional_vectors_index_linearly(rank1, rank2):
    """MATLAB S3: rank1(k) and rank2(k) are linear indices, so any vector shape gives the same M."""

    M = sphten2mat(1.5, rank1, rank2)
    np.testing.assert_allclose(M, _MATLAB_S2, rtol=0, atol=1e-13)


def test_round_trip_through_mat2sphten():
    """An identity: sphten2mat inverts mat2sphten on a general real 3x3 matrix."""

    rng = np.random.default_rng(20260925)
    for _ in range(20):
        A = rng.standard_normal((3, 3))
        rank0, rank1, rank2 = mat2sphten(A)
        np.testing.assert_allclose(sphten2mat(rank0, rank1, rank2), A, rtol=0, atol=1e-13)
        np.testing.assert_allclose(sphten2mat(np.array([rank0]), rank1, rank2), A, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    'args, message',
    [
        (
            (np.array([1.0, 2.0]), np.zeros(3), np.zeros(5)),
            'the first input must either be empty or have exactly one element.',
        ),
        (([1.0, 2.0], np.zeros(3), np.zeros(5)), 'the first input must either be empty or have exactly one element.'),
        ((True, np.zeros(3), np.zeros(5)), 'all inputs must be vectors.'),
        ((0, 'abc', np.zeros(5)), 'all inputs must be vectors.'),
        ((0, np.zeros(3), np.array(['a'] * 5)), 'all inputs must be vectors.'),
        (
            (0, np.array([1.0, 2.0]), np.zeros(5)),
            'the second input must either be empty or have exactly three elements.',
        ),
        ((0, np.zeros(3), np.zeros(4)), 'the third input must either be empty or have exactly five elements.'),
        (([1.0, 2.0], 'abc', np.zeros(4)), 'all inputs must be vectors.'),
    ],
    ids=['S8-array', 'S8-list', 'S9-logical', 'S10-char', 'rank2-char', 'S11', 'S12', 'S13-order'],
)
def test_grumble_raises_matlab_messages(args, message):
    """MATLAB S8-S13: each grumble clause, with upstream's message verbatim."""

    with pytest.raises(ValueError) as caught:
        sphten2mat(*args)
    assert str(caught.value) == message
