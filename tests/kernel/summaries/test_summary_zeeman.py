"""Tests for kernel/summaries/summary_zeeman.py: the number format of the tensor rows.

summary_zeeman.m formats each tensor row with num2str(x,'%+10.6e  %+10.6e  %+10.6e'). num2str prints a
negative zero as a positive one, so a -0 element prints as '+0.000000e+00'.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import summary_zeeman


def _spin_system(matrix) -> dict:
    """A one-spin system printing to the console, whose spin has the given Zeeman tensor."""
    return {
        'comp': {'nspins': 1, 'isotopes': ['1H'], 'mults': [2]},
        'inter': {'zeeman': {'matrix': [matrix]}},
        'sys': {'output': 1},
    }


def _rows(capsys) -> list[list[str]]:
    """The words of the three tensor rows, without report's call-stack prefix."""
    lines = capsys.readouterr().out.splitlines()
    return [line.split(']', 1)[1].split() for line in lines[4:7]]


def test_a_negative_zero_element_prints_as_a_positive_zero(capsys):
    summary_zeeman(_spin_system(-np.eye(3) * 4e8), 'zeeman')
    rows = _rows(capsys)
    assert rows[0][3:6] == ['-4.000000e+08', '+0.000000e+00', '+0.000000e+00']
    assert rows[1][0:3] == ['+0.000000e+00', '-4.000000e+08', '+0.000000e+00']
    assert rows[2][0:3] == ['+0.000000e+00', '+0.000000e+00', '-4.000000e+08']


def test_a_negative_zero_isotropic_part_prints_as_a_positive_zero(capsys):
    summary_zeeman(_spin_system(np.zeros((3, 3)) * -1.0), 'zeeman')
    assert '-0.0000e+00' not in capsys.readouterr().out


def test_a_tensor_without_negative_zeros_is_unchanged(capsys):
    summary_zeeman(_spin_system(np.diag([1.0, 2.0, 3.0])), 'zeeman')
    rows = _rows(capsys)
    assert rows[0][3:6] == ['+1.000000e+00', '+0.000000e+00', '+0.000000e+00']
    assert rows[1][1] == '+2.000000e+00'
    assert rows[1][3] == '+2.0000e+00'


def test_the_printout_cannot_tell_a_negative_zero_from_a_positive_one(capsys):
    """Adding zero is what num2str does first, so two tensors equal as numbers print the same characters."""
    plain = np.diag([-4e8, -4e8, -4e8]) + 0.0
    summary_zeeman(_spin_system(plain), 'zeeman')
    printed_plain = capsys.readouterr().out
    assert np.signbit(-np.eye(3) * 4e8).any()
    summary_zeeman(_spin_system(-np.eye(3) * 4e8), 'zeeman')
    assert capsys.readouterr().out == printed_plain


def test_a_non_structure_is_refused():
    with pytest.raises(ValueError, match='spin_system must be a structure'):
        summary_zeeman('not a dict', 'zeeman')
