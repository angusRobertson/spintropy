"""Tests for kernel/summaries/summary_pbc.py: the number format of the translation vectors.

summary_pbc.m formats each component with num2str(x,'%+5.3f   '). num2str prints a negative zero as a
positive one and a complex value whose imaginary part is zero as real.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import summary_pbc


def _spin_system(vector) -> dict:
    """A system with one translation vector, printing to the console."""
    return {'inter': {'pbc': [vector]}, 'sys': {'output': 1}}


def _row_tokens(capsys) -> list[str]:
    """The words of the vector's row, without report's call-stack prefix."""
    lines = capsys.readouterr().out.splitlines()
    return lines[4].split(']', 1)[1].split()


def test_a_zero_imaginary_complex_component_prints_as_real(capsys):
    summary_pbc(_spin_system(np.array([1.5 + 0j, 0 + 0j, 0 + 0j])), 'pbc')
    assert _row_tokens(capsys) == ['+1.500', '+0.000', '+0.000']


def test_a_negative_zero_component_prints_as_a_positive_zero(capsys):
    summary_pbc(_spin_system(np.array([-0.0, 1.0, -2.0])), 'pbc')
    assert _row_tokens(capsys) == ['+0.000', '+1.000', '-2.000']


def test_a_real_vector_is_unchanged(capsys):
    summary_pbc(_spin_system(np.array([1.25, -0.5, 3.0])), 'pbc')
    assert _row_tokens(capsys) == ['+1.250', '-0.500', '+3.000']


def test_the_printout_cannot_tell_a_narrowed_or_negative_zero_component_from_its_plain_twin(capsys):
    """num2str prints each of these as the same number, so the table holds the same characters."""
    summary_pbc(_spin_system(np.array([1.5, 0.0, 0.0])), 'pbc')
    plain = capsys.readouterr().out
    for twin in [
        np.array([1.5, -0.0, -0.0]),
        np.array([1.5 + 0j, 0j, 0j]),
        np.array([1.5 + 0j, complex(-0.0, 0.0), 0j]),
    ]:
        summary_pbc(_spin_system(twin), 'pbc')
        assert capsys.readouterr().out == plain


def test_a_non_structure_is_refused():
    with pytest.raises(ValueError, match='spin_system must be a structure'):
        summary_pbc('not a dict', 'pbc')
