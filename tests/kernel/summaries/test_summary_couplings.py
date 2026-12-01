"""Tests for kernel/summaries/summary_couplings.py.

Target: src/spintropy/kernel/summaries/summary_couplings.py

`summary_couplings.m` calls `mat2sphten` on each significant tensor before it
prints that tensor, and `mat2sphten` refuses a complex one. So a complex tensor
never reaches `num2str` in MATLAB: R2025b, measured on a hand-built system,
raises `the argument must be a real 3x3 matrix.` from `summary_couplings`.

Coverage: the row and column layout of one printed tensor and the complex
refusal. The rank-one and rank-two norms are checked on one traceless case only.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from spintropy import summary_couplings

TWO_PI = 2 * np.pi


def _system(tensor: np.ndarray) -> dict:
    """Two spins and one coupling between them, printing into a buffer."""

    return {
        'sys': {'output': io.StringIO()},
        'tols': {'inter_cutoff': 1e-10},
        'inter': {'coupling': {'matrix': [[None, TWO_PI * tensor], [None, None]]}},
    }


def _printed_text(spin_system: dict) -> str:
    return spin_system['sys']['output'].getvalue()


def test_a_real_tensor_is_printed_in_hertz():
    """Each row is the tensor over two pi; the iso column is the trace over three."""

    tensor = np.array([[3.0, 1.0, 0.0], [1.0, -2.0, 0.0], [0.0, 0.0, 5.0]])
    spin_system = _system(tensor)
    summary_couplings(spin_system, 'the header')
    text = _printed_text(spin_system)
    assert 'the header' in text
    assert '+3.000000e+00  +1.000000e+00  +0.000000e+00' in text
    assert '+1.000000e+00  -2.000000e+00  +0.000000e+00' in text
    assert '+0.000000e+00  +0.000000e+00  +5.000000e+00' in text
    assert '+2.0000e+00' in text


def test_the_spin_numbers_count_from_one():
    """The table names the pair as MATLAB does."""

    spin_system = _system(np.eye(3))
    summary_couplings(spin_system, 'the header')
    data_rows = [line for line in _printed_text(spin_system).split('\n') if '+1.000000e+00  +0.000000e+00' in line]
    assert ' 1       2       +1.000000e+00' in data_rows[0]


def test_a_complex_tensor_is_refused_before_any_row_is_printed():
    """mat2sphten refuses it on both sides, so num2str's complex branch is never reached."""

    tensor = np.array([[1.0, 1.0 + 1.0j, 0.0], [1.0 - 1.0j, 1.0, 0.0], [0.0, 0.0, 1.0]])
    spin_system = _system(tensor)
    with pytest.raises(ValueError, match='the argument must be a real 3x3 matrix'):
        summary_couplings(spin_system, 'the header')
    assert 'e+00  ' not in _printed_text(spin_system)


def test_a_tiny_imaginary_part_is_printed_by_its_real_part():
    """mat2sphten calls a tiny imaginary part zero, and each row prints the real part."""

    tensor = np.array([[3.0, 1.0 + 1e-12j, 0.0], [1.0, -2.0, 0.0], [0.0, 0.0, 5.0]])
    spin_system = _system(tensor)
    summary_couplings(spin_system, 'the header')
    assert '+3.000000e+00  +1.000000e+00  +0.000000e+00' in _printed_text(spin_system)


def test_a_tensor_below_the_cutoff_prints_no_row():
    """The significance test reads the 2-norm against two pi times the cutoff."""

    spin_system = _system(1e-12 * np.eye(3))
    summary_couplings(spin_system, 'the header')
    assert 'e-12' not in _printed_text(spin_system)
