"""Tests for kernel/summaries/summary_rlx_t1_t2.py.

Target: src/spintropy/kernel/summaries/summary_rlx_t1_t2.py

The `.m`'s `rate_text` helper dispatches three ways, so a relaxation rate may
be a scalar, an anisotropic 3x3 tensor, or an orientation-dependent function
handle, and the summary prints a different column for each. `_rate_text`
dispatches the same way.

**The scalar branch is the one with a measured oracle.** MATLAB's
`num2str(rate,'%+0.5e   ')` was run in R2025b for every case asserted below,
and the expected strings here are its output, transcribed:

    num2str(1+2i,  '%+0.5e   ')   ->  +1.00000e+00+2.00000e+00i
    num2str(1-2i,  '%+0.5e   ')   ->  +1.00000e+00-2.00000e+00i
    num2str(complex(1,0), ...)    ->  +1.00000e+00
    num2str(-0,    '%+0.5e   ')   ->  +0.00000e+00
    num2str(3.5,   '%+0.5e   ')   ->  +3.50000e+00

The complex case is why these exist. `isnumeric` is true for a complex scalar
in MATLAB, so a complex rate reaches `num2str`, which formats the real and
imaginary parts with the same specifier and concatenates them. `float()` would
discard the imaginary part with a `ComplexWarning` and no exception -- a
silently wrong number.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from spintropy.kernel.summaries.summary_rlx_t1_t2 import _rate_text, summary_rlx_t1_t2


# --------------------------------------------------------------------------
# rate_text, the scalar branch
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('rate', 'expected'),
    [
        (3.5, '+3.50000e+00'),
        (np.float64(2.5), '+2.50000e+00'),
        (-0.0, '+0.00000e+00'),
        (1 + 2j, '+1.00000e+00+2.00000e+00i'),
        (1 - 2j, '+1.00000e+00-2.00000e+00i'),
        (complex(1, 0), '+1.00000e+00'),
    ],
)
def test_a_scalar_rate_renders_as_matlab_num2str_does(rate, expected):
    """Every expected value here is MATLAB R2025b output, transcribed."""

    assert _rate_text(rate) == expected


def test_a_complex_rate_keeps_its_imaginary_part():
    """The imaginary part is printed, where float() would drop it in silence."""

    text = _rate_text(1 + 2j)
    assert text.endswith('i')
    assert '+2.00000e+00' in text


def test_a_one_element_array_is_a_scalar_to_matlab():
    """`isscalar` counts elements, so a 1x1 takes the scalar branch."""

    assert _rate_text(np.array([[1 + 2j]])) == '+1.00000e+00+2.00000e+00i'


# --------------------------------------------------------------------------
# rate_text, the other two branches
# --------------------------------------------------------------------------


def test_a_tensor_rate_renders_as_anisotropic():
    """`isnumeric(rate)` without `isscalar` is the 3x3 relaxation tensor."""

    assert _rate_text(np.eye(3)) == 'anisotropic    '


def test_a_function_handle_rate_renders_as_orientation():
    """Anything failing `isnumeric` is the orientation-dependent handle."""

    assert _rate_text(lambda alp, bet, gam: 1.0) == 'orientation    '


def test_a_logical_is_not_numeric_to_matlab():
    """`isnumeric(true)` is false, measured on R2025b."""

    assert _rate_text(True) == 'orientation    '


# --------------------------------------------------------------------------
# The table, and grumble
# --------------------------------------------------------------------------


def _system(r1, r2):
    """The smallest spin_system this function reads."""

    return {
        'comp': {'nspins': len(r1), 'isotopes': ['1H'] * len(r1), 'labels': [None] * len(r1)},
        'rlx': {'r1_rates': r1, 'r2_rates': r2},
        'sys': {'output': 'hush'},
    }


def test_the_three_branches_reach_the_table_together():
    """One spin of each kind, so the dispatch is exercised end to end."""

    sink = io.StringIO()
    system = _system([2.5, np.eye(3), lambda a, b, g: 1.0], [1 + 2j, np.eye(3), 3.0])
    system['sys']['output'] = sink
    summary_rlx_t1_t2(system, 'relaxation rates')
    printed = sink.getvalue()

    assert '+2.50000e+00' in printed
    assert '+1.00000e+00+2.00000e+00i' in printed
    assert 'anisotropic' in printed
    assert 'orientation' in printed


def test_a_non_struct_system_is_refused():
    with pytest.raises(ValueError, match='spin_system must be a structure'):
        summary_rlx_t1_t2([1, 2, 3], 'header')


def test_a_non_string_header_is_refused():
    with pytest.raises(ValueError, match='header must be a character string'):
        summary_rlx_t1_t2(_system([1.0], [1.0]), 42)
