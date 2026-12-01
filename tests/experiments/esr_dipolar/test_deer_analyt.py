"""Tests for experiments/esr_dipolar/deer_analyt.py: a single time point.

In MATLAB a scalar `t` is a 1x1 array, and `deer(t==0)=1` works on it. In Python,
arithmetic on a number gives a numpy scalar, which takes no item assignment, and a
Python float zero divides by zero before getting that far, so a single time point
needs handling of its own. The reference numbers below come from running the `.m`
in R2025b.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.experiments.esr_dipolar.deer_analyt import deer_analyt

D = 1e7
HALF_MICROSECOND = 0.5e-6

# What the .m returns for deer_analyt(1e7,0,0.5e-6)
MATLAB_VALUE = -0.12641687565371301

SCALAR_SPELLINGS = [
    pytest.param(lambda value: value, id='float'),
    pytest.param(np.float64, id='numpy'),
    pytest.param(np.asarray, id='0-d'),
]


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
class TestASingleTimePoint:
    @pytest.mark.parametrize('spelling', SCALAR_SPELLINGS)
    def test_time_zero_is_one(self, spelling):
        """The fix-up the .m needs a 1x1 array for: the formula alone is indeterminate here."""
        assert deer_analyt(D, 0, spelling(0.0)) == 1.0

    def test_an_integer_zero_is_one(self):
        assert deer_analyt(D, 0, 0) == 1.0

    @pytest.mark.parametrize('spelling', SCALAR_SPELLINGS)
    def test_a_later_time_gives_what_the_m_gives(self, spelling):
        answer = deer_analyt(D, 0, spelling(HALF_MICROSECOND))
        assert np.shape(answer) == ()
        assert float(answer) == pytest.approx(MATLAB_VALUE, rel=1e-13)

    def test_a_scalar_equals_the_one_element_array_exactly(self):
        assert deer_analyt(D, 0, HALF_MICROSECOND) == deer_analyt(D, 0, np.array([HALF_MICROSECOND]))[0]

    def test_a_short_time_approaches_the_value_at_zero(self):
        """The limit the fix-up stands in for, from the formula itself."""
        assert float(deer_analyt(D, 0, 1e-13)) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
class TestWhatWorkedBefore:
    def test_a_vector_gives_what_the_m_gives(self):
        answer = deer_analyt(D, 0, np.array([0.0, HALF_MICROSECOND]))
        assert answer.shape == (2,)
        assert answer[0] == 1.0
        assert answer[1] == pytest.approx(MATLAB_VALUE, rel=1e-13)

    @pytest.mark.parametrize('shape', [(1,), (1, 1), (3,), (3, 1), (1, 3)])
    def test_the_answer_has_the_dimension_of_t(self, shape):
        assert deer_analyt(D, 0, np.full(shape, HALF_MICROSECOND)).shape == shape

    def test_the_time_axis_is_left_alone(self):
        time_axis = np.array([0.0, HALF_MICROSECOND])
        deer_analyt(D, 0, time_axis)
        assert np.array_equal(time_axis, [0.0, HALF_MICROSECOND])

    def test_a_negative_scalar_is_refused(self):
        with pytest.raises(ValueError, match='non-negative'):
            deer_analyt(D, 0, -1.0)
