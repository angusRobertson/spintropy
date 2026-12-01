"""Tests for kernel/utilities/rlx_t1_t2.py.

The expected behaviour is MATLAB R2025b's, measured by running
`rlx_t1_t2.m` on one spin with the basis `[0;1;2;3]` at Euler angles `[0 0 0]`:

    r1=2, r2=5, as scalars or as handles   diag(R1)=[0;0;-2;0], diag(R2)=[0;-5;0;-5]
    a handle returning 1+0.5i, in r1 or r2 error: all R1 and R2 relaxation rates must be real numbers.
    a scalar 1+0.5i                        the same error
    a tensor (1+0.5i)*eye(3)               the same error
    complex(1,0), as a handle or a scalar  diag(R1)=[0;0;-1;0], real

MATLAB turns the rate vector complex when a complex value with a nonzero
imaginary part is assigned into it, and its guard then fires. In a float64
vector numpy would keep the real part and only warn, so the guard could never
fire.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import rlx_t1_t2

REAL_MESSAGE = 'all R1 and R2 relaxation rates must be real numbers.'


def _spin_system(r1_rate, r2_rate):
    """One spin, its unit state and its three rank-one states."""

    return {
        'bas': {'formalism': 'sphten-liouv', 'basis': np.array([[0], [1], [2], [3]])},
        'comp': {'isotopes': ['1H']},
        'rlx': {'r1_rates': [r1_rate], 'r2_rates': [r2_rate]},
    }


def _diagonals(r1_rate, r2_rate, euler_angles=(0, 0, 0)):
    """The diagonals of the two relaxation superoperators."""

    r1_op, r2_op = rlx_t1_t2(_spin_system(r1_rate, r2_rate), euler_angles)
    return r1_op.diagonal(), r2_op.diagonal()


class TestRealRatesAgainstMatlab:
    """Real rates, which no dtype handling may move."""

    @pytest.mark.parametrize(
        'r1_rate, r2_rate',
        [
            (2.0, 5.0),
            (2, 5),
            (np.float64(2.0), np.int64(5)),
            (lambda alpha, beta, gamma: 2.0, lambda alpha, beta, gamma: 5.0),
            (np.diag([1.0, 1.0, 2.0]), np.diag([0.0, 0.0, 5.0])),
        ],
    )
    def test_every_specification_gives_the_same_superoperators(self, r1_rate, r2_rate):
        r1_diagonal, r2_diagonal = _diagonals(r1_rate, r2_rate)

        np.testing.assert_array_equal(r1_diagonal, [0.0, 0.0, -2.0, 0.0])
        np.testing.assert_array_equal(r2_diagonal, [0.0, -5.0, 0.0, -5.0])

    def test_the_superoperators_are_real(self):
        r1_op, r2_op = rlx_t1_t2(_spin_system(2.0, 5.0))

        assert np.isrealobj(r1_op.data) and np.isrealobj(r2_op.data)

    def test_negative_rates_pass(self):
        """The guard asks only for real numbers."""

        r1_diagonal, _ = _diagonals(-2.0, 5.0)

        np.testing.assert_array_equal(r1_diagonal, [0.0, 0.0, 2.0, 0.0])


class TestTheRealnessGuard:
    """A nonzero imaginary part reaches the guard from all three branches."""

    @pytest.mark.parametrize(
        'value',
        [
            lambda alpha, beta, gamma: np.complex128(1 + 0.5j),
            lambda alpha, beta, gamma: 1 + 0.5j,
            1 + 0.5j,
            np.complex128(1 + 0.5j),
            (1 + 0.5j) * np.eye(3),
        ],
    )
    @pytest.mark.parametrize('side', ['r1', 'r2'])
    def test_a_complex_rate_is_refused(self, value, side):
        r1_rate, r2_rate = (value, 5.0) if side == 'r1' else (2.0, value)

        with pytest.raises(ValueError, match=REAL_MESSAGE):
            _diagonals(r1_rate, r2_rate)

    def test_a_complex_rate_gives_no_complex_warning(self):
        """The refusal is the guard's error, not numpy's ComplexWarning."""

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with pytest.raises(ValueError, match=REAL_MESSAGE):
                _diagonals(lambda alpha, beta, gamma: np.complex128(1 + 0.5j), 5.0)


class TestAZeroImaginaryPartNarrows:
    """MATLAB narrows complex(1,0) on assignment, so the guard does not fire."""

    @pytest.mark.parametrize('value', [lambda alpha, beta, gamma: complex(1, 0), complex(1, 0), np.complex128(1, 0)])
    def test_it_passes_as_the_real_value(self, value):
        r1_diagonal, r2_diagonal = _diagonals(value, 5.0)

        assert np.isrealobj(r1_diagonal)
        np.testing.assert_array_equal(r1_diagonal, [0.0, 0.0, -1.0, 0.0])
        np.testing.assert_array_equal(r2_diagonal, [0.0, -5.0, 0.0, -5.0])


class TestTheAngles:
    """The anisotropic branches need Euler angles."""

    @pytest.mark.parametrize('value', [np.eye(3), lambda alpha, beta, gamma: 1.0])
    def test_they_must_be_supplied(self, value):
        with pytest.raises(ValueError, match='Euler angles must be specified'):
            rlx_t1_t2(_spin_system(value, 5.0))


class TestGrumble:
    """Upstream's clauses."""

    def test_a_hilbert_space_system_is_refused(self):
        spin_system = _spin_system(2.0, 5.0)
        spin_system['bas']['formalism'] = 'zeeman-hilb'

        with pytest.raises(ValueError, match='this function is only available in sphten-liouv formalism.'):
            rlx_t1_t2(spin_system)

    def test_an_unknown_specification_is_refused(self):
        with pytest.raises(ValueError, match='unknown R1 rate specification.'):
            _diagonals('fast', 5.0)
