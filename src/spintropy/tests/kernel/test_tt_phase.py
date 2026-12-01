"""
Tests phase-independent tensor-train compression error budgets. Syntax:

    test_tt_phase()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The checks cover signed and complex coefficients, genuine rank reduction,
zero boundaries, and spin products.

Finite tolerances bound the absolute Frobenius error. Zero tolerance
comparisons allow numerical roundoff but require all resolved ranks.

Translated from test_tt_phase.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import TtClass
from spintropy.kernel.overloads.ttclass.full import full as tt_full
from spintropy.kernel.overloads.ttclass.pack import pack
from spintropy.kernel.overloads.ttclass.ranks import ranks
from spintropy.kernel.overloads.ttclass.shrink import shrink
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_tt_phase() -> None:
    """Compression must honour absolute error budgets independently of coefficient phase."""

    # Initialise the regression record and reproducible complex fixtures
    # DIV: 2498978b1e056407221126
    rng_state = np.random.get_state()
    try:
        np.random.seed(240924)
        phases = np.array([1, -1, 1j, -1j, np.exp(0.37j), 2 + 3j])
        max_error = 0.0
        reduced_cases = 0

        # Exercise independent complex cores and ranks across two sweep lengths
        for ncores in range(2, 4):
            cores: list[list[np.ndarray | None]] = [[None] * 3 for _ in range(ncores)]
            for k in range(ncores * 3):
                core = np.random.randn(2, 2) + 1j * np.random.randn(2, 2)
                cores[k % ncores][k // ncores] = core / np.linalg.norm(core, 'fro')
            for nranks in range(1, 4):
                if nranks == 1:
                    weights: int | list[float] = 1
                elif nranks == 2:
                    weights = [1, 1e-5]
                else:
                    weights = [1, 0.15, 1e-5]

                # Keep phase in the coefficient of an already packed train
                P = pack(TtClass(weights, [row[:nranks] for row in cores], 1e-3 * np.ones(nranks) / nranks))
                exact = pack(TtClass(weights, [row[:nranks] for row in cores], np.zeros(nranks)))
                reference = tt_full(P)
                for scale in (0.2, 7.0):
                    for phase in phases:
                        Q = (scale * phase) * P
                        rounded = shrink(Q)
                        expected = (scale * phase) * reference
                        residual = np.linalg.norm(tt_full(rounded) - expected, 'fro')
                        roundoff = 1e-12 * max(1, np.linalg.norm(expected, 'fro'))
                        max_error = max(max_error, residual)
                        label = (
                            f'{ncores} cores, rank {nranks}, scale {scale:.1f}, '
                            f'phase {phase.real:.2f}{phase.imag:+.2f}i'
                        )
                        test_close(
                            label,
                            tt_full(rounded),
                            expected,
                            Q.tolerance[0],
                            1e-12,
                            'absolute Frobenius truncation budget',
                        )

                        # Require measurable truncation rather than an exact low-rank identity
                        # DIV: 63bad2c1eb9b6a6cb638b6
                        if nranks > 1:
                            if not (residual > 100 * np.finfo(float).eps * max(1, np.linalg.norm(expected, 'fro'))):
                                raise AssertionError('Assertion failed.')
                            if not np.all(ranks(rounded)[1:-1, 0] < ranks(Q)[1:-1, 0]):
                                raise AssertionError('Assertion failed.')
                            reduced_cases = reduced_cases + 1

                        # Zero tolerance must retain the resolved rank and the dense value
                        exact_round = shrink((scale * phase) * exact)
                        if not np.all(ranks(exact_round) == ranks(exact)):
                            raise AssertionError('Assertion failed.')
                        test_close(
                            'zero tolerance: ' + label,
                            tt_full(exact_round),
                            expected,
                            roundoff,
                            0,
                            'zero tolerance permits only numerical roundoff',
                        )

        # Preserve the public compressor zero-coefficient escape at both tolerances
        for tolerance in (0.0, 1e-3):
            zero_train = shrink(TtClass(0, [[row[0]] for row in cores], tolerance))
            test_close(
                'zero coefficient',
                tt_full(zero_train),
                np.zeros((2**ncores, 2**ncores)),
                0,
                0,
                'a zero coefficient must return an exact finite zero',
            )

        # Multiply a signed Hermitian spin coupling with genuinely complex local factors
        spin_x = np.array([[0, 1], [1, 0]]) / 2
        spin_y = np.array([[0, -1j], [1j, 0]]) / 2
        spin_z = np.array([[1, 0], [0, -1]]) / 2
        left = (spin_x + spin_y) / np.sqrt(2)
        right = (spin_y + spin_z) / np.sqrt(2)
        H = TtClass(-2 * np.pi * 150, [[left], [right]], 1e-8)
        P = TtClass(1, [[np.eye(2)], [np.eye(2)]], 0)
        expected = -2 * np.pi * 150 * np.kron(left, right)
        if not (np.linalg.norm(expected - expected.conj().T, 'fro') == 0):
            raise AssertionError('Assertion failed.')
        observed = tt_full(H @ P)
        test_close(
            'signed Hermitian spin product',
            observed,
            expected,
            1e-8,
            0,
            'negative interaction coefficients must survive TT multiplication',
        )
        test_close(
            'spin product Hermiticity',
            observed,
            observed.conj().T,
            1e-12,
            0,
            'compression must preserve the Hermitian product to roundoff',
        )
        print(
            f'TT_PHASE max_error={max_error:.15g} reduced_cases={reduced_cases} '
            f'spin_error={np.linalg.norm(observed - expected, "fro"):.15g}'
        )

    finally:
        # Restore the random number generator state the test found
        np.random.set_state(rng_state)
