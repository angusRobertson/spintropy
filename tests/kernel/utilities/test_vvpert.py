"""Contract tests for src/spintropy/kernel/utilities/vvpert.py.

Three parts of the `H1` contract of `vvpert.m` are guarded here.

The Hermiticity test is tolerant:

    norm(H1-H1',1) > 1e-10*norm(H1,1)

An exact comparison such as `np.array_equal(H1_arr, H1_arr.conj().T)`
**rejects valid input**: anything that has been through a diagonalisation, a
rotation or a sum is Hermitian to about 1e-16 relative and not to zero.
`test_hermitian_to_within_1e15_is_accepted` passes a 4x4 whose (0,1) entry is
nudged by 1e-15 * norm(H1,1), a relative 1-norm asymmetry of 9.919109e-16,
which an exact test refuses.

The second is `H1=H1/2+H1'/2` between `grumble` and the recursion.
`test_the_symmetrisation_is_applied` and
`test_symmetrisation_does_not_move_an_exactly_hermitian_result` pin it from
both sides.

The third is `any(~isfinite(H1),'all')`. Without it an exact Hermiticity test
refuses a `NaN` by accident, `nan != nan`, under a message about Hermiticity
that has nothing to do with the real problem, and `inf == inf` lets an `Inf`
through to produce four `NaN` energies and a `RuntimeWarning`.
`test_non_finite_h1_is_rejected` covers both.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import vvpert

# The recursion is exact to machine precision at these orders on these
# well-separated levels, so the tolerances are absolute floors rather than
# physics thresholds.
RTOL = 1e-12
ATOL = 1e-12

# A well-separated four-level H0, non-degenerate as vvpert requires.
E0 = np.array([-3.0, -1.0, 2.0, 5.0])


def _hermitian(seed=20260902, size=4, scale=0.01):
    """A reproducible, exactly Hermitian complex perturbation."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size))
    return scale * (a + a.conj().T) / 2


def _nudged(mat, relative):
    """The same matrix with a single off-diagonal entry moved off Hermiticity."""
    out = mat.copy()
    out[0, 1] = out[0, 1] + relative * np.linalg.norm(mat, 1)
    return out


def _relative_asymmetry(mat):
    """The quantity vvpert.m's grumble compares against 1e-10."""
    return np.linalg.norm(mat - mat.conj().T, 1) / np.linalg.norm(mat, 1)


def test_hermitian_to_within_1e15_is_accepted():
    """A numerically derived H1 is Hermitian to ~1e-16, not to zero."""

    # Build a perturbation that is Hermitian to about 1e-15 relative
    h1 = _nudged(_hermitian(), 1e-15)

    # An exact Hermiticity test refuses this matrix
    assert not np.array_equal(h1, h1.conj().T)

    # Upstream's tolerant test is five orders of magnitude clear of it
    assert _relative_asymmetry(h1) < 1e-10 / 1e4

    # The function accepts it and returns the exactly-Hermitian answer
    energies, generator = vvpert(E0, h1, 6)
    reference, _ = vvpert(E0, _hermitian(), 6)
    np.testing.assert_allclose(energies, reference, rtol=RTOL, atol=ATOL)
    assert generator.shape == (4, 4)


def test_the_symmetrisation_is_applied():
    """H1=H1/2+H1'/2 runs, so a wobbly H1 behaves as its Hermitian part."""

    # A perturbation just inside the tolerance, and its symmetrised twin
    h1 = _nudged(_hermitian(), 1e-15)
    h1_sym = h1 / 2 + h1.conj().T / 2

    # Both routes must give bit-for-bit identical output
    energies, generator = vvpert(E0, h1, 6)
    energies_sym, generator_sym = vvpert(E0, h1_sym, 6)
    assert np.array_equal(energies, energies_sym)
    assert np.array_equal(generator, generator_sym)


def test_symmetrisation_does_not_move_an_exactly_hermitian_result():
    """The new statement is a bit-for-bit no-op on an exactly Hermitian H1."""

    # Halving and adding the adjoint is exact when the adjoint is already equal
    h1 = _hermitian()
    assert np.array_equal(h1, h1 / 2 + h1.conj().T / 2)

    # So the eighth-order energies still track exact diagonalisation
    energies, _ = vvpert(E0, h1, 8)
    exact = np.sort(np.real(np.linalg.eigvals(np.diag(E0) + h1)))
    np.testing.assert_allclose(np.sort(energies), exact, rtol=RTOL, atol=ATOL)


def test_the_generator_is_anti_hermitian():
    """A Hermitian perturbation gives an anti-Hermitian Van Vleck generator."""

    # Anti-Hermiticity of G is what makes expm(G) unitary
    _, generator = vvpert(E0, _hermitian(), 8)
    np.testing.assert_allclose(generator + generator.conj().T, np.zeros((4, 4)), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize(
    'label, entries',
    [
        ('nan on the diagonal', {(2, 2): np.nan}),
        ('nan off-diagonal, symmetric', {(0, 1): np.nan, (1, 0): np.nan}),
        ('inf on the diagonal', {(2, 2): np.inf}),
        ('inf off-diagonal, symmetric', {(0, 1): np.inf, (1, 0): np.inf}),
    ],
)
def test_non_finite_h1_is_rejected(label, entries):
    """All four are refused, where an exact Hermiticity test alone lets both Inf cases through to NaN energies."""

    # Plant the non-finite entries in an otherwise Hermitian perturbation
    h1 = _hermitian()
    for position, value in entries.items():
        h1[position] = value

    # Upstream's any(~isfinite(H1),'all') clause refuses all four
    with pytest.raises(ValueError, match=r'^H1 must be a finite Hermitian matrix\.$'):
        vvpert(E0, h1, 3)


def test_asymmetry_beyond_the_tolerance_is_still_rejected():
    """Widening the test did not remove it."""

    # A relative asymmetry of 1e-8 is two orders outside upstream's 1e-10
    h1 = _nudged(_hermitian(), 1e-8)
    assert _relative_asymmetry(h1) > 1e-10
    with pytest.raises(ValueError, match=r'^H1 must be a finite Hermitian matrix\.$'):
        vvpert(E0, h1, 3)


def test_asymmetry_inside_the_tolerance_is_accepted():
    """The gate is upstream's 1e-10 relative 1-norm, not a stricter one."""

    # A relative asymmetry of 1e-11 sits just inside the tolerance
    h1 = _nudged(_hermitian(), 1e-11)
    assert 1e-12 < _relative_asymmetry(h1) < 1e-10
    energies, _ = vvpert(E0, h1, 3)
    assert energies.shape == (4,)


def test_a_non_square_h1_is_rejected():
    """size(H1,1)~=size(H1,2) shares the message with the other H1 clauses."""

    # A 4x3 perturbation cannot be Hermitian at all
    with pytest.raises(ValueError, match=r'^H1 must be a finite Hermitian matrix\.$'):
        vvpert(E0, np.zeros((4, 3), dtype=complex), 3)


def test_an_all_zero_h1_is_accepted():
    """norm(H1,1) is zero there, and 0 > 0 is False on both sides."""

    # The tolerance is relative, so the degenerate denominator must not raise
    energies, generator = vvpert(E0, np.zeros((4, 4), dtype=complex), 3)
    np.testing.assert_allclose(energies, E0, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(generator, np.zeros((4, 4)), rtol=ATOL, atol=ATOL)


def test_a_mismatched_e0_is_reported_separately():
    """The dimension clause has its own message in the live .m."""

    # Three energies against a 4x4 perturbation
    with pytest.raises(ValueError, match=r'^dimensions of E0 and H1 must be consistent\.$'):
        vvpert(np.array([-3.0, -1.0, 2.0]), _hermitian(), 3)


def test_a_complex_e0_is_rejected():
    """MATLAB's isreal is a property of the stored array, and so is isrealobj."""

    # A complex-typed E0 with real values is still complex-typed
    with pytest.raises(ValueError, match=r'^E0 must be a real column vector\.$'):
        vvpert(E0.astype(complex), _hermitian(), 3)


@pytest.mark.parametrize('order', [0, -1, 2.5])
def test_a_bad_order_is_rejected(order):
    """order must be a positive real integer, as the .m says."""

    # Zero, negative and fractional orders all fail the same clause
    with pytest.raises(ValueError, match=r'^order must be a positive real integer\.$'):
        vvpert(E0, _hermitian(), order)


def test_degenerate_energies_are_reported_at_runtime():
    """The reciprocal-gap matrix is where a degeneracy shows up."""

    # Two coincident levels make 1/(E0'-E0) non-finite off the diagonal
    with pytest.raises(ValueError, match=r'^H0 has degenerate energy levels\.$'):
        vvpert(np.array([-3.0, -3.0, 2.0, 5.0]), _hermitian(), 3)
