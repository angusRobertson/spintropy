"""Tests for cart2mode.

Reference values in the ORACLE_* constants were produced by running
kernel/conventions/transforms/cart2mode.m under MATLAB R2025b on the
identical literal inputs constructed below, printed with
fprintf('%.17g'). They are MATLAB's answers, not cart2mode's.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import cart2mode

# Zero-point displacement scale, 1e10*sqrt(hbar/(m*omega)), in Angstrom
ORACLE_SCALE_M1_F3E13 = 0.1835536267571147
ORACLE_SCALE_M16_F3E13 = 0.045888406689278675

# First order, two atoms of different mass, cart_derivs = reshape(1:54,3,3,6)
ORACLE_A = np.array(
    [
        [3.3957420950066215, 4.2905660254475562, 5.1853899558884899],
        [3.6940167384869333, 4.5888406689278671, 5.4836645993688018],
        [3.9922913819672448, 4.8871153124081790, 5.7819392428491128],
    ]
)

# Second order, one atom, disjoint eigenvector supports, reshape(1:27,1,3,3,3)
ORACLE_B = np.array([[0.059559487322328547, 0.065515436054561407, 0.071471384786794254]])

# First order, 1x3 zeeman_mod output shape, single atom
ORACLE_C = np.array([[1.1599923392700426, -1.4206647750610637, 1.7074044544311866]])


def case_a():
    """First order, N=2, the case that pins the kron mass expansion."""
    cart_derivs = np.arange(1.0, 55.0).reshape(3, 3, 6, order='F')
    eigvecs = np.array([[0.5], [0.5], [0.5], [0.5], [0.0], [0.0]])
    masses = np.array([[1.0], [16.0]])
    return cart_derivs, eigvecs, masses, 3e13


def case_b():
    """Second order, N=1, the case that pins the contraction index order."""
    cart_derivs = np.arange(1.0, 28.0).reshape(1, 3, 3, 3, order='F')
    eigvecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    masses = np.array([[12.0]])
    return cart_derivs, eigvecs, masses, np.array([[1e13, 2e13]])


def case_c():
    """First order, N=1, zeeman_mod output shape."""
    cart_derivs = np.array([2.0, -3.0, 5.0, 7.0, -11.0, 13.0, 17.0, -19.0, 23.0]).reshape(1, 3, 3, order='F')
    eigvecs = np.array([[0.0], [0.6], [0.8]])
    masses = np.array([[14.0]])
    return cart_derivs, eigvecs, masses, 1.7e13


# MATLAB oracle agreement


def test_first_order_matches_matlab():
    """First order conversion reproduces MATLAB to the last bit."""
    assert np.array_equal(cart2mode(*case_a()), ORACLE_A)


def test_second_order_matches_matlab():
    """Second order conversion reproduces MATLAB to the last bit."""
    assert np.array_equal(cart2mode(*case_b()), ORACLE_B)


def test_zeeman_shape_matches_matlab():
    """A 1x3 zeeman_mod derivative reproduces MATLAB to the last bit."""
    assert np.array_equal(cart2mode(*case_c()), ORACLE_C)


def test_output_shape_is_the_leading_two_dimensions():
    """mode_derivs is [d1 d2], whatever the number of degrees of freedom."""
    assert cart2mode(*case_a()).shape == (3, 3)
    assert cart2mode(*case_b()).shape == (1, 3)
    assert cart2mode(*case_c()).shape == (1, 3)


# The physics the scale factors encode


def test_zero_point_scale_is_in_angstrom():
    """A unit eigenvector on one degree of freedom returns the raw scale.

    cart_derivs is unity on that degree of freedom and zero elsewhere, so
    the answer is 1e10*sqrt(hbar/(m*omega)) itself: the metre-to-Angstrom
    factor is what makes it 0.18, not 1.8e-11.
    """
    cart_derivs = np.zeros((1, 1, 3))
    cart_derivs[0, 0, 0] = 1.0
    got = cart2mode(cart_derivs, np.array([[1.0], [0.0], [0.0]]), np.array([[1.0]]), 3e13)
    assert got[0, 0] == pytest.approx(ORACLE_SCALE_M1_F3E13, rel=1e-14)
    assert 0.01 < got[0, 0] < 1.0


def test_mass_expands_per_degree_of_freedom_not_per_atom():
    """kron(masses,[1;1;1]) repeats each mass three times, in place.

    The fourth degree of freedom belongs to the second atom, so it carries
    the second mass. A tiling expansion would give it the first.
    """
    cart_derivs = np.zeros((1, 1, 6))
    cart_derivs[0, 0, 3] = 1.0
    eigvecs = np.array([[0.0], [0.0], [0.0], [1.0], [0.0], [0.0]])
    got = cart2mode(cart_derivs, eigvecs, np.array([[1.0], [16.0]]), 3e13)
    assert got[0, 0] == pytest.approx(ORACLE_SCALE_M16_F3E13, rel=1e-14)
    assert got[0, 0] != pytest.approx(ORACLE_SCALE_M1_F3E13, rel=1e-6)


def test_scale_falls_as_inverse_square_root_of_mass_and_frequency():
    """sqrt(hbar/(m*omega)): quadrupling either halves the displacement."""
    cart_derivs = np.zeros((1, 1, 3))
    cart_derivs[0, 0, 2] = 1.0
    eigvecs = np.array([[0.0], [0.0], [1.0]])
    base = cart2mode(cart_derivs, eigvecs, np.array([[3.0]]), 1e13)[0, 0]
    heavy = cart2mode(cart_derivs, eigvecs, np.array([[12.0]]), 1e13)[0, 0]
    fast = cart2mode(cart_derivs, eigvecs, np.array([[3.0]]), 4e13)[0, 0]
    assert heavy == pytest.approx(base / 2, rel=1e-14)
    assert fast == pytest.approx(base / 2, rel=1e-14)


def test_second_order_uses_the_first_column_on_the_third_axis():
    """The two eigenvectors contract different axes of cart_derivs.

    cart_derivs is unity at [0,0,0,1] alone. The first eigenvector must
    meet axis 2 and the second axis 3, so only e1[0]*e2[1] survives; the
    transposed reading would pick up nothing at all.
    """
    cart_derivs = np.zeros((1, 1, 3, 3))
    cart_derivs[0, 0, 0, 1] = 1.0
    eigvecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    frqs = np.array([[1e13, 2e13]])
    masses = np.array([[12.0]])
    assert cart2mode(cart_derivs, eigvecs, masses, frqs)[0, 0] != 0.0

    transposed = np.zeros((1, 1, 3, 3))
    transposed[0, 0, 1, 0] = 1.0
    assert cart2mode(transposed, eigvecs, masses, frqs)[0, 0] == 0.0


# Invariants: the eigenvector basis is not unique, so test what is promised


def test_first_order_is_odd_under_eigenvector_sign_flip():
    """An eigenvector sign is arbitrary; the first order result tracks it."""
    cart_derivs, eigvecs, masses, frqs = case_a()
    plus = cart2mode(cart_derivs, eigvecs, masses, frqs)
    minus = cart2mode(cart_derivs, -eigvecs, masses, frqs)
    assert np.allclose(minus, -plus, rtol=0, atol=1e-13)


def test_second_order_is_even_under_a_simultaneous_sign_flip():
    """Bilinear in the two eigenvectors: flipping both changes nothing."""
    cart_derivs, eigvecs, masses, frqs = case_b()
    ref = cart2mode(cart_derivs, eigvecs, masses, frqs)
    both = cart2mode(cart_derivs, -eigvecs, masses, frqs)
    one = cart2mode(cart_derivs, eigvecs * np.array([1.0, -1.0]), masses, frqs)
    assert np.allclose(both, ref, rtol=0, atol=1e-13)
    assert np.allclose(one, -ref, rtol=0, atol=1e-13)


def test_second_order_column_order_is_immaterial_for_a_symmetric_hessian():
    """Swap the eigenvector columns and their frequencies together.

    A true second derivative array is symmetric in its last two indices,
    and then the pairing of column to axis carries no information: the
    caller may hand the two modes over in either order.
    """
    raw = np.arange(1.0, 82.0).reshape(3, 3, 3, 3, order='F')
    cart_derivs = (raw + np.swapaxes(raw, 2, 3)) / 2
    eigvecs = np.array([[0.6, 0.0], [0.8, 0.0], [0.0, 1.0]])
    frqs = np.array([[1e13, 2.5e13]])
    masses = np.array([[12.0]])
    straight = cart2mode(cart_derivs, eigvecs, masses, frqs)
    swapped = cart2mode(cart_derivs, eigvecs[:, ::-1], masses, frqs[:, ::-1])
    assert np.allclose(swapped, straight, rtol=1e-12, atol=1e-12)


def test_result_is_linear_in_the_cartesian_derivatives():
    """Raw Taylor derivatives are returned, so scaling passes straight through."""
    cart_derivs, eigvecs, masses, frqs = case_a()
    ref = cart2mode(cart_derivs, eigvecs, masses, frqs)
    scaled = cart2mode(3.0 * cart_derivs, eigvecs, masses, frqs)
    assert np.allclose(scaled, 3.0 * ref, rtol=1e-14, atol=0)


# Python vector-shape acceptance


def test_one_dimensional_vectors_are_accepted():
    """A bare 1-D vector is the Python spelling of a MATLAB column."""
    cart_derivs, eigvecs, masses, frqs = case_a()
    flat = cart2mode(cart_derivs, eigvecs.ravel(), masses.ravel(), frqs)
    assert np.array_equal(flat, ORACLE_A)


def test_second_order_accepts_a_flat_frequency_pair():
    """frqs may be (2,) as well as MATLAB's (1,2)."""
    cart_derivs, eigvecs, masses, frqs = case_b()
    assert np.array_equal(cart2mode(cart_derivs, eigvecs, masses, np.array([1e13, 2e13])), ORACLE_B)


def test_integer_dtype_masses_are_accepted():
    """DIVERGENCE, measured: MATLAB's grumble admits int64 and its body refuses it.

    `isnumeric(int64(...))` is true and `isfinite(int64(8))` returns logical 1
    in R2025b, so cart2mode.m's grumble passes an integer `masses` straight
    through -- and `kron(masses,[1;1;1])` then dies with 'Integers can only be
    combined with integers of the same class, or scalar doubles.'

    cart2mode promotes to float64 and returns the arithmetically correct answer,
    which is the same call mev2hz.py makes at DIV: 9579448b8ef209ca9df361. So
    ORACLE_A below is what MATLAB gives for *double* masses, not what it gives
    for these.
    """
    cart_derivs, eigvecs, _, frqs = case_a()
    got = cart2mode(cart_derivs, eigvecs, np.array([[1], [16]], dtype=np.int64), frqs)
    assert np.array_equal(got, ORACLE_A)


# The reduction, DIV: 1866fc89ab27b2bcb9a1b8


class TestTheReductionIsPairwiseAndMatlabIsSequential:
    """np.sum is pairwise, and a left-to-right sum reproduces MATLAB R2025b's answer where np.sum misses it.

    The two are the same operation below numpy's 8-element unrolling threshold and
    diverge above it. The contracted axis here is 3N, so the boundary is N == 3
    atoms -- and every frozen oracle in this file sits below it (case_a is N=2,
    case_b and case_c are N=1). That is why their np.array_equal assertions are
    sound, and it is not a general property of cart2mode.

    Measured over 90 randomised cases against R2025b: 0 of 108 values differ at
    3N <= 6, and 27 of 54 differ at 3N == 9, worst relative difference 1.0e-13.
    """

    # N = 3, nine dense degrees of freedom. MATLAB R2025b, num2hex 3fdb6db6e1c436d4.
    MATLAB_N3 = 0.42857143447404877

    @staticmethod
    def case():
        v = np.arange(1.0, 10.0)
        eigvecs = (v / np.linalg.norm(v)).reshape(-1, 1)
        cart_derivs = np.array([[[37.0, 19.0, 0.5, 7.0, 7.0, 1.0, 2.0, 1.0, -1.0]]])
        return cart_derivs, eigvecs, np.array([[12.0], [14.0], [16.0]]), 3.7e13

    @staticmethod
    def sequential(cart_derivs, eigvecs, masses, frqs):
        """cart2mode's own arithmetic, summed left to right."""
        dof_masses = np.kron(masses.reshape(-1), np.ones(3)) * 1.66053906892e-27
        scales = 1e10 * eigvecs * np.sqrt((6.62607015e-34 / (2 * np.pi)) / (dof_masses[:, None] * (2 * np.pi * frqs)))
        products = (cart_derivs * scales.reshape(1, 1, -1))[0, 0]
        total = 0.0
        for term in products:
            total = total + term
        return total

    def test_the_port_does_not_reproduce_matlab_at_three_atoms(self):
        """The measured divergence, stated as a value rather than described."""
        got = cart2mode(*self.case())[0, 0]
        assert got != self.MATLAB_N3
        assert got == pytest.approx(self.MATLAB_N3, rel=1e-15)

    def test_a_sequential_sum_reproduces_matlab_exactly(self):
        """Which is what localises the difference to the reduction alone.

        The constants, the kron expansion, the zero-point scaling and the
        elementwise product are all bit-identical to MATLAB; swapping only the
        summation order recovers MATLAB's double exactly.
        """
        assert self.sequential(*self.case()) == self.MATLAB_N3

    def test_the_gap_is_two_ulp_not_a_structural_error(self):
        """A tolerance-based test would never see this, which is the point."""
        got = cart2mode(*self.case())[0, 0]
        assert abs(got - self.MATLAB_N3) <= 2 * np.spacing(abs(self.MATLAB_N3))

    def test_the_frozen_oracles_sit_below_the_threshold(self):
        """Why ORACLE_A/B/C may be asserted with np.array_equal and a fourth may not.

        Guards the three bit-exact tests above from being extended to N >= 3 in
        the same style, where they would fail for a reason that is not a defect.
        """
        assert case_a()[1].shape[0] == 6
        assert case_b()[1].shape[0] == 3
        assert case_c()[1].shape[0] == 3
        for case in (case_a, case_b, case_c):
            cart_derivs, eigvecs, masses, frqs = case()
            if cart_derivs.ndim == 3:
                products = cart_derivs * (
                    1e10
                    * eigvecs
                    * np.sqrt(
                        (6.62607015e-34 / (2 * np.pi))
                        / ((np.kron(masses.reshape(-1), np.ones(3)) * 1.66053906892e-27)[:, None] * (2 * np.pi * frqs))
                    )
                ).reshape(1, 1, -1)
                assert products.shape[2] <= 8


# Grumbles: every error the .m can raise


def test_grumble_non_finite_cart_derivs():
    cart_derivs, eigvecs, masses, frqs = case_a()
    bad = cart_derivs.copy()
    bad[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match='cart_derivs must be an array of finite real numbers'):
        cart2mode(bad, eigvecs, masses, frqs)


def test_grumble_complex_cart_derivs():
    cart_derivs, eigvecs, masses, frqs = case_a()
    with pytest.raises(ValueError, match='cart_derivs must be an array of finite real numbers'):
        cart2mode(cart_derivs.astype(complex), eigvecs, masses, frqs)


def test_grumble_wrong_number_of_dimensions():
    _, eigvecs, masses, frqs = case_a()
    with pytest.raises(ValueError, match='three \\(first order\\) or four \\(second order\\) dimensions'):
        cart2mode(np.ones((3, 6)), eigvecs, masses, frqs)
    with pytest.raises(ValueError, match='three \\(first order\\) or four \\(second order\\) dimensions'):
        cart2mode(np.ones((3, 3, 6, 6, 2)), eigvecs, masses, frqs)


def test_grumble_non_positive_mass():
    cart_derivs, eigvecs, _, frqs = case_a()
    with pytest.raises(ValueError, match='masses must be a column vector of positive real numbers'):
        cart2mode(cart_derivs, eigvecs, np.array([[1.0], [-16.0]]), frqs)
    with pytest.raises(ValueError, match='masses must be a column vector of positive real numbers'):
        cart2mode(cart_derivs, eigvecs, np.array([[1.0], [0.0]]), frqs)


def test_grumble_masses_must_be_a_column():
    cart_derivs, eigvecs, _, frqs = case_a()
    with pytest.raises(ValueError, match='masses must be a column vector of positive real numbers'):
        cart2mode(cart_derivs, eigvecs, np.array([[1.0, 16.0]]), frqs)


def test_grumble_complex_eigvecs():
    cart_derivs, eigvecs, masses, frqs = case_a()
    with pytest.raises(ValueError, match='eigvecs must be an array of finite real numbers'):
        cart2mode(cart_derivs, eigvecs.astype(complex) * 1j, masses, frqs)


def test_grumble_eigvecs_row_count():
    cart_derivs, _, masses, frqs = case_a()
    with pytest.raises(ValueError, match='three times the number of masses'):
        cart2mode(cart_derivs, np.ones((5, 1)) / np.sqrt(5), masses, frqs)


def test_grumble_non_positive_frequency():
    cart_derivs, eigvecs, masses, _ = case_a()
    with pytest.raises(ValueError, match='frqs must be an array of positive real numbers'):
        cart2mode(cart_derivs, eigvecs, masses, -3e13)
    with pytest.raises(ValueError, match='frqs must be an array of positive real numbers'):
        cart2mode(cart_derivs, eigvecs, masses, 0.0)


def test_grumble_first_order_third_dimension_mismatch():
    _, eigvecs, masses, frqs = case_a()
    with pytest.raises(ValueError, match='third dimension of cart_derivs must match'):
        cart2mode(np.ones((3, 3, 5)), eigvecs, masses, frqs)


def test_grumble_first_order_rejects_two_columns():
    cart_derivs, _, masses, frqs = case_a()
    eigvecs = np.zeros((6, 2))
    eigvecs[0, 0] = 1.0
    eigvecs[1, 1] = 1.0
    with pytest.raises(ValueError, match='first order conversion requires eigvecs with one column'):
        cart2mode(cart_derivs, eigvecs, masses, frqs)


def test_grumble_first_order_rejects_vector_frequency():
    cart_derivs, eigvecs, masses, _ = case_a()
    with pytest.raises(ValueError, match='first order conversion requires a scalar frqs'):
        cart2mode(cart_derivs, eigvecs, masses, np.array([[1e13, 2e13]]))


def test_grumble_second_order_last_two_dimensions_mismatch():
    _, eigvecs, masses, frqs = case_b()
    with pytest.raises(ValueError, match='last two dimensions of cart_derivs must match'):
        cart2mode(np.ones((1, 3, 3, 4)), eigvecs, masses, frqs)


def test_grumble_second_order_requires_two_columns():
    cart_derivs, _, masses, frqs = case_b()
    with pytest.raises(ValueError, match='second order conversion requires eigvecs with two columns'):
        cart2mode(cart_derivs, np.array([[1.0], [0.0], [0.0]]), masses, frqs)


def test_grumble_second_order_rejects_scalar_and_column_frqs():
    cart_derivs, eigvecs, masses, _ = case_b()
    with pytest.raises(ValueError, match='second order conversion requires frqs to be a 1x2 vector'):
        cart2mode(cart_derivs, eigvecs, masses, 1e13)
    with pytest.raises(ValueError, match='second order conversion requires frqs to be a 1x2 vector'):
        cart2mode(cart_derivs, eigvecs, masses, np.array([[1e13], [2e13]]))


def test_grumble_eigvecs_must_be_normalised():
    cart_derivs, eigvecs, masses, frqs = case_a()
    with pytest.raises(ValueError, match='normalised mass-weighted eigenvectors with unit 2-norm'):
        cart2mode(cart_derivs, 2.0 * eigvecs, masses, frqs)


def test_grumble_normalisation_tolerance_is_one_part_in_a_thousand():
    """MATLAB accepts a 2-norm within 1e-3 of unity and rejects beyond it."""
    cart_derivs, eigvecs, masses, frqs = case_a()
    cart2mode(cart_derivs, 1.0005 * eigvecs, masses, frqs)
    with pytest.raises(ValueError, match='normalised mass-weighted eigenvectors with unit 2-norm'):
        cart2mode(cart_derivs, 1.005 * eigvecs, masses, frqs)


def test_grumble_rejects_higher_rank_eigvecs():
    """A divergence: MATLAB never checks this, and numpy can express it.

    The (3, 1, 2) shape is the one measured against MATLAB: it satisfies
    every check in the .m, including the normalisation test, and then dies
    inside the arithmetic with 'Arrays have incompatible sizes for this
    operation'. Here it is named instead.
    """
    eigvecs = np.zeros((3, 1, 2))
    eigvecs[0, 0, 0] = 1.0
    eigvecs[1, 0, 1] = 1.0
    with pytest.raises(ValueError, match='eigvecs must be a column vector or a two-column array'):
        cart2mode(np.ones((3, 3, 3)), eigvecs, np.array([[12.0]]), 1e13)
