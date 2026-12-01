"""Tests for kernel/utilities/fluxonium.py.

Three kinds of evidence, kept apart so that a failure names its cause:

  * MATLAB reference values. Every number in the MATLAB_* tables below is a
    verbatim `%.17g` transcription from a MATLAB probe, run under R2026a
    against MATLAB Spinach's `kernel/utilities/fluxonium.m` at `47e537e4`.
    They are compared to a tolerance, not bit for bit: the body goes through
    `expm`, BLAS matrix products and a symmetric eigensolver, none of which is
    the same code on the two sides.

  * Identities that the Hamiltonian implies exactly in the TRUNCATED basis,
    so they hold to round-off at any nlevels and need no oracle: the
    canonical commutator with its edge element, 2*pi periodicity in phi_e,
    parity conjugation under phi_e -> -phi_e, and the diagonal oscillator
    matrix that a vanishing Josephson energy leaves behind.

  * The grumble, whose messages and clause order were read off the same
    MATLAB probe. One clause is also driven through `_grumble` directly,
    because `weyl` would raise the same message behind it.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from spintropy import weyl, fluxonium
from spintropy.kernel.utilities.fluxonium import _grumble

# Thesis parameter set used by the consumer example, Hz
EC = 1.0e9
EJ = 5.0e9
EL = 1.0e9

# The MATLAB probe: eig(fluxonium(1e9,5e9,1e9,phi_e,8)), ascending
# fmt: off
MATLAB_EIG_8 = {
    0.0: [-10893048269.940884, 23507484410.335045, 54675048147.009995, 58372302654.549583,
          84108673159.889618, 90012548145.954086, 91045698449.207779, 127652851608.00851],
    2.5132741228718345: [3937674116.0672359, 21583619585.249336, 37563701442.815941, 43637278290.347488,
                         65209132555.495346, 82792959266.563339, 100045035688.74091, 125942289900.42122],
}
# fmt: on

# The MATLAB probe: the five lowest of eig(fluxonium(1e9,5e9,1e9,pi,30))
MATLAB_EIG_30_HALF_FLUX = [
    11588343737.254501,
    13724097932.315031,
    38924298137.313057,
    53274986267.311363,
    74723526468.204697,
]

# The MATLAB probe: [H,n_op,phi_op]=fluxonium(1e9,5e9,1e9,2*pi*0.4,6), (row, col) keys
MATLAB_H_6 = {
    (0, 0): 21417389922.584129,
    (0, 1): -10829147733.376295,
    (1, 3): -11863590315.362003,
    (5, 5): 39591786410.96479,
}
MATLAB_N_OP_01 = -0.42044820762685731j
MATLAB_N_OP_10 = 0.42044820762685731j
MATLAB_PHI_OP_01 = 1.189207115002721
MATLAB_PHI_OP_45 = 2.6591479484724942

# The MATLAB probe: fluxonium(1e9,5e9,1e9,0.3,1)
MATLAB_H_ONE_LEVEL = -30012780959.43269

# Relative tolerance against MATLAB; measured agreement is 1.3e-15 (8 levels) and 2.0e-14 (30 levels)
RTOL_MATLAB = 1e-12

# Relative tolerance for identities that hold to round-off
RTOL_IDENTITY = 1e-13


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    """Largest elementwise difference, relative to the largest magnitude of b."""
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b))))


class TestMatlabReference:
    @pytest.mark.parametrize('phi_e', sorted(MATLAB_EIG_8))
    def test_eigenvalues_eight_levels(self, phi_e):
        H, _, _ = fluxonium(EC, EJ, EL, phi_e, 8)
        np.testing.assert_allclose(np.linalg.eigvalsh(H), MATLAB_EIG_8[phi_e], rtol=RTOL_MATLAB, atol=0)

    def test_eigenvalues_thirty_levels_at_half_flux(self):
        H, _, _ = fluxonium(EC, EJ, EL, np.pi, 30)
        np.testing.assert_allclose(np.linalg.eigvalsh(H)[:5], MATLAB_EIG_30_HALF_FLUX, rtol=RTOL_MATLAB, atol=0)

    def test_matrix_elements(self):
        H, n_op, phi_op = fluxonium(EC, EJ, EL, 2 * np.pi * 0.4, 6)
        for (row, col), value in MATLAB_H_6.items():
            assert H[row, col] == pytest.approx(value, rel=RTOL_MATLAB)
        assert n_op[0, 1] == pytest.approx(MATLAB_N_OP_01, rel=RTOL_MATLAB)
        assert n_op[1, 0] == pytest.approx(MATLAB_N_OP_10, rel=RTOL_MATLAB)
        assert phi_op[0, 1] == pytest.approx(MATLAB_PHI_OP_01, rel=RTOL_MATLAB)
        assert phi_op[4, 5] == pytest.approx(MATLAB_PHI_OP_45, rel=RTOL_MATLAB)

    def test_one_level_basis(self):
        H, n_op, phi_op = fluxonium(EC, EJ, EL, 0.3, 1)
        assert H.shape == (1, 1)
        assert H[0, 0] == pytest.approx(MATLAB_H_ONE_LEVEL, rel=RTOL_MATLAB)
        assert n_op[0, 0] == 0
        assert phi_op[0, 0] == 0

    def test_one_level_basis_is_the_josephson_term_alone(self):
        H, _, _ = fluxonium(EC, EJ, EL, 0.3, 1)
        assert H[0, 0] == pytest.approx(-2 * np.pi * EJ * np.cos(0.3), rel=RTOL_IDENTITY)


class TestOutputForm:
    def test_dense_arrays_of_dimension_nlevels(self):
        H, n_op, phi_op = fluxonium(EC, EJ, EL, 0.7, 9)
        for operator in (H, n_op, phi_op):
            assert type(operator) is np.ndarray
            assert operator.shape == (9, 9)

    def test_real_hamiltonian_complex_charge_real_phase(self):
        # The MATLAB probe: isreal(H)=1, isreal(n_op)=0, isreal(phi_op)=1
        H, n_op, phi_op = fluxonium(EC, EJ, EL, 0.7, 9)
        assert H.dtype == np.float64
        assert n_op.dtype == np.complex128
        assert phi_op.dtype == np.float64

    def test_narrowing_to_real_discards_nothing(self):
        nlevels = 9
        ladder = weyl(nlevels)
        phi_complex = ((2 * EC / EL) ** (1 / 4) * (ladder['c'] + ladder['a'])).toarray()
        _, n_op, _ = fluxonium(EC, EJ, EL, 0.7, nlevels)
        assert np.all(phi_complex.imag == 0)
        assert np.all((n_op @ n_op).imag == 0)

    def test_hamiltonian_is_real_symmetric(self):
        H, _, _ = fluxonium(EC, EJ, EL, 1.9, 20)
        assert np.max(np.abs(H - H.T)) <= 1e-12 * np.max(np.abs(H))

    def test_charge_operator_is_hermitian_and_phase_symmetric(self):
        _, n_op, phi_op = fluxonium(EC, EJ, EL, 1.9, 20)
        assert np.max(np.abs(n_op - n_op.conj().T)) == 0
        assert np.max(np.abs(phi_op - phi_op.T)) == 0

    def test_charge_operator_is_purely_imaginary(self):
        _, n_op, _ = fluxonium(EC, EJ, EL, 1.9, 20)
        assert np.all(n_op.real == 0)

    def test_one_level_charge_operator_stays_complex(self):
        # The MATLAB probe at one level: isreal=1 1 1, so MATLAB returns this n_op real; fluxonium()'s dtype is fixed
        H, n_op, phi_op = fluxonium(EC, EJ, EL, 0.3, 1)
        assert H.dtype == np.float64
        assert n_op.dtype == np.complex128
        assert phi_op.dtype == np.float64
        assert n_op[0, 0] == 0

    def test_real_outputs_own_contiguous_buffers(self):
        H, _, phi_op = fluxonium(EC, EJ, EL, 1.9, 12)
        for operator in (H, phi_op):
            assert operator.flags['OWNDATA']
            assert operator.base is None
            assert operator.flags['C_CONTIGUOUS'] or operator.flags['F_CONTIGUOUS']


class TestOperatorIdentities:
    @pytest.mark.parametrize(('ec', 'el'), [(1.0e9, 1.0e9), (0.8e9, 0.5e9), (2.3e9, 7.0e8)])
    def test_zero_point_amplitudes(self, ec, el):
        _, n_op, phi_op = fluxonium(ec, EJ, el, 0.0, 5)
        assert phi_op[1, 0] == pytest.approx((2 * ec / el) ** 0.25, rel=RTOL_IDENTITY)
        assert n_op[1, 0] == pytest.approx(1j * (el / (32 * ec)) ** 0.25, rel=RTOL_IDENTITY)
        assert phi_op[1, 0] * n_op[1, 0].imag == pytest.approx(0.5, rel=RTOL_IDENTITY)

    @pytest.mark.parametrize('nlevels', [2, 7, 25])
    def test_canonical_commutator_with_its_edge_element(self, nlevels):
        _, n_op, phi_op = fluxonium(0.8e9, EJ, 0.5e9, 0.0, nlevels)
        commutator = phi_op @ n_op - n_op @ phi_op
        expected = 1j * np.diag(np.r_[np.ones(nlevels - 1), 1 - nlevels])
        np.testing.assert_allclose(commutator, expected, rtol=0, atol=1e-13)

    def test_cosine_matches_the_eigendecomposition_of_the_phase(self):
        nlevels, phi_e = 16, 1.1
        H, n_op, phi_op = fluxonium(EC, EJ, EL, phi_e, nlevels)
        eigenvalues, eigenvectors = sla.eigh(phi_op)
        cos_op = eigenvectors @ np.diag(np.cos(eigenvalues - phi_e)) @ eigenvectors.T
        expected = 2 * np.pi * (4 * EC * (n_op @ n_op).real - EJ * cos_op + (EL / 2) * (phi_op @ phi_op))
        assert _max_rel(H, expected) < 1e-12

    def test_hamiltonian_is_affine_in_the_josephson_energy(self):
        H1, _, _ = fluxonium(EC, 1.0e9, EL, 0.4, 10)
        H2, _, _ = fluxonium(EC, 2.0e9, EL, 0.4, 10)
        H3, _, _ = fluxonium(EC, 3.0e9, EL, 0.4, 10)
        assert _max_rel(H3 - H2, H2 - H1) < 1e-12


class TestFluxDependence:
    @pytest.mark.parametrize('phi_e', [0.0, 0.7, np.pi, 4.4])
    def test_periodic_in_two_pi(self, phi_e):
        H, _, _ = fluxonium(EC, EJ, EL, phi_e, 14)
        H_shifted, _, _ = fluxonium(EC, EJ, EL, phi_e + 2 * np.pi, 14)
        assert _max_rel(H_shifted, H) < RTOL_IDENTITY
        np.testing.assert_allclose(np.linalg.eigvalsh(H_shifted), np.linalg.eigvalsh(H), rtol=RTOL_IDENTITY)

    @pytest.mark.parametrize('phi_e', [0.3, 1.7, 2.9])
    def test_flux_reversal_is_parity_conjugation(self, phi_e):
        nlevels = 13
        parity = np.diag((-1.0) ** np.arange(nlevels))
        H, _, _ = fluxonium(EC, EJ, EL, phi_e, nlevels)
        H_reversed, _, _ = fluxonium(EC, EJ, EL, -phi_e, nlevels)
        assert _max_rel(H_reversed, parity @ H @ parity) < RTOL_IDENTITY

    @pytest.mark.parametrize('offset', [0.2, 0.9])
    def test_spectrum_symmetric_about_half_flux(self, offset):
        H_above, _, _ = fluxonium(EC, EJ, EL, np.pi + offset, 30)
        H_below, _, _ = fluxonium(EC, EJ, EL, np.pi - offset, 30)
        np.testing.assert_allclose(np.linalg.eigvalsh(H_above), np.linalg.eigvalsh(H_below), rtol=1e-12)

    def test_zero_flux_spectrum_is_not_the_half_flux_spectrum(self):
        H_zero, _, _ = fluxonium(EC, EJ, EL, 0.0, 30)
        H_half, _, _ = fluxonium(EC, EJ, EL, np.pi, 30)
        assert _max_rel(np.linalg.eigvalsh(H_zero)[:3], np.linalg.eigvalsh(H_half)[:3]) > 0.1


class TestHarmonicLimit:
    @pytest.mark.parametrize('nlevels', [3, 12, 40])
    def test_vanishing_josephson_energy_leaves_the_truncated_oscillator(self, nlevels):
        ec, el = 0.9e9, 1.3e9
        H, _, _ = fluxonium(ec, 1e-9, el, 0.0, nlevels)
        levels = np.r_[2 * np.arange(nlevels - 1) + 1, nlevels - 1]
        expected = np.diag(2 * np.pi * np.sqrt(2 * ec * el) * levels)
        assert np.max(np.abs(H - expected)) <= 1e-13 * np.max(np.abs(expected))

    def test_vanishing_josephson_energy_spacing_is_the_plasma_frequency(self):
        H, _, _ = fluxonium(EC, 1.0, EL, 0.0, 60)
        energies = np.linalg.eigvalsh(H)
        spacing_hz = (energies[1] - energies[0]) / (2 * np.pi)
        assert spacing_hz == pytest.approx(np.sqrt(8 * EC * EL), rel=1e-6)


class TestArgumentForms:
    def test_integer_literals_are_doubles(self):
        # A second MATLAB R2026a probe: max|fluxonium(1,5,1,0,4)-fluxonium(1.0,5.0,1.0,0.0,4.0)|=0
        H_int, _, _ = fluxonium(1, 5, 1, 0, 4)
        H_float, _, _ = fluxonium(1.0, 5.0, 1.0, 0.0, 4.0)
        assert np.array_equal(H_int, H_float)

    def test_size_one_arrays_are_scalars(self):
        H_array, _, _ = fluxonium(
            np.array([EC]), np.array([[EJ]]), np.array(EL), np.ones((1, 1, 1)) * 0.5, np.array([[6]])
        )
        H_scalar, _, _ = fluxonium(EC, EJ, EL, 0.5, 6)
        assert np.array_equal(H_array, H_scalar)

    def test_negative_flux_is_accepted(self):
        H, _, _ = fluxonium(1, 5, 1, -3, 4)
        assert H.shape == (4, 4)

    def test_numpy_integer_level_count_is_accepted(self):
        # The MATLAB probe: fluxonium(1,5,1,0,int32(4)) runs
        H, _, _ = fluxonium(1, 5, 1, 0, np.int32(4))
        assert H.shape == (4, 4)

    def test_numpy_integer_energies_are_widened(self):
        # MATLAB refuses int32 ec/ej/el outside the grumble; fluxonium() widens them
        H_numpy, _, _ = fluxonium(np.int32(1), np.int64(5), np.int16(1), np.int32(0), 4)
        H_float, _, _ = fluxonium(1.0, 5.0, 1.0, 0.0, 4)
        assert np.array_equal(H_numpy, H_float)

    def test_single_precision_is_widened_to_double(self):
        H, n_op, phi_op = fluxonium(np.float32(1e9), EJ, EL, np.float32(0.3), 4)
        assert H.dtype == np.float64
        assert n_op.dtype == np.complex128
        assert phi_op.dtype == np.float64


# (label, args, message), from the MATLAB probe where MATLAB has the same input
# fmt: off
REFUSALS = [
    ('ej logical',        (1, True, 1, 0, 4),               'ej must be a positive real number.'),
    ('ej numpy bool',     (1, np.bool_(True), 1, 0, 4),     'ej must be a positive real number.'),
    ('el complex(1,0)',   (1, 5, complex(1, 0), 0, 4),      'el must be a positive real number.'),
    ('ec row',            (np.array([1, 1]), 5, 1, 0, 4),   'ec must be a positive real number.'),
    ('ec empty',          (np.array([]), 5, 1, 0, 4),       'ec must be a positive real number.'),
    ('ec NaN',            (np.nan, 5, 1, 0, 4),             'ec must be a positive real number.'),
    ('ej Inf',            (1, np.inf, 1, 0, 4),             'ej must be a positive real number.'),
    ('el zero',           (1, 5, 0, 0, 4),                  'el must be a positive real number.'),
    ('ec negative',       (-1, 5, 1, 0, 4),                 'ec must be a positive real number.'),
    ('phi_e Inf',         (1, 5, 1, np.inf, 4),             'phi_e must be a real number.'),
    ('phi_e NaN',         (1, 5, 1, np.nan, 4),             'phi_e must be a real number.'),
    ('phi_e complex',     (1, 5, 1, 1j, 4),                 'phi_e must be a real number.'),
    ('nlevels 2.5',       (1, 5, 1, 0, 2.5),                'nlevels must be a positive real integer.'),
    ('nlevels 0',         (1, 5, 1, 0, 0),                  'nlevels must be a positive real integer.'),
    ('nlevels negative',  (1, 5, 1, 0, -3),                 'nlevels must be a positive real integer.'),
    ('nlevels Inf',       (1, 5, 1, 0, np.inf),             'nlevels must be a positive real integer.'),
    ('nlevels NaN',       (1, 5, 1, 0, np.nan),             'nlevels must be a positive real integer.'),
    ('nlevels char',      (1, 5, 1, 0, 'a'),                'nlevels must be a positive real integer.'),
    ('nlevels list',      (1, 5, 1, 0, [4]),                'nlevels must be a positive real integer.'),
    ('nlevels logical',   (1, 5, 1, 0, True),               'nlevels must be a positive real integer.'),
    ('all bad',           (-1, -1, -1, np.nan, 0),          'ec must be a positive real number.'),
    ('ej and nlevels bad', (1, -1, 1, 0, 0),                'ej must be a positive real number.'),
]
# fmt: on


@pytest.mark.parametrize(('label', 'args', 'message'), REFUSALS, ids=[row[0] for row in REFUSALS])
def test_grumble_refuses(label, args, message):
    with pytest.raises(ValueError) as excinfo:
        fluxonium(*args)
    assert str(excinfo.value) == message


@pytest.mark.parametrize('nlevels', [0, 0.0], ids=['int', 'float'])
def test_own_grumble_refuses_zero_levels(nlevels):
    # weyl(0) raises the same message, so only a direct call shows that fluxonium's own nlevels<1 clause fires
    with pytest.raises(ValueError) as excinfo:
        _grumble(1, 5, 1, 0, nlevels)
    assert str(excinfo.value) == 'nlevels must be a positive real integer.'
