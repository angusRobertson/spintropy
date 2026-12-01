"""SCOPE31-PARTIAL: tests for kernel/utilities/apodisation.py, pinning the 'bad-z2' window.

The 'bad-z2' branch of `apodisation.m` builds the misset-Z2-shim window

    x=sqrt(x*winfuns{n}{2}); wf=zeros(size(x));
    parfor k=1:numel(x)
        wf(k)=(fresnelc(x(k))+1i*fresnels(x(k)))/x(k);
    end

and MATLAB turns the real `zeros` array complex on the first complex assignment,
so the window is complex. A float preallocation would keep only the fresnelc
part, C(x)/x, and lose the whole fresnels part.

Ground truth is MATLAB R2026a, running the branch's statements for npts=5,
k=40 with the parfor written as a for loop (the iterations are independent)
and printing with fprintf('%.17g'): isreal(wf) == 0, and the five values in
MATLAB_BAD_Z2 below.

Two more behaviours are pinned: MATLAB passes the FID by value, so halving
its first points never reaches the caller's array; and with a negative shim
constant k, sqrt(x*k) is purely imaginary in MATLAB. The same statements, run
in MATLAB R2025b for npts=5, k=-40 (the real function and the replica loop
agreed digit for digit), gave the values in
MATLAB_BAD_Z2_NEGATIVE_K below, and they are the complex conjugate of the k=40
values: fresnelc and fresnels are odd, C(iy)=iC(y) and S(iy)=-iS(y).

Only the 'bad-z2' window, the first-point halving, the caller's array and the
grumble are covered here, so the module stays PARTIAL until the other ten
window types are pinned.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import fresnel

from spintropy.kernel.utilities.apodisation import apodisation

HUSH = {'sys': {'output': 'hush'}}

# fmt: off
MATLAB_BAD_Z2 = np.array([
    1.0                  + 0.0j,
    0.15911256340988539  + 0.18985125652105111j,
    0.11155104351666387  + 0.09589989423347145j,
    0.091399483226928466 + 0.10189385291909163j,
    0.078993675678833045 + 0.071100702810309405j,
])
# fmt: on

# MATLAB R2025b, k=-40, npts=5: every value printed equals the k=40 value with its imaginary sign flipped.
MATLAB_BAD_Z2_NEGATIVE_K = MATLAB_BAD_Z2.conj()


class TestTheCallersFidIsNotWritten:
    """MATLAB passes fid by value: the first-point halving acts on a private copy."""

    def test_a_complex_input_is_unchanged(self):
        fid = np.ones(4, dtype=complex)
        apodisation(HUSH, fid, [['none']])
        np.testing.assert_array_equal(fid, np.ones(4, dtype=complex))

    def test_two_calls_in_a_row_each_halve_the_first_point_once(self):
        fid = np.ones(4, dtype=complex)
        first = apodisation(HUSH, fid, [['none']])
        second = apodisation(HUSH, fid, [['none']])
        assert first[0] == 0.5
        assert second[0] == 0.5

    def test_a_column_view_leaves_its_parent_unchanged(self):
        fids = np.ones((4, 3), dtype=complex)
        out = apodisation(HUSH, fids[:, 0], [['crisp']])
        np.testing.assert_array_equal(fids, np.ones((4, 3), dtype=complex))
        assert out[0] == 0.5

    def test_a_read_only_input_is_accepted(self):
        fid = np.ones(4, dtype=complex)
        fid.setflags(write=False)
        out = apodisation(HUSH, fid, [['none']])
        np.testing.assert_array_equal(out, [0.5, 1.0, 1.0, 1.0])

    def test_the_returned_array_is_not_the_input(self):
        fid = np.ones(4, dtype=complex)
        assert apodisation(HUSH, fid, [['none']]) is not fid


class TestTheBadZ2WindowWithANegativeConstant:
    """sqrt of a negative double is imaginary in MATLAB, and the window stays finite and complex."""

    def test_the_window_matches_matlab(self):
        wf = apodisation(HUSH, np.ones(5), [['bad-z2', -40]], fp_half=False)
        np.testing.assert_allclose(wf, MATLAB_BAD_Z2_NEGATIVE_K, rtol=1e-12, atol=1e-15)

    def test_the_window_is_finite(self):
        wf = apodisation(HUSH, np.ones(5), [['bad-z2', -10]], fp_half=False)
        assert np.all(np.isfinite(wf))

    def test_the_window_obeys_the_odd_symmetry_of_the_fresnel_integrals(self):
        """C(iy)=iC(y) and S(iy)=-iS(y) make the window at -k the conjugate of the window at +k."""
        positive = apodisation(HUSH, np.ones(7), [['bad-z2', 25]], fp_half=False)
        negative = apodisation(HUSH, np.ones(7), [['bad-z2', -25]], fp_half=False)
        np.testing.assert_allclose(negative, positive.conj(), rtol=1e-12, atol=1e-15)


def _fresnel_by_taylor_series(argument):
    """C(z)+1i*S(z) from the power series of the entire functions, valid at any complex z, with no symmetry used."""
    half_pi = np.pi / 2
    total_c = 0.0j
    total_s = 0.0j
    for n in range(40):
        total_c += (-1) ** n * half_pi ** (2 * n) * argument ** (4 * n + 1) / (math.factorial(2 * n) * (4 * n + 1))
        total_s += (
            (-1) ** n * half_pi ** (2 * n + 1) * argument ** (4 * n + 3) / (math.factorial(2 * n + 1) * (4 * n + 3))
        )
    return total_c + 1j * total_s


class TestTheFailingCallsAgainstIndependentValues:
    """Values that owe nothing to apodisation()'s reading of the window: a series, MATLAB's digits, a shared corner."""

    def test_a_negative_constant_matches_the_series_evaluated_at_the_imaginary_argument(self):
        npts = 6
        for shim_constant in (-4.0, -2.5, -1):
            wf = apodisation(HUSH, np.ones(npts), [['bad-z2', shim_constant]], fp_half=False)
            arguments = np.emath.sqrt(np.linspace(0, 1, npts)[1:] * shim_constant)
            expected = np.array([_fresnel_by_taylor_series(z) / z for z in arguments])
            np.testing.assert_allclose(wf[1:], expected, rtol=1e-11, atol=0)
            assert wf[0] == 1.0

    def test_k_minus_ten_matches_matlab(self):
        # MATLAB R2025b, the real apodisation's loop for npts=5, k=-10, printed with fprintf('%.17g')
        # fmt: off
        matlab_values = np.array([
            1.0                  + 0.0j,
            0.23916438007875251  - 0.41288698641742522j,
            0.28657753113648987  - 0.21975742415356242j,
            0.15147452674499748  - 0.1539594438292331j,
            0.15911256340988539  - 0.18985125652105111j,
        ])
        # fmt: on
        wf = apodisation(HUSH, np.ones(5), [['bad-z2', -10]], fp_half=False)
        np.testing.assert_allclose(wf, matlab_values, rtol=1e-12, atol=0)

    def test_a_positive_constant_is_bitwise_the_earlier_formula(self):
        npts = 33
        for shim_constant in (40, 40.0, 0.5):
            wf = apodisation(HUSH, np.ones(npts), [['bad-z2', shim_constant]], fp_half=False)
            arguments = np.sqrt(np.linspace(0, 1, npts)[1:] * shim_constant)
            sines, cosines = fresnel(arguments)
            np.testing.assert_array_equal(wf[1:], (cosines + 1j * sines) / arguments)

    def test_a_row_and_a_column_sharing_a_corner_each_halve_it_once(self):
        fids = np.ones((4, 3), dtype=complex)
        column = apodisation(HUSH, fids[:, 0], [['none']])
        row = apodisation(HUSH, fids[0, :], [['none']])
        assert column[0] == 0.5
        assert row[0] == 0.5
        assert fids[0, 0] == 1.0

    def test_two_active_dimensions_halve_the_corner_twice_in_the_copy_only(self):
        fid = np.full((3, 4), 8.0 + 0.0j)
        out = apodisation(HUSH, fid, [['none'], ['none']])
        np.testing.assert_array_equal(fid, np.full((3, 4), 8.0 + 0.0j))
        assert out[0, 0] == 2.0
        assert out[0, 1] == 4.0
        assert out[1, 0] == 4.0
        assert out[1, 1] == 8.0

    def test_complex_and_real_inputs_of_the_same_values_give_the_same_result(self):
        values = np.linspace(1.0, 2.0, 16).reshape(8, 2, order='F')
        real_result = apodisation(HUSH, values, [['exp', 3], ['cos']])
        complex_result = apodisation(HUSH, values.astype(complex), [['exp', 3], ['cos']])
        np.testing.assert_array_equal(real_result, complex_result)


class TestTheBadZ2WindowIsComplex:
    """The Z2-shim window is (fresnelc(x)+1i*fresnels(x))/x, complex by construction."""

    @pytest.mark.filterwarnings('error::numpy.exceptions.ComplexWarning')
    def test_the_window_matches_matlab(self):
        """On a FID of ones with fp_half off, the output is the window itself."""
        wf = apodisation(HUSH, np.ones(5), [['bad-z2', 40]], fp_half=False)
        np.testing.assert_allclose(wf, MATLAB_BAD_Z2, rtol=1e-12, atol=1e-15)

    @pytest.mark.filterwarnings('error::numpy.exceptions.ComplexWarning')
    def test_the_imaginary_part_is_the_fresnels_part(self):
        """imag(wf(k))*x(k) must be fresnels(x(k)), which is nowhere near zero here."""
        wf = apodisation(HUSH, np.ones(5), [['bad-z2', 40]], fp_half=False)
        assert np.max(np.abs(wf[1:].imag)) > 0.07

    @pytest.mark.filterwarnings('error::numpy.exceptions.ComplexWarning')
    def test_the_window_multiplies_the_fid(self):
        """fid.*wf: a complex FID picks up the complex window point by point."""
        fid = np.exp(-0.1 * np.arange(5)) * np.exp(2j * np.arange(5))
        out = apodisation(HUSH, fid, [['bad-z2', 40]], fp_half=False)
        np.testing.assert_allclose(out, fid * MATLAB_BAD_Z2, rtol=1e-12, atol=1e-15)

    @pytest.mark.filterwarnings('error::numpy.exceptions.ComplexWarning')
    def test_the_window_acts_along_the_right_dimension_of_a_2d_fid(self):
        """reshape(wf,idx) with idx(dim)=npts: the window runs along its own axis only."""
        fid = np.ones((3, 5))
        out = apodisation(HUSH, fid, [[], ['bad-z2', 40]], fp_half=False)
        np.testing.assert_allclose(out, np.tile(MATLAB_BAD_Z2, (3, 1)), rtol=1e-12, atol=1e-15)


class TestTheFirstPointIsHalved:
    """fp_half defaults to true(): fid(1) is divided by 2 before the window."""

    def test_the_first_point_is_halved_by_default(self):
        out = apodisation(HUSH, np.ones(4), [['none']])
        np.testing.assert_allclose(out, [0.5, 1.0, 1.0, 1.0], rtol=0, atol=0)

    def test_fp_half_false_leaves_it_alone(self):
        out = apodisation(HUSH, np.ones(4), [['none']], fp_half=False)
        np.testing.assert_allclose(out, [1.0, 1.0, 1.0, 1.0], rtol=0, atol=0)


class TestTheGrumbleFires:
    """Message strings are the .m's grumble() strings, with 'cell array' read as 'list'."""

    def test_one_spec_per_non_singleton_dimension(self):
        with pytest.raises(ValueError, match='one element per non-singleton dimension'):
            apodisation(HUSH, np.ones(5), [['none'], ['none']])

    def test_bad_z2_needs_its_parameter(self):
        with pytest.raises(ValueError, match='finite real scalar'):
            apodisation(HUSH, np.ones(5), [['bad-z2']])

    def test_an_unknown_window_is_refused(self):
        with pytest.raises(ValueError, match='window function type is not supported'):
            apodisation(HUSH, np.ones(5), [['bad-z3', 40]])
