"""Parity tests for kernel/conventions/transforms/ejec2duffing.py.

Ground truth is MATLAB R2025b, driven through
`kernel/conventions/transforms/ejec2duffing.m` on ten inputs and printed
at `%.17g`. Every number in EXPECTED below is a verbatim
transcription of that run, and ejec2duffing reproduces all 34 of them
BIT-FOR-BIT -- not to a tolerance. That is achievable here, and only here,
because the whole function is two multiplications, a square root and a
subtraction, all four of which IEEE-754 defines exactly; nothing in it goes
near BLAS or `expm`. `test_matlab_agreement_is_bit_exact` pins that measured
claim on its own, so a future ULP-level drift shows up as one clearly-labelled
failure rather than as a mystery inside the tolerance-based tests.

Three things could be wrong here and none of them is loud:

  * `-ec` sits OUTSIDE the square root. Swallowed inside it,
    `sqrt(8*ej*ec-ec)` still returns a plausible transmon frequency --
    `TestTermByTerm` separates the correct form from four rivals that a
    transcription slip would produce, and from the sign flip on `anharm`.

Below `ej/ec == 1/8` the returned frequency is NEGATIVE, which only the
correct grouping produces, so a small ratio pins the subtraction hardest.

  * the regime warning is a STRICT `<`. A ratio of exactly 20 must be
    silent, so `H_ratio_exact20` and the 2x2 case `C_matrix`, whose minimum
    ratio is exactly 20, both assert silence. A `<=` slip passes every
    numeric test in this file.

  * `frq(:)` in MATLAB flattens COLUMN-major. The 2x2 case is transcribed
    back into row-major order here, and `TestShapes` pins that a non-square
    input keeps its shape, so a transposed transcription cannot hide.

The grumble messages are transcribed from the same R2025b run, which also
settled two things that could not be read off the `.m`: `true` is refused
(MATLAB `islogical` is not `isnumeric`) and an empty pair is ACCEPTED.

The one measured divergence is `ejec2duffing(1e9, [1e8])` -- accepted by
MATLAB, refused here, because MATLAB has no 0-d shape. It is pinned by
`test_scalar_against_one_element_array_is_refused`.

Coverage: WRITTEN -- pins the two output values against MATLAB on
ten inputs, the term-by-term algebra against four rivals, the strict warning
threshold, shape and output-order preservation, and all sixteen grumble
branches.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import ejec2duffing

WARNING_TEXT = 'ej/ec ratio below 20, asymptotic transmon expressions are inaccurate.'

# MATLAB R2025b, `%.17g`. Each entry is (ej, ec, frq, anharm, warns).
# fmt: off
EXPECTED = {
    'A_scalar':        (15e9, 0.3e9,
                        5700000000.0, -300000000.0, False),
    'B_row':           ([20e9, 30e9, 12e9], [0.25e9, 0.3e9, 0.2e9],
                        [6074555320.3367586, 8185281374.2385702, 4181780460.0413294],
                        [-250000000.0, -300000000.0, -200000000.0], False),
    'C_matrix':        ([[1e9, 2e9], [3e9, 4e9]], [[0.05e9, 0.08e9], [0.1e9, 0.12e9]],
                        [[582455532.03367591, 1051370849.8984761],
                         [1449193338.4829667, 1839591794.2265425]],
                        [[-50000000.0, -80000000.0], [-100000000.0, -120000000.0]], False),
    'D_below20':       (1e9, 0.1e9,
                        794427190.99991584, -100000000.0, True),
    'E_awkward':       ([7.3e9, 41.9e9], [0.317e9, 0.2044e9],
                        [3985650346.007679, 8072971563.4855976],
                        [-317000000.0, -204400000.0], False),
    'F_unity':         (1, 1,
                        1.8284271247461903, -1.0, True),
    'G_col':           ([[5e9], [6e9]], [[0.2e9], [0.15e9]],
                        [[2628427124.7461901], [2533281572.9997478]],
                        [[-200000000.0], [-150000000.0]], False),
    'H_ratio_exact20': (20e9, 1e9,
                        11649110640.673517, -1000000000.0, False),
    'I_int':           (8, 2,
                        9.3137084989847612, -2.0, True),
    'J_negative_frq':  (1e3, 1e9,
                        -997171572.8752538, -1000000000.0, True),
}
# fmt: on


def run(ej, ec):
    """Call ejec2duffing with the regime warning silenced, for value assertions."""

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return ejec2duffing(ej, ec)


class TestMatlabParity:
    """The two outputs, against R2025b, on ten inputs."""

    @pytest.mark.parametrize('tag', sorted(EXPECTED))
    def test_matlab_values_agree(self, tag):
        """frq and anharm reproduce the MATLAB doubles to within a couple of ULP."""
        ej, ec, frq_ml, anharm_ml, _ = EXPECTED[tag]
        frq, anharm = run(ej, ec)
        np.testing.assert_allclose(frq, frq_ml, rtol=1e-15, atol=0.0)
        np.testing.assert_allclose(anharm, anharm_ml, rtol=1e-15, atol=0.0)

    @pytest.mark.parametrize('tag', sorted(EXPECTED))
    def test_matlab_agreement_is_bit_exact(self, tag):
        """All 34 numbers match R2025b bit for bit."""
        ej, ec, frq_ml, anharm_ml, _ = EXPECTED[tag]
        frq, anharm = run(ej, ec)
        np.testing.assert_array_equal(frq, np.asarray(frq_ml, dtype=float))
        np.testing.assert_array_equal(anharm, np.asarray(anharm_ml, dtype=float))

    def test_output_order_is_frequency_then_anharmonicity(self):
        """In the transmon regime the first output is positive, the second negative."""
        frq, anharm = run([20e9, 30e9, 12e9], [0.25e9, 0.3e9, 0.2e9])
        assert np.all(np.asarray(frq) > 0)
        assert np.all(np.asarray(anharm) < 0)

    def test_frequency_goes_negative_below_one_eighth(self):
        """Below ej/ec == 1/8 the subtraction wins, which only the right grouping does.

        `sqrt(8*ej*ec-ec)` cannot produce this, and MATLAB R2025b returns the
        same double: ejec2duffing(1e3,1e9) -> -997171572.8752538.
        """
        frq, _ = run(1e3, 1e9)
        assert frq < 0
        np.testing.assert_array_equal(frq, np.float64(-997171572.8752538))


class TestTermByTerm:
    """Separates the transcribed algebra from the slips that look plausible."""

    EJ = np.array([20e9, 30e9, 12e9])
    EC = np.array([0.25e9, 0.3e9, 0.2e9])

    def test_frequency_is_the_documented_expression(self):
        """frq == sqrt(8*ej*ec) - ec, with the subtraction outside the root."""
        frq, _ = run(self.EJ, self.EC)
        np.testing.assert_array_equal(frq, np.sqrt(8 * self.EJ * self.EC) - self.EC)

    def test_anharmonicity_is_the_negated_charging_energy(self):
        """anharm == -ec exactly, element for element."""
        _, anharm = run(self.EJ, self.EC)
        np.testing.assert_array_equal(anharm, -self.EC)

    @pytest.mark.parametrize(
        'rival',
        [
            pytest.param(lambda ej, ec: np.sqrt(8 * ej * ec - ec), id='ec_swallowed_by_the_root'),
            pytest.param(lambda ej, ec: np.sqrt(8 * ej / ec) - ec, id='product_written_as_quotient'),
            pytest.param(lambda ej, ec: np.sqrt(8 * ej) * ec - ec, id='factor_eight_misplaced'),
            pytest.param(lambda ej, ec: np.sqrt(8 * ej * ec) - ej, id='wrong_energy_subtracted'),
        ],
    )
    def test_frequency_differs_from_the_plausible_slips(self, rival):
        """Each rival form returns a finite number, and not this one."""
        frq, _ = run(self.EJ, self.EC)
        wrong = rival(self.EJ, self.EC)
        assert np.all(np.isfinite(wrong))
        assert np.max(np.abs(np.asarray(frq) - wrong) / np.abs(np.asarray(frq))) > 1e-3

    def test_anharmonicity_sign_is_negative_not_positive(self):
        """create.m treats a positive anharmonicity as an error, so the sign matters."""
        _, anharm = run(self.EJ, self.EC)
        assert np.all(np.asarray(anharm) == -self.EC)
        assert not np.any(np.asarray(anharm) == +self.EC)


class TestTransmonRegimeWarning:
    """The threshold is a strict `<` on ej/ec, taken over all elements."""

    @pytest.mark.parametrize('tag', sorted(t for t in EXPECTED if EXPECTED[t][4]))
    def test_warns_below_twenty(self, tag):
        """MATLAB emitted the warning on exactly these inputs."""
        ej, ec, *_ = EXPECTED[tag]
        with pytest.warns(UserWarning, match='asymptotic transmon expressions are inaccurate'):
            ejec2duffing(ej, ec)

    @pytest.mark.parametrize('tag', sorted(t for t in EXPECTED if not EXPECTED[t][4]))
    def test_silent_at_or_above_twenty(self, tag):
        """MATLAB was silent on exactly these inputs, including ratio == 20."""
        ej, ec, *_ = EXPECTED[tag]
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            ejec2duffing(ej, ec)

    def test_ratio_of_exactly_twenty_is_silent(self):
        """`any(ej./ec<20)` is strict; a `<=` slip would fire here."""
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            ejec2duffing(20e9, 1e9)

    def test_one_bad_element_warns_for_the_whole_array(self):
        """The `,'all'` in the .m means a single offender is enough."""
        with pytest.warns(UserWarning, match='asymptotic transmon expressions are inaccurate'):
            ejec2duffing([20e9, 30e9, 1e9], [1e9, 1e9, 1e9])

    def test_warning_text_is_transcribed_verbatim(self):
        """The message must match the .m word for word."""
        with pytest.warns(UserWarning) as caught:
            ejec2duffing(1e9, 0.1e9)
        assert str(caught[0].message) == WARNING_TEXT

    def test_the_warning_does_not_suppress_the_answer(self):
        """MATLAB used warning(), not error(), so values still come back."""
        with pytest.warns(UserWarning):
            frq, anharm = ejec2duffing(1e9, 0.1e9)
        np.testing.assert_allclose(frq, 794427190.99991584, rtol=1e-15, atol=0.0)
        np.testing.assert_allclose(anharm, -100000000.0, rtol=1e-15, atol=0.0)


class TestShapes:
    """Shape in, shape out -- and a transposed transcription cannot hide."""

    def test_scalars_stay_scalar(self):
        """A scalar pair returns numpy scalars, as MATLAB returns 1x1 doubles."""
        frq, anharm = run(15e9, 0.3e9)
        assert np.ndim(frq) == 0 and np.ndim(anharm) == 0

    def test_vector_shape_is_preserved(self):
        frq, anharm = run([20e9, 30e9, 12e9], [0.25e9, 0.3e9, 0.2e9])
        assert np.shape(frq) == (3,) and np.shape(anharm) == (3,)

    def test_matrix_shape_is_preserved(self):
        frq, anharm = run([[1e9, 2e9], [3e9, 4e9]], [[0.05e9, 0.08e9], [0.1e9, 0.12e9]])
        assert np.shape(frq) == (2, 2) and np.shape(anharm) == (2, 2)

    def test_a_non_square_input_is_not_transposed(self):
        """MATLAB flattens column-major; a transposed transcription would pass a 2x2 test."""
        ej = [[1e9, 2e9, 3e9], [4e9, 5e9, 6e9]]
        ec = [[0.02e9, 0.04e9, 0.06e9], [0.08e9, 0.1e9, 0.12e9]]
        frq, _ = run(ej, ec)
        assert np.shape(frq) == (2, 3)
        np.testing.assert_allclose(np.asarray(frq)[0, 2], np.sqrt(8 * 3e9 * 0.06e9) - 0.06e9, rtol=1e-15)

    def test_lists_tuples_and_arrays_agree(self):
        """MATLAB has neither type; ejec2duffing admits both and answers identically."""
        from_list = run([20e9, 30e9], [0.25e9, 0.3e9])
        from_tuple = run((20e9, 30e9), (0.25e9, 0.3e9))
        from_array = run(np.array([20e9, 30e9]), np.array([0.25e9, 0.3e9]))
        for a, b in zip(from_list, from_tuple, strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(from_list, from_array, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_integer_input_is_widened_to_double(self):
        """A MATLAB number literal is a double, so `ejec2duffing(8,2)` is a double calculation."""
        frq, anharm = run(8, 2)
        np.testing.assert_allclose(frq, 9.3137084989847612, rtol=1e-15, atol=0.0)
        assert np.asarray(frq).dtype == np.float64
        assert np.asarray(anharm).dtype == np.float64

    def test_an_empty_pair_survives_the_grumble(self):
        """Measured in R2025b: `ejec2duffing([],[])` returns empties, it does not error."""
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            frq, anharm = ejec2duffing([], [])
        assert np.size(frq) == 0 and np.size(anharm) == 0


class TestGrumble:
    """Every branch of the .m grumble, with the R2025b message verbatim."""

    EJ_MESSAGE = 'ej must be an array of positive real numbers.'
    EC_MESSAGE = 'ec must be an array of positive real numbers.'
    SIZE_MESSAGE = 'ej and ec must have the same size.'

    @pytest.mark.parametrize(
        'ej',
        [
            pytest.param(-1e9, id='negative'),
            pytest.param(0, id='zero'),
            pytest.param(1e9 + 1j, id='complex'),
            pytest.param(np.nan, id='nan'),
            pytest.param(np.inf, id='inf'),
            pytest.param('nonsense', id='char_array'),
            pytest.param(True, id='logical'),
            pytest.param([1e9, -2e9], id='one_negative_element'),
            pytest.param(np.array([1e9, 2e9], dtype=complex), id='complex_dtype_real_values'),
            pytest.param(np.array([True, True]), id='logical_array'),
            pytest.param(None, id='none'),
            pytest.param({'ej': 1e9}, id='dict'),
        ],
    )
    def test_ej_is_refused(self, ej):
        ec = np.full(np.shape(ej), 1e8) if np.ndim(ej) else 1e8
        with pytest.raises(ValueError, match=self.EJ_MESSAGE):
            ejec2duffing(ej, ec)

    @pytest.mark.parametrize(
        'ec',
        [
            pytest.param(-1e8, id='negative'),
            pytest.param(0, id='zero'),
            pytest.param(1e8 + 1j, id='complex'),
            pytest.param(np.nan, id='nan'),
            pytest.param(np.inf, id='inf'),
            pytest.param('nonsense', id='char_array'),
            pytest.param(True, id='logical'),
            pytest.param([1e8, -2e8], id='one_negative_element'),
        ],
    )
    def test_ec_is_refused(self, ec):
        ej = np.full(np.shape(ec), 1e9) if np.ndim(ec) else 1e9
        with pytest.raises(ValueError, match=self.EC_MESSAGE):
            ejec2duffing(ej, ec)

    def test_ej_is_checked_before_ec(self):
        """The .m runs its ej clause first; a bad pair reports ej, not ec."""
        with pytest.raises(ValueError, match=self.EJ_MESSAGE):
            ejec2duffing(-1e9, -1e8)

    @pytest.mark.parametrize(
        ('ej', 'ec'),
        [
            pytest.param([1e9, 2e9], [1e8, 2e8, 3e8], id='different_lengths'),
            pytest.param([[1e9, 2e9]], [[1e8], [2e8]], id='row_against_column'),
            pytest.param([[1e9, 2e9], [3e9, 4e9]], [1e8, 2e8], id='matrix_against_vector'),
        ],
    )
    def test_size_mismatch_is_refused(self, ej, ec):
        with pytest.raises(ValueError, match=self.SIZE_MESSAGE):
            ejec2duffing(ej, ec)

    def test_size_is_checked_after_both_value_clauses(self):
        """A mismatched pair whose ej is also invalid reports ej, as the .m does."""
        with pytest.raises(ValueError, match=self.EJ_MESSAGE):
            ejec2duffing([-1e9, -2e9], 1e8)

    def test_size_is_checked_after_the_ec_clause_too(self):
        """A mismatched pair whose ec is also invalid reports ec, not the size."""
        with pytest.raises(ValueError, match=self.EC_MESSAGE):
            ejec2duffing([1e9, 2e9], [-1e8, -2e8, -3e8])

    def test_scalar_against_one_element_array_is_refused(self):
        """DIVERGENCE, measured: MATLAB accepts this pair, because MATLAB has no 0-d shape.

        In R2025b `size(1e9)` and `size([1e8])` are both `[1 1]`, so
        `ejec2duffing(1e9,[1e8])` runs and warns. Here the shapes are `()` and
        `(1,)`, which are not equal, so the grumble fires. The fix at a call
        site is to make both arguments the same kind.
        """
        with pytest.raises(ValueError, match=self.SIZE_MESSAGE):
            ejec2duffing(1e9, [1e8])

    def test_a_numpy_integer_type_is_accepted(self):
        """DIVERGENCE, measured: MATLAB refuses int32, and not from this grumble.

        `ejec2duffing(int32(8),2)` dies in R2025b in the body's `sqrt`, with
        "Invalid data type. Argument must be double or single." A numpy integer
        is the counterpart of a MATLAB double LITERAL, not of a MATLAB storage
        class, so it is widened here rather than refused.
        """
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            frq, anharm = ejec2duffing(np.int32(8), np.int32(2))
        np.testing.assert_allclose(frq, 9.3137084989847612, rtol=1e-15, atol=0.0)
        np.testing.assert_allclose(anharm, -2.0, rtol=1e-15, atol=0.0)
