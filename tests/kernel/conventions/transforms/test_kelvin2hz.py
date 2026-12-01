"""Parity tests for kernel/conventions/transforms/kelvin2hz.py.

Ground truth is MATLAB R2025b, driven on the same inputs and dumped at `%.17g`.
Every reference number below is that dump, not a value recomputed in Python, and
kelvin2hz reproduces all 27 of them bit for bit.

Three things could be wrong here and none of them is loud, because a
transcription slip in a two-constant conversion returns a plausible number:

  1. the DIRECTION of the division. `k*T/h` and `h*T/k` are both dimensionally
     defensible-looking one-liners; only the first is a frequency.
     TestAgainstMatlab pins the factor to 17 significant figures, and
     test_the_inverse_direction_is_not_what_this_computes states the wrong
     answer explicitly so it cannot be arrived at by accident.
  2. the CONSTANTS. Both are SI-exact and are checked against scipy 1.17
     (CODATA 2022) in TestConstants, bit for bit, including against CODATA's
     own tabulated kelvin-hertz relationship -- an oracle that does not go
     through MATLAB.
  3. the multiplication ORDER. `(k/h)*T` is the obvious optimisation, is
     algebraically identical, and is one ulp off MATLAB on 31.6% of inputs.
     TestTheHoistedRatioIsForbidden separates them.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.constants as sc

from spintropy import kelvin2hz

# MATLAB R2025b: kelvin2hz(x) at %.17g, for x in the first column.
# fmt: off
MATLAB_SCALARS = [(1,       20836619123.327576),
                  (300,     6250985736998.2725),
                  (4.2,     87513800317.97583),
                  (77,      1604419672496.2231),
                  (2.7,     56258871632.984451),
                  (0,       0.0),
                  (-300,    -6250985736998.2725),
                  (1e-6,    20836.619123327575),
                  (1e9,     2.0836619123327574e+19),
                  (0.5,     10418309561.663788),
                  (123.456, 2572405650489.5293),
                  (1e-30,   2.0836619123327576e-20),
                  (1e30,    2.0836619123327577e+40)]
# fmt: on

# MATLAB R2025b: kelvin2hz([1 2 3; 4 5 6]) at %.17g
# fmt: off
MATLAB_ARRAY_2X3 = np.array([[20836619123.327576, 41673238246.655151, 62509857369.982727],
                             [83346476493.310303, 104183095616.63788, 125019714739.96545]])
# fmt: on

# MATLAB R2025b: kelvin2hz(1) -- the conversion factor, 17 significant figures
MATLAB_FACTOR = 20836619123.327576

# The literals of kelvin2hz.m
K_UPSTREAM = 1.380649e-23
H_UPSTREAM = 6.62607015e-34


class TestAgainstMatlab:
    """Bit for bit against the R2025b dump -- `==`, not allclose."""

    @pytest.mark.parametrize(('kelvin', 'expected'), MATLAB_SCALARS)
    def test_scalars_are_bit_identical(self, kelvin, expected):
        assert kelvin2hz(kelvin) == expected

    def test_the_conversion_factor(self):
        # 1 K -> 20.836619123327576 GHz. This one number pins both constants
        # and the direction of the division simultaneously.
        assert kelvin2hz(1) == MATLAB_FACTOR

    def test_array_2x3(self):
        got = kelvin2hz(np.array([[1, 2, 3], [4, 5, 6]]))
        assert got.shape == (2, 3)
        assert np.array_equal(got, MATLAB_ARRAY_2X3)

    def test_array_of_three_dimensions(self):
        # The header claims "arrays of any dimensions are supported", so the
        # 3-D case is measured rather than assumed. MATLAB's linear order is
        # column-major, hence order='F' on both the build and the ravel.
        got = kelvin2hz(np.arange(1, 9).reshape((2, 2, 2), order='F'))
        assert got.shape == (2, 2, 2)
        expected = [MATLAB_FACTOR * n for n in range(1, 9)]
        assert np.array_equal(got.ravel(order='F'), expected)


class TestDirection:
    """k*T/h, not its inverse and not a Joule."""

    def test_kelvin_to_hz_increases_with_temperature(self):
        assert kelvin2hz(300) > kelvin2hz(1) > 0

    def test_the_inverse_direction_is_not_what_this_computes(self):
        # h/k = 4.799e-11 K/Hz. Stated explicitly so that code which
        # transposed the two constants fails here rather than looking odd.
        inverted = H_UPSTREAM * 1 / K_UPSTREAM
        assert not np.isclose(kelvin2hz(1), inverted, rtol=1e-6)
        assert np.isclose(inverted, 4.799243073366221e-11, rtol=1e-12)

    def test_the_output_is_a_frequency_of_the_expected_magnitude(self):
        # ~20.8 GHz/K is the standard thermal-frequency conversion; a Debye
        # temperature of a few hundred K must land in the low THz.
        assert 20.0e9 < kelvin2hz(1) < 21.0e9
        assert 1e12 < kelvin2hz(300) < 1e13

    def test_energy_route_agrees(self):
        # Independently of the .m: E = k*T joules, nu = E/h. Same answer.
        assert kelvin2hz(77) == sc.k * 77 / sc.h


class TestLinearity:
    """The conversion is a pure scaling, so these hold exactly."""

    def test_zero_maps_to_zero(self):
        assert kelvin2hz(0) == 0.0

    def test_negative_temperatures_pass_through(self):
        # The grumble admits any real number; the .m does not restrict sign.
        assert kelvin2hz(-300) == -kelvin2hz(300)

    @pytest.mark.parametrize('kelvin', [1, 2, 5, 300])
    def test_scaling(self, kelvin):
        assert kelvin2hz(kelvin) == MATLAB_FACTOR * kelvin


class TestConstants:
    """Checked against CODATA, not transcribed on trust.

    Both are exact by the 2019 SI redefinition, so these are `==` rather than
    isclose, and both are identical in scipy's 2018 and 2022 tables. Neither
    constant in this file has a live vintage -- unlike m_u, which the sibling
    cart2mode.m carries.
    """

    def test_boltzmann_matches_scipy(self):
        assert K_UPSTREAM == sc.k

    def test_planck_matches_scipy(self):
        assert H_UPSTREAM == sc.h

    def test_both_are_si_exact(self):
        assert sc.physical_constants['Boltzmann constant'][2] == 0.0
        assert sc.physical_constants['Planck constant'][2] == 0.0

    def test_the_ratio_is_the_codata_kelvin_hertz_relationship(self):
        # An oracle that does not go through MATLAB at all.
        value, unit, uncertainty = sc.physical_constants['kelvin-hertz relationship']
        assert unit == 'Hz'
        assert uncertainty == 0.0
        assert value == MATLAB_FACTOR
        assert kelvin2hz(1) == value


class TestTheHoistedRatioIsForbidden:
    """KEEP: 0fb31374cf803cad4aecdf -- `k*T/h` must not become `(k/h)*T`.

    Algebraically identical, numerically one ulp apart on 31.6% of inputs
    (63103 of 200000 measured). These are the inputs on which the hoisted
    rewrite would have failed the MATLAB oracle.
    """

    # The 5 of the 13 oracle scalars that separate the two forms.
    SEPARATORS = [4.2, 77, 2.7, 1e-30, 1e30]

    @staticmethod
    def hoisted(kelvin):
        """The forbidden rewrite: one rounding of k/h, then a multiply."""
        return (K_UPSTREAM / H_UPSTREAM) * kelvin

    @pytest.mark.parametrize('kelvin', SEPARATORS)
    def test_the_port_matches_matlab_at_these_inputs(self, kelvin):
        expected = dict(MATLAB_SCALARS)[kelvin]
        assert kelvin2hz(kelvin) == expected

    @pytest.mark.parametrize('kelvin', SEPARATORS)
    def test_the_hoisted_form_does_not(self, kelvin):
        # Guards the test above against passing for the wrong reason: if the
        # two forms agreed here, the pair would prove nothing.
        expected = dict(MATLAB_SCALARS)[kelvin]
        assert self.hoisted(kelvin) != expected

    def test_the_two_forms_are_one_ulp_apart_not_wildly_different(self):
        # Documents why this is invisible to any allclose-based test.
        for kelvin in self.SEPARATORS:
            got = kelvin2hz(kelvin)
            assert abs(got - self.hoisted(kelvin)) <= 2 * np.spacing(abs(got))

    def test_most_inputs_do_not_separate_them(self):
        # And this is why a handful of tidy test values would have missed it.
        rng = np.random.default_rng(41)
        xs = rng.uniform(-1e4, 1e4, 2000)
        differ = sum(1 for x in xs if kelvin2hz(float(x)) != self.hoisted(float(x)))
        assert 0.2 < differ / len(xs) < 0.45


class TestGrumble:
    """kelvin2hz.m's grumble -- 'the argument must be an array of real numbers.'

    R2025b rejects complex, char and cell with exactly this message; all three
    are confirmed against the oracle run.
    """

    @pytest.mark.parametrize('bad', [1 + 2j, 'text', None, [1, 2, 3], (1, 2), {'a': 1}, {1: 2}, object()])
    def test_non_numeric_is_rejected(self, bad):
        with pytest.raises(ValueError, match='the argument must be an array of real numbers.'):
            kelvin2hz(bad)

    @pytest.mark.parametrize(
        'bad',
        [np.array([1 + 2j]), np.array(1 + 2j), np.array([[1 + 0j, 2 + 0j]]), np.complex128(1 + 2j)],
    )
    def test_complex_arrays_are_rejected(self, bad):
        # MATLAB's isreal() is a property of the ARRAY, not of its values: a
        # complex array with zero imaginary parts is still not real.
        with pytest.raises(ValueError, match='the argument must be an array of real numbers.'):
            kelvin2hz(bad)

    @pytest.mark.parametrize('good', [1, 1.0, np.int64(1), np.float64(1.0), np.array([1.0]), np.array(1.0)])
    def test_real_numeric_is_accepted(self, good):
        # The two integer entries are the DIVERGENCE below, not parity: MATLAB returns integer 0
        # for kelvin2hz(int64(1)). They are asserted because they are the answers kelvin2hz
        # must give, not because MATLAB gives them
        assert np.all(kelvin2hz(good) == MATLAB_FACTOR)

    def test_integer_arrays_are_accepted(self):
        # np.isrealobj is True for integer dtypes, matching MATLAB's isreal, so
        # the grumble agrees. The VALUE does not -- see the class below.
        assert np.array_equal(kelvin2hz(np.array([1, 2])), [MATLAB_FACTOR, 2 * MATLAB_FACTOR])


class TestIntegerClassesDivergeFromMatlab:
    """DIV: d87beef7b20b4f80aa2a89 -- MATLAB returns integer zero, and is wrong.

    MATLAB rounds back to the integer class at every step, so the ~1e-23
    intermediate `1.380649e-23*kelvin` becomes integer zero and kelvin2hz
    returns 0 for EVERY integer class and every temperature. Measured in
    R2025b: int64(1) -> 0, int32(300) -> 0, uint8(3) -> 0, int32([1 2]) -> [0
    0]. The grumble does not stop it -- isnumeric, isreal and isfinite are all
    true for an integer class.

    NumPy promotes to float64 under NEP 50 and gives the arithmetically correct
    answer, which kelvin2hz keeps. This is the identical divergence mev2hz.py
    carries at DIV: 9579448b8ef209ca9df361, and it matters more here because
    np.array([1, 2]) is int64 on this platform: an integer array is what the
    obvious literal produces, not something a caller has to ask for.
    """

    @pytest.mark.parametrize('dtype', [np.int8, np.int16, np.int32, np.int64, np.uint8])
    def test_integer_scalars_give_the_correct_answer_not_matlabs_zero(self, dtype):
        got = kelvin2hz(dtype(3))
        assert got != 0
        assert got == pytest.approx(3 * MATLAB_FACTOR, rel=1e-15)

    def test_the_premise_of_the_divergence(self):
        # Why MATLAB gets zero: it rounds the intermediate back to the integer class, and k*T
        # is ~1e-23 for any temperature a caller would type. Stated as arithmetic, so that a
        # reader can check it rather than take a claim about another language on trust
        assert round(K_UPSTREAM * 1) == 0
        assert round(K_UPSTREAM * 1e15) == 0

    def test_float32_is_not_bit_exact_against_matlab_single(self):
        # 124 of 300 log-uniform single values differ from R2025b by up to 2
        # ULP; single(4.2) is one of them. Recorded so the peers' "matches
        # single bit for bit" claim is not inherited by this file.
        got = kelvin2hz(np.float32(4.2))
        assert isinstance(got, np.float32)
        assert float(got) != 87513792512.0
        assert float(got) == pytest.approx(87513792512.0, rel=1e-6)


#: A call that works, per conversion whose .m gates an argument with isnumeric
_FAMILY = {
    'anas2mat': (1.0, 2.0, 0.5, 0.1, 0.2, 0.3),
    'anax2dcm': ([0.0, 0.0, 1.0], 0.5),
    'anax2qter': ([0.0, 0.0, 1.0], 0.5),
    'ang2cgsppm': (1.0,),
    'axis_tsymm': (np.eye(3), [0.0, 0.0, 1.0]),
    'axrh2mat': (1.0, 2.0, 0.5, 0.1, 0.2, 0.3),
    'castep2nqi': (np.eye(3), 1.0, 1.5),
    'cgsppm2ang': (1.0,),
    'dcm2euler': (np.eye(3),),
    'dcm2qter': (np.eye(3),),
    'dcm2wigner': (np.eye(3),),
    'eeqq2nqi': (1.0, 0.5, 1.5, [0.1, 0.2, 0.3]),
    'ejec2duffing': (1.0, 1.0),
    'euler2dcm': (0.1, 0.2, 0.3),
    'euler2qter': (np.array([[0.1]]), np.array([[0.2]]), np.array([[0.3]])),
    'euler_equiv': (np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.2, 0.3]), 1e-6),
    'euler_sup': (np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.2, 0.3])),
    'frac2cart': (1.0, 1.0, 1.0, 90.0, 90.0, 90.0, np.zeros((1, 3))),
    'fwhm2rlx': (1.0,),
    'g2freq': (2.0, 1.0),
    'gauss2mhz': (1.0, 2.0),
    'hartree2joule': (1.0,),
    'hz2icm': (1.0,),
    'hz2ppm': (1.0, 14.1, '1H'),
    'ias2mat': (1.0, np.array([1.0, 2.0, 3.0]), np.eye(3)),
    'icm2hz': (1.0,),
    'kelvin2hz': (1.0,),
    'mat2axrh': (np.eye(3),),
    'mat2ias': (np.eye(3),),
    'mat2sphten': (np.eye(3),),
    'mev2hz': (1.0,),
    'mhz2gauss': (1.0, 2.0),
    'mt2hz': (1.0, 2.0),
    'ppm2hz': (1.0, 14.1, '1H'),
    'qform2sph': (np.eye(3),),
    'rotmat_align': (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])),
    'spsk2mat': (1.0, 2.0, 0.5, 0.1, 0.2, 0.3),
    'stev2sph': (2, np.ones(5)),
    'weblab2nqi': (1.0, 0.5, 1.5, 0.1, 0.2, 0.3),
    'xyz2sph': (1.0, 1.0, 1.0),
    'zfs2mat': (1.0, 0.1, 0.2, 0.3, 0.4),
}

#: Every argument of those calls that the .m's isnumeric gates; a nucleus name is a string, and is not gated by it
_FAMILY_SLOTS = [
    (name, slot) for name in sorted(_FAMILY) for slot, value in enumerate(_FAMILY[name]) if not isinstance(value, str)
]


def _logical(value):
    """The logical of a number or an array, as MATLAB's logical() gives."""
    if isinstance(value, (list, np.ndarray)):
        return np.asarray(value).astype(bool)
    return bool(value)


class TestBoolIsRefused:
    """MATLAB rejects `logical` and so does the family, as `mev2hz` does."""

    def test_kelvin2hz_and_its_peers_refuse_bool(self):
        from spintropy import hartree2joule, icm2hz, mev2hz

        for function in (kelvin2hz, icm2hz, hartree2joule, mev2hz):
            with pytest.raises(ValueError):
                function(True)

    @pytest.mark.parametrize(('name', 'slot'), _FAMILY_SLOTS)
    def test_the_family_agrees_on_every_numeric_slot(self, name, slot):
        import spintropy

        arguments = list(_FAMILY[name])
        arguments[slot] = _logical(arguments[slot])
        with pytest.raises(ValueError):
            getattr(spintropy, name)(*arguments)

    @pytest.mark.parametrize('name', sorted(_FAMILY))
    def test_the_family_still_takes_the_numbers(self, name):
        import spintropy

        getattr(spintropy, name)(*_FAMILY[name])


class TestALogicalWrittenAsAPythonValue:
    """A caller writes a logical as a list, a tuple or a scalar; the family table above gives each slot an array.

    The messages are what MATLAB R2025b printed for the same call. The rotations are read from the definitions of the
    two conventions, and agree with what MATLAB printed for them.
    """

    @pytest.mark.parametrize(
        ('name', 'arguments', 'message'),
        [
            ('anax2dcm', ([True, False, False], 0.5), 'both inputs must be numeric.'),
            ('anax2dcm', ((True, False, False), 0.5), 'both inputs must be numeric.'),
            ('anax2qter', ([True, False, False], 0.5), 'both inputs must be numeric.'),
            ('anax2dcm', ([1.0, 0.0, 0.0], True), 'both inputs must be numeric.'),
            ('anax2qter', ([1.0, 0.0, 0.0], True), 'both inputs must be numeric.'),
            ('axis_tsymm', (np.eye(3), [True, False, False]), 'a must be a real 3x1 vector.'),
            ('eeqq2nqi', (True, 0.5, 1.5, [0.1, 0.2, 0.3]), 'all inputs must be numeric.'),
            ('euler2dcm', (0.1, 0.2, True), 'all inputs must be numeric.'),
            ('euler2dcm', ([True, False, True],), 'all inputs must be numeric.'),
            ('gauss2mhz', (np.array([True, False]), 2.0), 'hfc_gauss must be an array of real numbers.'),
            ('gauss2mhz', (1.0, True), 'g must be a real number.'),
            ('ang2cgsppm', (True,), 'input must be numeric.'),
            ('ang2cgsppm', (np.array([True, False]),), 'input must be numeric.'),
        ],
    )
    def test_it_is_refused_with_the_message_of_the_m(self, name, arguments, message):
        import spintropy

        with pytest.raises(ValueError) as caught:
            getattr(spintropy, name)(*arguments)
        assert str(caught.value) == message

    def test_a_list_that_mixes_a_logical_and_a_number_is_a_double(self):
        """[true;0;0] is a double in MATLAB, which printed a maximum difference of 0 against [1;0;0]."""
        from spintropy import anax2dcm

        np.testing.assert_array_equal(anax2dcm([True, 0.0, 0.0], 0.5), anax2dcm([1.0, 0.0, 0.0], 0.5))

    def test_the_two_conventions_still_give_a_quarter_turn_about_z(self):
        """Both are the same active rotation, so a logical refused takes no number away from an integer or a double."""
        from spintropy import anax2dcm, euler2dcm

        quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(euler2dcm(np.pi / 2, 0, 0), quarter_turn, atol=1e-15)
        np.testing.assert_allclose(anax2dcm([0, 0, 1], np.pi / 2), quarter_turn, atol=1e-15)
        np.testing.assert_allclose(euler2dcm(np.float32(0.0), np.int64(0), 0), np.eye(3), atol=1e-15)

    def test_gauss2mhz_gives_the_number_matlab_printed_for_integers(self):
        from spintropy import gauss2mhz

        assert gauss2mhz(10, 2) == pytest.approx(27.9924946516528, abs=1e-12)
