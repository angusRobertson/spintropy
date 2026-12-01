"""Contract tests for src/spintropy/kernel/conventions/transforms/mev2hz.py.

The conversion in `mev2hz.m` is a single line:

    hz=1e-3*1.602176634e-19*mev/6.62607015e-34;

so a transcription slip -- a dropped `1e-3`, a folded constant, `hbar` for `h`,
a multiply for a divide -- returns a plausible number rather than an error.
Every value below is therefore anchored on the live `.m` driven as an oracle,
printing `num2hex` beside `%.17g`. The `_ML_*` tables are that output, and the
comparisons are on IEEE-754 BITS, not on a tolerance: the function is three
floating-point operations with no `expm`, no BLAS and no summation order, so
bit-exactness is achievable here and anything less would mean a real
disagreement was being tolerated.

The grumble verdicts are measured the same way. MATLAB's `isnumeric` is FALSE
for `logical` and `char`, which the peer transforms in this directory let
through; see `KEEP: 809aa1cfbfe841866c2110`.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from spintropy import mev2hz

# The conversion factor, 1e-3*e/h, in Hz per meV. MATLAB: mev2hz(1) prints
# 241798924208.49179 and num2hex 424c262b63d83ef3.
HZ_PER_MEV = 241798924208.4918

# MATLAB oracle, scalars: input -> (%.17g, num2hex).
# fmt: off
_ML_SCALARS = [
    (1.0,          '241798924208.49179',      '424c262b63d83ef3'),
    (0.0,          '0',                       '0000000000000000'),
    (-3.5,         '-846296234729.72131',     'c268a165f75d3715'),
    (0.123456789,  '29851718766.434765',      '421bcd3451b9bd33'),
    (1e-7,         '24179.892420849177',      '40d79cf91d6c565f'),
    (1234567.89,   '2.9851718766434765e+17',  '4390922f33c85408'),
    (np.pi,        '759633723939.31299',      '42661bb658446a04'),
    (-1e12,        '-2.4179892420849179e+23', 'c4c999f914c70231'),
]

# MATLAB oracle, A = [1 2 3; -4 5.5 0] -> num2hex of B, row-major here.
_ML_2X3 = [
    ['424c262b63d83ef3', '425c262b63d83ef3', '42651ca08ae22f36'],
    ['c26c262b63d83ef3', '42735a3dd4a4ab48', '0000000000000000'],
]

# MATLAB oracle, C = reshape(1:8,[2 2 2]) -> D(:).' printed at %.17g.
_ML_1_TO_8 = [
    241798924208.49179, 483597848416.98358, 725396772625.47534, 967195696833.96716,
    1208994621042.459,  1450793545250.9507, 1692592469459.4426, 1934391393667.9343,
]
# fmt: on

_MSG = 'the argument must be an array of real numbers.'


def _bits(x):
    """The IEEE-754 double bit pattern, as MATLAB's num2hex prints it."""
    return struct.pack('>d', float(x)).hex()


# --------------------------------------------------------------------------
# The value, against the MATLAB oracle, bit for bit
# --------------------------------------------------------------------------


@pytest.mark.parametrize(('mev', 'ml_decimal', 'ml_hex'), _ML_SCALARS)
def test_scalars_match_matlab_bit_for_bit(mev, ml_decimal, ml_hex):
    """Every scalar reproduces MATLAB's exact double."""
    hz = mev2hz(mev)
    assert _bits(hz) == ml_hex
    assert float(hz) == float(ml_decimal)


def test_conversion_factor_is_one_milli_electronvolt_over_planck():
    """mev2hz(1) is 1e-3*e/h, and the constants are the exact SI ones.

    e = 1.602176634e-19 C and h = 6.62607015e-34 J/Hz are both exact by the
    2019 SI redefinition, so this number carries no CODATA vintage and cannot
    drift. It agrees with scipy.constants of scipy 1.17.0 (CODATA 2022), and is
    asserted here against the value MATLAB prints.
    """
    assert _bits(mev2hz(1.0)) == '424c262b63d83ef3'
    assert mev2hz(1.0) == HZ_PER_MEV
    assert mev2hz(1.0) == pytest.approx(2.417989242e11, rel=1e-9)


def test_the_milli_prefix_is_present():
    """A dropped 1e-3 is the transcription slip this line invites.

    eV -> Hz is 1000x larger. Pin the decade so the factor cannot silently
    become an eV converter.
    """
    assert 2.4e11 < mev2hz(1.0) < 2.5e11
    assert mev2hz(1000.0) == pytest.approx(2.417989242084918e14, rel=1e-15)


def test_it_divides_by_h_not_hbar():
    """hbar would be the other plausible transcription, and is 2*pi too small."""
    hbar_answer = 1e-3 * 1.602176634e-19 / (6.62607015e-34 / (2 * np.pi))
    assert not np.isclose(mev2hz(1.0), hbar_answer, rtol=1e-6)
    assert mev2hz(1.0) == pytest.approx(hbar_answer / (2 * np.pi), rel=1e-15)


def test_it_is_linear_and_odd():
    """One multiplication and one division: scaling and sign must pass through."""
    assert mev2hz(0.0) == 0.0
    assert mev2hz(-3.5) == -mev2hz(3.5)
    assert mev2hz(2.0 * 7.0) == pytest.approx(2.0 * mev2hz(7.0), rel=1e-15)


# --------------------------------------------------------------------------
# Arrays of any dimensions, as the .m header promises
# --------------------------------------------------------------------------


def test_two_by_three_array_matches_matlab_bit_for_bit():
    """mev2hz.m header -- 'arrays of any dimensions are supported'."""
    a = np.array([[1.0, 2.0, 3.0], [-4.0, 5.5, 0.0]])
    b = mev2hz(a)

    assert isinstance(b, np.ndarray)
    assert b.shape == (2, 3)
    for r in range(2):
        for c in range(3):
            assert _bits(b[r, c]) == _ML_2X3[r][c]


def test_three_dimensional_array_matches_matlab():
    """MATLAB reshape(1:8,[2 2 2]); numpy keeps its own layout, values agree."""
    c = np.arange(1.0, 9.0).reshape(2, 2, 2)
    d = mev2hz(c)

    assert d.ndim == 3
    assert d.shape == (2, 2, 2)
    for got, expected in zip(np.sort(d.ravel()), _ML_1_TO_8):
        assert _bits(got) == _bits(expected)


def test_zero_dimensional_array_gives_the_scalar_answer():
    """A 0-d ndarray is accepted and yields MATLAB's value.

    numpy collapses 0-d arithmetic to an np.float64 scalar rather than
    returning a 0-d array; MATLAB has no 0-d, so there is no .m contract to
    honour here. Measured, not assumed -- asserting ndarray fails.
    """
    result = mev2hz(np.array(1.0))
    assert np.ndim(result) == 0
    assert isinstance(result, np.float64)
    assert _bits(result) == '424c262b63d83ef3'


def test_empty_array_is_accepted_and_stays_empty():
    """MATLAB: mev2hz([]) is empty. numpy keeps (0,) where MATLAB says 0x0."""
    result = mev2hz(np.array([]))
    assert isinstance(result, np.ndarray)
    assert result.size == 0


def test_elementwise_not_matrix_arithmetic():
    """MATLAB's `/` by a scalar is elementwise; a matmul would change the shape."""
    a = np.arange(1.0, 13.0).reshape(3, 4)
    b = mev2hz(a)
    assert b.shape == a.shape
    np.testing.assert_array_equal(b, a * (1e-3 * 1.602176634e-19) / 6.62607015e-34)


# --------------------------------------------------------------------------
# The association, KEEP: 7c18073cc96fe33129c61f
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('mev', 'two_step_hex', 'folded_hex'),
    [
        (0.123456789, '421bcd3451b9bd33', '421bcd3451b9bd32'),
        (1234567.89, '4390922f33c85408', '4390922f33c85407'),
    ],
)
def test_the_constant_must_not_be_folded(mev, two_step_hex, folded_hex):
    """Precomputing 1e-3*e/h moves the rounding, and away from MATLAB.

    MATLAB's `*` and `/` are left-associative with equal precedence, so
    `1e-3*e*mev/h` associates as `((1e-3*e)*mev)/h`. Python associates the
    identical transliteration the same way, which is why mev2hz is
    bit-exact. Folding the two constants into one multiply is the obvious
    simplification and is measurably different: over a 200k random sweep only
    68.4% of results agree bitwise. Both inputs here disagree, and in both
    cases MATLAB sides with the two-step form.
    """
    folded = 2.4179892420849179e11 * mev

    assert _bits(mev2hz(mev)) == two_step_hex
    assert _bits(folded) == folded_hex
    assert _bits(folded) != two_step_hex
    # ... and it is only ever the last bit, so a tolerance would never see it.
    assert mev2hz(mev) == pytest.approx(folded, rel=1e-15)


# --------------------------------------------------------------------------
# dtype behaviour, including DIV: 9579448b8ef209ca9df361
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('mev', 'ml_single'),
    [(np.float32(2.5), 604497313792.0), (np.float32(3.0), 725396750336.0)],
)
def test_float32_matches_matlab_single_exactly(mev, ml_single):
    """MATLAB propagates `single` through the conversion; numpy does the same."""
    result = mev2hz(mev)
    assert isinstance(result, np.float32)
    assert float(result) == ml_single


@pytest.mark.parametrize('dtype', [np.int8, np.int16, np.int32, np.int64, np.uint8])
def test_integer_dtypes_diverge_from_matlab_deliberately(dtype):
    """DIV: 9579448b8ef209ca9df361 -- MATLAB returns integer 0 here, and is wrong.

    MATLAB rounds back to the integer class at every step, so the ~1e-22
    intermediate `1e-3*1.602176634e-19*mev` becomes integer zero and mev2hz
    returns 0 for EVERY integer class and every magnitude -- measured, all of
    int8/int16/int32/int64/uint8 at 3, and int32 at 1e6. NumPy promotes to
    float64 under NEP 50 and gives the arithmetically correct answer, which
    mev2hz keeps.
    """
    result = mev2hz(dtype(3))
    assert result == pytest.approx(3.0 * HZ_PER_MEV, rel=1e-15)
    assert result != 0


def test_python_int_is_accepted_and_returns_a_float():
    """MATLAB has no unboxed int; a Python int must convert, not be rejected."""
    result = mev2hz(3)
    assert isinstance(result, float)
    assert _bits(result) == _bits(3.0 * HZ_PER_MEV)


@pytest.mark.parametrize('special', [float('nan'), float('inf'), float('-inf')])
def test_non_finite_values_pass_through(special):
    """mev2hz.m has NO finiteness check -- isnumeric(NaN) and isreal(NaN) are true.

    MATLAB returns NaN for NaN and Inf for Inf. Adding an isfinite gate here
    would be a divergence invented by the porter, so this pins the absence.
    """
    result = mev2hz(special)
    assert np.isnan(result) if np.isnan(special) else result == special * HZ_PER_MEV


# --------------------------------------------------------------------------
# The grumble -- mev2hz.m's, verbatim error string
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('label', 'bad'),
    [
        ('logical true', True),
        ('logical false', False),
        ('np.bool_', np.True_),
        ('logical array', np.array([True, False])),
        ('complex scalar', 1j),
        ('complex array', np.array([1.0, 2.0, 1j])),
        ('np.complex128', np.complex128(1 + 0j)),
        ('char', 'abc'),
        ('char array', np.array(['a', 'b'])),
        ('object array', np.array([None], dtype=object)),
        ('None', None),
        ('list', [1.0, 2.0]),
        ('dict', {'a': 1.0}),
    ],
)
def test_non_real_non_numeric_grumbles(label, bad):
    """'~isnumeric || ~isreal' rejects every one of these.

    The five that MATLAB was actually driven on (logical scalar, logical
    array, char, complex scalar, complex array) all printed
    'REJECTED -> the argument must be an array of real numbers.'

    logical and char are the two the sibling transforms in this directory let
    through: `isinstance(True, int)` is True in Python, and `np.isrealobj`
    returns True for any non-complex dtype including bool and the string
    dtypes. See KEEP: 809aa1cfbfe841866c2110.
    """
    with pytest.raises(ValueError, match='must be an array of real numbers'):
        mev2hz(bad)


def test_the_grumble_message_is_the_matlab_message_verbatim():
    """The string a caller sees must be the one the .m raises."""
    with pytest.raises(ValueError) as excinfo:
        mev2hz('abc')
    assert str(excinfo.value) == _MSG

    with pytest.raises(ValueError) as excinfo:
        mev2hz(np.array([1.0, 1j]))
    assert str(excinfo.value) == _MSG


def test_the_peer_pattern_would_have_let_logicals_and_strings_through():
    """Pin the numpy behaviour that makes the peer _grumble unfaithful.

    This asserts on numpy, not on mev2hz, so it passes either way and is
    documentation rather than a guard -- but it is the premise the KEEP tag
    rests on, and it would rot silently if numpy ever changed.
    """
    assert isinstance(True, int)
    assert np.isrealobj(np.array([True, False]))
    assert np.isrealobj(np.array(['a', 'b']))

    # The gate mev2hz actually uses rejects all three.
    assert not np.issubdtype(np.array([True]).dtype, np.number)
    assert not np.issubdtype(np.array(['a']).dtype, np.number)


def test_the_grumble_runs_before_the_arithmetic():
    """A bad argument must raise the MATLAB message, not a numpy TypeError.

    Without the dtype gate a string array reaches the multiply and dies with
    numpy's own 'ufunc did not contain a loop' message instead.
    """
    with pytest.raises(ValueError, match='must be an array of real numbers'):
        mev2hz(np.array(['1.0', '2.0']))
