"""`bss_ops`, checked element for element against MATLAB, and against an identity.

Target: src/spintropy/kernel/optimcon/bss_ops.py

A sign error in `bss_ops` would be invisible to every other test, so nothing
below is asserted against its own arithmetic.

Two independent references are used.

**MATLAB.** The oracle ran MATLAB Spinach's own `bss_ops.m` under
MATLAB R2025b on a two-spin `1H`/`13C` system at `sys.magnet=5`,
`bas.approximation='none'`, in both `sphten-liouv` and `zeeman-hilb`, and dumped
every nonzero of every response operator at `%.17g` with 1-based indices. Those
dumps are transcribed below, rebased to 0. The three channels are

    channels    = ['1H', '13C', '1H']
    carrier_frq = [-spin('1H')*5, -spin('13C')*5, -0.5*spin('1H')*5]

the third being deliberately off resonance, which is what makes the table
discriminate an `abs()` anywhere near a denominator -- see
`TestNoAbsoluteValueSurvivesInADenominator`.

**An identity.** For a foreign isotope the two terms sum to the Ramsey shift,

    scal/(2*(w_n+w_c)) + scal/(2*(w_n-w_c))  ==  scal*w_n/(w_n^2-w_c^2)

which is stated in the `.m` header and holds independently of whether `bss_ops`
is right. It catches a dropped factor of two, a dropped term, or a sign flip in
either denominator without reference to any golden file.

Two measured facts govern the tolerances.

*   `sphten-liouv` is compared **bit for bit**. The commutation superoperator's
    eigenvalues are exactly `+-1` there and the coefficient arithmetic of
    `bss_ops` reproduces MATLAB's to the last bit.
*   `zeeman-hilb` is compared **bit for bit** too. `irr_sph_ten` takes its
    rank-1 prefactor as MATLAB's `2^(-1/2)`, `0x3fe6a09e667f3bcc`
    (0.70710678118654746), not as CPython's `2**(-0.5)`, `0x3fe6a09e667f3bcd`
    (0.70710678118654757), and multiplies that top state by `1/sqrt(2)`, so the
    Hilbert-space `Lz` diagonal is `0.49999999999999989` on both sides
    (measured in MATLAB, `irr_sph_ten(2,1){2}(1,1)`), and all three operators
    equal MATLAB's exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, clean_up, create, spin
from spintropy.kernel.optimcon.bss_ops import bss_ops

# The oracle's magnet, isotopes and shifts
ORACLE_MAGNET = 5.0
ORACLE_ISOTOPES = ['1H', '13C']
ORACLE_SHIFTS = [1.0, 50.0]

# The oracle's channels and carriers, carrier_frq(n) = -spin(iso)*magnet as optimcon() does it,
# %.17g from MATLAB's own evaluation of the expressions in the module docstring
ORACLE_CHANNELS = ['1H', '13C', '1H']
ORACLE_CARRIERS = [-1337610935.4000001, -336393983.52702379, -668805467.70000005]

# MATLAB's coefficient table, (channel index, spin index, coeff), both 0-based
# fmt: off
ORACLE_COEFFS = [
    (0, 0, -1.8690038589228477e-10),
    (0, 1,  1.2694047354410898e-11),
    (1, 0, -1.2618509771536467e-08),
    (1, 1, -7.4317619292354724e-10),
    (2, 0, -2.4920051452304636e-10),
    (2, 1,  6.3673214548304197e-11),
]
# fmt: on

# MATLAB's sphten-liouv response operators, (row, col, value) with 1-BASED indices
# fmt: off
ORACLE_SPHTEN = {
    0: [( 2,  2,  1.2694047354410898e-11), ( 4,  4, -1.2694047354410898e-11),
        ( 5,  5, -1.8690038589228477e-10), ( 6,  6, -1.7420633853787389e-10),
        ( 7,  7, -1.8690038589228477e-10), ( 8,  8, -1.9959443324669566e-10),
        (10, 10,  1.2694047354410898e-11), (12, 12, -1.2694047354410898e-11),
        (13, 13,  1.8690038589228477e-10), (14, 14,  1.9959443324669566e-10),
        (15, 15,  1.8690038589228477e-10), (16, 16,  1.7420633853787389e-10)],
    1: [( 2,  2, -7.4317619292354724e-10), ( 4,  4,  7.4317619292354724e-10),
        ( 5,  5, -1.2618509771536467e-08), ( 6,  6, -1.3361685964460015e-08),
        ( 7,  7, -1.2618509771536467e-08), ( 8,  8, -1.1875333578612919e-08),
        (10, 10, -7.4317619292354724e-10), (12, 12,  7.4317619292354724e-10),
        (13, 13,  1.2618509771536467e-08), (14, 14,  1.1875333578612919e-08),
        (15, 15,  1.2618509771536467e-08), (16, 16,  1.3361685964460015e-08)],
    2: [( 2,  2,  6.3673214548304197e-11), ( 4,  4, -6.3673214548304197e-11),
        ( 5,  5, -2.4920051452304636e-10), ( 6,  6, -1.8552729997474217e-10),
        ( 7,  7, -2.4920051452304636e-10), ( 8,  8, -3.1287372907135053e-10),
        (10, 10,  6.3673214548304197e-11), (12, 12, -6.3673214548304197e-11),
        (13, 13,  2.4920051452304636e-10), (14, 14,  3.1287372907135053e-10),
        (15, 15,  2.4920051452304636e-10), (16, 16,  1.8552729997474217e-10)],
}
# fmt: on

# MATLAB's zeeman-hilb response operators, (row, col, value) with 1-BASED indices
# fmt: off
ORACLE_ZEEMAN = {
    0: [(1, 1, -8.7103169268936918e-11), (2, 2, -9.9797216623347802e-11),
        (3, 3,  9.9797216623347802e-11), (4, 4,  8.7103169268936918e-11)],
    1: [(1, 1, -6.6808429822300048e-09), (2, 2, -5.9376667893064585e-09),
        (3, 3,  5.9376667893064585e-09), (4, 4,  6.6808429822300048e-09)],
    2: [(1, 1, -9.2763649987371070e-11), (2, 2, -1.5643686453567524e-10),
        (3, 3,  1.5643686453567524e-10), (4, 4,  9.2763649987371070e-11)],
}
# fmt: on

# MATLAB's response operator for the 1H/C4 system, diagonal only, 8x8
ORACLE_MODE_DIAG = [-9.345019294614236e-11] * 4 + [9.345019294614236e-11] * 4


def _build(formalism, isotopes=None, shifts=None):
    """The oracle's spin system, in the requested formalism."""

    isotopes = ORACLE_ISOTOPES if isotopes is None else isotopes
    shifts = ORACLE_SHIFTS if shifts is None else shifts
    nspins = len(isotopes)
    sys_dict = {'isotopes': list(isotopes), 'magnet': ORACLE_MAGNET, 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': list(shifts)},
        'coupling': {'scalar': [[None] * nspins for _ in range(nspins)]},
    }
    return basis(create(sys_dict, inter), {'formalism': formalism, 'approximation': 'none'})


def _dense(operator_matrix):
    """A dense complex copy of a response operator."""

    if sps.issparse(operator_matrix):
        return np.asarray(operator_matrix.todense())
    return np.asarray(operator_matrix)


def _oracle_matrix(table, dim):
    """Rebase a 1-based MATLAB dump into a dense 0-based array."""

    reference = np.zeros((dim, dim), dtype=complex)
    for row, col, value in table:
        reference[row - 1, col - 1] = value
    return reference


@pytest.fixture(scope='module')
def sphten_system():
    return _build('sphten-liouv')


@pytest.fixture(scope='module')
def zeeman_system():
    return _build('zeeman-hilb')


class TestTheSphtenLiouvOperatorsMatchMatlabBitForBit:
    """Every nonzero, and every zero, of the three sphten-liouv response operators."""

    def test_the_output_is_one_operator_per_channel(self, sphten_system):
        resp_ops = bss_ops(sphten_system, ORACLE_CHANNELS, ORACLE_CARRIERS)
        assert isinstance(resp_ops, list)
        assert len(resp_ops) == len(ORACLE_CHANNELS)

    @pytest.mark.parametrize('channel_index', [0, 1, 2])
    def test_every_element_equals_matlab_exactly(self, sphten_system, channel_index):
        """MATLAB's dump, rebased to 0, compared with `array_equal` and no tolerance."""

        resp_ops = bss_ops(sphten_system, ORACLE_CHANNELS, ORACLE_CARRIERS)
        produced = _dense(resp_ops[channel_index])
        reference = _oracle_matrix(ORACLE_SPHTEN[channel_index], 16)
        assert produced.shape == (16, 16)
        assert np.array_equal(produced, reference)

    @pytest.mark.parametrize('channel_index', [0, 1, 2])
    def test_the_sparsity_pattern_is_matlab_s(self, sphten_system, channel_index):
        """MATLAB reports nnz = 12 for each of the three channels."""

        resp_ops = bss_ops(sphten_system, ORACLE_CHANNELS, ORACLE_CARRIERS)
        assert np.count_nonzero(_dense(resp_ops[channel_index])) == 12

    def test_the_operators_are_real_and_hermitian(self, sphten_system):
        """MATLAB reports `ishermitian` 1 and `max|imag|` 0 for all three."""

        for resp_op in bss_ops(sphten_system, ORACLE_CHANNELS, ORACLE_CARRIERS):
            produced = _dense(resp_op)
            assert np.abs(produced.imag).max() == 0.0
            assert np.array_equal(produced, produced.conj().T)


class TestTheZeemanHilbOperatorsMatchMatlabBitForBit:
    """The Hilbert-space case, where the `Lz` of `operator()` is MATLAB's, one ulp below a half."""

    @pytest.mark.parametrize('channel_index', [0, 1, 2])
    def test_every_element_equals_matlab_exactly(self, zeeman_system, channel_index):
        resp_ops = bss_ops(zeeman_system, ORACLE_CHANNELS, ORACLE_CARRIERS)
        produced = _dense(resp_ops[channel_index])
        reference = _oracle_matrix(ORACLE_ZEEMAN[channel_index], 4)
        assert produced.shape == (4, 4)
        assert np.array_equal(produced, reference)

    def test_the_port_s_hilbert_lz_is_matlab_s(self, zeeman_system):
        """`irr_sph_ten` takes MATLAB's rank-1 prefactor, `1/sqrt(2)`, so `Lz` is
        its square, one ulp below a half, as MATLAB's is. Pinned so that a later
        change to `irr_sph_ten` cannot move it silently."""

        from spintropy import operator

        diagonal = _dense(operator(zeeman_system, ['Lz'], [0])).diagonal().real
        assert set(np.abs(diagonal)) == {0.49999999999999989}
        assert (1.0 / np.sqrt(2.0)) ** 2 == 0.49999999999999989
        assert 2 ** (-0.5) * (1.0 / np.sqrt(2.0)) == 0.5


class TestTheCoefficientsMatchMatlabAndTheRamseyIdentity:
    """The per-spin coefficients, read off the operator and checked two ways."""

    @staticmethod
    def _coefficients(resp_op):
        """Read the two coefficients off a sphten-liouv response operator.

        The basis rows are `l*(l+1)+l-m` per spin, so 1-based row 5 is
        `(1,0)`, whose only nonzero projection is `m_1=+1`, and 1-based row 2
        is `(0,1)`, whose only nonzero projection is `m_2=+1`. The commutation
        superoperator's eigenvalues are exactly `+-1`, so the diagonal entries
        at those two rows ARE the coefficients, with no division.
        """

        diagonal = _dense(resp_op).diagonal().real
        return diagonal[4], diagonal[1]

    @pytest.mark.parametrize('channel_index,spin_index,expected', ORACLE_COEFFS)
    def test_each_coefficient_equals_matlab_exactly(self, sphten_system, channel_index, spin_index, expected):
        resp_ops = bss_ops(sphten_system, ORACLE_CHANNELS, ORACLE_CARRIERS)
        assert self._coefficients(resp_ops[channel_index])[spin_index] == expected

    @pytest.mark.parametrize('channel_index', [0, 1, 2])
    def test_the_foreign_isotope_coefficient_is_the_ramsey_shift(self, sphten_system, channel_index):
        """The identity from the `.m` header, which does not depend on `bss_ops`.

        Channel 0 and 2 address `1H`, so spin 1 (`13C`) is the foreign one;
        channel 1 addresses `13C`, so spin 0 (`1H`) is foreign.
        """

        channel = ORACLE_CHANNELS[channel_index]
        carrier = ORACLE_CARRIERS[channel_index]
        foreign = 0 if channel == '13C' else 1
        scal = (sphten_system['inter']['gammas'][foreign] / spin(channel)[1]) ** 2
        omega_n = sphten_system['inter']['basefrqs'][foreign]
        ramsey = scal * omega_n / (omega_n**2 - carrier**2)
        produced = self._coefficients(bss_ops(sphten_system, ORACLE_CHANNELS, ORACLE_CARRIERS)[channel_index])[foreign]
        assert produced == pytest.approx(ramsey, rel=1e-14, abs=0.0)

    @pytest.mark.parametrize('channel_index', [0, 1, 2])
    def test_the_same_isotope_coefficient_is_the_never_resonant_term_alone(self, sphten_system, channel_index):
        """The resonant term is the control operator itself and must be absent."""

        channel = ORACLE_CHANNELS[channel_index]
        carrier = ORACLE_CARRIERS[channel_index]
        same = 0 if channel == '1H' else 1
        scal = (sphten_system['inter']['gammas'][same] / spin(channel)[1]) ** 2
        omega_n = sphten_system['inter']['basefrqs'][same]
        never_resonant = scal / (2 * (omega_n + carrier))
        produced = self._coefficients(bss_ops(sphten_system, ORACLE_CHANNELS, ORACLE_CARRIERS)[channel_index])[same]
        assert produced == never_resonant

    @pytest.mark.parametrize('channel_index,ramsey_over_never_resonant', [(0, np.inf), (1, np.inf), (2, 4.0)])
    def test_giving_the_channel_isotope_both_terms_would_be_visibly_wrong(
        self, sphten_system, channel_index, ramsey_over_never_resonant
    ):
        """Measured, so the assertion above is known to have power.

        On the two on-resonance channels `omega_n-omega_c` is exactly zero, so a
        body that gave the channel isotope both terms would divide by zero; on
        the off-resonance channel it would be four times too large.
        """

        channel = ORACLE_CHANNELS[channel_index]
        carrier = ORACLE_CARRIERS[channel_index]
        same = 0 if channel == '1H' else 1
        omega_n = sphten_system['inter']['basefrqs'][same]
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = (omega_n / (omega_n**2 - carrier**2)) / (1 / (2 * (omega_n + carrier)))
        assert ratio == pytest.approx(ramsey_over_never_resonant, rel=1e-14, abs=0.0)

    def test_the_ramsey_identity_is_algebraically_what_the_header_claims(self, sphten_system):
        """Dropping the factor of two, or a sign, breaks it -- demonstrated, not asserted."""

        omega_n, carrier = -336414200.0, -1337610937.2
        two_term = 1 / (2 * (omega_n + carrier)) + 1 / (2 * (omega_n - carrier))
        assert two_term == pytest.approx(omega_n / (omega_n**2 - carrier**2), rel=1e-14, abs=0.0)
        no_half = 1 / (omega_n + carrier) + 1 / (omega_n - carrier)
        assert abs(no_half - two_term) > 0.9 * abs(two_term)


class TestNoAbsoluteValueSurvivesInADenominator:
    """The sign discipline, demonstrated against the MATLAB table rather than asserted."""

    @staticmethod
    def _sabotaged(spin_system, channel, carrier, spin_index, which):
        """What the coefficient would be with an `abs()` at one of three sites."""

        scal = (spin_system['inter']['gammas'][spin_index] / spin(channel)[1]) ** 2
        omega_n = spin_system['inter']['basefrqs'][spin_index]
        if which == 'carrier':
            carrier = abs(carrier)
        plus = omega_n + carrier
        minus = omega_n - carrier
        if which == 'sum':
            plus = abs(plus)
        if which == 'omega':
            plus = abs(omega_n) + carrier
            minus = abs(omega_n) - carrier
        coeff = scal / (2 * plus)
        if spin_system['comp']['isotopes'][spin_index] != channel:
            coeff = coeff + scal / (2 * minus)
        return coeff

    @pytest.mark.parametrize('which,divergences', [('carrier', 3), ('sum', 6), ('omega', 6)])
    def test_the_matlab_table_would_reject_an_abs_at_each_site(self, sphten_system, which, divergences):
        """Measured counts, out of the six coefficients MATLAB reported.

        `abs(carrier_frq)` is caught on three of the six: the two on-resonance
        channels turn `omega_n+omega_c` into an exact zero, and channel 2 is
        deliberately off resonance so that the sabotage is merely wrong rather
        than infinite there. The other two sites are caught on all six.
        """

        caught = 0
        for channel_index, spin_index, expected in ORACLE_COEFFS:
            with np.errstate(divide='ignore', invalid='ignore'):
                sabotaged = self._sabotaged(
                    sphten_system, ORACLE_CHANNELS[channel_index], ORACLE_CARRIERS[channel_index], spin_index, which
                )
            if (not np.isfinite(sabotaged)) or abs(sabotaged - expected) > 1e-12 * abs(expected):
                caught += 1
        assert caught == divergences

    def test_the_port_carries_the_signed_carrier_through(self, sphten_system):
        """`carrier_frq` is negative for a positive gamma; the answer must know it."""

        assert all(carrier < 0 for carrier in ORACLE_CARRIERS)
        signed = bss_ops(sphten_system, ['1H'], [ORACLE_CARRIERS[2]])[0]
        flipped = bss_ops(sphten_system, ['1H'], [-ORACLE_CARRIERS[2]])[0]
        assert not np.allclose(_dense(signed), _dense(flipped), rtol=1e-6, atol=0.0)


class TestTheChannelGammaComesFromTheSecondReturnOfSpin:
    """`spin()` returns `(multiplicity, gamma, data)` here and `[gamma, multiplicity, data]` in MATLAB."""

    def test_the_second_element_is_the_gamma_basefrqs_was_built_from(self, sphten_system):
        for spin_index, isotope in enumerate(ORACLE_ISOTOPES):
            multiplicity, gamma, _ = spin(isotope)
            assert multiplicity == 2
            assert gamma == sphten_system['inter']['gammas'][spin_index]
            assert -gamma * ORACLE_MAGNET == sphten_system['inter']['basefrqs'][spin_index]

    def test_unpacking_the_first_element_would_be_off_by_sixteen_orders(self, sphten_system):
        """A swapped unpacking silently rescales every coefficient by (gamma/mult)^2."""

        wrong = (spin('1H')[1] / spin('1H')[0]) ** 2
        right = (spin('1H')[1] / spin('1H')[1]) ** 2
        assert right == 1.0
        assert wrong / right > 1e15


class TestNonSpinParticlesAreSkipped:
    """`if ~strcmp(spin_system.comp.types{n},'S'), continue; end`."""

    def test_a_cavity_mode_contributes_nothing(self):
        """MATLAB's 1H/C4 dump: an 8x8 operator whose only structure is the proton's."""

        spin_system = _build('zeeman-hilb', isotopes=['1H', 'C4'], shifts=[1.0, None])
        assert spin_system['comp']['types'] == ['S', 'C']
        produced = _dense(bss_ops(spin_system, ['1H'], [ORACLE_CARRIERS[0]])[0])
        assert produced.shape == (8, 8)
        assert np.allclose(produced.diagonal().real, ORACLE_MODE_DIAG, rtol=1e-15, atol=0.0)
        assert np.abs(produced - np.diag(produced.diagonal())).max() == 0.0


class TestTheOperatorsAreStoredWithoutCleanUp:
    """`bss_ops.m`'s own comment: elements scale as inverse Zeeman frequencies."""

    def test_the_elements_are_of_order_1e_10_and_all_survive(self, sphten_system):
        resp_op = bss_ops(sphten_system, ['1H'], [ORACLE_CARRIERS[0]])[0]
        assert sps.issparse(resp_op)
        assert resp_op.nnz == 12
        assert abs(resp_op).max() < 1e-8

    def test_the_operators_are_sparse_in_both_formalisms(self, sphten_system, zeeman_system):
        """A `numpy.matrix` here would propagate through `grape_hilb`'s product
        chain; the guarantee this file owes its consumers is that its operand
        is sparse."""

        for spin_system in (sphten_system, zeeman_system):
            for resp_op in bss_ops(spin_system, ORACLE_CHANNELS, ORACLE_CARRIERS):
                assert sps.issparse(resp_op)
                assert not isinstance(resp_op, np.matrix)

    def test_a_clean_up_at_the_liouville_tolerance_would_destroy_a_third_of_it(self, sphten_system):
        """Measured: nnz 12 -> 8 at `tols.liouv_zero` = 1e-10. This is why the
        `.m` stores the operator raw, and why `bss_ops` must not chop it."""

        resp_op = bss_ops(sphten_system, ['1H'], [ORACLE_CARRIERS[0]])[0]
        cleaned = clean_up(sphten_system, resp_op.copy(), sphten_system['tols']['liouv_zero'])
        assert np.count_nonzero(_dense(cleaned)) == 8
        assert resp_op.nnz == 12


class TestTheArgumentSurface:
    """Shapes and containers `bss_ops.m` accepts, measured on the MATLAB side."""

    def test_a_numpy_row_and_a_numpy_column_give_the_same_answer(self, sphten_system):
        """MATLAB compares `numel`, not `size`, so both orientations are accepted."""

        as_list = bss_ops(sphten_system, ORACLE_CHANNELS, ORACLE_CARRIERS)
        as_row = bss_ops(sphten_system, ORACLE_CHANNELS, np.array([ORACLE_CARRIERS]))
        as_column = bss_ops(sphten_system, ORACLE_CHANNELS, np.array([ORACLE_CARRIERS]).T)
        for channel_index in range(3):
            assert np.array_equal(_dense(as_list[channel_index]), _dense(as_row[channel_index]))
            assert np.array_equal(_dense(as_list[channel_index]), _dense(as_column[channel_index]))

    def test_a_tuple_of_channels_is_accepted(self, sphten_system):
        produced = bss_ops(sphten_system, ('1H', '13C'), ORACLE_CARRIERS[:2])
        assert len(produced) == 2

    def test_no_channels_gives_no_operators(self, sphten_system):
        """MATLAB: `channels={}` with `carrier_frq=[]` returns a 0x0 cell."""

        assert bss_ops(sphten_system, [], []) == []

    def test_a_matrix_carrier_is_refused(self, sphten_system):
        """MATLAB refuses this too, but with its own `MATLAB:nonLogicalConditional`.
        What matters is that neither side accepts it."""

        with pytest.raises(ValueError, match='carrier_frq must be a finite real vector'):
            bss_ops(sphten_system, ORACLE_CHANNELS[:2] * 2, np.zeros((2, 2)) + 1.0)


class TestEveryGrumbleStringIsMatlabsByteForByte:
    """The eleven paths the oracle captured, with the exact MATLAB text."""

    @staticmethod
    def _message(spin_system, channels, carrier_frq):
        with pytest.raises(ValueError) as excinfo:
            bss_ops(spin_system, channels, carrier_frq)
        return str(excinfo.value)

    def test_i_zero_carrier_frequency(self, sphten_system):
        message = self._message(sphten_system, ['1H', '13C'], [0.0, ORACLE_CARRIERS[1]])
        assert message == 'zero carrier frequency, Bloch-Siegert denominators are undefined.'

    def test_ii_channel_isotope_absent_from_the_system(self, sphten_system):
        message = self._message(sphten_system, ['15N'], [-spin('15N')[1] * ORACLE_MAGNET])
        assert message == 'channel isotope 15N is not present in the system.'

    def test_iii_carrier_frq_of_the_wrong_length(self, sphten_system):
        message = self._message(sphten_system, ['1H', '13C'], [ORACLE_CARRIERS[0]])
        assert message == 'carrier_frq must be a finite real vector with one element per channel.'

    def test_iv_degenerate_sum_denominator(self, sphten_system):
        """`carrier_frq = -w_13C` puts spin 1 on `omega_n+omega_c == 0`."""

        message = self._message(sphten_system, ['1H'], [-ORACLE_CARRIERS[1]])
        assert message == 'degenerate omega_n+omega_c denominator in the system.'

    def test_v_degenerate_difference_denominator(self, sphten_system):
        """`carrier_frq = w_13C` on a `1H` channel puts the foreign spin on zero."""

        message = self._message(sphten_system, ['1H'], [ORACLE_CARRIERS[1]])
        assert message == 'degenerate omega_n-omega_c denominator in the system.'

    def test_vi_spin_system_is_not_a_spinach_data_structure(self):
        message = self._message({'nonsense': 1}, ['1H'], [ORACLE_CARRIERS[0]])
        assert message == 'spin_system must be a Spinach data structure.'

    def test_vii_channels_is_not_a_cell_array(self, sphten_system):
        message = self._message(sphten_system, '1H', [ORACLE_CARRIERS[0]])
        assert message == 'channels must be a cell array of character strings.'

    def test_viii_channels_contains_a_non_string(self, sphten_system):
        message = self._message(sphten_system, ['1H', 42], ORACLE_CARRIERS[:2])
        assert message == 'channels must be a cell array of character strings.'

    def test_ix_carrier_frq_is_complex(self, sphten_system):
        message = self._message(sphten_system, ['1H'], [ORACLE_CARRIERS[0] + 1j])
        assert message == 'carrier_frq must be a finite real vector with one element per channel.'

    def test_x_carrier_frq_is_not_finite(self, sphten_system):
        message = self._message(sphten_system, ['1H'], [np.inf])
        assert message == 'carrier_frq must be a finite real vector with one element per channel.'

    def test_xi_carrier_frq_is_not_numeric(self, sphten_system):
        message = self._message(sphten_system, ['1H'], ['x'])
        assert message == 'carrier_frq must be a finite real vector with one element per channel.'

    def test_the_degenerate_tolerances_are_relative_to_the_carrier(self, sphten_system):
        """1e-6*abs(carrier_frq(c)), not 1e-6*abs(omega_n) and not absolute."""

        carrier = ORACLE_CARRIERS[1]
        just_inside = -carrier * (1.0 - 0.5e-6)
        just_outside = -carrier * (1.0 - 2.0e-6)
        with pytest.raises(ValueError, match=r'degenerate omega_n\+omega_c'):
            bss_ops(sphten_system, ['1H'], [just_inside])
        assert len(bss_ops(sphten_system, ['1H'], [just_outside])) == 1

    def test_the_degeneracy_tolerance_uses_the_magnitude_of_a_negative_carrier(self):
        """`1e-6*abs(carrier_frq(c))`, not `1e-6*carrier_frq(c)`.

        Every degeneracy case above pairs a POSITIVE `carrier_frq` with the
        negative `basefrqs` of `1H` and `13C`, so none of them can tell the two
        spellings apart. A negative magnetogyric ratio makes the difference
        reachable: measured, `spin('15N')[1]` is -27113644.897116765, so the
        nitrogen's `basefrqs` is +135568224.48558384 and the carrier that
        cancels it is -135568224.48558384, as MATLAB gives them both.
        `abs(omega_n+omega_c)` is then exactly 0.0 while `1e-6*carrier_frq(c)`
        is -135.56822448558384, so a guard written without the `abs()` compares
        `0.0 < -135.57`, never fires, and hands the caller a response operator
        whose diagonal is `inf` -- measured, with the `abs()` removed from the
        source.
        """

        spin_system = _build('sphten-liouv', isotopes=['1H', '15N'])
        omega_n = spin_system['inter']['basefrqs'][1]
        carrier = -omega_n
        assert spin('15N')[1] < 0.0
        assert omega_n > 0.0
        assert carrier == -135568224.48558384
        assert abs(omega_n + carrier) == 0.0
        assert 1e-6 * carrier < 0.0
        message = self._message(spin_system, ['15N'], [carrier])
        assert message == 'degenerate omega_n+omega_c denominator in the system.'

    def test_a_logical_carrier_is_refused(self, sphten_system):
        """`isnumeric(true)` is false in MATLAB, and `np.bool_` is not `np.number`."""

        message = self._message(sphten_system, ['1H'], [True])
        assert message == 'carrier_frq must be a finite real vector with one element per channel.'
