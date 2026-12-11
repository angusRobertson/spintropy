"""`bloch_siegert`, checked against MATLAB and against an identity.

Target: src/spintropy/kernel/pulses/bloch_siegert.py

Nothing here is asserted against `bloch_siegert`'s own arithmetic.

**The oracle.** A probe ran MATLAB Spinach's own `bloch_siegert.m` under MATLAB
R2025b, on a two-spin `1H`/`13C` system at
`sys.magnet=14.1` with zero shifts and zero couplings, `sphten-liouv`,
`bas.approximation='none'`, after `optimcon()` with

    control.isotopes = {'1H','13C'};  control.channels = [1 1];
    control.operators = {Lx('1H'), Ly('1H')};  control.bsiegert = true();

It dumped every nonzero of the appended response operator at `%.17g` with
1-based indices, the augmented coefficient vectors, and all eleven grumble
messages. Those dumps are transcribed below; the indices are rebased to 0 where
they index a numpy array and left 1-based in the table itself so a reader can
diff it against the MATLAB dump a row at a time.

**An identity.** `bloch_siegert.m` calls `bss_ops` rather than reading
`control.resp_ops`, so the appended operator must equal the closed form in the
`bss_ops.m` header, built here by hand from `inter.gammas`, `inter.basefrqs` and
the carrier frequency. That check needs neither `bss_ops` nor the golden table
to be right.

Measured, the response operator agrees with MATLAB **bit for bit** — all twelve
nonzeros, same rows, same columns, no extras — so the comparison below is exact
equality rather than a tolerance.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, operator, spin, state
from spintropy.kernel.optimcon.optimcon import optimcon
from spintropy.kernel.pulses.bloch_siegert import bloch_siegert
from spintropy.kernel.pulses.shaped_pulse_xy import shaped_pulse_xy

# The oracle's spin system
ORACLE_MAGNET = 14.1
ORACLE_ISOTOPES = ['1H', '13C']

# The oracle's ingredients, %.17g from its numbers dump
ORACLE_GAMMA_H = 267522187.08000001
ORACLE_GAMMA_C = 67278796.705404758
ORACLE_OMEGA_H = -3772062837.8280001
ORACLE_OMEGA_C = -948631033.54620707
ORACLE_CARRIER = -3772062837.8280001

# The oracle's closed-form response coefficients, %.17g from its numbers dump
ORACLE_COEF_CHANNEL = -6.6276732585916588e-11
ORACLE_COEF_FOREIGN = 4.5014352320606024e-12

# MATLAB's nonzeros of resp_ops{1}, (row, col, value) with 1-BASED indices
# fmt: off
ORACLE_RESP_NNZ = [
    ( 2,  2,  4.5014352320606024e-12),
    ( 4,  4, -4.5014352320606024e-12),
    ( 5,  5, -6.6276732585916588e-11),
    ( 6,  6, -6.1775297353855986e-11),
    ( 7,  7, -6.6276732585916588e-11),
    ( 8,  8, -7.0778167817977190e-11),
    (10, 10,  4.5014352320606024e-12),
    (12, 12, -4.5014352320606024e-12),
    (13, 13,  6.6276732585916588e-11),
    (14, 14,  7.0778167817977190e-11),
    (15, 15,  6.6276732585916588e-11),
    (16, 16,  6.1775297353855986e-11),
]
# fmt: on

# MATLAB's augmented coefficient vectors for c1=[1 2 3], c2=[4 5 6]
ORACLE_AUG_COEFS = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [1.0, 4.0, 9.0], [16.0, 25.0, 36.0]]

# MATLAB's nnz of each augmented operator, from the oracle's transcript
ORACLE_AUG_NNZ = [16, 16, 12, 12]

# Every grumble message MATLAB emitted, from the oracle's error dump
ORACLE_ERRORS = {
    'not_a_struct': 'spin_system must be a structure.',
    'no_control_field': 'control data missing from spin_system, run optimcon() first.',
    'bsiegert_false': 'Bloch-Siegert corrections must be enabled in optimcon().',
    'carrier_frq_missing': 'channel settings missing, run optimcon() first.',
    'channels_out_of_range': 'control.channels must be indices into control.isotopes.',
    'wrong_oper_count': 'ctrl_opers must be a cell array with one element per control channel.',
    'wrong_coef_count': 'ctrl_coefs must be a cell array with one element per control channel.',
    'nonsquare_oper': 'all elements of ctrl_opers must be square matrices.',
    'complex_coefs': 'all elements of ctrl_coefs must be real vectors.',
    'unequal_coef_lengths': 'all elements of ctrl_coefs must have the same length.',
    'empty_ctrl_opers': 'ctrl_opers must be a cell array with one element per control channel.',
}

# The clause that MATLAB's complex_coefs case exercises, shared with the ndim check
REAL_VECTORS_MESSAGE = ORACLE_ERRORS['complex_coefs']


def _dense(operator_matrix) -> np.ndarray:
    """Dense array of a sparse or dense operator."""

    if sps.issparse(operator_matrix):
        return np.asarray(operator_matrix.todense())
    return np.asarray(operator_matrix)


@pytest.fixture(scope='module')
def oracle_system() -> dict:
    """The oracle's spin system, before optimcon()."""

    spin_system = create(
        {'magnet': ORACLE_MAGNET, 'isotopes': list(ORACLE_ISOTOPES), 'disable': ['hygiene']},
        {'zeeman': {'scalar': [0.0, 0.0]}, 'coupling': {'scalar': np.zeros((2, 2)).tolist()}},
    )
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    return assume(spin_system, 'nmr')


@pytest.fixture(scope='module')
def oracle_control(oracle_system: dict) -> dict:
    """The oracle's control structure, the one that reaches bloch_siegert()."""

    return {
        'isotopes': list(ORACLE_ISOTOPES),
        'channels': [1, 1],
        'operators': [operator(oracle_system, 'Lx', '1H'), operator(oracle_system, 'Ly', '1H')],
        'rho_init': [state(oracle_system, 'Lz', '1H')],
        'rho_targ': [state(oracle_system, 'Lx', '1H')],
        'pulse_dt': 0.5 * np.ones(4),
        'drifts': [[hamiltonian(oracle_system)[0]]],
        'pwr_levels': 2 * np.pi * 2e4,
        'method': 'lbfgs',
        'integrator': 'rectangle',
        'bsiegert': True,
    }


@pytest.fixture(scope='module')
def frozen_system(oracle_system: dict, oracle_control: dict) -> dict:
    """The spin system as optimcon() returns it, with bsiegert enabled."""

    return optimcon(oracle_system, copy.deepcopy(oracle_control))


class TestTheControlStructureReachesThisFunction:
    """Reachability: a real optimcon() run produces exactly what this function reads."""

    def test_optimcon_enables_bloch_siegert_and_keeps_the_channel_metadata(self, frozen_system: dict) -> None:
        control = frozen_system['control']
        assert control['bsiegert'] is True
        assert control['isotopes'] == ORACLE_ISOTOPES
        assert list(np.asarray(control['channels']).ravel()) == [1, 1]
        assert control['carrier_frq'].shape == (2,)

    def test_the_channel_map_is_one_based_as_optimcon_stores_it(self, frozen_system: dict) -> None:
        # optimcon.m's % Process control channel map block validates control.channels against 1:numel(isotopes)
        channels = np.asarray(frozen_system['control']['channels'])
        assert channels.min() >= 1
        assert channels.max() <= len(frozen_system['control']['isotopes'])

    def test_optimcon_deletes_resp_ops_so_they_must_be_rebuilt(self, frozen_system: dict) -> None:
        # This is why bloch_siegert.m calls bss_ops instead of reading control.resp_ops
        assert 'resp_ops' in frozen_system['control']['frozen_fields']
        assert 'resp_ops' not in frozen_system['control']

    def test_the_carrier_frequency_matches_matlab(self, frozen_system: dict) -> None:
        carrier = frozen_system['control']['carrier_frq']
        assert float(carrier[0]) == ORACLE_CARRIER
        assert float(carrier[1]) == ORACLE_CARRIER


class TestTheOracleIngredients:
    """The numbers the response operator is built from, against MATLAB."""

    def test_gammas_and_base_frequencies_match_matlab(self, oracle_system: dict) -> None:
        assert float(oracle_system['inter']['gammas'][0]) == ORACLE_GAMMA_H
        assert float(oracle_system['inter']['gammas'][1]) == ORACLE_GAMMA_C
        assert float(oracle_system['inter']['basefrqs'][0]) == ORACLE_OMEGA_H
        assert float(oracle_system['inter']['basefrqs'][1]) == ORACLE_OMEGA_C

    def test_the_port_unpacks_spin_as_multiplicity_gamma(self) -> None:
        # spin() returns (multiplicity, gamma, data), so the magnetogyric ratio is its second element
        assert spin('1H')[1] == ORACLE_GAMMA_H
        assert spin('13C')[1] == ORACLE_GAMMA_C


class TestTheAugmentedArrays:
    """The augmented operator and coefficient lists, against MATLAB."""

    def test_two_channels_become_four(self, frozen_system: dict, oracle_control: dict) -> None:
        opers_in = list(oracle_control['operators'])
        coefs_in = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
        aug_opers, aug_coefs = bloch_siegert(frozen_system, opers_in, coefs_in)
        assert len(aug_opers) == 4
        assert len(aug_coefs) == 4

    def test_the_physical_channels_come_back_untouched(self, frozen_system: dict, oracle_control: dict) -> None:
        opers_in = list(oracle_control['operators'])
        coefs_in = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
        aug_opers, aug_coefs = bloch_siegert(frozen_system, opers_in, coefs_in)
        for n in range(2):
            assert np.array_equal(_dense(aug_opers[n]), _dense(opers_in[n]))
            assert np.array_equal(np.asarray(aug_coefs[n]), coefs_in[n])

    def test_the_appended_operators_have_matlabs_nonzero_counts(
        self, frozen_system: dict, oracle_control: dict
    ) -> None:
        opers_in = list(oracle_control['operators'])
        coefs_in = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
        aug_opers, _ = bloch_siegert(frozen_system, opers_in, coefs_in)
        counts = [int(np.count_nonzero(_dense(op))) for op in aug_opers]
        assert counts == ORACLE_AUG_NNZ

    def test_the_appended_coefficients_are_matlabs(self, frozen_system: dict, oracle_control: dict) -> None:
        opers_in = list(oracle_control['operators'])
        coefs_in = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
        _, aug_coefs = bloch_siegert(frozen_system, opers_in, coefs_in)
        for n in range(4):
            assert list(np.asarray(aug_coefs[n])) == ORACLE_AUG_COEFS[n]

    def test_the_virtual_coefficient_is_the_square_element_for_element(
        self, frozen_system: dict, oracle_control: dict
    ) -> None:
        # MATLAB reported isequal(aug_coefs{3}, c1.^2)==1 and isequal(aug_coefs{4}, c2.^2)==1
        opers_in = list(oracle_control['operators'])
        coefs_in = [np.array([1.5, -2.25, 3.0, 0.0]), np.array([-4.0, 5.5, 6.0, -1.0])]
        _, aug_coefs = bloch_siegert(frozen_system, opers_in, coefs_in)
        n_ctrls = len(coefs_in)
        for n in range(n_ctrls):
            assert np.array_equal(np.asarray(aug_coefs[n_ctrls + n]), coefs_in[n] ** 2)

    def test_the_appended_operator_matches_matlab_bit_for_bit(self, frozen_system: dict, oracle_control: dict) -> None:
        opers_in = list(oracle_control['operators'])
        coefs_in = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
        aug_opers, _ = bloch_siegert(frozen_system, opers_in, coefs_in)
        resp = _dense(aug_opers[2])
        assert np.max(np.abs(resp.imag)) == 0.0
        for row, col, value in ORACLE_RESP_NNZ:
            assert resp[row - 1, col - 1].real == value
        assert int(np.count_nonzero(resp)) == len(ORACLE_RESP_NNZ)

    def test_both_channels_are_the_same_isotope_so_both_response_operators_agree(
        self, frozen_system: dict, oracle_control: dict
    ) -> None:
        # control.channels is [1 1], so chan_isos is ['1H','1H'] and MATLAB
        # reported isequal(resp_ops{1}, resp_ops{2})==1
        opers_in = list(oracle_control['operators'])
        coefs_in = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
        aug_opers, _ = bloch_siegert(frozen_system, opers_in, coefs_in)
        assert np.array_equal(_dense(aug_opers[2]), _dense(aug_opers[3]))


class TestTheClosedFormIdentity:
    """The appended operator against the bss_ops.m header formula, built by hand."""

    def test_the_channel_and_foreign_coefficients_are_matlabs(self, oracle_system: dict) -> None:
        gamma_chan = spin('1H')[1]
        scal_h = (oracle_system['inter']['gammas'][0] / gamma_chan) ** 2
        scal_c = (oracle_system['inter']['gammas'][1] / gamma_chan) ** 2
        omega_h = oracle_system['inter']['basefrqs'][0]
        omega_c = oracle_system['inter']['basefrqs'][1]

        # The channel isotope gets the never-resonant term only
        coef_channel = scal_h / (2 * (omega_h + ORACLE_CARRIER))

        # A foreign isotope gets both terms
        coef_foreign = scal_c * (1 / (2 * (omega_c + ORACLE_CARRIER)) + 1 / (2 * (omega_c - ORACLE_CARRIER)))

        assert float(coef_channel) == ORACLE_COEF_CHANNEL
        assert float(coef_foreign) == ORACLE_COEF_FOREIGN

    def test_the_appended_operator_is_the_hand_built_sum(
        self, oracle_system: dict, frozen_system: dict, oracle_control: dict
    ) -> None:
        gamma_chan = spin('1H')[1]
        scal_h = (oracle_system['inter']['gammas'][0] / gamma_chan) ** 2
        scal_c = (oracle_system['inter']['gammas'][1] / gamma_chan) ** 2
        omega_h = oracle_system['inter']['basefrqs'][0]
        omega_c = oracle_system['inter']['basefrqs'][1]
        coef_channel = scal_h / (2 * (omega_h + ORACLE_CARRIER))
        coef_foreign = scal_c * (1 / (2 * (omega_c + ORACLE_CARRIER)) + 1 / (2 * (omega_c - ORACLE_CARRIER)))

        # The same operator, assembled without bss_ops
        hand_built = coef_channel * operator(oracle_system, ['Lz'], [0]) + coef_foreign * operator(
            oracle_system, ['Lz'], [1]
        )

        opers_in = list(oracle_control['operators'])
        coefs_in = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
        aug_opers, _ = bloch_siegert(frozen_system, opers_in, coefs_in)
        assert np.max(np.abs(_dense(aug_opers[2]) - _dense(hand_built))) == 0.0

    def test_the_foreign_terms_sum_to_the_ramsey_shift(self, oracle_system: dict) -> None:
        # scal/(2(w+wc)) + scal/(2(w-wc)) == scal*w/(w^2-wc^2), which catches a
        # dropped factor of two, a dropped term or a sign flip in a denominator
        scal = (oracle_system['inter']['gammas'][1] / spin('1H')[1]) ** 2
        omega_c = oracle_system['inter']['basefrqs'][1]
        two_term = scal / (2 * (omega_c + ORACLE_CARRIER)) + scal / (2 * (omega_c - ORACLE_CARRIER))
        ramsey = scal * omega_c / (omega_c**2 - ORACLE_CARRIER**2)
        assert two_term == pytest.approx(ramsey, rel=1e-14)


class TestTheCallersListsAreNotMutated:
    """MATLAB passes cell arrays by value; bloch_siegert must not append to the caller's list."""

    def test_a_repeated_replay_does_not_grow_the_callers_arrays(
        self, frozen_system: dict, oracle_control: dict
    ) -> None:
        # coote_goodcop calls this in a 251-iteration loop with the same
        # pulse_bs, bound once before the loop and never rebound
        opers_in = list(oracle_control['operators'])
        coefs_in = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
        for _ in range(3):
            aug_opers, aug_coefs = bloch_siegert(frozen_system, opers_in, coefs_in)
            assert len(aug_opers) == 4
            assert len(aug_coefs) == 4
            assert len(opers_in) == 2
            assert len(coefs_in) == 2


class TestTheGrumble:
    """Every clause, against the messages MATLAB emitted."""

    @staticmethod
    def _broken(frozen_system: dict, **overrides) -> dict:
        """A shallow copy of the frozen system with control fields overridden."""

        broken = dict(frozen_system)
        broken['control'] = dict(frozen_system['control'])
        for name, value in overrides.items():
            broken['control'][name] = value
        return broken

    def test_a_non_structure_is_refused(self, oracle_control: dict) -> None:
        with pytest.raises(ValueError, match=r'^spin_system must be a structure\.$'):
            bloch_siegert(42, list(oracle_control['operators']), [np.zeros(3), np.zeros(3)])

    def test_a_missing_control_structure_is_refused(self, frozen_system: dict, oracle_control: dict) -> None:
        no_control = {key: value for key, value in frozen_system.items() if key != 'control'}
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(no_control, list(oracle_control['operators']), [np.zeros(3), np.zeros(3)])
        assert str(excinfo.value) == ORACLE_ERRORS['no_control_field']

    def test_bsiegert_false_gives_the_same_message_as_bsiegert_missing(
        self, frozen_system: dict, oracle_control: dict
    ) -> None:
        # The .m clause is a four-way or whose last arm is the value itself
        opers = list(oracle_control['operators'])
        coefs = [np.zeros(3), np.zeros(3)]
        disabled = self._broken(frozen_system, bsiegert=False)
        with pytest.raises(ValueError) as first:
            bloch_siegert(disabled, opers, coefs)
        absent = dict(frozen_system)
        absent['control'] = {k: v for k, v in frozen_system['control'].items() if k != 'bsiegert'}
        with pytest.raises(ValueError) as second:
            bloch_siegert(absent, opers, coefs)
        assert str(first.value) == ORACLE_ERRORS['bsiegert_false']
        assert str(second.value) == ORACLE_ERRORS['bsiegert_false']

    def test_an_integer_one_is_not_a_logical(self, frozen_system: dict, oracle_control: dict) -> None:
        # MATLAB islogical(1) is false, and so is Python isinstance(1, bool)
        numeric = self._broken(frozen_system, bsiegert=1)
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(numeric, list(oracle_control['operators']), [np.zeros(3), np.zeros(3)])
        assert str(excinfo.value) == ORACLE_ERRORS['bsiegert_false']

    @pytest.mark.parametrize('field', ['isotopes', 'channels', 'carrier_frq'])
    def test_missing_channel_metadata_is_refused(self, frozen_system: dict, oracle_control: dict, field: str) -> None:
        stripped = dict(frozen_system)
        stripped['control'] = {k: v for k, v in frozen_system['control'].items() if k != field}
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(stripped, list(oracle_control['operators']), [np.zeros(3), np.zeros(3)])
        assert str(excinfo.value) == ORACLE_ERRORS['carrier_frq_missing']

    @pytest.mark.parametrize('channels', [[1, 5], [0, 1], [1.5, 1], ['a', 'b']])
    def test_channels_outside_the_isotope_list_are_refused(
        self, frozen_system: dict, oracle_control: dict, channels: list
    ) -> None:
        # MATLAB's clause is ismember(channels, 1:numel(isotopes)), i.e. 1-based;
        # index 0 is out of range on both sides
        broken = self._broken(frozen_system, channels=np.asarray(channels))
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(broken, list(oracle_control['operators']), [np.zeros(3), np.zeros(3)])
        assert str(excinfo.value) == ORACLE_ERRORS['channels_out_of_range']

    def test_the_wrong_number_of_operators_is_refused(self, frozen_system: dict, oracle_control: dict) -> None:
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(frozen_system, [oracle_control['operators'][0]], [np.zeros(3), np.zeros(3)])
        assert str(excinfo.value) == ORACLE_ERRORS['wrong_oper_count']

    def test_an_empty_operator_list_is_refused(self, frozen_system: dict) -> None:
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(frozen_system, [], [])
        assert str(excinfo.value) == ORACLE_ERRORS['empty_ctrl_opers']

    def test_the_wrong_number_of_coefficient_vectors_is_refused(
        self, frozen_system: dict, oracle_control: dict
    ) -> None:
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(frozen_system, list(oracle_control['operators']), [np.zeros(3)])
        assert str(excinfo.value) == ORACLE_ERRORS['wrong_coef_count']

    def test_a_non_square_operator_is_refused(self, frozen_system: dict, oracle_control: dict) -> None:
        lx_h = oracle_control['operators'][0]
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(frozen_system, [lx_h, lx_h[:, [0]]], [np.zeros(3), np.zeros(3)])
        assert str(excinfo.value) == ORACLE_ERRORS['nonsquare_oper']

    def test_complex_coefficients_are_refused(self, frozen_system: dict, oracle_control: dict) -> None:
        # isreal() is a property of the stored array, so a complex array of zero
        # imaginary parts is refused too, exactly as MATLAB refuses it
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(
                frozen_system, list(oracle_control['operators']), [np.zeros(3), 1j * np.array([4.0, 5.0, 6.0])]
            )
        assert str(excinfo.value) == ORACLE_ERRORS['complex_coefs']

    def test_a_complex_array_of_real_values_is_still_refused(self, frozen_system: dict, oracle_control: dict) -> None:
        real_valued_complex = np.array([1.0, 2.0, 3.0], dtype=complex)
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(frozen_system, list(oracle_control['operators']), [np.zeros(3), real_valued_complex])
        assert str(excinfo.value) == ORACLE_ERRORS['complex_coefs']

    def test_coefficient_vectors_of_different_lengths_are_refused(
        self, frozen_system: dict, oracle_control: dict
    ) -> None:
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(
                frozen_system, list(oracle_control['operators']), [np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0])]
            )
        assert str(excinfo.value) == ORACLE_ERRORS['unequal_coef_lengths']

    def test_a_two_dimensional_coefficient_array_is_refused(self, frozen_system: dict, oracle_control: dict) -> None:
        # A vector is a 1-D array here, so a (1, N) array is refused at the call
        # rather than as a matmul dimension mismatch inside step()
        waveform = 2e4 * np.ones((2, 3))
        with pytest.raises(ValueError) as excinfo:
            bloch_siegert(frozen_system, list(oracle_control['operators']), [waveform[0:1, :], waveform[1:2, :]])
        assert str(excinfo.value) == REAL_VECTORS_MESSAGE


class TestTheAugmentedArraysFeedShapedPulseXy:
    """The output goes straight into shaped_pulse_xy, which needs no change."""

    def test_a_four_channel_call_runs_and_matches_a_hand_built_generator(
        self, oracle_system: dict, frozen_system: dict, oracle_control: dict
    ) -> None:
        from spintropy import step

        drift = hamiltonian(oracle_system)[0]
        n_slices = 4
        waveform = 2e4 * np.ones((2, n_slices))
        opers, coefs = bloch_siegert(frozen_system, list(oracle_control['operators']), [waveform[0], waveform[1]])
        assert len(opers) == 4
        assert len(coefs) == 4

        rho_init = state(oracle_system, 'Lz', '1H')
        slice_durs = 1e-5 * np.ones(n_slices)
        rho, _, _ = shaped_pulse_xy(frozen_system, drift, opers, coefs, slice_durs, rho_init, 'expv-pwc')

        # The same slice generators, assembled outside shaped_pulse_xy
        rho_ref = rho_init
        for n in range(n_slices):
            generator = drift + sum(coefs[k][n] * opers[k] for k in range(len(opers)))
            rho_ref = step(frozen_system, generator, rho_ref, slice_durs[n])
        assert np.max(np.abs(np.asarray(_dense(rho)) - np.asarray(_dense(rho_ref)))) == 0.0

    def test_the_response_channels_actually_move_the_answer(
        self, oracle_system: dict, frozen_system: dict, oracle_control: dict
    ) -> None:
        from spintropy import step  # noqa: F401

        drift = hamiltonian(oracle_system)[0]
        n_slices = 4
        waveform = 2e4 * np.ones((2, n_slices))
        opers, coefs = bloch_siegert(frozen_system, list(oracle_control['operators']), [waveform[0], waveform[1]])
        rho_init = state(oracle_system, 'Lz', '1H')
        slice_durs = 1e-5 * np.ones(n_slices)
        rho_aug, _, _ = shaped_pulse_xy(frozen_system, drift, opers, coefs, slice_durs, rho_init, 'expv-pwc')
        rho_bare, _, _ = shaped_pulse_xy(
            frozen_system,
            drift,
            list(oracle_control['operators']),
            [waveform[0], waveform[1]],
            slice_durs,
            rho_init,
            'expv-pwc',
        )
        assert np.max(np.abs(_dense(rho_aug) - _dense(rho_bare))) > 1e-9

    def test_the_piecewise_linear_misuse_is_unguarded_on_both_sides(
        self, oracle_system: dict, frozen_system: dict, oracle_control: dict
    ) -> None:
        # The .m docstring warns about it and neither side enforces it; this
        # test pins the absence of a guard so a future one is a deliberate act
        drift = hamiltonian(oracle_system)[0]
        n_slices = 4
        waveform = 2e4 * np.ones((2, n_slices))
        opers, coefs = bloch_siegert(frozen_system, list(oracle_control['operators']), [waveform[0], waveform[1]])
        rho_init = state(oracle_system, 'Lz', '1H')
        slice_durs = 1e-5 * np.ones(n_slices)
        rho, _, _ = shaped_pulse_xy(
            frozen_system,
            drift,
            opers,
            [np.append(c, c[-1]) for c in coefs],
            slice_durs,
            rho_init,
            'expv-pwl',
        )
        assert _dense(rho).shape[0] == _dense(rho_init).shape[0]
