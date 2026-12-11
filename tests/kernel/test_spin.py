"""Tests of spin(): the literature isotope table's lookup, its metadata output and its payload.

Where the answers come from:

- MATLAB. ``tests/reference_data/spin_reference.json`` holds what MATLAB Spinach
  answered for every name of the table and for the special names: the bits of
  gamma, the multiplicity, the refusal's message, and one SHA-256 per table
  variable.
- The conversion the table's sources note states, gamma = (mu/I)*mu_N/hbar with
  the CODATA 2022 nuclear magneton and the exact Planck constant, worked here
  from the table's own moment and spin columns.
- The contract: one return width on every path, the third value on request only,
  a payload read once per process and without pickle.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import pickle
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from _reference import load_reference
from spintropy import spin

REFERENCE = load_reference('spin_reference')
SPIN_MODULE = importlib.import_module('spintropy.kernel.spin')
PAYLOAD = Path(SPIN_MODULE.__file__).parent.parent / 'etc' / 'isotopes.npz'

# MATLAB's regular expression class for a digit also takes a digit outside ASCII, and
# then returns a multiplicity that is not a number; here such a name is unknown
NON_ASCII_DIGIT_NAMES = ['C٣', 'E٣']

# Names with a row of their own, with none, and refused ones, for the checks on the return width
SAMPLE_NAMES = ['1H', '13C', 'E', 'E4', 'G', 'C3', 'V4', 'T5', 'M+', '180Ta_m']


def _bits(value: float) -> str:
    """Hex of a double's bits, most significant byte first, as MATLAB's num2hex prints them."""
    return struct.pack('>d', float(value)).hex()


def _column_sha256(kind: str, column: np.ndarray) -> str:
    """SHA-256 of a table variable in the reference's serialisation, one line per row."""
    if kind == 'double':
        lines = ['nan' if np.isnan(value) else _bits(value) for value in column]
    elif kind == 'logical':
        lines = ['1' if value else '0' for value in column]
    else:
        lines = ['null' if value is None else json.dumps(value, ensure_ascii=True) for value in column]
    return hashlib.sha256('\n'.join(lines).encode('utf-8')).hexdigest()


def _empty_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty the per-process cache for one test; the loaded one comes back afterwards."""
    monkeypatch.setattr(SPIN_MODULE, '_PERSISTENT', {})


def _refuse_to_load(source_file: str) -> dict:
    """Stand-in for the payload reader that fails the test when it is reached."""
    raise AssertionError('the payload was read')


def _whole_table() -> dict:
    """The table, through the selector."""
    _, _, table = spin('table', compute_data=True)
    assert table is not None
    return table


class TestEveryNameAgainstMatlab:
    """The whole table, name by name."""

    def test_the_reference_covers_the_table(self):
        """Every row is either answered or refused as unavailable: nothing is left out."""
        answered = [name for name in REFERENCE['table_names'] if name in REFERENCE['answered']]
        refused = [name for name in REFERENCE['table_names'] if name in REFERENCE['unavailable']]
        assert REFERENCE['height'] == 3051
        assert len(answered) + len(refused) == REFERENCE['height']
        assert (len(answered), len(refused)) == (1248, 1803)

    def test_gamma_is_matlabs_to_the_last_bit_and_the_multiplicity_is_equal(self):
        """Both sides build gamma from the same text by the same three operations."""
        wrong = []
        for name, (gamma_bits, multiplicity, _, _) in REFERENCE['answered'].items():
            if name in NON_ASCII_DIGIT_NAMES:
                continue
            mult, gamma, data = spin(name)
            if _bits(gamma) != gamma_bits or float(mult) != multiplicity or data is not None:
                wrong.append((name, mult, gamma))
        assert wrong == []

    def test_types_are_an_integer_and_a_float(self):
        """A multiplicity dimensions arrays, so it is a Python int on every path."""
        for name in ['1H', '14N', 'E', 'E4', 'C5', 'G', '180Ta_m', 'Omega-']:
            mult, gamma, _ = spin(name)
            assert type(mult) is int
            assert type(gamma) is float

    def test_a_row_without_a_confirmed_spin_or_a_signed_gamma_is_refused(self):
        """1,803 of the 3,051 rows cannot be simulated, and each says so by name."""
        wrong = []
        for name in REFERENCE['unavailable']:
            with pytest.raises(ValueError) as refusal:
                spin(name)
            if str(refusal.value) != name + REFERENCE['unavailable_suffix']:
                wrong.append(name)
        assert wrong == []
        assert len(REFERENCE['unavailable']) == 1803

    @pytest.mark.parametrize('name', REFERENCE['unknown'])
    def test_an_unknown_name_is_refused(self, name: str):
        """Trailing blanks, a trailing newline, other letter case and excluded nuclei among them."""
        with pytest.raises(ValueError) as refusal:
            spin(name)
        assert str(refusal.value) == name + REFERENCE['unknown_suffix']

    @pytest.mark.parametrize('name', sorted(set(REFERENCE['other_refusals']) - {'table'}))
    def test_too_few_levels_are_refused(self, name: str):
        """Two for an electron, three for a cavity, a phonon mode and a transmon."""
        with pytest.raises(ValueError) as refusal:
            spin(name)
        assert str(refusal.value) == REFERENCE['other_refusals'][name]

    @pytest.mark.parametrize('name', NON_ASCII_DIGIT_NAMES)
    def test_a_digit_outside_ascii_makes_the_name_unknown(self, name: str):
        """MATLAB answers these two with a multiplicity that is not a number; the port refuses them."""
        assert REFERENCE['answered'][name][1] is None
        with pytest.raises(ValueError) as refusal:
            spin(name)
        assert str(refusal.value) == name + ' - unknown isotope.'

    def test_a_level_count_too_large_for_a_double_is_kept_exactly(self):
        """MATLAB rounds E99999999999999999999 to 1e20; the integer here is exact and equal to it."""
        mult, gamma, _ = spin('E99999999999999999999')
        assert mult == 99999999999999999999
        assert float(mult) == REFERENCE['answered']['E99999999999999999999'][1]
        assert gamma == spin('E')[1]


class TestGammaFollowsFromTheMomentAndTheSpin:
    """gamma = (mu/I)*mu_N/hbar, from the table's own columns and CODATA 2022."""

    def test_every_usable_nucleus_obeys_the_conversion(self):
        mu_n = 5.0507837393e-27
        hbar = 6.62607015e-34 / (2 * np.pi)
        table = _whole_table()
        checked = 0
        for row_idx, name in enumerate(table['isotope']):
            if table['kind'][row_idx] != 'nuclide' or name not in REFERENCE['answered']:
                continue
            _, gamma, _ = spin(name)
            if table['spin'][row_idx] == 0:
                assert gamma == 0
                assert table['mag_moment'][row_idx] == 0
                continue
            expected = table['mag_moment'][row_idx] / table['spin'][row_idx] * mu_n / hbar
            # The proton carries a directly sourced gamma, which the conversion reproduces to its printed digits
            if name == '1H':
                assert gamma != expected
                assert gamma == pytest.approx(expected, rel=1e-9, abs=0)
            else:
                assert gamma == pytest.approx(expected, rel=4e-16, abs=0)
            checked += 1
        assert checked > 600

    def test_literature_values(self):
        """CODATA 2022: the proton, electron and neutron magnetogyric ratios, in rad/(s*T)."""
        assert spin('1H')[1] == 2.6752218708e8
        assert spin('E')[1] == -1.76085962784e11
        assert spin('N')[1] == -1.83247174e8

    def test_charge_conjugates_have_the_opposite_sign(self):
        assert spin('E+')[1] == -spin('E')[1]
        assert spin('M+')[1] == -spin('M')[1]
        assert spin('M')[1] < 0
        assert spin('antiN')[1] == -spin('N')[1]

    def test_a_high_spin_electron_has_the_electrons_gamma(self):
        for name, levels in [('E2', 2), ('E3', 3), ('E4', 4), ('E03', 3)]:
            assert spin(name)[:2] == (levels, spin('E')[1])

    def test_abstract_modes_have_no_gamma(self):
        assert spin('G')[:2] == (1, 0.0)
        for name, levels in [('C3', 3), ('V4', 4), ('T5', 5), ('T10', 10), ('C05', 5)]:
            assert spin(name)[:2] == (levels, 0.0)


class TestReturnWidth:
    """Three values on every path; the third only when asked for."""

    @pytest.mark.parametrize('name', SAMPLE_NAMES)
    def test_three_values_and_no_data_by_default(self, name: str):
        result = spin(name)
        assert isinstance(result, tuple) and len(result) == 3
        assert result[2] is None

    @pytest.mark.parametrize('name', SAMPLE_NAMES)
    def test_the_numbers_do_not_depend_on_the_request(self, name: str):
        plain = spin(name)
        with_data = spin(name, compute_data=True)
        assert len(with_data) == 3
        assert with_data[:2] == plain[:2]
        assert isinstance(with_data[2], dict)

    def test_the_flag_is_keyword_only(self):
        any_call: Any = spin
        with pytest.raises(TypeError):
            any_call('1H', True)


class TestTheTable:
    """spin('table', compute_data=True) against MATLAB's table, variable by variable."""

    def test_the_selector_needs_the_third_output(self):
        assert set(REFERENCE['table_selector_messages']) == {'the table selector requires the third output.'}
        with pytest.raises(ValueError) as refusal:
            spin('table')
        assert str(refusal.value) == 'the table selector requires the third output.'

    def test_the_numeric_outputs_are_none(self):
        mult, gamma, table = spin('table', compute_data=True)
        assert mult is None and gamma is None
        assert isinstance(table, dict)

    def test_every_variable_equals_matlabs(self):
        table = _whole_table()
        assert table['Properties']['VariableNames'] == REFERENCE['variable_names']
        assert [key for key in table if key != 'Properties'] == REFERENCE['variable_names']
        for name, kind in zip(REFERENCE['variable_names'], REFERENCE['classes']):
            assert table[name].shape == (REFERENCE['height'],), name
            assert _column_sha256(kind, table[name]) == REFERENCE['columns_sha256'][name], name

    def test_variable_types(self):
        table = _whole_table()
        dtypes = {'double': np.dtype(np.float64), 'logical': np.dtype(bool), 'string': np.dtype(object)}
        for name, kind in zip(REFERENCE['variable_names'], REFERENCE['classes']):
            assert table[name].dtype == dtypes[kind], name
            if kind == 'string':
                assert all(value is None or type(value) is str for value in table[name]), name

    def test_missing_strings_are_none(self):
        """MATLAB reads the particles' empty element symbol as a missing string."""
        table = _whole_table()
        for name, count in REFERENCE['missing_strings'].items():
            assert sum(value is None for value in table[name]) == count, name
        assert REFERENCE['missing_strings']['element'] == 19
        without_symbol = [row_idx for row_idx, symbol in enumerate(table['element']) if symbol is None]
        assert all(table['kind'][row_idx] == 'particle' for row_idx in without_symbol)

    def test_properties(self):
        table = _whole_table()
        properties = table['Properties']
        assert list(properties) == [
            'RowNames',
            'VariableNames',
            'VariableUnits',
            'VariableDescriptions',
            'Description',
            'UserData',
        ]
        assert properties['RowNames'] == REFERENCE['table_names'] == list(table['isotope'])
        for key in ['VariableUnits', 'VariableDescriptions', 'Description', 'UserData']:
            assert properties[key] == REFERENCE['properties'][key], key
        assert type(properties['UserData']['schema']) is int

    def test_the_labels_are_unique_and_every_row_names_a_doi(self):
        table = _whole_table()
        assert len(set(table['isotope'])) == len(table['isotope'])
        assert all('10.' in dois for dois in table['source_dois'])

    def test_facts_the_sources_note_states(self):
        """State identity, interval abundance, the one-second cutoff and the particle conventions."""
        table = _whole_table()
        row = {name: row_idx for row_idx, name in enumerate(table['isotope'])}

        # Natural tantalum-180 is the spin-nine isomer, the ground state lives for hours
        assert table['spin'][row['180Ta']] == 1 and table['spin'][row['180Ta_m']] == 9
        assert table['half_life'][row['180Ta']] < 86400 and np.isinf(table['half_life'][row['180Ta_m']])
        assert table['abundance'][row['180Ta_m']] > 0 and np.isnan(table['abundance'][row['180Ta']])

        # Hydrogen's terrestrial composition is a published interval, with no midpoint invented
        assert np.isnan(table['abundance'][row['1H']])
        assert table['abund_low'][row['1H']] == 0.99972 and table['abund_high'][row['1H']] == 0.99999

        # The free muon's half-life is ln(2) times its mean lifetime
        assert table['half_life'][row['M']] == pytest.approx(np.log(2) * 2.1969811e-6, rel=1e-12, abs=0)

        # Omega- has spin three-halves and an unmeasured quadrupole moment; particles have no nuclear g factor
        assert table['spin'][row['Omega-']] == 1.5
        assert spin('Omega-')[0] == 4
        assert abs(spin('Omega-')[1] + 6.44974765394e7) < 1
        assert np.isnan(table['quad_moment'][row['Omega-']]) and np.isnan(table['quad_moment'][row['antiOmega-']])
        particles = np.array([kind == 'particle' for kind in table['kind']])
        assert particles.sum() == 19 and np.all(np.isnan(table['gn'][particles]))

        # An unsigned moment gets no positive default
        assert np.isnan(table['gamma'][row['139Ce']])

        # Nuclear states below one second are out, unless the lifetime is only a lower limit
        subsecond = ~particles & (table['half_life'] < 1)
        assert subsecond.sum() > 0
        assert all(kind == 'lower limit' for kind in table['half_life_kind'][subsecond])
        assert table['half_life'][row['128Pm']] == 1
        assert '6He' not in row and '229Th_m' not in row
        assert {'264Lr', '268Sg', '231Am'} <= set(row)


class TestTheDataOutput:
    """A row, a typed empty table, and copies that leave the cache alone."""

    def test_a_row_is_the_tables_row(self):
        table = _whole_table()
        row_idx = list(table['isotope']).index('13C')
        mult, gamma, data = spin('13C', compute_data=True)
        assert data is not None
        assert (mult, gamma) == spin('13C')[:2]
        for name in REFERENCE['variable_names']:
            assert data[name].shape == (1,)
            assert data[name].dtype == table[name].dtype
            value, expected = data[name][0], table[name][row_idx]
            assert value == expected or (np.isnan(value) and np.isnan(expected)), name
        assert data['Properties']['RowNames'] == ['13C']
        assert data['gamma'][0] == gamma
        assert 2 * data['spin'][0] + 1 == mult

    def test_spin_zero_has_no_moments(self):
        mult, gamma, data = spin('12C', compute_data=True)
        assert data is not None
        assert (mult, gamma) == (1, 0.0)
        assert data['quad_moment'][0] == 0 and data['mag_moment'][0] == 0

    @pytest.mark.parametrize('name', ['G', 'C3', 'V4', 'T5', 'E4', 'E2'])
    def test_ghosts_modes_and_high_spin_electrons_get_a_typed_empty_table(self, name: str):
        """MATLAB returns no row for these, with every variable keeping its class."""
        assert REFERENCE['answered'][name][3] == 0
        table = _whole_table()
        _, _, data = spin(name, compute_data=True)
        assert data is not None
        assert [key for key in data if key != 'Properties'] == REFERENCE['variable_names']
        for column in REFERENCE['variable_names']:
            assert data[column].shape == (0,)
            assert data[column].dtype == table[column].dtype
        assert data['Properties']['RowNames'] == []
        for key in ['VariableNames', 'VariableUnits', 'VariableDescriptions', 'Description', 'UserData']:
            assert data['Properties'][key] == table['Properties'][key]

    def test_the_plain_electron_has_its_row(self):
        """Only E followed by digits is a high-spin electron; E itself is a physical row."""
        assert REFERENCE['answered']['E'][3] == 1
        _, _, data = spin('E', compute_data=True)
        assert data is not None
        assert list(data['isotope']) == ['E']

    def test_a_physical_name_gets_exactly_its_own_row(self):
        with_a_row = [name for name, answer in REFERENCE['answered'].items() if answer[3] == 1]
        assert len(with_a_row) == 1248
        for name in with_a_row[::25]:
            _, _, data = spin(name, compute_data=True)
            assert data is not None
            assert list(data['isotope']) == [name]

    def test_editing_a_returned_row_does_not_reach_the_cache(self):
        gamma = spin('13C')[1]
        _, _, meta = spin('13C', compute_data=True)
        assert meta is not None
        meta['gamma'][0] = 0
        meta['Properties']['UserData']['schema'] = 99
        meta['Properties']['VariableUnits'][12] = 'changed'
        _, again, fresh = spin('13C', compute_data=True)
        assert fresh is not None
        assert again == gamma and fresh['gamma'][0] == gamma
        assert fresh['Properties']['UserData']['schema'] == 1
        assert fresh['Properties']['VariableUnits'][12] == 'rad/(s*T)'

    def test_editing_the_returned_table_does_not_reach_the_cache(self):
        gamma = spin('1H')[1]
        table = _whole_table()
        table['gamma'][:] = 0
        table['spin'][:] = 7
        table['spin_status'][:] = 'unknown'
        table['isotope'][0] = 'renamed'
        assert spin('1H')[:2] == (2, gamma)
        assert _whole_table()['isotope'][0] == '1H'


class TestThePayload:
    """Read once per process, only when a physical name or the metadata needs it, and without pickle."""

    def test_ghosts_and_modes_do_not_load_it(self, monkeypatch: pytest.MonkeyPatch):
        _empty_cache(monkeypatch)
        monkeypatch.setattr(SPIN_MODULE, '_load_payload', _refuse_to_load)
        assert spin('G') == (1, 0.0, None)
        assert spin('C3') == (3, 0.0, None)
        assert spin('V4') == (4, 0.0, None)
        assert spin('T5') == (5, 0.0, None)
        with pytest.raises(ValueError, match='bosonic modes need at least three energy levels'):
            spin('C2')
        assert SPIN_MODULE._PERSISTENT == {}

    @pytest.mark.parametrize('name', ['G', 'C3', 'T5'])
    def test_their_metadata_does_load_it(self, name: str, monkeypatch: pytest.MonkeyPatch):
        _empty_cache(monkeypatch)
        monkeypatch.setattr(SPIN_MODULE, '_load_payload', _refuse_to_load)
        with pytest.raises(AssertionError, match='the payload was read'):
            spin(name, compute_data=True)

    @pytest.mark.parametrize('name', ['1H', 'E', 'E3', 'not_an_isotope', 'table'])
    def test_every_other_name_loads_it(self, name: str, monkeypatch: pytest.MonkeyPatch):
        _empty_cache(monkeypatch)
        monkeypatch.setattr(SPIN_MODULE, '_load_payload', _refuse_to_load)
        with pytest.raises(AssertionError, match='the payload was read'):
            spin(name)

    def test_it_is_read_once_per_process(self, monkeypatch: pytest.MonkeyPatch):
        _empty_cache(monkeypatch)
        calls = []
        real_loader = SPIN_MODULE._load_payload

        def counting(source_file: str) -> dict:
            calls.append(source_file)
            return real_loader(source_file)

        monkeypatch.setattr(SPIN_MODULE, '_load_payload', counting)
        first = spin('1H')
        spin('13C', compute_data=True)
        spin('G', compute_data=True)
        spin('table', compute_data=True)
        with pytest.raises(ValueError):
            spin('not_an_isotope')
        assert spin('1H') == first
        assert len(calls) == 1
        assert Path(calls[0]).resolve() == PAYLOAD.resolve()

    def test_a_fresh_load_gives_the_same_answers(self, monkeypatch: pytest.MonkeyPatch):
        names = ['1H', '2H', '14N', 'E', 'M+', '180Ta_m']
        before = [spin(name) for name in names]
        _empty_cache(monkeypatch)
        assert [spin(name) for name in names] == before

    def test_loading_does_not_use_pickle(self, monkeypatch: pytest.MonkeyPatch):
        """Every member is a plain array, and a fresh load works with unpickling made to fail."""
        with np.load(PAYLOAD, allow_pickle=False) as payload:
            members = {key: payload[key] for key in payload.files}
        assert len(members) > 30
        assert all(array.dtype.kind in 'fbiu' for array in members.values())
        assert not any(array.dtype.hasobject for array in members.values())

        def refuse(*arguments: object, **options: object) -> None:
            raise AssertionError('pickle was used')

        _empty_cache(monkeypatch)
        monkeypatch.setattr(pickle, 'load', refuse)
        monkeypatch.setattr(pickle, 'loads', refuse)
        monkeypatch.setattr(pickle, 'Unpickler', refuse)
        assert spin('1H')[0] == 2
        assert len(_whole_table()['isotope']) == REFERENCE['height']

    def test_another_schema_is_refused(self, monkeypatch: pytest.MonkeyPatch):
        _empty_cache(monkeypatch)
        real_loader = SPIN_MODULE._load_payload

        def other_schema(source_file: str) -> dict:
            isotopes = real_loader(source_file)
            isotopes['Properties']['UserData']['schema'] = 2
            return isotopes

        monkeypatch.setattr(SPIN_MODULE, '_load_payload', other_schema)
        with pytest.raises(ValueError) as refusal:
            spin('1H')
        assert str(refusal.value) == 'unsupported isotope table schema.'
        assert SPIN_MODULE._PERSISTENT == {}


class TestGrumble:
    """The name is a nonempty string."""

    @pytest.mark.parametrize('name', [1, 1.5, None, True, ['1H'], ('1H',), b'1H', np.array(['1H']), ''])
    def test_anything_but_a_nonempty_string_is_refused(self, name: Any):
        assert set(REFERENCE['bad_inputs'].values()) == {
            'isotope specification must be a nonempty character row vector.'
        }
        with pytest.raises(ValueError) as refusal:
            spin(name)
        assert str(refusal.value) == 'isotope specification must be a nonempty character row vector.'

    def test_a_refused_name_is_refused_with_the_data_requested_too(self):
        for name in ['not_an_isotope', '139Ce', 'C2', 'E1']:
            with pytest.raises(ValueError) as plain:
                spin(name)
            with pytest.raises(ValueError) as with_data:
                spin(name, compute_data=True)
            assert str(plain.value) == str(with_data.value)
