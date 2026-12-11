"""Tests of build_isotopes(): the reader, the derivation, the invariants and the payload it writes.

Where the answers come from:

- MATLAB. ``tests/reference_data/spin_reference.json`` holds one SHA-256 per
  variable of the table MATLAB Spinach built from the same TSV, and, under
  ``reader``, what MATLAB's reader made of each field spelling and file layout
  used below, and what its builder said about each broken invariant.
- The conversion itself, gamma = (mu/I)*mu_N/hbar, worked here by hand.
- The contract: the shipped payload is what the builder writes from the shipped
  TSV, the same table always makes the same file, and no member needs pickle.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import struct
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import spintropy
from _reference import load_reference
from spintropy import build_isotopes, spin

REFERENCE = load_reference('spin_reference')
READER = REFERENCE['reader']
MORE = REFERENCE['reader_more']
BUILD_MODULE = importlib.import_module('spintropy.etc.build_isotopes')
ETC = Path(spintropy.__file__).parent / 'etc'
NAMES = REFERENCE['variable_names']
TYPES = REFERENCE['classes']

# The valid row the measurements were made on, and the header line above it
GOOD = [
    '1H',
    'nuclide',
    'ground',
    'required',
    '1',
    '1',
    'H',
    'Hydrogen',
    '0.5',
    'confirmed',
    '2.79',
    'NaN',
    'NaN',
    'NaN',
    '0.9',
    '0.99',
    'basis',
    '0',
    '0',
    'Inf',
    'stable',
    'x: 10.1/a',
    'note',
]
HEADER = '\t'.join(NAMES)

# The spellings the reader takes in a number column, and in the flag column; every other one measured is refused
ACCEPTED_NUMBERS = [
    '1',
    '1.5',
    '-1.5',
    '+1.5',
    '1e3',
    '1E3',
    '1d3',
    '1D3',
    '1.5e-3',
    '.5',
    '5.',
    ' 1.5',
    '1.5 ',
    'NaN',
    'nan',
    'NAN',
    'Inf',
    'inf',
    'INF',
    '-Inf',
    '+Inf',
    '',
    '"1.5"',
    '1.5e+308',
    '1e400',
    '4.9e-324',
    '1e-400',
    '0.1',
    '267522187.08',
    '2.79284734463',
    '0.30000000000000004',
    '9007199254740993',
    '1.7976931348623157e308',
    '2.2250738585072014e-308',
    '-0',
    '-0.0',
]
ACCEPTED_FLAGS = [
    '0',
    '1',
    'true',
    'false',
    'TRUE',
    'FALSE',
    'True',
    'False',
    'T',
    'F',
    't',
    'f',
    '',
    ' 1',
    '1 ',
    '"1"',
]
REFUSED_STRINGS = ['"a"b', '"', '"tab\tin"', '"unterminated', '"a";"b"', '"a" "b"']


def _bits(value: float) -> str:
    """Hex of a double's bits, most significant byte first, as MATLAB's num2hex prints them."""
    return struct.pack('>d', float(value)).hex()


def _same_number(value: float, matlab_hex: str) -> bool:
    """Equal bits, or not a number on both sides."""
    theirs = struct.unpack('>d', bytes.fromhex(matlab_hex))[0]
    return _bits(value) == matlab_hex or (np.isnan(value) and np.isnan(theirs))


def _column_sha256(kind: str, column: np.ndarray) -> str:
    """SHA-256 of a table variable in the reference's serialisation, one line per row."""
    if kind == 'double':
        lines = ['nan' if np.isnan(value) else _bits(value) for value in column]
    elif kind == 'logical':
        lines = ['1' if value else '0' for value in column]
    else:
        lines = ['null' if value is None else json.dumps(value, ensure_ascii=True) for value in column]
    return hashlib.sha256('\n'.join(lines).encode('utf-8')).hexdigest()


def _write(folder: Path, text: str, name: str = 'table.tsv') -> str:
    """A source file holding exactly this text, UTF-8, with its line ends as given."""
    path = folder / name
    path.write_bytes(text.encode('utf-8'))
    return str(path)


def _one_row(folder: Path, column: int, spelling: str) -> str:
    """A source file of the header and the valid row with one field respelled."""
    row = list(GOOD)
    row[column] = spelling
    return _write(folder, HEADER + '\n' + '\t'.join(row) + '\n')


def _read(source_file: str) -> dict[str, Any]:
    """The reader alone, without the derivation and the invariants."""
    return BUILD_MODULE._read_table(source_file, NAMES, TYPES)


def _shipped_copy(folder: Path) -> str:
    """A scratch copy of the shipped TSV, so that the build writes its payload outside the package."""
    return shutil.copyfile(ETC / 'isotopes.tsv', folder / 'isotopes.tsv').as_posix()


def _members(payload_file: Path | str) -> dict[str, np.ndarray]:
    """Every array of a payload, read with pickle switched off."""
    with np.load(payload_file, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


class TestTheShippedPayload:
    """The table built from the shipped TSV is MATLAB's, and the shipped payload is that table."""

    @pytest.fixture(scope='class')
    def rebuilt(self, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
        folder = tmp_path_factory.mktemp('rebuild')
        table = build_isotopes(_shipped_copy(folder))
        return table, folder

    def test_the_three_files_ship_together(self):
        assert sorted(path.name for path in ETC.glob('isotopes*')) == [
            'isotopes.npz',
            'isotopes.tsv',
            'isotopes_sources.md',
        ]

    def test_matlab_built_the_same_table_from_the_same_source(self, rebuilt):
        """MATLAB's own rebuild equalled its shipped payload, and every variable here equals MATLAB's."""
        table, _ = rebuilt
        assert REFERENCE['rebuilt_isequaln'] is True
        assert [key for key in table if key != 'Properties'] == NAMES
        for name, kind in zip(NAMES, TYPES):
            assert table[name].shape == (REFERENCE['height'],), name
            assert _column_sha256(kind, table[name]) == REFERENCE['columns_sha256'][name], name
        for key in ['VariableUnits', 'VariableDescriptions', 'Description', 'UserData']:
            assert table['Properties'][key] == REFERENCE['properties'][key], key
        assert table['Properties']['RowNames'] == REFERENCE['table_names']
        assert table['Properties']['VariableNames'] == NAMES

    def test_the_payload_is_written_beside_the_source(self, rebuilt):
        _, folder = rebuilt
        assert sorted(path.name for path in folder.iterdir()) == ['isotopes.npz', 'isotopes.tsv']

    def test_the_shipped_payload_is_exactly_what_the_builder_writes(self, rebuilt):
        """Member for member: the same names in the same order, the same types, shapes and values."""
        _, folder = rebuilt
        shipped = _members(ETC / 'isotopes.npz')
        built = _members(folder / 'isotopes.npz')
        assert list(shipped) == list(built)
        for key in built:
            assert shipped[key].dtype == built[key].dtype, key
            assert shipped[key].shape == built[key].shape, key
            assert np.array_equal(shipped[key], built[key], equal_nan=shipped[key].dtype.kind == 'f'), key

    def test_the_table_spin_serves_is_the_rebuilt_table(self, rebuilt):
        table, _ = rebuilt
        _, _, served = spin('table', compute_data=True)
        assert served is not None
        assert list(served) == list(table)
        for name, kind in zip(NAMES, TYPES):
            assert served[name].dtype == table[name].dtype, name
            assert _column_sha256(kind, served[name]) == _column_sha256(kind, table[name]), name
        assert served['Properties'] == table['Properties']

    def test_the_same_table_always_makes_the_same_file(self, rebuilt, tmp_path: Path):
        _, folder = rebuilt
        build_isotopes(_shipped_copy(tmp_path))
        assert (tmp_path / 'isotopes.npz').read_bytes() == (folder / 'isotopes.npz').read_bytes()

    def test_no_member_needs_pickle_and_none_is_compressed(self, rebuilt):
        _, folder = rebuilt
        for payload_file in [ETC / 'isotopes.npz', folder / 'isotopes.npz']:
            members = _members(payload_file)
            assert len(members) == 2 * TYPES.count('string') + TYPES.count('double') + TYPES.count('logical') + 15
            assert not any(array.dtype.hasobject for array in members.values())
            assert {array.dtype.kind for array in members.values()} == {'f', 'b', 'u', 'i'}
            with zipfile.ZipFile(payload_file) as archive:
                assert all(member.compress_type == zipfile.ZIP_STORED for member in archive.infolist())
                assert all(member.date_time == (1980, 1, 1, 0, 0, 0) for member in archive.infolist())

    def test_text_is_stored_as_utf8_with_one_length_per_string(self):
        members = _members(ETC / 'isotopes.npz')
        _, _, table = spin('table', compute_data=True)
        assert table is not None
        for name, kind in zip(NAMES, TYPES):
            if kind != 'string':
                assert np.array_equal(members[name], table[name], equal_nan=kind == 'double')
                continue
            lengths = members[name + '__lengths']
            raw = members[name + '__utf8'].tobytes()
            assert lengths.dtype == np.int64 and members[name + '__utf8'].dtype == np.uint8
            assert int(np.maximum(lengths, 0).sum()) == len(raw)
            assert [length < 0 for length in lengths] == [value is None for value in table[name]]
        assert int(members['Properties__schema']) == 1


class TestTheDerivation:
    """Nuclear g factors and gamma, from the valid row and its variations, against MATLAB's bits."""

    def _measured(self, label: str) -> dict[str, str]:
        """What MATLAB's builder returned for one variation of the valid row."""
        message = READER['viol_msg'][READER['viol_label'].index(label)]
        assert message.startswith('no error: gamma ')
        words = message.split(' ', 10)
        return {'gamma': words[3], 'gn': words[5], 'mag': words[7], 'quad': words[9], 'dois': words[10][len('dois ') :]}

    def _built(self, folder: Path, column: int, spelling: str) -> dict[str, Any]:
        return build_isotopes(_one_row(folder, column, spelling))

    def test_a_nucleus_gets_its_g_factor_and_its_gamma(self, tmp_path: Path):
        """gn = mu/I and gamma = gn*mu_N/hbar, with the source's DOI list extended by the constants' DOI."""
        measured = self._measured('radioactive=1')
        table = self._built(tmp_path, 18, '1')
        mu_n, hbar = 5.0507837393e-27, 6.62607015e-34 / (2 * np.pi)
        assert table['gn'][0] == 2.79 / 0.5
        assert table['gamma'][0] == 2.79 / 0.5 * mu_n / hbar
        assert _bits(table['gamma'][0]) == measured['gamma'] and _bits(table['gn'][0]) == measured['gn']
        assert _bits(table['mag_moment'][0]) == measured['mag'] and _bits(table['quad_moment'][0]) == measured['quad']
        assert table['source_dois'][0] == measured['dois'] == 'x: 10.1/a; gamma,constants: 10.1103/RevModPhys.97.025002'
        assert bool(table['radioactive'][0]) is True

    def test_a_sourced_gamma_is_kept_and_its_dois_are_not_extended(self, tmp_path: Path):
        table = self._built(tmp_path, 12, '267522187.08')
        assert table['gamma'][0] == 267522187.08
        assert table['gn'][0] == 2.79 / 0.5
        assert table['source_dois'][0] == 'x: 10.1/a'

    @pytest.mark.parametrize(
        'label, column, spelling', [('kind=particle', 1, 'particle'), ('kind=Nuclide', 1, 'Nuclide')]
    )
    def test_only_a_row_of_kind_nuclide_is_derived(self, tmp_path: Path, label: str, column: int, spelling: str):
        """The comparison is exact and case-sensitive; a particle has no nuclear g factor."""
        measured = self._measured(label)
        table = self._built(tmp_path, column, spelling)
        assert np.isnan(table['gamma'][0]) and np.isnan(table['gn'][0])
        assert measured['gamma'] == measured['gn'] == 'fff8000000000000'
        assert _bits(table['mag_moment'][0]) == measured['mag'] and _bits(table['quad_moment'][0]) == measured['quad']
        assert table['source_dois'][0] == measured['dois'] == 'x: 10.1/a'

    def test_an_unknown_spin_derives_nothing(self, tmp_path: Path):
        measured = self._measured('spin=NaN')
        table = self._built(tmp_path, 8, 'NaN')
        assert np.isnan(table['gamma'][0]) and np.isnan(table['gn'][0])
        assert _bits(table['mag_moment'][0]) == measured['mag'] and _bits(table['quad_moment'][0]) == measured['quad']
        assert table['source_dois'][0] == measured['dois']

    def test_spin_zero_has_exactly_zero_moments(self, tmp_path: Path):
        row = list(GOOD)
        row[8], row[10], row[17] = '0', '1.25', '0.5'
        table = build_isotopes(_write(tmp_path, HEADER + '\n' + '\t'.join(row) + '\n'))
        assert table['mag_moment'][0] == 0 and table['gamma'][0] == 0 and table['quad_moment'][0] == 0
        assert np.isnan(table['gn'][0])
        assert table['source_dois'][0] == 'x: 10.1/a'

    @pytest.mark.parametrize('spin_text, expected', [('0.5', 0.0), ('1', 0.25), ('1.5', 0.25)])
    def test_the_quadrupole_moment_is_zeroed_below_spin_one_only(self, tmp_path: Path, spin_text: str, expected: float):
        row = list(GOOD)
        row[8], row[17] = spin_text, '0.25'
        table = build_isotopes(_write(tmp_path, HEADER + '\n' + '\t'.join(row) + '\n'))
        assert table['quad_moment'][0] == expected

    def test_a_particles_quadrupole_moment_is_left_alone(self, tmp_path: Path):
        row = list(GOOD)
        row[1], row[17] = 'particle', '0.25'
        table = build_isotopes(_write(tmp_path, HEADER + '\n' + '\t'.join(row) + '\n'))
        assert table['quad_moment'][0] == 0.25

    def test_a_missing_moment_derives_no_gamma(self, tmp_path: Path):
        table = self._built(tmp_path, 10, 'NaN')
        assert np.isnan(table['gamma'][0]) and np.isnan(table['gn'][0])
        assert table['source_dois'][0] == 'x: 10.1/a'


class TestTheInvariants:
    """Each broken invariant is refused with the message MATLAB's builder gives."""

    @pytest.mark.parametrize('label, message', list(zip(READER['viol_label'], READER['viol_msg'])))
    def test_one_changed_field(self, tmp_path: Path, label: str, message: str):
        name, spelling = label.split('=', 1)
        source_file = _one_row(tmp_path, NAMES.index(name), spelling)
        if message.startswith('no error'):
            build_isotopes(source_file)
        else:
            with pytest.raises(ValueError) as refusal:
                build_isotopes(source_file)
            assert str(refusal.value) == message
            assert not (tmp_path / 'table.npz').exists()

    def test_thirteen_measured_cases_are_refused_with_six_messages(self):
        refused = [message for message in READER['viol_msg'] if not message.startswith('no error')]
        assert len(refused) == 13 and len(set(refused)) == 6

    def test_a_row_without_a_doi_is_refused(self, tmp_path: Path):
        """A sourced gamma keeps the constants' DOI off the row, so nothing rescues the attribution."""
        row = list(GOOD)
        row[12], row[21] = '267522187.08', 'no doi here'
        with pytest.raises(ValueError) as refusal:
            build_isotopes(_write(tmp_path, HEADER + '\n' + '\t'.join(row) + '\n'))
        assert str(refusal.value) == 'every physical row needs academic DOI attribution.'

    def test_a_derived_row_is_attributed_by_the_constants_doi(self, tmp_path: Path):
        """MATLAB accepts 'no doi here' on a derived row, because the appended DOI satisfies the check."""
        message = READER['viol_msg'][READER['viol_label'].index('source_dois=no doi here')]
        assert message.endswith('dois no doi here; gamma,constants: 10.1103/RevModPhys.97.025002')
        table = build_isotopes(_one_row(tmp_path, 21, 'no doi here'))
        assert table['source_dois'][0] == 'no doi here; gamma,constants: 10.1103/RevModPhys.97.025002'

    def test_a_missing_doi_list_is_refused(self, tmp_path: Path):
        with pytest.raises(ValueError) as refusal:
            build_isotopes(_one_row(tmp_path, 21, ''))
        assert str(refusal.value) == 'every physical row needs academic DOI attribution.'

    def test_duplicate_labels_are_refused(self, tmp_path: Path):
        line = '\t'.join(GOOD)
        with pytest.raises(ValueError) as refusal:
            build_isotopes(_write(tmp_path, HEADER + '\n' + line + '\n' + line + '\n'))
        assert str(refusal.value) == 'duplicate isotope labels.'

    @pytest.mark.parametrize('label', ['missing label', 'two missing labels', 'missing label and a row'])
    def test_a_missing_label_is_refused(self, tmp_path: Path, label: str):
        """MATLAB refuses each of these when it names the rows, after every invariant has passed."""
        assert MORE['build_msg'][MORE['build_label'].index(label)] == 'refused'
        missing = list(GOOD)
        missing[0] = ''
        second = list(GOOD)
        second[0] = '2H'
        rows = {
            'missing label': [missing],
            'two missing labels': [missing, missing],
            'missing label and a row': [missing, second],
        }[label]
        text = HEADER + '\n' + '\n'.join('\t'.join(row) for row in rows) + '\n'
        with pytest.raises(ValueError) as refusal:
            build_isotopes(_write(tmp_path, text))
        assert str(refusal.value) == 'isotope labels must hold one or more characters.'
        assert not (tmp_path / 'table.npz').exists()

    def test_an_empty_label_is_refused_like_a_missing_one(self, tmp_path: Path):
        with pytest.raises(ValueError) as refusal:
            build_isotopes(_one_row(tmp_path, 0, '""'))
        assert str(refusal.value) == 'isotope labels must hold one or more characters.'

    def test_an_invariant_is_reported_before_a_missing_label(self, tmp_path: Path):
        """The rows are named last, so a broken invariant on the same row speaks first."""
        row = list(GOOD)
        row[0], row[19] = '', '-1'
        with pytest.raises(ValueError) as refusal:
            build_isotopes(_write(tmp_path, HEADER + '\n' + '\t'.join(row) + '\n'))
        assert str(refusal.value) == 'known half-lives must be positive.'

    @pytest.mark.parametrize(
        'label, column, expected',
        [('missing kind', 1, 'fff8000000000000'), ('missing spin status', 9, '41afdbce4961e6dd')],
    )
    def test_other_missing_text_is_accepted(self, tmp_path: Path, label: str, column: int, expected: str):
        """A row of no kind is not a nuclide, so nothing is derived for it; the spin status plays no part here."""
        message = MORE['build_msg'][MORE['build_label'].index(label)]
        assert message.startswith('no error: height 1 gamma ' + expected + ' ')
        table = build_isotopes(_one_row(tmp_path, column, ''))
        assert _same_number(table['gamma'][0], expected)
        assert table[NAMES[column]][0] is None

    @pytest.mark.parametrize('name', ['abundance', 'abund_low', 'abund_high'])
    @pytest.mark.parametrize('spelling', ['-0.01', '1.01'])
    def test_each_abundance_variable_is_checked(self, tmp_path: Path, name: str, spelling: str):
        with pytest.raises(ValueError) as refusal:
            build_isotopes(_one_row(tmp_path, NAMES.index(name), spelling))
        assert str(refusal.value) == 'abundance fractions are outside [0,1].'

    def test_a_particle_is_exempt_from_the_nuclear_number_checks(self, tmp_path: Path):
        row = list(GOOD)
        row[1], row[4], row[5] = 'particle', 'NaN', 'NaN'
        table = build_isotopes(_write(tmp_path, HEADER + '\n' + '\t'.join(row) + '\n'))
        assert np.isnan(table['z'][0]) and np.isnan(table['a'][0])


class TestTheReader:
    """Field spellings: what the reader takes it reads as MATLAB does, and it refuses what MATLAB fills silently."""

    @pytest.mark.parametrize('spelling, matlab', list(zip(READER['num_spell'], READER['num_hex'])))
    def test_a_number_column(self, tmp_path: Path, spelling: str, matlab: str):
        source_file = _one_row(tmp_path, 4, spelling)
        if spelling in ACCEPTED_NUMBERS:
            assert _same_number(_read(source_file)['z'][0], matlab)
        else:
            # MATLAB reads these as not-a-number, or as a complex number, without a word
            assert matlab.startswith('complex') or matlab == 'fff8000000000000'
            with pytest.raises(ValueError) as refusal:
                _read(source_file)
            assert str(refusal.value) == (
                "line 2 of the isotope table: z cannot be read as a number from '" + spelling.strip(' ') + "'."
            )

    def test_every_accepted_number_spelling_was_measured(self):
        assert set(ACCEPTED_NUMBERS) <= set(READER['num_spell'])
        assert len(READER['num_spell']) - len(ACCEPTED_NUMBERS) == 32

    @pytest.mark.parametrize('spelling, matlab', list(zip(READER['log_spell'], READER['log_val'])))
    def test_the_flag_column(self, tmp_path: Path, spelling: str, matlab: str):
        source_file = _one_row(tmp_path, 18, spelling)
        if spelling in ACCEPTED_FLAGS:
            flag = _read(source_file)['radioactive'][0]
            assert flag.dtype == np.dtype(bool)
            assert matlab == 'logical ' + ('1' if flag else '0')
        else:
            # MATLAB reads every one of these as false
            assert matlab == 'logical 0'
            with pytest.raises(ValueError) as refusal:
                _read(source_file)
            assert str(refusal.value) == (
                "line 2 of the isotope table: radioactive cannot be read as a flag from '" + spelling.strip(' ') + "'."
            )

    def test_every_accepted_flag_spelling_was_measured(self):
        assert set(ACCEPTED_FLAGS) <= set(READER['log_spell'])
        assert len(READER['log_spell']) - len(ACCEPTED_FLAGS) == 13

    @pytest.mark.parametrize('position', ['mid', 'last'])
    @pytest.mark.parametrize('index', range(len(READER['str_spell'])))
    def test_a_text_column(self, tmp_path: Path, position: str, index: int):
        """The second column and the last one, whose field ends at the line end."""
        spelling = READER['str_spell'][index]
        column, name = (1, 'kind') if position == 'mid' else (22, 'notes')
        source_file = _one_row(tmp_path, column, spelling)
        if spelling in REFUSED_STRINGS:
            with pytest.raises(ValueError, match='malformed quoted field|more than 23 columns'):
                _read(source_file)
            return
        table = _read(source_file)
        missing = READER['str_' + position + '_missing'][index]
        expected = None if missing else READER['str_' + position][index]
        assert table[name][0] == expected
        assert (table[name][0] is None) == missing
        if position == 'mid':
            assert table['state'][0] == 'ground' == READER['str_mid_next'][index]

    def test_the_refused_text_spellings_are_the_six_matlab_reads_across_fields_or_past_a_quote(self):
        """MATLAB joins text after a closing quote, and an unclosed quote swallows the fields after it."""
        assert set(REFUSED_STRINGS) <= set(READER['str_spell'])
        index = READER['str_spell'].index('"')
        assert (
            READER['str_mid'][index].startswith('\tground\trequired') and READER['str_mid_next'][index] == '<missing>'
        )
        index = READER['str_spell'].index('"a"b')
        assert READER['str_mid'][index] == 'ab'

    def test_an_empty_text_field_is_missing_and_a_quoted_empty_one_is_not(self, tmp_path: Path):
        assert _read(_one_row(tmp_path, 6, ''))['element'][0] is None
        assert _read(_one_row(tmp_path, 6, '""'))['element'][0] == ''

    @pytest.mark.parametrize('spelling, matlab', list(zip(MORE['num_spell'], MORE['num_hex'])))
    def test_more_number_spellings(self, tmp_path: Path, spelling: str, matlab: str):
        """Signed special values, exponent letters, and blanks that are not spaces."""
        source_file = _one_row(tmp_path, 4, spelling)
        refused_here = ['1 d3', 'nan(123)', chr(160) + '1.5', '1.5' + chr(160), chr(9) + '1.5']
        if spelling in refused_here:
            assert matlab in ('refused', 'fff8000000000000')
            with pytest.raises(ValueError, match='cannot be read as a number|more than 23 columns'):
                _read(source_file)
        else:
            assert _same_number(_read(source_file)['z'][0], matlab)

    @pytest.mark.parametrize('spelling, matlab', list(zip(MORE['str_spell'], MORE['str_val'])))
    def test_more_text_spellings(self, tmp_path: Path, spelling: str, matlab: str):
        """Spaces outside a quoted field go, anything inside stays, and only the plain space is a blank."""
        assert matlab.startswith('text:')
        assert _read(_one_row(tmp_path, 1, spelling))['kind'][0] == matlab[len('text:') :]

    def test_the_refusal_names_the_line(self, tmp_path: Path):
        second = list(GOOD)
        second[0], second[8] = '2H', 'one'
        text = HEADER + '\n' + '\t'.join(GOOD) + '\n\n' + '\t'.join(second) + '\n'
        with pytest.raises(ValueError) as refusal:
            _read(_write(tmp_path, text))
        assert str(refusal.value) == "line 4 of the isotope table: spin cannot be read as a number from 'one'."


class TestFileLayouts:
    """Line ends, blank lines, short and long rows, a byte order mark and the header line."""

    def _layouts(self) -> dict[str, str]:
        """The files of the measurement, by label, as text."""
        line_a = '\t'.join(GOOD)
        second = list(GOOD)
        second[0] = '2H'
        line_b = '\t'.join(second)
        return {
            'lf, trailing newline': HEADER + '\n' + line_a + '\n' + line_b + '\n',
            'lf, no trailing newline': HEADER + '\n' + line_a + '\n' + line_b,
            'crlf': HEADER + '\r\n' + line_a + '\r\n' + line_b + '\r\n',
            'cr only': HEADER + '\r' + line_a + '\r' + line_b + '\r',
            'blank line between rows': HEADER + '\n' + line_a + '\n\n' + line_b + '\n',
            'whitespace line between rows': HEADER + '\n' + line_a + '\n   \n' + line_b + '\n',
            'two trailing newlines': HEADER + '\n' + line_a + '\n' + line_b + '\n\n',
            'header only': HEADER + '\n',
            'empty file': '',
            '22 fields in a row': HEADER + '\n' + '\t'.join(GOOD[:22]) + '\n' + line_b + '\n',
            '5 fields in a row': HEADER + '\n' + '\t'.join(GOOD[:5]) + '\n' + line_b + '\n',
            '24 fields in a row': HEADER + '\n' + '\t'.join(GOOD + ['extra']) + '\n' + line_b + '\n',
            'trailing tab on a row': HEADER + '\n' + line_a + '\t\n' + line_b + '\n',
            'byte order mark': chr(65279) + HEADER + '\n' + line_a + '\n' + line_b + '\n',
            'header with other names': HEADER.replace('isotope', 'zzz') + '\n' + line_a + '\n' + line_b + '\n',
            'header with 3 fields': 'a\tb\tc\n' + line_a + '\n' + line_b + '\n',
            'duplicate isotope': HEADER + '\n' + line_a + '\n' + line_a + '\n',
            'first data line blank': HEADER + '\n\n' + line_a + '\n' + line_b + '\n',
            'comment line': HEADER + '\n% comment\n' + line_a + '\n',
            'hash line': HEADER + '\n# comment\n' + line_a + '\n',
        }

    def test_every_measured_layout_is_built_here(self):
        assert list(self._layouts()) == READER['layout_label']

    @pytest.mark.parametrize('index', range(len(READER['layout_label'])))
    def test_a_layout_reads_as_in_matlab(self, tmp_path: Path, index: int):
        label = READER['layout_label'][index]
        source_file = _write(tmp_path, self._layouts()[label])

        # MATLAB refuses a row with more fields than the schema, and so does the reader
        if READER['layout_err'][index] == 'refused':
            assert label in ('24 fields in a row', 'trailing tab on a row')
            with pytest.raises(ValueError) as refusal:
                _read(source_file)
            assert str(refusal.value) == 'line 2 of the isotope table has more than 23 columns.'
            return

        # The same rows, with a short row filled by missing values
        table = _read(source_file)
        assert len(table['isotope']) == READER['layout_height'][index]
        marked = ['<missing>' if value is None else value for value in table['isotope']]
        assert marked == READER['layout_isotopes'][index]
        assert ['<missing>' if value is None else value for value in table['notes']] == READER['layout_notes'][index]
        if READER['layout_height'][index] == 0:
            for name, kind in zip(NAMES, TYPES):
                assert table[name].shape == (0,)
                assert table[name].dtype == {'string': object, 'double': np.float64, 'logical': bool}[kind]
            return
        for name, kind, matlab in zip(NAMES, TYPES, READER['layout_dump'][index]):
            value = table[name][0]
            if kind == 'string':
                assert ('<missing>' if value is None else value) == matlab, name
            elif kind == 'double':
                assert _same_number(value, matlab), name
            else:
                assert ('1' if value else '0') == matlab, name

    def test_lines_of_blank_fields_are_skipped(self, tmp_path: Path):
        """Tabs alone, or tabs between spaces, make no row; a no-break space is text, and makes one."""
        line = '\t'.join(GOOD)
        second = list(GOOD)
        second[0] = '2H'
        layouts = {
            'tabs only line': HEADER + '\n' + line + '\n' + '\t' * 22 + '\n',
            'two tabs line': HEADER + '\n' + line + '\n\t\t\n',
            'space tab line': HEADER + '\n' + line + '\n \t \n',
            'nbsp line': HEADER + '\n' + line + '\n' + chr(160) + '\n',
            'blank header': '\n' + line + '\n',
            'no header at all': line + '\n' + '\t'.join(second) + '\n',
        }
        assert list(layouts) == MORE['layout_label']
        for label, matlab in zip(MORE['layout_label'], MORE['layout_isotopes']):
            table = _read(_write(tmp_path, layouts[label]))
            assert 'height ' + str(len(table['isotope'])) + ': ' + '|'.join(table['isotope']) == matlab, label

    def test_an_empty_source_builds_an_empty_table_and_its_payload(self, tmp_path: Path):
        table = build_isotopes(_write(tmp_path, HEADER + '\n', name='nothing.tsv'))
        assert all(table[name].shape == (0,) for name in NAMES)
        assert table['Properties']['RowNames'] == []
        members = _members(tmp_path / 'nothing.npz')
        assert all(members[name].shape == (0,) for name, kind in zip(NAMES, TYPES) if kind != 'string')

    def test_text_outside_ascii_survives_the_payload(self, tmp_path: Path):
        """UTF-8 in, the same string out of the written payload."""
        row = list(GOOD)
        row[7], row[22] = 'café', 'T½ → μ'
        table = build_isotopes(_write(tmp_path, HEADER + '\n' + '\t'.join(row) + '\n'))
        assert table['element_name'][0] == 'café' and table['notes'][0] == 'T½ → μ'
        spin_module = importlib.import_module('spintropy.kernel.spin')
        loaded = spin_module._load_payload(str(tmp_path / 'table.npz'))
        assert loaded['element_name'][0] == 'café' and loaded['notes'][0] == 'T½ → μ'


class TestThePayloadRoundTrip:
    """What the builder writes, spin()'s reader gives back: missing strings, empty strings and all."""

    def test_a_small_table_comes_back_as_built(self, tmp_path: Path):
        first = list(GOOD)
        second = list(GOOD)
        second[0], second[1], second[6], second[22] = 'E', 'particle', '', '""'
        third = list(GOOD)
        third[0], third[8], third[18] = '2H', '1', 'true'
        text = HEADER + '\n' + '\n'.join('\t'.join(row) for row in [first, second, third]) + '\n'
        table = build_isotopes(_write(tmp_path, text))
        spin_module = importlib.import_module('spintropy.kernel.spin')
        loaded = spin_module._load_payload(str(tmp_path / 'table.npz'))
        assert list(loaded) == list(table)
        for name, kind in zip(NAMES, TYPES):
            assert loaded[name].dtype == table[name].dtype, name
            assert _column_sha256(kind, loaded[name]) == _column_sha256(kind, table[name]), name
        assert loaded['Properties'] == table['Properties']
        assert list(loaded['element']) == ['H', None, 'H']
        assert list(loaded['notes']) == ['note', '', 'note']
        assert list(loaded['radioactive']) == [False, False, True]

    @pytest.mark.parametrize('file_name, matlab', list(zip(MORE['stem_source'], MORE['stem_files'])))
    def test_the_payload_takes_the_sources_name_with_its_last_extension_replaced(
        self, tmp_path: Path, file_name: str, matlab: str
    ):
        """As MATLAB names its own payload, extension apart: a.b.tsv gives a.b, and .tsv gives an empty stem."""
        build_isotopes(_write(tmp_path, HEADER + '\n' + '\t'.join(GOOD) + '\n', name=file_name))
        mine = '|'.join(sorted(path.name for path in tmp_path.iterdir()))
        assert mine == '|'.join(sorted(name.replace('.mat', '.npz') for name in matlab.split('|')))


class TestGrumble:
    """The source is named by a nonempty string."""

    @pytest.mark.parametrize('source_file', [1, '', None, ['a.tsv'], Path('a.tsv'), b'a.tsv'])
    def test_anything_but_a_nonempty_string_is_refused(self, source_file: Any):
        assert set(READER['build_bad'][:5]) == {'source_file must be a nonempty character row vector.'}
        with pytest.raises(ValueError) as refusal:
            build_isotopes(source_file)
        assert str(refusal.value) == 'source_file must be a nonempty character row vector.'

    def test_a_missing_file_is_an_error(self, tmp_path: Path):
        assert READER['build_bad'][5] == 'refused'
        with pytest.raises(FileNotFoundError):
            build_isotopes(str(tmp_path / 'no_such_file.tsv'))
