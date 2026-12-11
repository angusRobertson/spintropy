"""
Build the typed runtime isotope table from the audited literature TSV.
Syntax:

    isotopes = build_isotopes(source_file)

Parameters:

    source_file  - character string, path to the isotope TSV;
                   the NPZ payload is saved alongside that file

Outputs:

    isotopes     - physical-data table with explicit units, row names,
                   source qualifiers, and derived nuclear g factors

This is an offline data-preparation operation, never a lookup fallback.
Source DOI attribution, completeness, and adoption choices must already
have been audited. Nuclear moments are in nuclear magnetons; quadrupole
moments are in barns. CODATA2022 mu_N and exact hbar define the conversion
to angular magnetogyric ratio. Particle gamma values are supplied by their
independently cited source, not calculated as nuclear g factors.

Note: the table is a dictionary. Each of its 23 variables is a key that
      holds a one-dimensional NumPy array with one element per row:
      float64 for the numbers, bool for the radioactive flag, and an
      object array of Python strings for text, in which a missing
      string is None. The key 'Properties' holds a dictionary with the
      row names, the variable names, units and descriptions, the table
      description, and the user data (schema, constants and half-life
      note).

Note: the payload holds the same table as NumPy arrays alone, text as
      UTF-8 bytes with one length per string (minus one for a missing
      string), so that it loads without pickle.

Translated from build_isotopes.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os
import re
import zipfile
from typing import Any

import numpy as np


def build_isotopes(source_file: str) -> dict[str, Any]:
    """Build the typed runtime isotope table from the audited literature TSV.

    Parameters
    ----------
    source_file : str
        Path to the isotope TSV. The NPZ payload is saved alongside it,
        under the same name with the extension replaced by '.npz'.

    Returns
    -------
    isotopes : dict
        The physical-data table: 23 variables, each a one-dimensional
        array with one element per row, and 'Properties', a dictionary
        with the row names, units, descriptions and user data.
    """

    # Check consistency
    _grumble(source_file)

    # Import the reviewed schema without text type inference
    # fmt: off
    names = ['isotope', 'kind', 'state', 'coverage_status', 'z', 'a', 'element',
             'element_name', 'spin', 'spin_status', 'mag_moment', 'gn', 'gamma',
             'abundance', 'abund_low', 'abund_high', 'abund_basis', 'quad_moment',
             'radioactive', 'half_life', 'half_life_kind', 'source_dois', 'notes']
    types = ['string', 'string', 'string', 'string', 'double', 'double', 'string',
             'string', 'double', 'string', 'double', 'double', 'double', 'double',
             'double', 'double', 'string', 'double', 'logical', 'double', 'string',
             'string', 'string']
    # fmt: on
    isotopes = _read_table(source_file, names, types)

    # Derive nuclear g factors and gamma with one explicit constants convention
    mu_n = 5.0507837393e-27
    hbar = 6.62607015e-34 / (2 * np.pi)
    is_nucleus = np.array([kind == 'nuclide' for kind in isotopes['kind']], dtype=bool)
    nonzero = is_nucleus & (isotopes['spin'] > 0)
    isotopes['gn'][nonzero] = isotopes['mag_moment'][nonzero] / isotopes['spin'][nonzero]
    derived = nonzero & ~np.isnan(isotopes['mag_moment']) & np.isnan(isotopes['gamma'])
    isotopes['gamma'][derived] = isotopes['gn'][derived] * mu_n / hbar
    zero_spin = is_nucleus & (isotopes['spin'] == 0)
    isotopes['mag_moment'][zero_spin] = 0
    isotopes['gamma'][zero_spin] = 0
    isotopes['quad_moment'][is_nucleus & (isotopes['spin'] < 1)] = 0
    for row_idx in np.flatnonzero(derived):
        if isotopes['source_dois'][row_idx] is not None:
            isotopes['source_dois'][row_idx] = (
                isotopes['source_dois'][row_idx] + '; gamma,constants: 10.1103/RevModPhys.97.025002'
            )

    # Enforce physically meaningful source-independent invariants
    labels = [label for label in isotopes['isotope'] if label is not None]
    if len(set(labels)) != len(labels):
        raise ValueError('duplicate isotope labels.')
    z_nuc = isotopes['z'][is_nucleus]
    a_nuc = isotopes['a'][is_nucleus]
    if not np.all((z_nuc >= 1) & (z_nuc == np.fix(z_nuc))):
        raise ValueError('nuclear atomic numbers must be positive integers.')
    if not np.all((a_nuc >= z_nuc) & (a_nuc == np.fix(a_nuc))):
        raise ValueError('nuclear mass numbers must be integers no smaller than atomic numbers.')
    known = ~np.isnan(isotopes['spin'])
    known_spins = isotopes['spin'][known]
    if not np.all((known_spins >= 0) & (2 * known_spins == np.fix(2 * known_spins))):
        raise ValueError('known spins must be nonnegative integer or half-integer.')
    for name in ['abundance', 'abund_low', 'abund_high']:
        values = isotopes[name]
        known = ~np.isnan(values)
        if not np.all((values[known] >= 0) & (values[known] <= 1)):
            raise ValueError('abundance fractions are outside [0,1].')
    known = ~np.isnan(isotopes['abund_low']) & ~np.isnan(isotopes['abund_high'])
    if not np.all(isotopes['abund_low'][known] <= isotopes['abund_high'][known]):
        raise ValueError('abundance bounds are reversed.')
    if not np.all(np.isnan(isotopes['half_life']) | (isotopes['half_life'] > 0)):
        raise ValueError('known half-lives must be positive.')
    if not all(dois is not None and '10.' in dois for dois in isotopes['source_dois']):
        raise ValueError('every physical row needs academic DOI attribution.')

    # Attach physical units and stable schema metadata before saving
    # DIV: e77b98e6d5c56613f9b5f1
    if any(label is None or label == '' for label in isotopes['isotope']):
        raise ValueError('isotope labels must hold one or more characters.')
    # DIV: c8a2f41b77488058793520
    units = [''] * len(names)
    units[10] = 'nuclear magneton'
    units[12] = 'rad/(s*T)'
    units[13] = 'fraction'
    units[14] = 'fraction'
    units[15] = 'fraction'
    units[17] = 'barn'
    units[19] = 's'
    # fmt: off
    descriptions = [
        'Canonical exact lookup label', 'Nuclide or particle', 'Nuclear state or free particle',
        'Inclusion qualification', 'Atomic number', 'Mass number', 'Element symbol', 'Element name',
        'Angular momentum quantum number', 'Spin assignment qualification',
        'Signed magnetic dipole moment', 'Nuclear moment divided by nonzero spin',
        'Signed angular magnetogyric ratio', 'Representative terrestrial abundance',
        'Published terrestrial abundance lower bound', 'Published terrestrial abundance upper bound',
        'Abundance convention and evaluation', 'Signed spectroscopic quadrupole moment',
        'Finite decay or unclassified lifetime', 'Adopted half-life in seconds',
        'Lifetime value, bound, estimate, stability, or unknown',
        'Field-labelled academic source DOIs', 'Source uncertainties, conditions, and adoption qualifications']
    # fmt: on
    isotopes['Properties'] = {
        'RowNames': list(isotopes['isotope']),
        'VariableNames': list(names),
        'VariableUnits': units,
        'VariableDescriptions': descriptions,
        'Description': 'Literature-sourced nuclear and particle spin properties',
        'UserData': {
            'schema': 1,
            'constants': 'CODATA2022',
            'half_life_note': 'Inf denotes classified stable; qualifiers and source conditions remain explicit',
        },
    }

    # Save an uncompressed release payload without a runtime regeneration path
    # DIV: 13c0de19c29b28be2a9078
    folder, file_name = os.path.split(source_file)
    stem = file_name[: file_name.rfind('.')] if '.' in file_name else file_name
    _save_payload(os.path.join(folder, stem + '.npz'), isotopes, types)

    return isotopes


def _read_table(source_file: str, names: list[str], types: list[str]) -> dict[str, Any]:
    """Read the tab-delimited source into typed columns, one array per variable."""

    # Read the text, taking any of the three line end conventions
    # DIV: 3b2daf85b949e32805de34
    with open(source_file, encoding='utf-8', newline=None) as source:
        lines = source.read().split('\n')

    # Skip the header line and the lines whose fields are all blank
    rows = []
    row_lines = []
    for line_number, line in enumerate(lines[1:], start=2):
        fields = line.split('\t')
        if all(field.strip(' ') == '' for field in fields):
            continue

        # Refuse a row with more fields than the schema, fill one with fewer
        # DIV: 399d660be19a1109689577
        if len(fields) > len(names):
            raise ValueError(
                'line ' + str(line_number) + ' of the isotope table has more than ' + str(len(names)) + ' columns.'
            )
        fields = fields + [''] * (len(names) - len(fields))
        rows.append([_read_field(field, line_number) for field in fields])
        row_lines.append(line_number)

    # Convert each column into the type its variable declares
    isotopes: dict[str, Any] = {}
    for col_idx, (name, kind) in enumerate(zip(names, types)):
        column = [row[col_idx] for row in rows]
        if kind == 'string':
            isotopes[name] = _object_column(column)
        elif kind == 'double':
            numbers = [_read_double(text, name, line_number) for text, line_number in zip(column, row_lines)]
            isotopes[name] = np.array(numbers, dtype=np.float64)
        else:
            flags = [_read_logical(text, name, line_number) for text, line_number in zip(column, row_lines)]
            isotopes[name] = np.array(flags, dtype=bool)

    return isotopes


def _read_field(field: str, line_number: int) -> str | None:
    """Text of one field: spaces trimmed, quotes removed, None when nothing is there."""

    # Trim the spaces around the field, an empty field is a missing value
    field = field.strip(' ')
    if field == '':
        return None

    # A field that opens with a quote is quoted as a whole, with doubled quotes inside
    # DIV: 2d6cd01d7282190ac9f0bb
    if field.startswith('"'):
        if re.fullmatch('"(?:[^"]|"")*"', field) is None:
            raise ValueError('line ' + str(line_number) + ' of the isotope table has a malformed quoted field.')
        return field[1:-1].replace('""', '"')

    return field


def _read_double(text: str | None, name: str, line_number: int) -> float:
    """Number in a double column; a missing value is NaN."""

    # A missing value is unknown
    if text is None:
        return float('nan')

    # Plain decimal numbers, with an optional exponent, and the two special values
    # DIV: e82bee53e324f9cee61612
    if re.fullmatch(r'[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eEdD][+-]?[0-9]+)?', text) is not None:
        return float(text.replace('d', 'e').replace('D', 'e'))
    if re.fullmatch('[+-]?nan', text.lower()) is not None:
        return float('nan')
    if re.fullmatch('[+-]?inf', text.lower()) is not None:
        return float(text)

    raise ValueError(
        'line '
        + str(line_number)
        + ' of the isotope table: '
        + name
        + " cannot be read as a number from '"
        + text
        + "'."
    )


def _read_logical(text: str | None, name: str, line_number: int) -> bool:
    """Flag in a logical column; a missing value is False."""

    # A missing value is false
    if text is None:
        return False

    # The spellings of true and false
    # DIV: da0d8184ce713e49206575
    if text.lower() in ('1', 'true', 't'):
        return True
    if text.lower() in ('0', 'false', 'f'):
        return False

    raise ValueError(
        'line ' + str(line_number) + ' of the isotope table: ' + name + " cannot be read as a flag from '" + text + "'."
    )


def _object_column(strings: list[str | None]) -> np.ndarray:
    """One-dimensional object array holding the given strings."""
    column = np.empty(len(strings), dtype=object)
    column[:] = strings
    return column


def _save_payload(payload_file: str, isotopes: dict[str, Any], types: list[str]) -> None:
    """Write the table as an uncompressed archive of plain NumPy arrays."""

    # Numbers and flags go as they are, text as UTF-8 bytes with one length per string
    names = isotopes['Properties']['VariableNames']
    arrays: dict[str, np.ndarray] = {}
    for name, kind in zip(names, types):
        if kind == 'string':
            arrays[name + '__utf8'], arrays[name + '__lengths'] = _pack_strings(list(isotopes[name]))
        else:
            arrays[name] = isotopes[name]

    # Table properties, the row names are the isotope column
    properties = isotopes['Properties']
    user_data = properties['UserData']
    text_properties = {
        'VariableNames': names,
        'VariableTypes': types,
        'VariableUnits': properties['VariableUnits'],
        'VariableDescriptions': properties['VariableDescriptions'],
        'Description': [properties['Description']],
        'constants': [user_data['constants']],
        'half_life_note': [user_data['half_life_note']],
    }
    for key, strings in text_properties.items():
        arrays['Properties__' + key + '__utf8'], arrays['Properties__' + key + '__lengths'] = _pack_strings(strings)
    arrays['Properties__schema'] = np.array(user_data['schema'], dtype=np.int64)

    # Members are stored uncompressed and carry a fixed date, so that the same table always makes the same file
    with zipfile.ZipFile(payload_file, mode='w') as archive:
        for key, array in arrays.items():
            member = zipfile.ZipInfo(key + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_STORED
            with archive.open(member, mode='w') as stream:
                np.lib.format.write_array(stream, array, allow_pickle=False)


def _pack_strings(strings: list[str | None]) -> tuple[np.ndarray, np.ndarray]:
    """UTF-8 bytes of the strings end to end, and the byte count of each (-1 when missing)."""
    encoded = [b'' if text is None else text.encode('utf-8') for text in strings]
    lengths = np.array([-1 if text is None else len(raw) for text, raw in zip(strings, encoded)], dtype=np.int64)
    return np.frombuffer(b''.join(encoded), dtype=np.uint8), lengths


def _grumble(source_file: str) -> None:
    """Consistency enforcement."""
    if not isinstance(source_file, str) or source_file == '':
        raise ValueError('source_file must be a nonempty character row vector.')
