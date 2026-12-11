"""
Literature-sourced spin properties for nuclei and magnetic particles.
Syntax:

    multiplicity, gamma, data = spin(name, compute_data=True)

Parameters:

    name  - character string: nuclear label such as '13C',
            isomer label such as '99Tc_m', particle label 'E',
            'E+', 'N', 'M', 'M+', or 'anti1H'; '1H' is a proton

            'G' is a ghost (gamma=0, multiplicity=1); 'E#' is
            a high-spin electron with integer multiplicity #;
            'C#', 'V#', and 'T#' are cavity, phonon, and transmon
            modes with integer level count # and gamma=0

            'table' returns the entire physical-data table in
            the required third output; numeric outputs are None

    compute_data  - True to receive the third output; False,
                    the default, leaves it None

Outputs:

    multiplicity  - number of spin or population levels; 2*I+1
                    for physical entries

    gamma         - signed angular magnetogyric ratio, rad/(s*T)

    data          - table row with spin, abundance, quadrupole
                    moment, half-life (seconds), qualifiers,
                    and field-labelled academic source DOIs;
                    typed empty table for ghosts/abstract modes

Unknown properties are missing, not zero. Numerical lookup requires a
confirmed spin and signed gamma; other rows remain inspectable with
spin('table', compute_data=True). Stable half_life=Inf means no observed
decay, not proof of infinite lifetime. Metadata does not apply decay or
abundance weights. The uncompressed NPZ payload is loaded once per
process; warm numerical calls use a dictionary and numeric vectors,
without filesystem access. Start a new Python session to load an updated
payload. Source conventions and units are in etc/isotopes_sources.md.

Note: the table is a dictionary. Each of its 23 variables is a key that
      holds a one-dimensional NumPy array with one element per row:
      float64 for the numbers, bool for the radioactive flag, and an
      object array of Python strings for text, in which a missing
      string is None. The key 'Properties' holds a dictionary with the
      row names, the variable names, units and descriptions, the table
      description, and the user data. A table row is the same dictionary
      with one element in each array, and a typed empty table has none.

Note: the multiplicity comes first and the magnetogyric ratio second.

Translated from spin.m

MATLAB implementation author(s):

    matthew.krzystyniak@oerc.ox.ac.uk
    a.biternas@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spin.m

"""

from __future__ import annotations

import copy
import os
import re
from typing import Any

import numpy as np

# The physical table and its numerical projections, filled once per process
_PERSISTENT: dict[str, Any] = {}


def spin(name: str, *, compute_data: bool = False) -> tuple[int | None, float | None, dict[str, Any] | None]:
    """
    Returns the multiplicity, the magnetogyric ratio and, on request,
    the physical metadata of an isotope or a particle.

    Parameters
    ----------
    name : str
        Nuclear label such as '13C', isomer label such as '99Tc_m',
        particle label such as 'E', 'E+', 'N', 'M', 'M+' or 'anti1H',
        the ghost 'G', a high-spin electron 'E#', a cavity, phonon or
        transmon mode 'C#', 'V#' or 'T#', or the selector 'table'.

    compute_data : bool
        True to return the physical metadata in the third output.

    Returns
    -------
    multiplicity : int or None
        The number of spin or population levels; None for 'table'.

    gamma : float or None
        Signed angular magnetogyric ratio in rad/(s*T); zero for
        ghosts, cavities, phonons and transmons; None for 'table'.

    data : dict or None
        The table row of a physical entry, a typed empty table for
        ghosts and abstract modes, the entire table for 'table';
        None when compute_data is False.
    """

    # Check consistency
    _grumble(name)

    # Identify abstract modes without accessing the physical database
    # DIV: 7b0f2c4a91d6e35c8af204
    is_ghost = name == 'G'
    is_mode = name[0] in 'CVT' and re.fullmatch('[CVT][0-9]+', name) is not None

    # Initialise the physical table and numerical projections once per process
    # DIV: 71fd7c5428027116d759c8
    if not _PERSISTENT and ((not is_ghost and not is_mode) or compute_data):
        source_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'etc', 'isotopes.npz')
        isotopes = _load_payload(source_file)
        if isotopes['Properties']['UserData']['schema'] != 1:
            raise ValueError('unsupported isotope table schema.')
        mults = 2 * isotopes['spin'] + 1
        confirmed = np.array([status == 'confirmed' for status in isotopes['spin_status']], dtype=bool)
        _PERSISTENT.update(
            {
                'isotopes': isotopes,
                'row_map': {label: row_idx for row_idx, label in enumerate(isotopes['isotope'])},
                'gammas': isotopes['gamma'],
                'mults': mults,
                'usable': np.isfinite(isotopes['gamma']) & np.isfinite(mults) & confirmed,
            }
        )

    # Return the full physical-data table only through the metadata output
    # DIV: 7310f19aad2f53868df869
    if name == 'table':
        if not compute_data:
            raise ValueError('the table selector requires the third output.')
        return None, None, _table_rows(_PERSISTENT['isotopes'], slice(None))

    # Preserve ghost and abstract mode numerical behaviour
    multiplicity: int
    gamma: float
    if is_ghost:
        gamma = 0.0
        multiplicity = 1
    elif is_mode:
        multiplicity = int(name[1:])
        gamma = 0.0
        if multiplicity < 3:
            raise ValueError('bosonic modes need at least three energy levels.')
    else:
        # Resolve high-spin electron multiplicities and physical dictionary keys
        # DIV: 7b0f2c4a91d6e35c8af204
        is_high = name[0] == 'E' and re.fullmatch('E[0-9]+', name) is not None
        if is_high:
            row_idx = _PERSISTENT['row_map']['E']
            multiplicity = int(name[1:])
            if multiplicity < 2:
                raise ValueError('electrons need at least two energy levels.')
        else:
            row_idx = _PERSISTENT['row_map'].get(name, -1)
            # DIV: 564d85dadf96ef31f0523d
            if row_idx == -1:
                raise ValueError(name + ' - unknown isotope.')

        # Refuse numerical simulation when required physical properties are missing
        if not _PERSISTENT['usable'][row_idx]:
            raise ValueError(
                name + " - confirmed spin or signed magnetogyric ratio unavailable; inspect spin('table')."
            )

        # Multiplicity and magnetogyric ratio of a usable physical row
        # DIV: aa6e8895c88bcb5de4c4a6
        if not is_high:
            multiplicity = int(_PERSISTENT['mults'][row_idx])
        gamma = float(_PERSISTENT['gammas'][row_idx])

        # Construct physical metadata only when requested
        data = None
        if compute_data:
            if is_high:
                data = _table_rows(_PERSISTENT['isotopes'], slice(0, 0))
            else:
                data = _table_rows(_PERSISTENT['isotopes'], slice(row_idx, row_idx + 1))
        return multiplicity, gamma, data

    # Return a typed empty metadata table for abstract specifications
    data = None
    if compute_data:
        data = _table_rows(_PERSISTENT['isotopes'], slice(0, 0))

    return multiplicity, gamma, data


def _load_payload(source_file: str) -> dict[str, Any]:
    """Read the release payload into the table dictionary, without pickle."""

    # The archive holds plain arrays alone
    with np.load(source_file, allow_pickle=False) as payload:
        arrays = {key: payload[key] for key in payload.files}

    # Table properties, the row names follow from the isotope labels below
    names = _unpack_strings(arrays, 'Properties__VariableNames')
    types = _unpack_strings(arrays, 'Properties__VariableTypes')
    properties: dict[str, Any] = {
        'RowNames': [],
        'VariableNames': names,
        'VariableUnits': _unpack_strings(arrays, 'Properties__VariableUnits'),
        'VariableDescriptions': _unpack_strings(arrays, 'Properties__VariableDescriptions'),
        'Description': _unpack_strings(arrays, 'Properties__Description')[0],
        'UserData': {
            'schema': int(arrays['Properties__schema']),
            'constants': _unpack_strings(arrays, 'Properties__constants')[0],
            'half_life_note': _unpack_strings(arrays, 'Properties__half_life_note')[0],
        },
    }

    # Numbers and flags are stored as they are, text as UTF-8 bytes
    isotopes: dict[str, Any] = {}
    for name, kind in zip(names, types):
        if kind == 'string':
            strings = _unpack_strings(arrays, name)
            isotopes[name] = np.empty(len(strings), dtype=object)
            isotopes[name][:] = strings
        else:
            isotopes[name] = arrays[name]
    properties['RowNames'] = list(isotopes['isotope'])
    isotopes['Properties'] = properties

    return isotopes


def _unpack_strings(arrays: dict[str, np.ndarray], key: str) -> list[Any]:
    """Strings from their UTF-8 bytes end to end and the byte count of each (-1 when missing)."""
    raw = arrays[key + '__utf8'].tobytes()
    strings: list[Any] = []
    start = 0
    for length in arrays[key + '__lengths'].tolist():
        if length < 0:
            strings.append(None)
        else:
            strings.append(raw[start : start + length].decode('utf-8'))
            start = start + length
    return strings


def _table_rows(isotopes: dict[str, Any], rows: slice) -> dict[str, Any]:
    """Copy of the selected rows of the table, with the properties that go with them."""
    data: dict[str, Any] = {}
    for name in isotopes['Properties']['VariableNames']:
        data[name] = isotopes[name][rows].copy()
    data['Properties'] = {}
    for key, value in isotopes['Properties'].items():
        if key == 'RowNames':
            data['Properties'][key] = list(data['isotope'])
        else:
            data['Properties'][key] = copy.deepcopy(value)
    return data


def _grumble(name: str) -> None:
    """Consistency enforcement."""
    if not isinstance(name, str) or name == '':
        raise ValueError('isotope specification must be a nonempty character row vector.')
