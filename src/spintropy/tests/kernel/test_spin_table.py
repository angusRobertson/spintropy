"""
Tests sourced isotope metadata and numerical simulation boundaries. Syntax:

    test_spin_table()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks source conventions, state identity, particle signs, and the API.

Translated from test_spin_table.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import inspect
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from spintropy import assume, build_isotopes, hamiltonian, isnucleus, spin
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_spin_table(tmp_path_factory: pytest.TempPathFactory) -> None:
    """metadata must retain source qualifications without guessing physical inputs."""

    # Obtain the physical table through the public API
    _, _, data = spin('table', compute_data=True)
    test_true(
        'unique physical keys',
        len(set(data['isotope'])) == local_height(data),
        'each observed nuclear state or particle has exactly one key',
    )
    test_true(
        'academic row attribution',
        all(dois is not None and '10.' in dois for dois in data['source_dois']),
        'every physical row names an academic DOI source',
    )
    test_true(
        'required recent nuclei',
        all(name in data['Properties']['RowNames'] for name in ['264Lr', '268Sg', '231Am']),
        'published later discoveries with measured lifetimes above one second are retained',
    )

    # Compare the shipped payload with an independently rebuilt temporary source copy
    # DIV: fb6a674acc86b8ccdb180a
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('spin_table')
    temp_dir = tempfile.mkdtemp(dir=scratch_root)
    try:
        source_file = os.path.join(os.path.dirname(inspect.getfile(spin)), '..', 'etc', 'isotopes.tsv')
        shutil.copyfile(source_file, os.path.join(temp_dir, 'isotopes.tsv'))
        rebuilt = build_isotopes(os.path.join(temp_dir, 'isotopes.tsv'))
        test_true(
            'release source equality',
            local_isequaln(data, rebuilt),
            'the shipped MAT must represent every TSV value and source qualification',
        )
    finally:
        shutil.rmtree(temp_dir)

    # Check exact spin-zero restrictions and distinct tantalum nuclear states
    # DIV: a249b4e461e6cc4ff0c1bb
    mult, gamma, zero = spin('12C', compute_data=True)
    test_true(
        'spin zero',
        gamma == 0 and mult == 1 and zero['quad_moment'][0] == 0,
        'spin zero has no magnetic or quadrupole moment',
    )
    ground = local_row(data, '180Ta')
    isomer = local_row(data, '180Ta_m')
    test_true(
        'tantalum state identity',
        ground['spin'][0] == 1
        and isomer['spin'][0] == 9
        and ground['half_life'][0] < 86400
        and np.isinf(isomer['half_life'][0])
        and isomer['abundance'][0] > 0
        and np.isnan(ground['abundance'][0]),
        'natural tantalum-180 abundance belongs to the long-lived isomer',
    )

    # Preserve interval abundance rather than inventing a midpoint
    hydrogen = local_row(data, '1H')
    test_true(
        'hydrogen interval',
        np.isnan(hydrogen['abundance'][0])
        and hydrogen['abund_low'][0] == 0.99972
        and hydrogen['abund_high'][0] == 0.99999,
        'the adopted terrestrial hydrogen composition is a published interval',
    )

    # Check particle charge signs and the mean-lifetime conversion
    _, elec, _ = spin('E')
    _, posi, _ = spin('E+')
    _, muon, negative = spin('M', compute_data=True)
    _, anti_muon, _ = spin('M+')
    test_true(
        'charged counterparts',
        elec < 0 and posi == -elec and muon < 0 and anti_muon == -muon,
        'electron and negative muon signs differ from their CPT counterparts',
    )
    test_close(
        'free muon half-life',
        negative['half_life'][0],
        np.log(2) * 2.1969811e-6,
        1e-20,
        1e-12,
        'the source mean lifetime is not labelled as a half-life',
    )
    test_true(
        'particle classification',
        not isnucleus('E+') and not isnucleus('M+') and not isnucleus('anti1H') and isnucleus('13C'),
        'physical particle rows must not be mistaken for nuclei',
    )

    # Anchor the spin-three-halves hyperon conversion and particle g-factor convention
    _, omega, hyperon = spin('Omega-', compute_data=True)
    test_true(
        'hyperon angular momentum',
        hyperon['spin'][0] == 1.5 and abs(omega + 6.44974765394e7) < 1,
        'PDG Omega spin is three-halves, not one-half',
    )
    test_true(
        'hyperon quadrupole unknown',
        np.isnan(hyperon['quad_moment'][0]) and np.isnan(local_row(data, 'antiOmega-')['quad_moment'][0]),
        'spin-three-halves permits a quadrupole moment; unmeasured values are not zero',
    )
    test_true(
        'particle g-factor convention',
        np.all(np.isnan(data['gn'][data['kind'] == 'particle'])),
        'nuclear g factors are inapplicable to particle rows',
    )

    # Distinguish unrecognised keys from known but unmeasured signed moments
    bad_keys = ['not_an_isotope', '139Ce', '231Am']
    expected = ['unknown isotope', 'unavailable', 'unavailable']
    for n in range(len(bad_keys)):
        caught = False
        try:
            spin(bad_keys[n])
        except Exception as fault:
            caught = expected[n] in str(fault)
        test_true(
            'diagnostic ' + bad_keys[n],
            caught,
            'missing physical input is a qualified row, not an invented value',
        )
    test_true(
        'unsigned moment',
        np.isnan(local_row(data, '139Ce')['gamma'][0]),
        'an experimentally unsigned moment is not given a positive default',
    )

    # Exclude subsecond nuclear states without guessing unresolved lifetimes
    is_nucleus = data['kind'] == 'nuclide'
    subsecond = is_nucleus & (data['half_life'] < 1)
    test_true(
        'isotope lifetime cutoff',
        np.all(data['half_life_kind'][subsecond] == 'lower limit'),
        'a lower bound below one second does not establish a subsecond lifetime',
    )
    test_true(
        'one-second boundary',
        local_row(data, '128Pm')['half_life'][0] == 1,
        'exactly one second is not shorter than one second',
    )
    for name in ['6He', '229Th_m']:
        caught = False
        try:
            spin(name)
        except Exception as fault:
            # DIV: e1ac6aa3b0ed04296f6c18
            caught = str(fault) == name + ' - unknown isotope.'
        test_true(
            'excluded ' + name,
            caught,
            'the adopted lifetime determines inclusion, not alternative environments',
        )

    # Preserve synthetic modes and isolate returned metadata from the cache
    mult, gamma, abstract = spin('G', compute_data=True)
    test_true(
        'ghost metadata',
        gamma == 0 and mult == 1 and local_height(abstract) == 0,
        'ghosts are not physical isotope records',
    )
    for name in ['C3', 'V4', 'T5', 'E4']:
        mult, gamma, abstract = spin(name, compute_data=True)
        test_true(
            'mode ' + name,
            mult == float(name[1:]) and local_height(abstract) == 0 and (gamma == 0 or gamma == elec),
            'synthetic levels preserve the existing numerical contract',
        )
    # DIV: cfa99cdf65b5e2bea4d154
    _, gamma, meta = spin('13C', compute_data=True)
    meta['gamma'][0] = 0
    _, again, meta = spin('13C', compute_data=True)
    test_true(
        'metadata value semantics',
        again == gamma and meta['gamma'][0] == gamma,
        'editing a returned table must not mutate the persistent database',
    )

    # Compare a spin-zero-plus-proton Hilbert system with the proton alone
    sys: dict[str, Any] = {}
    sys['magnet'] = 1
    sys['isotopes'] = ['12C', '1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0, 1]}
    bas: dict[str, Any] = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_zero = test_spin_system(sys, inter, bas)
    sys['isotopes'] = ['1H']
    inter['zeeman']['scalar'] = [1]
    spin_half = test_spin_system(sys, inter, bas)
    test_close(
        'spin-zero integration',
        hamiltonian(assume(spin_zero, 'nmr'))[0],
        hamiltonian(assume(spin_half, 'nmr'))[0],
        1e-12,
        1e-12,
        'a spin-zero factor cannot change the magnetic Hamiltonian',
    )


def local_height(table: dict[str, Any]) -> int:
    """MATLAB's height(table): the number of rows, one per element of each variable.

    Parameters
    ----------
    table : dict
        A table in the layout spin() returns: one array per variable, and
        'Properties'.

    Returns
    -------
    height : int
        The number of rows.
    """

    # Every variable has one element per row, so the first one counts them
    return len(table[table['Properties']['VariableNames'][0]])


def local_row(table: dict[str, Any], name: str) -> dict[str, Any]:
    """MATLAB's table(name,:): the one-row table that a row name selects.

    Parameters
    ----------
    table : dict
        A table in the layout spin() returns.

    name : str
        A row name, which is an isotope label.

    Returns
    -------
    row : dict
        One array of one element per variable, the layout of a row that
        spin() returns.
    """

    # Row names are the isotope labels, in row order
    row_idx = table['Properties']['RowNames'].index(name)

    # Each variable keeps its one element, as an array of one
    return {variable: table[variable][row_idx : row_idx + 1] for variable in table['Properties']['VariableNames']}


def local_isequaln(first: Any, second: Any) -> bool:
    """MATLAB's isequaln for the tables spin() and build_isotopes() return.

    Parameters
    ----------
    first, second : object
        Dicts, lists, strings, None (a missing string), numbers and arrays,
        nested as a table and its properties nest them.

    Returns
    -------
    equal : bool
        True when the two have the same keys, sizes and values, with NaN
        equal to NaN and a missing string equal only to a missing string.
    """

    # Dicts compare key sets, then every value
    if isinstance(first, dict):
        return (
            isinstance(second, dict)
            and first.keys() == second.keys()
            and all(local_isequaln(first[key], second[key]) for key in first)
        )

    # Lists compare lengths, then every element
    if isinstance(first, (list, tuple)):
        return (
            isinstance(second, (list, tuple))
            and len(first) == len(second)
            and all(local_isequaln(one, other) for one, other in zip(first, second))
        )

    # A missing string equals only another missing string
    if first is None or second is None:
        return first is second

    # Strings compare as text
    if isinstance(first, str) or isinstance(second, str):
        return isinstance(first, str) and isinstance(second, str) and first == second

    # Arrays of text compare element for element
    first_array = np.asarray(first)
    second_array = np.asarray(second)
    if first_array.dtype.kind == 'O' or second_array.dtype.kind == 'O':
        return first_array.shape == second_array.shape and all(
            local_isequaln(one, other) for one, other in zip(first_array.ravel(), second_array.ravel())
        )

    # Numbers and flags compare size and values, NaN equal to NaN
    return first_array.shape == second_array.shape and bool(
        np.array_equal(first_array, second_array, equal_nan=first_array.dtype.kind in 'fc')
    )
