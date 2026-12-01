"""
Tests isotope-resolved Gaussian and ORCA hyperfine imports. Syntax:

    test_hfc_isotopes()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

Complete tensors are compared, including anisotropic and off-diagonal
components. The source isotopes come from the shipped electronic
structure logs, not from assumed naturally abundant isotopes.

Translated from test_hfc_isotopes.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy
import traceback

import numpy as np
import pytest

from spintropy import g2spinach, gauss2mhz, gparse, isoswap, oparse, spin
from spintropy.demodata import demodata_path
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_hfc_isotopes(capsys: pytest.CaptureFixture[str]) -> None:
    """hyperfine tensors follow the requested nuclear gyromagnetic ratio."""

    # Read the Gaussian source used by the shipped ENDOR example
    # DIV: 22ff25f0229ab541452082
    props = gparse(demodata_path('gaussian', 'standard_systems', 'nitroxide.log'))
    atom = props['symbols'].index('N')
    options = {'no_xyz': 1}
    test_true(
        'Gaussian source isotope',
        props['isotopes'][atom] == 14,
        'the printed hyperfine belongs to 14N, not the target 15N',
    )
    sys14, inter14 = g2spinach(props, [['E', 'E'], ['N', '14N']], [0, 0], options)
    _, inter15 = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], options)
    source_hfc = 1e6 * gauss2mhz(props['hfc']['full']['matrix'][atom] / 2)
    test_close(
        'same isotope',
        inter14['coupling']['matrix'][0][1],
        source_hfc,
        0,
        0,
        'same-isotope import is unchanged',
    )
    _, swapped = isoswap(sys14, inter14, 0, '15N')
    test_close(
        'negative gamma ratio',
        inter15['coupling']['matrix'][0][1],
        swapped['coupling']['matrix'][0][1],
        1e-8,
        1e-14,
        'direct 15N import agrees with isotope replacement',
    )
    test_close(
        'reverse stored pair',
        inter15['coupling']['matrix'][1][0],
        swapped['coupling']['matrix'][1][0],
        1e-8,
        1e-14,
        'both halves of the tensor carry the isotope scaling',
    )

    # Scale Gaussian proton tensors without assuming negative gamma ratios
    _, protons = g2spinach(props, [['E', 'E'], ['H', '1H']], [0, 0], options)
    _, deuterons = g2spinach(props, [['E', 'E'], ['H', '2H']], [0, 0], options)
    test_close(
        'Gaussian deuteration',
        np.block(deuterons['coupling']['matrix']),
        np.block(protons['coupling']['matrix']) * (spin('2H')[1] / spin('1H')[1]),
        1e-8,
        1e-14,
        'every proton tensor scales with the positive deuterium gamma ratio',
    )

    # Check that a larger target coupling survives the threshold and purge
    options['min_hfc'] = np.linalg.norm(source_hfc, 'fro') * (1 + abs(spin('15N')[1] / spin('14N')[1])) / 2
    options['purge'] = 'on'
    retained, _ = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], options)
    removed, _ = g2spinach(props, [['E', 'E'], ['N', '14N']], [0, 0], options)
    test_true(
        'threshold after growth',
        retained['isotopes'] == ['15N', 'E'] and removed['isotopes'] == ['E'],
        '15N grows above the threshold while source 14N stays below it',
    )

    # Check the strict less-than threshold boundary
    options['min_hfc'] = np.linalg.norm(source_hfc, 'fro')
    retained, _ = g2spinach(props, [['E', 'E'], ['N', '14N']], [0, 0], options)
    test_true(
        'threshold equality',
        len(retained['isotopes']) == 2,
        'a tensor exactly at the existing threshold is retained',
    )
    del options['min_hfc'], options['purge']

    # Preserve NMR conversion independently of hyperfine isotope provenance
    sys_nmr, inter_nmr = g2spinach(props, [['N', '15N']], 0, options)
    unknown = copy.deepcopy(props)
    del unknown['isotopes']
    sys_ref, inter_ref = g2spinach(unknown, [['N', '15N']], 0, options)
    test_true(
        'NMR independent of provenance',
        _isequaln(sys_nmr, sys_ref) and _isequaln(inter_nmr, inter_ref),
        'NMR does not use the EPR source-isotope metadata',
    )

    # Refuse to guess the source isotope when its metadata is absent
    caught = False
    try:
        g2spinach(unknown, [['E', 'E'], ['N', '15N']], [0, 0], options)
    except Exception as exception:
        caught = 'not implemented' in str(exception) and 'source isotope' in str(exception)
    test_true(
        'missing provenance',
        caught,
        'a nonempty hyperfine tensor needs an explicit source isotope',
    )

    # Unprinted Gaussian isotope entries must not become natural-abundance guesses
    unknown = copy.deepcopy(props)
    unknown['isotopes'][atom] = 0
    caught = False
    try:
        g2spinach(unknown, [['E', 'E'], ['N', '15N']], [0, 0], options)
    except Exception as exception:
        caught = 'not implemented' in str(exception) and 'source isotope' in str(exception)
    test_true(
        'unprinted Gaussian isotope',
        caught,
        'zero in the parser metadata does not identify a source isotope',
    )

    # Reject missing and malformed provenance before warnings or parameter access
    invalids = [copy.deepcopy(props) for _ in range(8)]
    del invalids[0]['isotopes']
    invalids[1]['isotopes'][atom] = 0
    # DIV: e343834d00649a0f88b8b2
    invalids[2]['isotopes'] = invalids[2]['isotopes'].astype(float)
    invalids[2]['isotopes'][atom] = np.nan
    invalids[3]['isotopes'] = props['isotopes'][:atom].copy()
    invalids[4]['isotopes'] = [None] * len(props['symbols'])
    invalids[4]['isotopes'][atom] = '14C'
    invalids[5]['isotopes'] = [None] * len(props['symbols'])
    # DIV: 81d7be024faef84d419f26
    invalids[5]['isotopes'][atom] = np.array([list('14N'), list('15N')])
    invalids[6]['isotopes'] = [None] * len(props['symbols'])
    invalids[6]['isotopes'][atom] = 14
    invalids[7]['isotopes'] = '14N'
    for n, invalid in enumerate(invalids, start=1):
        for mode in range(1, 4):
            # Exercise normal input and missing coordinate or interaction fields
            unknown = copy.deepcopy(invalid)
            if mode == 2:
                del unknown['std_geom']
            if mode == 3:
                del unknown['g_tensor']
            caught = False
            # DIV: df6be40c12ac1bb180414a
            capsys.readouterr()
            try:
                g2spinach(unknown, [['E', 'E'], ['N', '15N']], [0, 0], None)
            except Exception as exception:
                # DIV: ac1eb6334c632ddd768713
                caught = (
                    'explicit HFC source isotope' in str(exception)
                    and traceback.extract_tb(exception.__traceback__)[-1].name == '_grumble'
                )
            output = capsys.readouterr().out
            test_true(
                f'early provenance {n}/{mode}',
                caught and output == '',
                'grumble rejects provenance before console output or parameter processing',
            )

    # Selected empty tensors do not need provenance even when its field is absent
    unknown = copy.deepcopy(props)
    del unknown['isotopes']
    unknown['hfc']['full']['matrix'][atom] = None
    _, empty_hfc = g2spinach(unknown, [['E', 'E'], ['N', '15N']], [0, 0], options)
    test_true(
        'empty tensor without provenance',
        _isempty(empty_hfc['coupling']['matrix'][0][1]),
        'an unprinted selected tensor remains empty without an isotope field',
    )
    unknown['isotopes'] = props['isotopes'][0]
    _, empty_hfc = g2spinach(unknown, [['E', 'E'], ['N', '15N']], [0, 0], options)
    test_true(
        'empty tensor with partial isotope metadata',
        _isempty(empty_hfc['coupling']['matrix'][0][1]),
        'no isotope alignment is required without a selected HFC',
    )
    other = copy.deepcopy(props)
    other['isotopes'] = props['isotopes'][0]
    electron, _ = g2spinach(other, [['E', 'E'], ['F', '19F']], [0, 0], options)
    test_true(
        'unselected isotope metadata',
        electron['isotopes'] == ['E'],
        'irrelevant nuclear tensors do not require isotope alignment',
    )

    # Diagnose atom selection that did not also subset the isotope metadata
    selected = copy.deepcopy(props)
    selected['symbols'] = [props['symbols'][atom]]
    selected['hfc']['full']['matrix'] = [props['hfc']['full']['matrix'][atom]]
    caught = False
    try:
        g2spinach(selected, [['E', 'E'], ['N', '14N']], [0, 0], options)
    except Exception as exception:
        caught = 'props.isotopes' in str(exception) and 'same indices' in str(exception)
    test_true(
        'misaligned isotope metadata',
        caught,
        'an unsliced isotope array gives an actionable alignment error',
    )
    selected['isotopes'] = props['isotopes'][atom]
    _, aligned = g2spinach(selected, [['E', 'E'], ['N', '14N']], [0, 0], options)
    test_close(
        'aligned isotope metadata',
        aligned['coupling']['matrix'][0][1],
        inter14['coupling']['matrix'][0][1],
        0,
        0,
        'the same atom selection applied to isotopes restores the original HFC',
    )

    # Diagnose unsupported source isotopes without exposing a bare spin() error
    invalid = copy.deepcopy(props)
    invalid['isotopes'][atom] = 99
    caught = False
    try:
        g2spinach(invalid, [['E', 'E'], ['N', '14N']], [0, 0], options)
    except Exception as exception:
        caught = 'invalid HFC source isotope 99N' in str(exception) and 'props.isotopes' in str(exception)
    test_true(
        'invalid source isotope context',
        caught,
        'an unsupported source mass identifies the offending metadata',
    )
    no_data = copy.deepcopy(props)
    no_data['symbols'][atom] = 'At'
    no_data['isotopes'][atom] = 210
    caught = False
    try:
        g2spinach(no_data, [['E', 'E'], ['At', '210At']], [0, 0], options)
    except Exception as exception:
        caught = 'no spin data for HFC source isotope 210At' in str(exception) and 'props.isotopes' in str(exception)
    test_true(
        'no-data source isotope context',
        caught,
        'a known isotope without spin data identifies its atom and metadata',
    )

    # No nuclear hyperfine provenance is needed for an electron-only import
    electron, _ = g2spinach(unknown, [['E', 'E']], 0, options)
    test_true(
        'electron only',
        electron['isotopes'] == ['E'],
        'the provenance requirement applies only to imported nuclear tensors',
    )
    electron_only = copy.deepcopy(props)
    electron_only['isotopes'] = props['isotopes'][0]
    electron, _ = g2spinach(electron_only, [['E', 'E']], 0, options)
    test_true(
        'electron only with stale isotope metadata',
        electron['isotopes'] == ['E'],
        'unused isotope metadata does not block an electron-only import',
    )

    # Read ORCA isotope strings and compare every proton tensor component
    props = oparse(demodata_path('gaussian', 'orca_methyl_radical.out'))
    atoms = [n for n, symbol in enumerate(props['symbols']) if symbol == 'H']
    _, protons = g2spinach(props, [['E', 'E'], ['H', '1H']], [0, 0], options)
    _, deuterons = g2spinach(props, [['E', 'E'], ['H', '2H']], [0, 0], options)
    for n in range(len(atoms)):
        # Compare same-isotope and positive-ratio isotope conversion
        source_hfc = 1e6 * gauss2mhz(props['hfc']['full']['matrix'][atoms[n]] / 2)
        test_true(
            f'ORCA isotope {n + 1}',
            props['isotopes'][atoms[n]] == '1H',
            'ORCA HFC provenance comes from A:ISTP, not Q:ISTP',
        )
        test_close(
            f'ORCA proton {n + 1}',
            protons['coupling']['matrix'][n][-1],
            source_hfc,
            0,
            0,
            'same-isotope ORCA import is unchanged',
        )
        test_close(
            f'ORCA deuteron {n + 1}',
            deuterons['coupling']['matrix'][n][-1],
            source_hfc * (spin('2H')[1] / spin('1H')[1]),
            1e-8,
            1e-14,
            'the full non-diagonal tensor scales by the gamma ratio',
        )

    # Preserve direct zero-spin targets and reject zero-gamma source provenance
    zero_spin, zero_hfc = g2spinach(props, [['E', 'E'], ['C', '12C']], [0, 0], options)
    test_true(
        'direct zero-spin target',
        zero_spin['isotopes'] == ['12C', 'E']
        and np.array_equal(zero_hfc['coupling']['matrix'][0][1], np.zeros((3, 3))),
        'a zero-gamma target produces a zero tensor without division by its gamma',
    )
    unknown = copy.deepcopy(props)
    atom = props['symbols'].index('C')
    unknown['isotopes'][atom] = '12C'
    caught = False
    capsys.readouterr()
    try:
        g2spinach(unknown, [['E', 'E'], ['C', '13C']], [0, 0], options)
    except Exception as exception:
        caught = (
            'zero-gamma HFC source isotope' in str(exception)
            and traceback.extract_tb(exception.__traceback__)[-1].name == '_grumble'
        )
    output = capsys.readouterr().out
    test_true(
        'early zero-gamma source',
        caught and output == '',
        'a zero-gamma source is rejected before warnings rather than divided into',
    )

    # Check a shrinking target coupling before threshold and optional purge
    source_norm = np.linalg.norm(protons['coupling']['matrix'][0][-1], 'fro')
    options['min_hfc'] = source_norm * (1 + spin('2H')[1] / spin('1H')[1]) / 2
    retained, pruned = g2spinach(props, [['E', 'E'], ['H', '2H']], [0, 0], options)
    test_true(
        'threshold without purge',
        len(retained['isotopes']) == 4 and _isempty(pruned['coupling']['matrix'][0][-1]),
        'thresholding removes the deuterium coupling but not the nucleus',
    )
    options['purge'] = 'on'
    removed, _ = g2spinach(props, [['E', 'E'], ['H', '2H']], [0, 0], options)
    test_true(
        'threshold after shrinkage',
        removed['isotopes'] == ['E'],
        'all three deuterium tensors fall below the threshold',
    )
    del options['min_hfc'], options['purge']

    # Empty ORCA isotope entries cannot supply provenance for a printed tensor
    unknown = copy.deepcopy(props)
    unknown['isotopes'][atoms[0]] = None
    caught = False
    try:
        g2spinach(unknown, [['E', 'E'], ['H', '2H']], [0, 0], options)
    except Exception as exception:
        caught = 'not implemented' in str(exception) and 'source isotope' in str(exception)
    test_true(
        'unprinted ORCA isotope',
        caught,
        'empty isotope metadata is not a licence to assume 1H',
    )

    # Partial ORCA outputs do not require metadata for unprinted tensors
    props = oparse(demodata_path('gaussian', 'porphyrine.out'))
    partial, inter = g2spinach(props, [['E', 'E'], ['N', '15N'], ['H', '2H']], [0, 0, 0], options)
    nitrogens = [n for n, isotope in enumerate(partial['isotopes']) if isotope == '15N']
    test_true(
        'partial ORCA output',
        len(nitrogens) > 0 and all(_isempty(inter['coupling']['matrix'][n][-1]) for n in nitrogens),
        'unprinted nitrogen tensors stay empty without fabricated provenance',
    )

    # Add a declared antisymmetric orbital contribution to the parsed HFC
    atom = props['symbols'].index('H')
    source_hfc = props['hfc']['full']['matrix'][atom] + np.array([[0, 1, -2], [-1, 0, 3], [2, -3, 0]]) / 10
    props['hfc']['full']['matrix'][atom] = source_hfc
    _, inter = g2spinach(props, [['E', 'E'], ['H', '2H']], [0, 0], options)
    test_close(
        'nonsymmetric isotope scaling',
        inter['coupling']['matrix'][0][-1],
        1e6 * gauss2mhz(source_hfc / 2) * (spin('2H')[1] / spin('1H')[1]),
        1e-8,
        1e-14,
        'a declared antisymmetric HFC part is scaled without symmetrisation',
    )


def _isempty(value: object) -> bool:
    """True for an empty slot of the lists g2spinach returns.

    Parameters
    ----------
    value : object
        Contents of one coupling slot: a 3x3 tensor, or an empty slot for a
        tensor that was never printed or was removed by the threshold.

    Returns
    -------
    empty : bool
        True when the slot holds no elements.
    """

    # An unfilled slot is None
    if value is None:
        return True

    # Everything else is empty exactly when it holds no elements
    return bool(np.size(value) == 0)


def _isequaln(first: object, second: object) -> bool:
    """Equality of the nested dicts, lists and arrays g2spinach returns, NaN equal to NaN.

    Parameters
    ----------
    first, second : object
        Two values of the kinds g2spinach puts in sys and inter: dicts,
        lists, strings, None (an empty slot) and numeric arrays.

    Returns
    -------
    equal : bool
        True when the two have the same fields, sizes and values, with NaN
        equal to NaN.
    """

    # Dicts compare key sets, then every value
    if isinstance(first, dict):
        return (
            isinstance(second, dict)
            and first.keys() == second.keys()
            and all(_isequaln(first[key], second[key]) for key in first)
        )

    # Lists compare lengths, then every element
    if isinstance(first, list):
        return (
            isinstance(second, list)
            and len(first) == len(second)
            and all(_isequaln(a, b) for a, b in zip(first, second))
        )

    # An empty slot equals only another empty slot
    if first is None or second is None:
        return first is second

    # Strings compare as text, which array_equal cannot do with equal_nan
    if isinstance(first, str) or isinstance(second, str):
        return first == second

    # Numeric arrays compare size and values, NaN equal to NaN
    return bool(np.array_equal(first, second, equal_nan=True))
