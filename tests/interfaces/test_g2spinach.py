"""Tests for interfaces/g2spinach.py.

Target: ``src/spintropy/interfaces/g2spinach.py``
MATLAB: ``interfaces/g2spinach.m``

In EPR mode every selected nonempty hyperfine tensor is multiplied by
gamma(target)/gamma(source) before the ``min_hfc`` threshold and the purge, and
``grumble`` resolves each source isotope from ``props['isotopes']`` or refuses
the import. Upstream's own oracle,
``src/spintropy/tests/interfaces/test_hfc_isotopes.py``, checks the physics on
three shipped logs. ``grumble`` also refuses a ``props['isotopes']`` whose
element count differs from ``props['symbols']``, and ``spin()``'s two
unknown-isotope errors are wrapped in messages that name the atom. The tests
here pin what that oracle cannot see: the Python-only translation hazards.

- ``grumble``'s first three checks run before its provenance block.
- ``grumble`` reads an atom's HFC slot only once its symbol is selected, as
  the ``.m``'s ``||`` short-circuits, so an electron-only import needs no
  ``props['hfc']``.
- ``props['isotopes']`` alignment. MATLAB's ``numel`` is 3 for ``'14N'`` and 0
  for ``[]``, so a str counts its characters and ``None`` counts nothing, and a
  matrix counts its elements, not its rows. Only a selected nonempty tensor asks
  for alignment. The message's atom number is 1-based, as the ``.m`` prints it.
- ``spin()`` errors. Only the two whose whole message names this source isotope
  are replaced, and any other is rethrown unchanged.
- ``props['isotopes']`` dispatch. A list is a MATLAB cell, so a list of mass
  numbers is refused, as MATLAB refuses a cell of numbers. A tuple, a str,
  ``None``, a dict and an object ndarray are neither a cell nor numeric. An ndarray is
  numeric only when its dtype is a number, so a string array is not. A bare
  numeric scalar is numeric, complex and integer classes included, because
  MATLAB's ``isnumeric(14)`` is true for a 1x1. A logical is not numeric. A
  matrix of mass numbers is indexed as MATLAB's linear index is: its length
  is its element count, and it is read in column-major order.
- MATLAB narrows a complex element with a zero imaginary part to real when it
  is indexed, element by element, and a nonzero imaginary part, however
  small, is refused. MATLAB's ``$`` does not match before a trailing newline.
- The source-isotope pattern is anchored at the start, its first digit is
  ``[1-9]``, and it is case-sensitive.
- ``num2str`` of an integral float mass number is ``'14'``, never ``'14.0'``.
- The ratio is parenthesised, so a same-isotope import is bit-identical, and
  the source gamma keeps its sign.
- A zero-size tensor is as empty as ``None``, so it needs no source isotope.
- An unprinted (``None``) tensor still passes through ``gauss2mhz``, which
  prints its console line, and is stored as ``None``. The threshold loop skips
  it, and the purge removes its spin.

Every MATLAB number quoted below was printed by MATLAB Spinach's
``g2spinach.m`` under MATLAB R2026a or, for an input that the element-count
check or the wrapped ``spin()`` errors reach, under R2025b. The three pinned
tensor diagonals move with the magnetogyric ratios, so they were printed again
under R2025b with the literature isotope table, and
``tests/reference_data/spin_reference.json`` holds them. The nitroxide
fixture is a real ``gparse`` parse of the log upstream's ENDOR
example reads.
"""

from __future__ import annotations

import copy
import importlib
import struct

import numpy as np
import pytest

from _reference import load_reference
from spintropy import g2spinach, gauss2mhz, gparse, oparse, spin
from spintropy.demodata import demodata_path

#: The refusal message of grumble's provenance block, verbatim from the .m
_NO_SOURCE = 'EPR import without an explicit HFC source isotope is not implemented.'

#: The refusal message of grumble's alignment check, verbatim from the .m
_NOT_ALIGNED = (
    'EPR import requires an explicit HFC source isotope for each atom: '
    'props.isotopes and props.symbols must have the same length; subset both with the same indices.'
)

#: The refusal message of grumble's third check, verbatim from the .m
_BAD_REFERENCES = 'references must be a numerical array with the same number of entries as nuclei.'

#: A one-atom props whose provenance is the only thing each test varies
_ONE_NITROGEN = {
    'symbols': ['N'],
    'hfc': {'full': {'matrix': [np.eye(3)]}},
    'g_tensor': {'matrix': 2 * np.eye(3)},
}

#: What MATLAB's g2spinach.m returns on the diagonal of _ONE_NITROGEN's
#: 14N -> 15N tensor, printed with %.17g, with the magnetogyric ratios of the
#: literature isotope table (-1965607.0812814634 with the table before it)
_MATLAB_ONE_NITROGEN_15N = -1965610.2281986934

#: What MATLAB's g2spinach.m returns on the diagonal of _ONE_NITROGEN's
#: 15N -> 14N tensor, printed with %.17g, with the literature isotope table
#: (-998925.69832880807 with the table before it)
_MATLAB_ONE_NITROGEN_15N_TO_14N = -998924.09906134068

#: The same three measurements and the two wrapped refusals, as MATLAB wrote them
_MATLAB = load_reference('spin_reference')['g2spinach']


@pytest.fixture(scope='module')
def nitroxide_props() -> dict:
    """The parsed Gaussian log of upstream's endor_nitroxide example."""
    return gparse(demodata_path('gaussian', 'standard_systems', 'nitroxide.log'))


def _scaled_reference(tensor: np.ndarray, source: str, target: str) -> np.ndarray:
    """The .m's expression for one imported tensor, evaluated independently of g2spinach."""
    return 1e6 * gauss2mhz(tensor / 2) * (spin(target)[1] / spin(source)[1])


def test_the_references_check_runs_before_the_source_isotope_check() -> None:
    """MATLAB refuses this props on the references with [0] and on the source isotope with [0 0]."""
    props = dict(_ONE_NITROGEN)
    with pytest.raises(ValueError, match=_BAD_REFERENCES):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0], {'no_xyz': 1})
    with pytest.raises(ValueError, match=_NO_SOURCE):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


def test_an_electron_only_import_never_reads_the_hfc_field() -> None:
    """MATLAB imports a props with no hfc field as {'E'}, because ~ismember(...)||isempty(...) short-circuits."""
    props = {'symbols': ['N'], 'g_tensor': {'matrix': 2 * np.eye(3)}}
    sys, _ = g2spinach(props, [['E', 'E']], [0], {'no_xyz': 1})
    assert sys['isotopes'] == ['E']


def test_float_mass_numbers_name_the_same_source_isotope(nitroxide_props: dict) -> None:
    """An integral float mass number is num2str'd as '14', not '14.0'."""
    props = copy.deepcopy(nitroxide_props)
    atom = props['symbols'].index('N')
    props['isotopes'] = props['isotopes'].astype(float)
    _, inter = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    reference = _scaled_reference(props['hfc']['full']['matrix'][atom], '14N', '15N')
    np.testing.assert_array_equal(inter['coupling']['matrix'][0][1], reference)
    np.testing.assert_array_equal(inter['coupling']['matrix'][1][0], reference)


def test_a_non_integral_mass_number_is_refused(nitroxide_props: dict) -> None:
    """mod(mass_number,1)==0 is tested; 14.5 is not truncated to 14."""
    props = copy.deepcopy(nitroxide_props)
    atom = props['symbols'].index('N')
    props['isotopes'] = props['isotopes'].astype(float)
    props['isotopes'][atom] = 14.5
    with pytest.raises(ValueError, match=_NO_SOURCE):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


def test_a_list_of_mass_numbers_is_a_cell_and_is_refused(nitroxide_props: dict) -> None:
    """A Python list is a MATLAB cell, and a cell of numbers names no isotope."""
    props = copy.deepcopy(nitroxide_props)
    props['isotopes'] = [int(mass_number) for mass_number in props['isotopes']]
    with pytest.raises(ValueError, match=_NO_SOURCE):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


def test_a_cell_shorter_than_the_atom_list_is_not_aligned() -> None:
    """MATLAB refuses isotopes={'14N'} on two atoms, because numel(props.isotopes)~=numel(props.symbols)."""
    props = {
        'symbols': ['H', 'N'],
        'hfc': {'full': {'matrix': [None, np.eye(3)]}},
        'isotopes': ['14N'],
        'g_tensor': {'matrix': 2 * np.eye(3)},
    }
    with pytest.raises(ValueError, match=_NOT_ALIGNED):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


def test_an_array_longer_than_the_atom_list_is_refused_though_its_entry_names_a_valid_isotope() -> None:
    """MATLAB refuses [15 14] on one nitrogen; reading its first entry would rescale by the wrong gamma, silently."""
    props = dict(_ONE_NITROGEN, isotopes=np.array([15, 14]))
    with pytest.raises(ValueError, match=_NOT_ALIGNED):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


@pytest.mark.parametrize('isotopes', [np.array([[1, 99], [14, 99]]), 14, np.array([14])])
def test_the_alignment_counts_elements_not_rows(isotopes: object) -> None:
    """MATLAB refuses [1 99; 14 99], whose 2 rows match 2 atoms and whose numel is 4, and a scalar on 2 atoms."""
    props = {
        'symbols': ['H', 'N'],
        'hfc': {'full': {'matrix': [None, np.eye(3)]}},
        'isotopes': isotopes,
        'g_tensor': {'matrix': 2 * np.eye(3)},
    }
    with pytest.raises(ValueError, match=_NOT_ALIGNED):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


@pytest.mark.parametrize('isotopes', [['14N'], np.array([1, 2, 3])])
def test_no_alignment_is_required_without_a_selected_nonempty_tensor(isotopes: object) -> None:
    """MATLAB imports these as {'15N','E'} with an empty slot, because the check sits after the loop's continue."""
    props = {
        'symbols': ['H', 'N'],
        'hfc': {'full': {'matrix': [None, None]}},
        'isotopes': isotopes,
        'g_tensor': {'matrix': 2 * np.eye(3)},
    }
    sys, inter = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    assert sys['isotopes'] == ['15N', 'E']
    assert inter['coupling']['matrix'][0][1] is None


@pytest.mark.parametrize('isotopes', [np.array([1, 99]), ['1H', '99N']])
def test_an_unknown_source_isotope_names_its_atom_from_one(isotopes: object) -> None:
    """MATLAB refuses [1 99] and {'1H','99N'} on {'H','N'} with this message, the atom number being num2str(n)."""
    props = {
        'symbols': ['H', 'N'],
        'hfc': {'full': {'matrix': [None, np.eye(3)]}},
        'isotopes': isotopes,
        'g_tensor': {'matrix': 2 * np.eye(3)},
    }
    with pytest.raises(ValueError) as refusal:
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    assert str(refusal.value) == (
        'invalid HFC source isotope 99N at atom 2; check props.isotopes and props.symbols atom order.'
    )
    assert refusal.traceback[-1].name == '_grumble'


@pytest.mark.parametrize('isotopes', [np.array([1, 210]), ['1H', '210At']])
def test_a_source_isotope_without_spin_data_names_its_atom(isotopes: object) -> None:
    """MATLAB refuses [1 210] and {'1H','210At'} on {'H','At'} with this message."""
    props = {
        'symbols': ['H', 'At'],
        'hfc': {'full': {'matrix': [None, np.eye(3)]}},
        'isotopes': isotopes,
        'g_tensor': {'matrix': 2 * np.eye(3)},
    }
    with pytest.raises(ValueError) as refusal:
        g2spinach(props, [['E', 'E'], ['At', '210At']], [0, 0], {'no_xyz': 1})
    assert str(refusal.value) == (
        'no spin data for HFC source isotope 210At at atom 2; check props.isotopes and props.symbols atom order.'
    )
    assert refusal.traceback[-1].name == '_grumble'


def test_the_pinned_tensors_are_the_ones_matlab_wrote() -> None:
    """The three diagonals above against the measurement file: equal bits, not equal digits."""
    pinned = {
        'one_nitrogen_14n_as_15n': _MATLAB_ONE_NITROGEN_15N,
        'one_nitrogen_15n_as_14n': _MATLAB_ONE_NITROGEN_15N_TO_14N,
        'empty_slot_beside_a_proton_as_2h': 215100.09303125771,
    }
    for label, value in pinned.items():
        assert set(_MATLAB[label]['diag_hex']) == {struct.pack('>d', value).hex()}, label
    assert _MATLAB['one_nitrogen_14n_as_15n']['isotopes'] == ['15N', 'E']
    assert _MATLAB['one_nitrogen_15n_as_14n']['isotopes'] == ['14N', 'E']
    assert _MATLAB['empty_slot_beside_a_proton_as_2h']['isotopes'] == ['2H', 'E']


def test_the_wrapped_refusals_are_the_ones_matlab_gives() -> None:
    """A source without a confirmed spin or a signed gamma, given as a mass number and as a string."""
    assert _MATLAB['wrapped_unknown'] == (
        'invalid HFC source isotope 99N at atom 2; check props.isotopes and props.symbols atom order.'
    )
    assert _MATLAB['wrapped_unavailable'] == (
        'no spin data for HFC source isotope 210At at atom 2; check props.isotopes and props.symbols atom order.'
    )
    props = {
        'symbols': ['H', 'Ce'],
        'hfc': {'full': {'matrix': [None, np.eye(3)]}},
        'isotopes': ['1H', '139Ce'],
        'g_tensor': {'matrix': 2 * np.eye(3)},
    }
    with pytest.raises(ValueError) as refusal:
        g2spinach(props, [['E', 'E'], ['Ce', '139Ce']], [0, 0], {'no_xyz': 1})
    assert str(refusal.value) == _MATLAB['wrapped_unavailable_cell']
    assert str(refusal.value) == (
        'no spin data for HFC source isotope 139Ce at atom 2; check props.isotopes and props.symbols atom order.'
    )
    assert str(refusal.value.__cause__) == (
        "139Ce - confirmed spin or signed magnetogyric ratio unavailable; inspect spin('table')."
    )


@pytest.mark.parametrize(
    'message',
    [
        'stand-in failure',
        '14C - unknown isotope.',
        '14N - no data available in the current NMR literature.',
        "14C - confirmed spin or signed magnetogyric ratio unavailable; inspect spin('table').",
        "14N - confirmed spin or signed magnetogyric ratio unavailable; inspect spin('table')",
    ],
)
def test_any_other_spin_error_is_rethrown_unchanged(message: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only spin()'s two refusals of this very source isotope are reworded; the older table's wording is not one."""
    stand_in_error = ValueError(message)

    def _failing_spin(name: str) -> tuple[int, float, None]:
        raise stand_in_error

    monkeypatch.setattr(importlib.import_module('spintropy.interfaces.g2spinach'), 'spin', _failing_spin)
    props = dict(_ONE_NITROGEN, isotopes=['14N'])
    with pytest.raises(ValueError) as refusal:
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    assert refusal.value is stand_in_error
    assert refusal.traceback[-1].name == '_failing_spin'


@pytest.mark.parametrize('isotopes', [('14N',), {0: '14N'}, np.array(['14N'], dtype=object)])
def test_only_a_list_is_a_cell(isotopes: object) -> None:
    """MATLAB refuses a struct; numel is 1 on one atom, so the refusal is the source isotope's.

    A tuple and an object ndarray are refused because only a list is a cell (DIV 1c945518db8e5b03eaeea1). MATLAB
    accepts the cell {'14N'}, so the object ndarray case pins that ruling, not MATLAB's answer.
    """
    props = dict(_ONE_NITROGEN, isotopes=isotopes)
    with pytest.raises(ValueError, match=_NO_SOURCE):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


@pytest.mark.parametrize('isotopes', ['14N', None, (np.eye(3), 14)])
def test_a_str_none_and_a_tuple_count_their_own_entries(isotopes: object) -> None:
    """MATLAB's numel is 3 for the char '14N' and 0 for [], and it refuses both on one atom as misaligned.

    A tuple has no MATLAB counterpart. It counts its entries, as a list does, so a ragged one is refused here rather
    than by the error np.size raises for an inhomogeneous shape.
    """
    props = dict(_ONE_NITROGEN, isotopes=isotopes)
    with pytest.raises(ValueError, match=_NOT_ALIGNED):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


def test_a_bad_source_mass_on_a_parsed_log_names_the_atom_matlab_names(nitroxide_props: dict) -> None:
    """MATLAB R2025b refuses a mass of 99 on this log's nitrogen, naming it atom 27 of 30."""
    props = copy.deepcopy(nitroxide_props)
    props['isotopes'][props['symbols'].index('N')] = 99
    with pytest.raises(ValueError) as refusal:
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    assert str(refusal.value) == (
        'invalid HFC source isotope 99N at atom 27; check props.isotopes and props.symbols atom order.'
    )


def test_stale_metadata_cannot_rescale_a_real_tensor_by_the_wrong_gamma(nitroxide_props: dict) -> None:
    """A tensor scales as 1/gamma(source), so a stale 15 would divide this 14N tensor by the wrong gamma, silently."""
    atom = nitroxide_props['symbols'].index('N')
    selected = {
        'symbols': ['N'],
        'hfc': {'full': {'matrix': [nitroxide_props['hfc']['full']['matrix'][atom]]}},
        'g_tensor': nitroxide_props['g_tensor'],
    }
    particles = [['E', 'E'], ['N', '15N']]

    # The whole log and the same atom selection, applied to every field, give one tensor
    _, whole_log = g2spinach(nitroxide_props, particles, [0, 0], {'no_xyz': 1})
    _, from_14n = g2spinach(dict(selected, isotopes=np.array([14])), particles, [0, 0], {'no_xyz': 1})
    np.testing.assert_array_equal(from_14n['coupling']['matrix'][0][1], whole_log['coupling']['matrix'][0][1])

    # An aligned 15 is the rescaling the source-isotope rule prescribes
    _, from_15n = g2spinach(dict(selected, isotopes=np.array([15])), particles, [0, 0], {'no_xyz': 1})
    np.testing.assert_allclose(
        from_15n['coupling']['matrix'][0][1],
        from_14n['coupling']['matrix'][0][1] * spin('14N')[1] / spin('15N')[1],
        rtol=1e-14,
    )

    # Metadata left unsliced, whose first entry is that valid 15, is refused rather than read
    stale_isotopes = np.array(nitroxide_props['isotopes'])
    stale_isotopes[0] = 15
    with pytest.raises(ValueError, match=_NOT_ALIGNED):
        g2spinach(dict(selected, isotopes=stale_isotopes), particles, [0, 0], {'no_xyz': 1})


def test_a_char_array_as_long_as_the_atom_list_names_no_source_isotope() -> None:
    """MATLAB's numel('14N') is 3, so three atoms are aligned, and then a char is neither numeric nor a cell."""
    props = {
        'symbols': ['H', 'N', 'H'],
        'hfc': {'full': {'matrix': [None, np.eye(3), None]}},
        'isotopes': '14N',
        'g_tensor': {'matrix': 2 * np.eye(3)},
    }
    with pytest.raises(ValueError, match=_NO_SOURCE):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


@pytest.mark.parametrize(
    'isotopes',
    [
        14,
        14.0,
        14 + 0j,
        np.int8(14),
        np.int64(14),
        np.float64(14.0),
        np.array([14]),
        np.array([14], dtype=np.int8),
        np.array([[14.0]]),
    ],
)
def test_a_bare_numeric_scalar_is_a_one_element_numeric_array(isotopes: object) -> None:
    """MATLAB isnumeric is true for 14, complex(14,0) and int8(14); MATLAB's answer is the reference."""
    props = dict(_ONE_NITROGEN, isotopes=isotopes)
    sys, inter = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    assert sys['isotopes'] == ['15N', 'E']
    for tensor in (inter['coupling']['matrix'][0][1], inter['coupling']['matrix'][1][0]):
        np.testing.assert_array_equal(np.diag(tensor), 3 * [_MATLAB_ONE_NITROGEN_15N])
        np.testing.assert_array_equal(tensor - np.diag(np.diag(tensor)), np.zeros((3, 3)))


@pytest.mark.parametrize('isotopes', [np.array([[1, 99], [14, 99]]), np.array([[1, 14]])])
def test_a_matrix_of_mass_numbers_is_linearly_indexed_in_column_major_order(isotopes: np.ndarray) -> None:
    """MATLAB imports {'15N','E'} for [1 99; 14 99] on 4 atoms (isotopes(2) is 14) and [1 14] on 2 (numel 2)."""
    nspare = isotopes.size - 2
    props = {
        'symbols': ['H', 'N'] + ['H'] * nspare,
        'hfc': {'full': {'matrix': [None, np.eye(3)] + [None] * nspare}},
        'isotopes': isotopes,
        'g_tensor': {'matrix': 2 * np.eye(3)},
    }
    sys, inter = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    assert sys['isotopes'] == ['15N', 'E']
    np.testing.assert_array_equal(np.diag(inter['coupling']['matrix'][0][1]), 3 * [_MATLAB_ONE_NITROGEN_15N])


@pytest.mark.parametrize('isotopes', [True, np.bool_(True), np.array([True])])
def test_a_logical_is_not_numeric_and_is_refused(isotopes: object) -> None:
    """MATLAB isnumeric(true) is false; MATLAB refuses isotopes=true with this message."""
    props = dict(_ONE_NITROGEN, isotopes=isotopes)
    with pytest.raises(ValueError, match=_NO_SOURCE):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


def test_a_string_array_is_not_numeric_and_is_refused() -> None:
    """MATLAB refuses the string array "14N" (isnumeric 0, iscell 0); an ndarray is numeric only by its dtype."""
    props = dict(_ONE_NITROGEN, isotopes=np.array(['14N']))
    with pytest.raises(ValueError, match=_NO_SOURCE):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


@pytest.mark.parametrize('isotopes', [np.array([14 + 0j, 1 + 0j]), np.array([14 + 0j, 1 + 1j])])
def test_a_zero_imaginary_mass_number_is_narrowed_as_matlab_indexing_does(isotopes: np.ndarray) -> None:
    """MATLAB's isreal(x(1)) is 1 for x=complex([14 1],[0 0]) and complex([14 1],[0 1]); {'N','H'} imports both."""
    props = {
        'symbols': ['N', 'H'],
        'hfc': {'full': {'matrix': [np.eye(3), None]}},
        'isotopes': isotopes,
        'g_tensor': {'matrix': 2 * np.eye(3)},
    }
    sys, inter = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    assert sys['isotopes'] == ['15N', 'E']
    np.testing.assert_array_equal(np.diag(inter['coupling']['matrix'][0][1]), 3 * [_MATLAB_ONE_NITROGEN_15N])


@pytest.mark.parametrize('isotopes', [np.array([14 + 1j]), np.array([14 + 1e-15j])])
def test_a_nonzero_imaginary_mass_number_is_refused_however_small(isotopes: np.ndarray) -> None:
    """MATLAB's isreal(x(1)) is 0 for x=complex(14,1e-15), and MATLAB refuses that x as props.isotopes."""
    props = dict(_ONE_NITROGEN, isotopes=isotopes)
    with pytest.raises(ValueError, match=_NO_SOURCE):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


def test_a_trailing_newline_is_not_a_source_isotope() -> None:
    """MATLAB regexp(sprintf('14N\\n'),'^[1-9][0-9]*N$','once') is empty; Python's $ would match."""
    props = dict(_ONE_NITROGEN, isotopes=['14N\n'])
    with pytest.raises(ValueError, match=_NO_SOURCE):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    props = dict(_ONE_NITROGEN, isotopes=['14N'])
    sys, _ = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    assert sys['isotopes'] == ['15N', 'E']


@pytest.mark.parametrize('isotope', ['014N', 'x14N', '14n'])
def test_a_source_isotope_the_pattern_does_not_match_is_refused(isotope: str) -> None:
    """MATLAB refuses {'014N'}, {'x14N'} and {'14n'}.

    The pattern is anchored with ^, its first digit is [1-9], and it is case-sensitive.
    """
    props = dict(_ONE_NITROGEN, isotopes=[isotope])
    with pytest.raises(ValueError, match=_NO_SOURCE):
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})


def test_a_same_isotope_import_is_bit_identical(nitroxide_props: dict) -> None:
    """hfc*(target/source) is exact for target == source; (hfc*target)/source is not."""
    props = copy.deepcopy(nitroxide_props)
    atom = props['symbols'].index('N')
    props['hfc']['full']['matrix'][atom] = 1.3 * np.arange(1, 10, dtype=float).reshape(3, 3)
    source_hfc = 1e6 * gauss2mhz(props['hfc']['full']['matrix'][atom] / 2)
    gamma = spin('14N')[1]
    assert np.any((source_hfc * gamma) / gamma != source_hfc), 'the tensor no longer separates the two orders'
    _, inter = g2spinach(props, [['E', 'E'], ['N', '14N']], [0, 0], {'no_xyz': 1})
    np.testing.assert_array_equal(inter['coupling']['matrix'][0][1], source_hfc)
    np.testing.assert_array_equal(inter['coupling']['matrix'][1][0], source_hfc)


def test_a_negative_gamma_source_keeps_its_sign() -> None:
    """A 15N tensor imported as 14N changes sign; MATLAB returns this diagonal for this props."""
    props = dict(_ONE_NITROGEN, isotopes=['15N'])
    sys, inter = g2spinach(props, [['E', 'E'], ['N', '14N']], [0, 0], {'no_xyz': 1})
    assert sys['isotopes'] == ['14N', 'E']
    reference = _scaled_reference(np.eye(3), '15N', '14N')
    np.testing.assert_array_equal(np.diag(reference), 3 * [_MATLAB_ONE_NITROGEN_15N_TO_14N])
    np.testing.assert_array_equal(inter['coupling']['matrix'][0][1], reference)
    np.testing.assert_array_equal(inter['coupling']['matrix'][1][0], reference)


def test_a_zero_size_tensor_is_empty_and_needs_no_source_isotope() -> None:
    """MATLAB imports hfc {[],zeros(0,3)} with no isotopes field as {'15N','E'} and a 0x3 slot; here None."""
    props = {
        'symbols': ['H', 'N'],
        'hfc': {'full': {'matrix': [None, np.zeros((0, 3))]}},
        'g_tensor': {'matrix': 2 * np.eye(3)},
    }
    sys, inter = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    assert sys['isotopes'] == ['15N', 'E']
    assert inter['coupling']['matrix'][0][1] is None
    assert inter['coupling']['matrix'][1][0] is None


def test_an_empty_selected_tensor_passes_threshold_and_purge(nitroxide_props: dict) -> None:
    """norm([],'fro') is 0 in MATLAB, so an empty slot stays empty and its spin is purged."""
    props = copy.deepcopy(nitroxide_props)
    atom = props['symbols'].index('N')
    del props['isotopes']
    props['hfc']['full']['matrix'][atom] = None
    sys, inter = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1, 'min_hfc': 1.0, 'purge': 'on'})
    assert sys['isotopes'] == ['E']
    assert len(inter['coupling']['matrix']) == 1


def test_an_empty_selected_tensor_is_stored_as_none_and_purged_without_a_threshold(nitroxide_props: dict) -> None:
    """MATLAB stores a 0x0 double and purges it on isempty() alone; here that is None."""
    props = copy.deepcopy(nitroxide_props)
    atom = props['symbols'].index('N')
    del props['isotopes']
    props['hfc']['full']['matrix'][atom] = None
    sys, inter = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    assert sys['isotopes'] == ['15N', 'E']
    assert inter['coupling']['matrix'][0][1] is None
    assert inter['coupling']['matrix'][1][0] is None
    sys, _ = g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1, 'purge': 'on'})
    assert sys['isotopes'] == ['E']


def test_an_empty_slot_beside_a_printed_one_matches_matlab() -> None:
    """MATLAB returns {'2H','E'} and 215100.09303125771 on the diagonal for this input."""
    props = {
        'symbols': ['N', 'H'],
        'hfc': {'full': {'matrix': [None, np.eye(3)]}},
        'isotopes': np.array([0, 1]),
        'g_tensor': {'matrix': 2 * np.eye(3)},
    }
    options = {'no_xyz': 1, 'min_hfc': 1.0, 'purge': 'on'}
    sys, inter = g2spinach(props, [['E', 'E'], ['N', '15N'], ['H', '2H']], [0, 0, 0], options)
    assert sys['isotopes'] == ['2H', 'E']
    np.testing.assert_array_equal(np.diag(inter['coupling']['matrix'][0][1]), 3 * [215100.09303125771])


def test_an_empty_tensor_still_prints_the_free_electron_line(capsys: pytest.CaptureFixture[str]) -> None:
    """gauss2mhz([]/2) prints its line in MATLAB, so g2spinach prints one line per selected nucleus."""
    props = oparse(demodata_path('gaussian', 'porphyrine.out'))
    capsys.readouterr()
    sys, inter = g2spinach(props, [['E', 'E'], ['N', '15N'], ['H', '2H']], [0, 0, 0], {'no_xyz': 1})
    output = capsys.readouterr().out
    nitrogens = [n for n, isotope in enumerate(sys['isotopes']) if isotope == '15N']
    assert len(nitrogens) == 4
    assert all(inter['coupling']['matrix'][n][-1] is None for n in nitrogens)
    assert output.count('gauss2mhz: using free electron g-factor.\n') == len(sys['isotopes']) - 1 == 16


def test_the_first_message_is_the_m_text() -> None:
    """MATLAB R2025b printed this for props=42."""
    with pytest.raises(ValueError) as caught:
        g2spinach(42, [['H', '1H']], [0])
    assert str(caught.value) == 'the first argument must be a structure returned by gparse().'


def test_the_second_message_is_the_m_text() -> None:
    """MATLAB R2025b printed this for a second argument that is not a cell."""
    with pytest.raises(ValueError) as caught:
        g2spinach({'a': 1}, 'x', [0])
    assert str(caught.value) == "the second argument must have the form {{'H','1H'},{'C','13C'},...}"


def test_an_epr_import_prints_the_two_warnings_in_the_m_order(
    nitroxide_props: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    """The .m prints both once per import, after the g-tensor and before the first hyperfine tensor."""
    capsys.readouterr()
    g2spinach(nitroxide_props, [['H', '1H'], ['N', '14N'], ['E', 'E']], [0, 0, 0])
    lines = capsys.readouterr().out.splitlines()
    first = lines.index('WARNING: nuclear chemical shifts were set to zero.')
    assert lines[first + 1] == 'WARNING: offset specification has been ignored.'
    assert lines[first + 2] == 'gauss2mhz: using free electron g-factor.'
    assert lines.count('WARNING: nuclear chemical shifts were set to zero.') == 1
    assert lines.count('WARNING: offset specification has been ignored.') == 1


def test_a_nan_stored_straight_into_the_parsed_table_is_refused_as_matlab_refuses_it(nitroxide_props: dict) -> None:
    """MATLAB R2025b printed this refusal for props.isotopes(atom)=NaN on gparse's own table of this log."""
    props = copy.deepcopy(nitroxide_props)
    atom = props['symbols'].index('N')
    props['isotopes'][atom] = np.nan
    with pytest.raises(ValueError) as caught:
        g2spinach(props, [['E', 'E'], ['N', '15N']], [0, 0], {'no_xyz': 1})
    assert str(caught.value) == _NO_SOURCE


def test_the_console_of_an_epr_import_is_the_transcript_matlab_printed(
    nitroxide_props: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    """MATLAB R2025b printed 21 lines for this call: the two warnings, then one gauss2mhz line per atom imported."""
    capsys.readouterr()
    g2spinach(nitroxide_props, [['H', '1H'], ['N', '14N'], ['E', 'E']], [0, 0, 0])
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == [
        'WARNING: nuclear chemical shifts were set to zero.',
        'WARNING: offset specification has been ignored.',
        'gauss2mhz: using free electron g-factor.',
    ]
    assert len(lines) == 21


def test_a_refused_epr_import_prints_no_warning(nitroxide_props: dict, capsys: pytest.CaptureFixture[str]) -> None:
    """Consistency enforcement runs first, so a refused import has nothing to warn about."""
    props = {key: value for key, value in nitroxide_props.items() if key != 'isotopes'}
    capsys.readouterr()
    with pytest.raises(ValueError, match='explicit HFC source isotope'):
        g2spinach(props, [['H', '1H'], ['N', '14N'], ['E', 'E']], [0, 0, 0])
    assert 'WARNING' not in capsys.readouterr().out


def test_an_nmr_import_prints_neither_warning(nitroxide_props: dict, capsys: pytest.CaptureFixture[str]) -> None:
    """The two lines belong to the electron branch of the .m's switch."""
    capsys.readouterr()
    g2spinach(nitroxide_props, [['H', '1H']], [0])
    assert 'nuclear chemical shifts' not in capsys.readouterr().out
