"""Parity tests for interfaces/gissmo/gissmo2spinach.py.

These tests pin that ``current_subsystem`` advances for **every**
``<coupling_matrix>`` element seen, in a sibling ``if`` rather than an
``elseif``, so the ``subsystem`` argument selects exactly one block.

They guard against the frozen-counter control flow, in which the counter
advances only while blocks are being SKIPPED: once a block matches, the counter
freezes and every later ``<coupling_matrix>`` matches too and is imported on
top of it, a chimera of tail spins that duplicate earlier ones and carry no
couplings.

Ground truth is the structure of the three shipped GISSMO files under
``src/spintropy/demodata/xml/``. ``test_xml_block_structure_is_as_assumed``
reads them back with ElementTree so that the hard-coded expectations below
cannot quietly come to describe a different file, and every label and coupling
literal asserted here is copied verbatim from the XML attributes.

Note that ``nspins`` alone does NOT discriminate the two control flows: the
first block of each multi-block file is also the largest, so the frozen-counter
flow's growing accumulators reach the same length. The label lists and the
coupling lists are what differ, which is why they are asserted element by
element.

Counts, indices and labels are exact; the two float quantities that are not
verbatim XML literals carry an explicit rtol.
"""

from __future__ import annotations

import importlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.demodata import demodata_path
from spintropy import basis, clean_up, create, gissmo2spinach, relaxation, spin, unit_oper, unit_state

gissmo_module = importlib.import_module('spintropy.interfaces.gissmo.gissmo2spinach')

# The demo XMLs ship inside the package.
_XML_DIR = Path(demodata_path('xml'))

# Per-file expectations for subsystem=1, all read off the shipped XMLs.
#   nblocks         - number of <coupling_matrix> elements in the file
#   nspins          - <spin> entries in the FIRST block, which is the one imported
#   ncoup           - <coupling> entries in the first block
#   ncoup_pre_f121  - couplings the frozen-counter control flow produces, i.e. those
#                     of the LAST block, which it imports over the first
_CASES = {
    'molecule_a': {'nblocks': 1, 'nspins': 9, 'ncoup': 10, 'ncoup_pre_f121': 10},
    'molecule_b': {'nblocks': 3, 'nspins': 13, 'ncoup': 10, 'ncoup_pre_f121': 4},
    'molecule_c': {'nblocks': 3, 'nspins': 14, 'ncoup': 15, 'ncoup_pre_f121': 9},
}

_ALL = sorted(_CASES)


def _xml(name: str) -> Path:
    """Path to a shipped GISSMO demo file."""
    return _XML_DIR / f'{name}.xml'


def _nonzeros(coupling_matrix) -> list[tuple[int, int, float]]:
    """Nonzero entries of the scalar coupling matrix, as 1-based (i, j, value)."""
    return [
        (i + 1, j + 1, value) for i, row in enumerate(coupling_matrix) for j, value in enumerate(row) if value != 0.0
    ]


@pytest.fixture(scope='module')
def imported():
    """Import all three demo molecules once, with subsystem=1."""
    return {name: gissmo2spinach(str(_xml(name)), 1) for name in _ALL}


# ---------------------------------------------------------------- ground truth


@pytest.mark.parametrize('name', _ALL)
def test_xml_block_structure_is_as_assumed(name):
    """The shipped XML really has the blocks every expectation below assumes.

    Without this, the counts asserted elsewhere could silently come to describe
    a file that has changed underneath them.
    """
    expected = _CASES[name]
    root = ET.parse(_xml(name)).getroot()
    blocks = [child for child in root if child.tag.lower() == 'coupling_matrix']
    assert len(blocks) == expected['nblocks']

    # The FIRST block is the one subsystem=1 imports, and the LAST block is the
    # one the frozen-counter control flow ends up with.
    assert len(blocks[0].find('spin_names')) == expected['nspins']
    assert len(blocks[0].find('couplings_Hz')) == expected['ncoup']
    assert len(blocks[-1].find('couplings_Hz')) == expected['ncoup_pre_f121']

    # Each block declares as many <cs> entries as <spin> entries, indexed from 1
    # with no gaps -- which is why gissmo2spinach's gap-filling defaults never show.
    for block in blocks:
        spin_idx = sorted(int(elem.attrib['index']) for elem in block.find('spin_names'))
        cs_idx = sorted(int(elem.attrib['index']) for elem in block.find('chemical_shifts_ppm'))
        assert spin_idx == cs_idx
        assert spin_idx == list(range(1, len(spin_idx) + 1))


# ------------------------------------------------------- the selected block


@pytest.mark.parametrize('name', _ALL)
def test_nspins_is_the_selected_blocks_spin_count(imported, name):
    """nspins is the size of the block subsystem names, not of the last one."""
    expected = _CASES[name]
    _, inter = imported[name]
    assert len(inter['zeeman']['scalar']) == expected['nspins']


@pytest.mark.parametrize('name', _ALL)
def test_labels_and_isotopes_have_the_same_length_as_shifts(imported, name):
    """sys.labels, sys.isotopes and inter.zeeman.scalar agree on nspins."""
    expected = _CASES[name]
    sys_, inter = imported[name]

    assert len(sys_['labels']) == expected['nspins']
    assert len(sys_['isotopes']) == expected['nspins']
    assert len(inter['zeeman']['scalar']) == expected['nspins']

    # Every spin is a proton; GISSMO is a 1H database.
    assert set(sys_['isotopes']) == {'1H'}

    # No label was left empty by the gap-filling default.
    assert '' not in sys_['labels']


@pytest.mark.parametrize('name', _ALL)
def test_coupling_matrix_is_square_and_holds_the_selected_blocks_couplings(imported, name):
    """The matrix is nspins x nspins and holds the FIRST block's couplings.

    This is the guard against the frozen-counter control flow, which leaves
    the LAST block's couplings in place: on the two multi-block files the count
    is different, so this assertion cannot pass on that flow.
    """
    expected = _CASES[name]
    _, inter = imported[name]
    matrix = inter['coupling']['scalar']

    assert len(matrix) == expected['nspins']
    assert {len(row) for row in matrix} == {expected['nspins']}
    assert len(_nonzeros(matrix)) == expected['ncoup']

    # State the defect explicitly: on the multi-block files the frozen-counter
    # answer is a different number of couplings.
    if expected['nblocks'] > 1:
        assert expected['ncoup'] != expected['ncoup_pre_f121']

    # Every coupling sits in bounds and off the diagonal.
    for source, destin, _ in _nonzeros(matrix):
        assert source != destin
        assert 1 <= source <= expected['nspins']
        assert 1 <= destin <= expected['nspins']


@pytest.mark.parametrize('name', _ALL)
def test_no_spin_duplicates_another(imported, name):
    """Every label is distinct: one block in, one block out, no leftovers.

    The frozen-counter chimera fails this -- molecule_b's spins 8-13 duplicate
    spins 2-7 in both label and chemical shift, because a later, shorter block
    overwrites the low indices while the high ones keep the first block's values.
    """
    expected = _CASES[name]
    sys_, _ = imported[name]
    assert len(set(sys_['labels'])) == expected['nspins']


@pytest.mark.parametrize('name', _ALL)
def test_coupled_spins_are_exactly_those_the_first_block_couples(imported, name):
    """The coupled index set is read back from the XML, not asserted from memory.

    Not every spin is coupled -- molecule_a's spin 9, and molecule_c's spins 10
    and 11, are singlets within their own block -- so the expected set is
    derived from the first <coupling_matrix>'s own from_index / to_index
    attributes. Under the frozen-counter control flow this set comes from the
    LAST block instead.
    """
    block = next(child for child in ET.parse(_xml(name)).getroot() if child.tag.lower() == 'coupling_matrix')
    declared = {int(elem.attrib[key]) for elem in block.find('couplings_Hz') for key in ('from_index', 'to_index')}

    _, inter = imported[name]
    nonzeros = _nonzeros(inter['coupling']['scalar'])
    coupled = {source for source, _, _ in nonzeros} | {destin for _, destin, _ in nonzeros}
    assert coupled == declared


def test_molecule_a_labels_shifts_and_couplings(imported):
    """The single-block file, verbatim from the XML.

    molecule_a.xml carries one <coupling_matrix>, so both control flows give
    it the same answer and it serves as the control: if it moves, a change has
    touched behaviour it had no business touching.
    """
    sys_, inter = imported['molecule_a']

    assert sys_['labels'] == [
        'Atom 16',
        'Atom 17',
        'Atom 18',
        'Atom 19',
        'Atom 20',
        'Atom 21',
        'Atom 22',
        'Atom 23',
        'Atom 24',
    ]

    assert inter['zeeman']['scalar'] == [
        7.56962,
        7.56962,
        7.56297,
        7.56297,
        4.38919,
        4.38919,
        4.49640,
        4.49640,
        6.83110,
    ]

    # Exactly the ten couplings the single block declares, verbatim from the XML.
    assert _nonzeros(inter['coupling']['scalar']) == [
        (1, 2, 1.5000000),
        (1, 3, 7.5694702),
        (2, 4, 7.5694702),
        (3, 4, 1.5000000),
        (5, 6, -14.0000000),
        (5, 7, 9.9373145),
        (5, 8, 9.9373145),
        (6, 7, 9.9373145),
        (6, 8, 9.9373145),
        (7, 8, -14.0000000),
    ]


def test_molecule_b_imports_the_merged_block(imported):
    """subsystem=1 gives block 1 (`merged`), not the frozen-counter chimera.

    The chimera is 13 spins labelled 'Atom 20'..'Atom 26' followed by
    'Atom 21'..'Atom 26', carrying sub_matrix_2's four couplings.
    """
    sys_, inter = imported['molecule_b']

    assert sys_['labels'] == [
        'Atom 14',
        'Atom 15',
        'Atom 16',
        'Atom 17',
        'Atom 18',
        'Atom 19',
        'Atom 20',
        'Atom 21',
        'Atom 22',
        'Atom 23',
        'Atom 24',
        'Atom 25',
        'Atom 26',
    ]

    assert inter['zeeman']['scalar'] == [
        1.49275,
        1.49275,
        1.49275,
        1.49275,
        1.49275,
        1.49275,
        6.93530,
        7.15550,
        7.29510,
        3.10383,
        3.10383,
        4.13448,
        4.13448,
    ]

    assert _nonzeros(inter['coupling']['scalar']) == [
        (1, 2, -14.0000000),
        (1, 3, -14.0000000),
        (2, 3, -14.0000000),
        (4, 5, -14.0000000),
        (4, 6, -14.0000000),
        (5, 6, -14.0000000),
        (7, 8, 7.8796692),
        (7, 9, 7.8796692),
        (10, 11, -14.0000000),
        (12, 13, -14.0000000),
    ]


def test_molecule_c_imports_the_merged_block(imported):
    """subsystem=1 gives block 1 (`merged`) -- 14 spins and 15 couplings.

    The frozen-counter chimera is 14 spins with labels 9-14 duplicating 3-8, carrying
    sub_matrix_2's nine couplings.
    """
    sys_, inter = imported['molecule_c']

    assert sys_['labels'] == [
        'Atom 16',
        'Atom 17',
        'Atom 18',
        'Atom 19',
        'Atom 20',
        'Atom 21',
        'Atom 22',
        'Atom 23',
        'Atom 24',
        'Atom 25',
        'Atom 26',
        'Atom 27',
        'Atom 28',
        'Atom 29',
    ]

    assert _nonzeros(inter['coupling']['scalar']) == [
        (1, 2, -14.0000000),
        (1, 3, -14.0000000),
        (2, 3, -14.0000000),
        (4, 5, -14.0000000),
        (4, 6, -14.0000000),
        (5, 6, -14.0000000),
        (7, 8, -14.0000000),
        (7, 9, -14.0000000),
        (7, 14, 6.2743041),
        (8, 9, -14.0000000),
        (8, 14, 6.2743041),
        (9, 14, 6.2743041),
        (12, 13, -14.7015381),
        (12, 14, 6.2056479),
        (13, 14, 6.2056479),
    ]


# ------------------------------------------------------ selecting other blocks


def test_subsystem_two_selects_exactly_the_second_block():
    """molecule_b with subsystem=2 gives sub_matrix_1 alone: 6 spins.

    This is the sharpest discriminator of the two control flows. Under the
    frozen-counter flow block 1 is skipped, block 2 matches, and block 3 then
    matches as well and overwrites it -- giving 7 spins labelled
    'Atom 20'..'Atom 26' with sub_matrix_2's four couplings.
    """
    sys_, inter = gissmo2spinach(str(_xml('molecule_b')), 2)

    assert sys_['labels'] == ['Atom 14', 'Atom 15', 'Atom 16', 'Atom 17', 'Atom 18', 'Atom 19']
    assert inter['zeeman']['scalar'] == [1.49275, 1.49275, 1.49275, 1.49275, 1.49275, 1.49275]
    assert len(sys_['isotopes']) == 6

    assert _nonzeros(inter['coupling']['scalar']) == [
        (1, 2, -14.0000000),
        (1, 3, -14.0000000),
        (2, 3, -14.0000000),
        (4, 5, -14.0000000),
        (4, 6, -14.0000000),
        (5, 6, -14.0000000),
    ]


def test_subsystem_three_selects_exactly_the_third_block():
    """molecule_b with subsystem=3 gives sub_matrix_2 alone: 7 spins.

    This is the one request the two control flows answer alike: under the
    frozen-counter flow blocks 1 and 2 are both skipped, the counter reaches 3,
    and block 3 is imported on its own -- the same answer. It is asserted so
    that the last block stays reachable and keeps its own content.
    """
    sys_, inter = gissmo2spinach(str(_xml('molecule_b')), 3)

    assert sys_['labels'] == [
        'Atom 20',
        'Atom 21',
        'Atom 22',
        'Atom 23',
        'Atom 24',
        'Atom 25',
        'Atom 26',
    ]

    assert _nonzeros(inter['coupling']['scalar']) == [
        (1, 2, 7.8796692),
        (1, 3, 7.8796692),
        (4, 5, -14.0000000),
        (6, 7, -14.0000000),
    ]


# ------------------------------------------------------------- scalar outputs


@pytest.mark.parametrize('name', _ALL)
def test_magnet_line_width_and_relaxation_fields(imported, name):
    """The non-spin-indexed outputs, which the subsystem selection must not touch."""
    sys_, inter = imported[name]

    # <field_strength> is 600.01 MHz in all three files: the field at which that is the proton's Larmor frequency
    _, gamma_1h, _ = spin('1H')
    assert sys_['magnet'] == pytest.approx(2 * np.pi * 600.01e6 / gamma_1h, rel=1e-10)

    # <lw> is 1 Hz in all three files -> pi rad/s.
    assert inter['damp_rate'] == pytest.approx(3.1415926536, rel=1e-10)

    assert inter['relaxation'] == ['damp']
    assert inter['rlx_keep'] == 'labframe'
    assert inter['equilibrium'] == 'zero'


@pytest.mark.parametrize('name', _ALL)
def test_the_imported_relaxation_fields_build_a_zeeman_liouv_generator(imported, name):
    """<lw> asks for 'labframe' retention, not 'diagonal'.

    relaxation() refuses 'diagonal' in zeeman-liouv, so with that value no
    imported system could be relaxed in that formalism. For pure damping the
    choice costs nothing: relaxation.m adds damping after the keep
    switch, where R is still the zero matrix, so the generator is -rate*(1-|U><U|)
    either way. The four imported fields are applied to a single proton to keep
    the build small.
    """
    sys_, inter = imported[name]
    fields = {key: inter[key] for key in ('relaxation', 'rlx_keep', 'equilibrium', 'damp_rate')}
    spin_system = create(
        {'magnet': sys_['magnet'], 'isotopes': ['1H'], 'output': 'hush'}, {'zeeman': {'scalar': [0.0]}, **fields}
    )
    spin_system = basis(spin_system, {'formalism': 'zeeman-liouv', 'approximation': 'none'})

    R = relaxation(spin_system)

    # relaxation() ends on clean_up to the rlx_zero grid, so the reference does too
    unit = unit_state(spin_system)
    expected = -inter['damp_rate'] * (unit_oper(spin_system) - unit @ unit.conj().T)
    expected = clean_up(spin_system, expected, spin_system['tols']['rlx_zero'])
    built = R.toarray() if sps.issparse(R) else np.asarray(R)
    expected = expected.toarray() if sps.issparse(expected) else np.asarray(expected)
    assert np.abs(built).max() > 1
    np.testing.assert_allclose(built, expected, rtol=0, atol=1e-12)


# ------------------------------------------------------------------- contract


@pytest.mark.parametrize('name', _ALL)
def test_returns_two_dicts(imported, name):
    """MATLAB's [sys,inter] becomes a Python 2-tuple of dicts."""
    result = imported[name]
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert all(isinstance(item, dict) for item in result)


def _gissmo_file(folder: Path, index_text: str) -> str:
    """A two-spin GISSMO file whose first spin, first shift and coupling source carry the index text given."""
    path = folder / 'indices.xml'
    path.write_text(
        '<spin_simulation><field_strength>600.01</field_strength><coupling_matrix><lw>1.0</lw><spin_names>'
        f'<spin index="{index_text}" name="H1"/><spin index="2" name="H2"/></spin_names><chemical_shifts_ppm>'
        f'<cs index="{index_text}" ppm="1.5"/><cs index="2" ppm="2.5"/></chemical_shifts_ppm><couplings_hz>'
        f'<coupling from_index="{index_text}" to_index="2" value="7.1"/></couplings_hz></coupling_matrix>'
        '</spin_simulation>'
    )
    return str(path)


# Index text MATLAB R2025b's str2double reads as 1, and which the import accepts
_READS_AS_ONE = ['1.0', '1.', '1e0', '1E0', '.1e1', '10e-1', '+1.0', ' 1.0 ', ',1', '1,', '1,.0', '1.0,0', '1.,0']


@pytest.mark.parametrize('index_text', _READS_AS_ONE)
def test_a_whole_number_in_any_spelling_is_an_index(tmp_path, index_text):
    """The same file with the index written 1 is the control: every output agrees."""
    control_sys, control_inter = gissmo2spinach(_gissmo_file(tmp_path, '1'))
    sys_out, inter = gissmo2spinach(_gissmo_file(tmp_path, index_text))
    assert sys_out == control_sys
    assert inter == control_inter
    assert sys_out['labels'] == ['Atom H1', 'Atom H2']
    assert inter['zeeman']['scalar'] == [1.5, 2.5]
    assert inter['coupling']['scalar'] == [[0.0, 7.1], [0.0, 0.0]]


@pytest.mark.parametrize('index_text, index_value', [('1,0', 10), ('1,,0', 10), ('1,000', 1000), ('1e1,0', 10**10)])
def test_commas_are_thousands_separators(tmp_path, index_text, index_value):
    """str2double('1,0') is 10, and the arrays grow to it. The largest case is only read, not imported."""
    if index_value > 1000:
        assert gissmo_module._index_attribute(index_text) == index_value
        return
    sys_out, inter = gissmo2spinach(_gissmo_file(tmp_path, index_text))
    assert len(sys_out['labels']) == index_value
    assert sys_out['labels'][index_value - 1] == 'Atom H1'
    assert sys_out['labels'][1] == 'Atom H2'
    assert inter['zeeman']['scalar'][index_value - 1] == 1.5
    assert inter['coupling']['scalar'][index_value - 1][1] == 7.1


@pytest.mark.parametrize(
    'index_text',
    ['1.5', '0.0', '-1.0', '1d0', '1D0', '1+0i', '1i', 'NaN', 'Inf', 'x', '', '1 ,0', '1 0', '1e', '1.0.0'],
)
def test_anything_else_is_not_an_index(tmp_path, index_text):
    """What str2double makes of these cannot index a cell in MATLAB R2025b."""
    with pytest.raises(ValueError) as caught:
        gissmo2spinach(_gissmo_file(tmp_path, index_text))
    assert str(caught.value) == 'Array indices must be positive integers or logical values.'


def test_the_text_int_read_reads_as_it_did(tmp_path):
    """Five spellings int() reads give what int() gives."""
    assert [gissmo_module._index_attribute(text) for text in ('1', '01', '+1', ' 1 ', '12')] == [1, 1, 1, 1, 12]


def test_missing_file_is_rejected():
    """_grumble raises rather than letting ElementTree produce the error."""
    with pytest.raises(ValueError, match='not found'):
        gissmo2spinach(str(_XML_DIR / 'no_such_molecule.xml'), 1)


def test_subsystem_beyond_the_last_block_raises():
    """Selecting a block that does not exist leaves the essential data unset.

    molecule_a.xml has one <coupling_matrix>, so subsystem=2 never matches,
    nothing is imported, and MATLAB reaches the same combined error via
    ~(magnet&&lw&&shifts&&jc).
    """
    with pytest.raises(ValueError, match='essential information is missing'):
        gissmo2spinach(str(_xml('molecule_a')), 2)
