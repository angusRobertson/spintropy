"""Tests for kernel/utilities/polinfo.py.

The expected diagrams were printed by MATLAB R2025b for polinfo(polyadic({{opium(3,1),speye(2)}})) and
polinfo(prefix(ones(3,2),polyadic({{speye(2)}}))).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic, polinfo
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.suffix import suffix


def test_an_opium_core_prints_its_own_size(capsys):
    """An opium core is 'opium  k [NxN]' and the header size is the product of the core sizes."""
    polinfo(Polyadic([[Opium(3, 1), sps.eye(2, format='csc')]]))
    assert capsys.readouterr().out.splitlines() == [
        'polyadic [6x6]',
        '    kron 1',
        '        opium  1 [3x3]',
        '        matrix 2 [2x2]',
    ]


def test_a_prefix_is_printed_and_sets_the_row_count(capsys):
    """The prefix section lists the prefix matrices, and the header size runs from the prefix."""
    polinfo(prefix(np.ones((3, 2)), Polyadic([[sps.eye(2, format='csc')]])))
    assert capsys.readouterr().out.splitlines() == [
        'polyadic [3x2]',
        '    prefix:',
        '        matrix 1 [3x2]',
        '    kron 1',
        '        matrix 1 [2x2]',
    ]


def test_a_suffix_is_printed_and_sets_the_column_count(capsys):
    """The suffix section lists the suffix matrices, which the .m indents by four spaces."""
    polinfo(suffix(Polyadic([[sps.eye(2, format='csc')]]), np.ones((2, 5))))
    assert capsys.readouterr().out.splitlines() == [
        'polyadic [2x5]',
        '    kron 1',
        '        matrix 1 [2x2]',
        '    suffix:',
        '    matrix 1 [2x5]',
    ]


def test_a_nested_polyadic_core_is_recursed_into(capsys):
    """A polyadic inside a kron term is described one level deeper, under its own label."""
    inner = Polyadic([[sps.eye(2, format='csc'), Opium(3, 1)]])
    polinfo(Polyadic([[inner, sps.eye(2, format='csc')]]))
    assert capsys.readouterr().out.splitlines() == [
        'polyadic [12x12]',
        '    kron 1',
        '        polyad 1 [6x6]',
        '            kron 1',
        '                matrix 1 [2x2]',
        '                opium  2 [3x3]',
        '        matrix 2 [2x2]',
    ]


def test_what_matlab_printed_for_a_nested_polyadic(capsys):
    """MATLAB R2025b:polinfo(polyadic({{polyadic({{speye(2)}}),speye(3)}}))."""
    polinfo(Polyadic([[Polyadic([[sps.eye(2, format='csc')]]), sps.eye(3, format='csc')]]))
    assert capsys.readouterr().out.splitlines() == [
        'polyadic [6x6]',
        '    kron 1',
        '        polyad 1 [2x2]',
        '            kron 1',
        '                matrix 1 [2x2]',
        '        matrix 2 [3x3]',
    ]


def test_what_matlab_printed_for_a_suffix(capsys):
    """MATLAB R2025b:polinfo(suffix(polyadic({{speye(2)}}),ones(2,3))); a suffix indents by four."""
    polinfo(suffix(Polyadic([[sps.eye(2, format='csc')]]), np.ones((2, 3))))
    assert capsys.readouterr().out.splitlines() == [
        'polyadic [2x3]',
        '    kron 1',
        '        matrix 1 [2x2]',
        '    suffix:',
        '    matrix 1 [2x3]',
    ]


def test_what_matlab_printed_for_a_polyadic_prefix(capsys):
    """MATLAB R2025b:polinfo(prefix(polyadic({{speye(2)}}),polyadic({{speye(2)}})))."""
    polinfo(prefix(Polyadic([[sps.eye(2, format='csc')]]), Polyadic([[sps.eye(2, format='csc')]])))
    assert capsys.readouterr().out.splitlines() == [
        'polyadic [2x2]',
        '    prefix:',
        '        polyad 1 [2x2]',
        '            kron 1',
        '                matrix 1 [2x2]',
        '    kron 1',
        '        matrix 1 [2x2]',
    ]


@pytest.mark.parametrize(
    'not_a_polyadic',
    [
        pytest.param(np.ones((2, 2)), id='dense'),
        pytest.param(sps.eye(2, format='csc'), id='sparse'),
        pytest.param({'cores': [[sps.eye(2, format='csc')]]}, id='dict-with-cores'),
        pytest.param(Opium(3, 1), id='opium'),
    ],
)
def test_anything_but_a_polyadic_is_refused(capsys, not_a_polyadic):
    """MATLAB R2025b:polinfo(ones(2)) and polinfo(struct('cores',...)) raise this message."""
    with pytest.raises(ValueError) as refusal:
        polinfo(not_a_polyadic)
    assert str(refusal.value) == 'p must be a polyadic object.'
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize(
    'level',
    [
        pytest.param(-1, id='negative'),
        pytest.param(1.5, id='fractional'),
        pytest.param([1, 2], id='two-elements'),
        pytest.param('a', id='character'),
        pytest.param(1j, id='imaginary'),
        pytest.param(True, id='logical'),
    ],
)
def test_a_level_that_is_not_a_non_negative_integer_is_refused(level):
    """The .m's second clause: numeric, real, scalar, at least zero and whole."""
    with pytest.raises(ValueError) as refusal:
        polinfo(Polyadic([[sps.eye(2, format='csc')]]), level)
    assert str(refusal.value) == 'level must be a non-negative integer.'


def test_a_label_that_is_not_text_is_refused():
    """The .m's third clause."""
    with pytest.raises(ValueError) as refusal:
        polinfo(Polyadic([[sps.eye(2, format='csc')]]), 1, 2)
    assert str(refusal.value) == 'label must be a character string.'


@pytest.mark.parametrize(
    'level', [1, 1.0, np.int64(1), np.array([1])], ids=['int', 'whole-float', 'numpy-int', 'array']
)
def test_every_form_of_a_whole_level_indents_alike(capsys, level):
    """A whole level of any numeric form is the same level, as MATLAB holds them all as one double."""
    polinfo(Polyadic([[sps.eye(2, format='csc')]]), level, 'labelled')
    assert capsys.readouterr().out.splitlines() == [
        '    labelled [2x2]',
        '        kron 1',
        '            matrix 1 [2x2]',
    ]


@pytest.mark.parametrize(
    'level',
    [pytest.param([], id='empty'), pytest.param(np.nan, id='nan'), pytest.param(np.inf, id='inf')],
)
def test_a_level_of_no_whole_value_is_refused_and_nothing_prints(capsys, level):
    """MATLAB R2025b:polinfo(p,[]), polinfo(p,NaN) and polinfo(p,Inf) raise this message."""
    with pytest.raises(ValueError) as refusal:
        polinfo(Polyadic([[sps.eye(2, format='csc')]]), level)
    assert str(refusal.value) == 'level must be a non-negative integer.'
    assert capsys.readouterr().out == ''


def test_an_empty_first_argument_is_refused():
    """MATLAB R2025b:polinfo([]) raises this message."""
    with pytest.raises(ValueError) as refusal:
        polinfo([])
    assert str(refusal.value) == 'p must be a polyadic object.'


def test_matrix_cores_print_as_they_did(capsys):
    """A polyadic of plain matrices, which worked before, prints the same."""
    polinfo(Polyadic([[sps.eye(2, format='csc'), sps.csc_matrix(np.array([[1.0]]))]]), 1, 'labelled')
    assert capsys.readouterr().out.splitlines() == [
        '    labelled [2x2]',
        '        kron 1',
        '            matrix 1 [2x2]',
        '            matrix 2 [1x1]',
    ]


def _implicit_core():
    """An implicit core of a complex 2x3 matrix."""
    matrix = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])
    return {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': [2, 3]}


def test_what_matlab_printed_for_an_implicit_core(capsys):
    """polinfo(polyadic({{core}})), with core an implicit core of a 2x3 matrix: the handle line carries the
    stored dimensions."""
    polinfo(Polyadic([[_implicit_core()]]))
    assert capsys.readouterr().out == 'polyadic [2x3]\n    kron 1\n        handle 1 [2x3]\n'


def test_what_matlab_printed_for_an_implicit_core_under_a_prefix(capsys):
    """polinfo(prefix(sparse(2*eye(4)),p),0,'implicit'), with p=polyadic({{core,B},{C,D}}), B and C 2x2 and D 2x3."""
    p = Polyadic([[_implicit_core(), np.ones((2, 2))], [np.ones((2, 2)), np.ones((2, 3))]])
    polinfo(prefix(sps.csc_matrix(2 * np.eye(4)), p), 0, 'implicit')
    assert capsys.readouterr().out == (
        'implicit [4x6]\n'
        '    prefix:\n'
        '        matrix 1 [4x4]\n'
        '    kron 1\n'
        '        handle 1 [2x3]\n'
        '        matrix 2 [2x2]\n'
        '    kron 2\n'
        '        matrix 1 [2x2]\n'
        '        matrix 2 [2x3]\n'
    )


def test_a_handle_in_a_later_place_prints_its_own_number_and_dimensions(capsys):
    """The number is the core's place in its term, and the dimensions are the ones stored for that place."""
    polinfo(Polyadic([[np.ones((4, 4)), Opium(2, 1), _implicit_core()]]))
    assert capsys.readouterr().out.splitlines() == [
        'polyadic [16x24]',
        '    kron 1',
        '        matrix 1 [4x4]',
        '        opium  2 [2x2]',
        '        handle 3 [2x3]',
    ]
