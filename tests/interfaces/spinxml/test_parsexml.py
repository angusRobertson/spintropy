"""Tests for interfaces/spinxml/parsexml.py.

parsexml.m walks the document's children, so the answer is a struct array of the top-level nodes, and an element's
text and comments are child nodes of their own. Every structure below is what the .m returned in MATLAB R2025b,
with its `xmlread` call answered through `matlab.io.xml.dom.Parser`, for the same file.
"""

from __future__ import annotations

import importlib
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from spintropy.interfaces.spinxml.parsexml import parsexml

x2spinach_module = importlib.import_module('spintropy.interfaces.spinxml.x2spinach')

#: The repository scratch tier. `tmp_path` resolves under `/tmp`, which this repository forbids.
REPO_TMP = Path(__file__).resolve().parents[3] / 'tmp'


@pytest.fixture
def xml_file() -> Iterator[Any]:
    """Writes one XML file under the repository's tmp/ and gives its path."""

    REPO_TMP.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='parsexml-', dir=REPO_TMP) as scratch:

        def write(text: str) -> str:
            path = Path(scratch) / 'subject.xml'
            path.write_text(text)
            return str(path)

        yield write


def _node(name: str, data: str = '', children: list | None = None, attributes: list | None = None) -> dict:
    """One node, in the form parsexml.m builds with struct(...)."""

    return {'name': name, 'attributes': attributes or [], 'data': data, 'children': children or []}


def test_an_elements_text_is_a_child_of_it(xml_file):
    """data is '' on the element, and the text sits in a '#text' child, untrimmed."""

    xml = parsexml(xml_file('<spin_system><field>600.0</field></spin_system>'))
    assert xml == _node('spin_system', children=[_node('field', children=[_node('#text', '600.0')])])


def test_a_top_level_comment_makes_two_nodes(xml_file):
    """A 1x2 struct array: the comment, then the root."""

    assert parsexml(xml_file('<!-- c --><spin_system/>')) == [_node('#comment', ' c '), _node('spin_system')]


def test_text_comments_and_tails_keep_their_places(xml_file):
    """All of it, in document order and with its white space, and a comment after the root is a top-level node."""

    text = (
        '<?xml version="1.0"?>\n'
        '<root z="1" b="2" a="3">\n'
        '  lead<!-- mid --><kid q="7">text</kid>tail &amp; more<![CDATA[raw]]>\n'
        '  <?pi go?>\n'
        '</root>\n'
        '<!-- after -->\n'
    )
    root, comment = parsexml(xml_file(text))
    assert comment == _node('#comment', ' after ')
    assert root['name'] == 'root'
    assert root['data'] == ''
    assert root['attributes'] == [
        {'name': 'a', 'value': '3'},
        {'name': 'b', 'value': '2'},
        {'name': 'z', 'value': '1'},
    ]
    assert [(child['name'], child['data']) for child in root['children']] == [
        ('#text', '\n  lead'),
        ('#comment', ' mid '),
        ('kid', ''),
        ('#text', 'tail & more'),
        ('CDATASection', 'raw'),
        ('#text', '\n  '),
        ('ProcessingInstruction', 'go'),
        ('#text', '\n'),
    ]
    assert root['children'][2]['attributes'] == [{'name': 'q', 'value': '7'}]
    assert root['children'][2]['children'] == [_node('#text', 'text')]


def test_attributes_come_in_order_of_name(xml_file):
    """The .m gave a, b, c, z for attributes written b, z, a, c."""

    xml = parsexml(xml_file('<r b="1" z="2" a="3" c="4"/>'))
    assert [attribute['name'] for attribute in xml['attributes']] == ['a', 'b', 'c', 'z']


def test_a_file_that_does_not_parse_is_refused(xml_file):
    """The .m's own message, in parsexml's capitalisation."""

    with pytest.raises(RuntimeError, match='could not read XML file'):
        parsexml(xml_file('<unclosed>'))


@pytest.mark.parametrize('filename', [1, ''], ids=['not text', 'empty'])
def test_a_filename_that_is_not_text_is_refused(filename):
    """The .m's grumble."""

    untyped_call: Any = parsexml
    with pytest.raises(ValueError, match='filename must be a non-empty character string'):
        untyped_call(filename)


def test_a_file_that_is_not_there_is_refused():
    """The .m's grumble, for a name that exists on no disk."""

    with pytest.raises(ValueError, match='the file specified was not found'):
        parsexml(str(REPO_TMP / 'no-such-file.xml'))


#: A file with an entity, CDATA, nested elements, comments and text on both sides of each.
_LAID_OUT = (
    '<?xml version="1.0"?>\n'
    '<root b="2" a="1">\n'
    '  lead &amp; more<!-- one -->\n'
    '  <kid z="26" y="25">inner<grandkid/>tail of grandkid</kid>tail of kid\n'
    '  <![CDATA[<raw>]]>\n'
    '  <kid/>\n'
    '  <!-- two -->\n'
    '</root>\n'
)


def _words_of(node: dict) -> str:
    """The node's text, in document order, read off the nodes that carry it."""

    if node['name'] in ('#text', 'CDATASection'):
        return node['data']
    return ''.join(_words_of(child) for child in node['children'])


def _assert_same_elements(node: dict, element: ET.Element) -> None:
    """The element nodes of the answer, against ElementTree's tree of the same file."""

    assert node['name'] == element.tag
    assert {attribute['name']: attribute['value'] for attribute in node['attributes']} == element.attrib
    assert [attribute['name'] for attribute in node['attributes']] == sorted(element.attrib)
    assert node['data'] == ''
    tags = [
        child for child in node['children'] if not child['name'].startswith('#') and child['name'] != 'CDATASection'
    ]
    assert len(tags) == len(element)
    for child, element_child in zip(tags, element):
        _assert_same_elements(child, element_child)


def test_the_tree_holds_what_another_parser_reads_in_the_file(xml_file):
    """No text, element or attribute is lost or moved, measured against ElementTree, not parsexml's walk."""

    root = parsexml(xml_file(_LAID_OUT))
    element = ET.fromstring(_LAID_OUT)
    assert _words_of(root) == ''.join(element.itertext())
    _assert_same_elements(root, element)


def test_each_comment_stays_a_node_where_the_file_has_it(xml_file):
    """ElementTree drops comments by default, so the count comes from its comment-keeping builder."""

    root = parsexml(xml_file(_LAID_OUT))
    kept = ET.fromstring(_LAID_OUT, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    assert [child['data'] for child in root['children'] if child['name'] == '#comment'] == [
        child.text for child in kept if child.tag is ET.Comment
    ]


def test_x2spinach_refuses_a_file_with_a_top_level_comment(xml_file):
    """Two top-level nodes are a list, and x2spinach.m's xml.children raised 'Bad subscripting index.' on them."""

    with pytest.raises(TypeError):
        x2spinach_module.x2spinach(xml_file('<!-- top --><spin_system/>'), [])


def test_x2spinach_reads_a_laid_out_file_as_it_read_a_flat_one(xml_file):
    """White space between the elements becomes '#text' children, and x2spinach goes by name, as its .m does."""

    flat = (
        '<spin_system><spin id="1" isotope="1H"><coordinates x="0" y="0" z="0"/></spin>'
        '<interaction kind="shift" id="1" units="ppm" spin_a="1">'
        '<tensor xx="1" xy="0" xz="0" yx="0" yy="2" yz="0" zx="0" zy="0" zz="3"/>'
        '<orientation><angle_axis><angle phi="0.5"/><axis x="0" y="1" z="0"/></angle_axis></orientation>'
        '</interaction></spin_system>'
    )
    laid_out = flat.replace('><', '>\n  <')
    sys_flat, inter_flat = x2spinach_module.x2spinach(xml_file(flat), [])
    sys_laid_out, inter_laid_out = x2spinach_module.x2spinach(xml_file(laid_out), [])
    assert sys_flat['isotopes'] == ['1H']
    np.testing.assert_equal(sys_laid_out, sys_flat)
    np.testing.assert_equal(inter_laid_out, inter_flat)
