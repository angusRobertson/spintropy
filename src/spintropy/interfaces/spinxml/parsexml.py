"""
Converts an XML file into a Python dictionary structure. Syntax:

    xml = parsexml(filename)

This function is called by x2spinach() during import
of SpinXML files. Direct calls are discouraged.

Parameters:

    filename - a string with the XML file name

Outputs:

    xml      - the document's top-level nodes, each a dict with
               keys 'name', 'attributes', 'data' and 'children':
               one dict for a document with one top-level node,
               and a list of dicts for several. The text and the
               comments of an element are children of it, named
               '#text' and '#comment', and hold their words under
               'data'; the 'data' of an element is empty

Translated from parsexml.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=parsexml.m

"""

from __future__ import annotations

import os
from typing import Any
from xml.dom import Node, minidom
from xml.parsers.expat import ExpatError


def parsexml(filename: str) -> Any:
    """Parses an XML file into a nested dict structure."""

    # Check consistency
    _grumble(filename)

    # Read the file
    try:
        tree = minidom.parse(filename)
    except ExpatError:
        raise RuntimeError(f'could not read XML file {filename}.')

    # Parse child nodes
    try:
        xml = _parse_child_nodes(tree)
    except Exception:
        raise RuntimeError(f'could not parse XML file {filename}.')

    # A one-element struct array is the struct itself
    return xml[0] if len(xml) == 1 else xml


def _parse_child_nodes(the_node: Node) -> list[dict]:
    """Parses the child nodes of an XML node into a list of dicts."""

    # Initialise children list
    children = []

    # Process each child node
    for child in the_node.childNodes:
        # Build structure from this node
        children.append(_make_struct_from_node(child))

    return children


def _make_struct_from_node(the_node: Node) -> dict:
    """Creates a dict structure from an XML node."""

    # Name the node: elements by tag, text and comments by a mark, the rest by class
    if the_node.nodeType == Node.ELEMENT_NODE:
        node_name = the_node.tagName
    elif the_node.nodeType == Node.TEXT_NODE:
        node_name = '#text'
    elif the_node.nodeType == Node.COMMENT_NODE:
        node_name = '#comment'
    else:
        node_name = type(the_node).__name__

    # An element's words live in its children
    if the_node.nodeType == Node.ELEMENT_NODE:
        node_data = ''
    else:
        node_data = getattr(the_node, 'data', '')

    # Build the node structure
    return {
        'name': node_name,
        'attributes': _parse_attributes(the_node),
        'data': node_data,
        'children': _parse_child_nodes(the_node),
    }


def _parse_attributes(the_node: Node) -> list[dict]:
    """Parses the attributes of an XML node into a list of dicts, in order of name."""

    # Initialise attributes list
    attributes: list[dict] = []

    # Only an element has attributes
    if the_node.nodeType != Node.ELEMENT_NODE:
        return attributes

    # Process each attribute
    for attr_name, attr_value in sorted(the_node.attributes.items()):
        attributes.append({'name': attr_name, 'value': attr_value})

    return attributes


def _grumble(filename: str) -> None:
    """Input validation for parsexml."""
    if not isinstance(filename, str) or len(filename) == 0:
        raise ValueError('filename must be a non-empty character string.')
    if not os.path.isfile(filename):
        raise ValueError('the file specified was not found.')
