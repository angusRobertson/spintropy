"""
Tests the magres file parser on the CASTEP files bundled with the
examples and on small synthetic files. Syntax:

    test_c2spinach()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks that tensors are attached to atoms by label and
index rather than by the order of the records, that the glued
label and index tokens CASTEP prints for three-digit indices are
resolved, that isc records become K-couplings in gparse units,
and that malformed or ambiguous files are refused.

Translated from test_c2spinach.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from spintropy import c2spinach
from spintropy.demodata import demodata_path
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_c2spinach(tmp_path_factory: pytest.TempPathFactory) -> None:
    """magnetic parameters are read from magres files and attached to the correct atoms."""

    # Perchlorate, 248 atoms with glued label and index tokens
    # DIV: a8f78ee2c796d3336dc768
    props = c2spinach(demodata_path('magres', 'perchlorate.magres'))
    test_true(
        'atom count',
        props['natoms'] == 248,
        'the atom records set the length of every per-atom output',
    )
    test_true(
        'complete tensor lists',
        all(not _isempty(tensor) for tensor in props['cst']) and all(not _isempty(tensor) for tensor in props['efg']),
        'every atom, including those with glued records, receives its tensors',
    )
    test_close(
        'glued record value',
        props['cst'][99][0, 0],
        26.187706893612472,
        1e-12,
        1e-12,
        'the record "ms H100" lands on atom H 100',
    )

    # Synthetic file with reordered and partial records, a zero-padded index,
    # angle bracket tags, comments, and glued isc endpoints
    # DIV: 04f548fe73be602a41cc23
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('c2spinach')
    file_handle, file_name = tempfile.mkstemp(suffix='.magres', dir=scratch_root)
    os.close(file_handle)
    with open(file_name, 'w') as file_id:
        file_id.write(
            ''.join(
                line + '\n'
                for line in [
                    '#$magres-abinitio-v1.0',
                    '<atoms>',
                    'units atom Angstrom',
                    'atom H H 001 0.0 0.0 0.0 # first',
                    'atom C C1 1 1.0 0.0 0.0',
                    'atom N N 100 0.0 1.0 0.0',
                    '</atoms>',
                    '<magres>',
                    'units ms ppm',
                    'ms N100 30 0 0 0 30 0 0 0 30',
                    'ms H 1 10 1 2 3 10 4 5 6 10',
                    'units isc 10^19.T^2.J^-1',
                    'isc C1 1 N100 3 0 0 0 3 0 0 0 3',
                    'isc N100 C1 1 6 0 0 0 6 0 0 0 6',
                    'isc N100 N100 1 0 0 0 1 0 0 0 1',
                    '</magres>',
                ]
            )
        )
    props = c2spinach(file_name)
    os.remove(file_name)
    test_true(
        'record order',
        np.array_equal(props['cst'][2], 30 * np.eye(3)) and _isempty(props['cst'][1]),
        'tensors follow the atom label and index, not the order of the records',
    )
    test_true(
        'zero padded index',
        np.array_equal(props['cst'][0], np.array([[10, 1, 2], [3, 10, 4], [5, 6, 10]])),
        'the printed component order is kept and the index 001 matches the index 1',
    )
    k_factor = 1e19 * (5.0507837461e-27) ** 2 / 6.62607015e-34
    test_close(
        'averaged K-coupling',
        props['k_couplings'][1, 2],
        4.5 * k_factor,
        1e-9,
        1e-9,
        'the isotropic parts of K(A,B) and K(B,A) are averaged and scaled into gparse units',
    )
    test_true(
        'no self-coupling',
        bool(np.all(np.diag(props['k_couplings']) == 0)),
        'self-coupling records do not reach the diagonal',
    )

    # Ambiguous glued token: label C1 index 1 and label C index 11
    with open(file_name, 'w') as file_id:
        file_id.write(
            ''.join(
                line + '\n'
                for line in [
                    '[atoms]',
                    'atom C C1 1 0 0 0',
                    'atom C C 11 1 0 0',
                    '[/atoms]',
                    '[magres]',
                    'ms C11 1 0 0 0 1 0 0 0 1',
                    '[/magres]',
                ]
            )
        )
    try:
        c2spinach(file_name)
        refused = False
    except Exception as err:
        refused = 'exactly one atom' in str(err)
    os.remove(file_name)
    test_true(
        'ambiguous glued record',
        refused,
        'a glued token that fits two atoms is an error, not a guess',
    )


def _isempty(value: object) -> bool:
    """True for an empty slot of the per-atom lists c2spinach returns.

    Parameters
    ----------
    value : object
        Contents of one per-atom slot: a 3x3 tensor for an atom whose
        record the file carries, and an empty slot for one it does not.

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
