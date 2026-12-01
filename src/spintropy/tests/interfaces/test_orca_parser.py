"""
Tests the ORCA log parser on the logs bundled with the examples. Syntax:

    test_orca_parser()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks version detection, the mapping of ORCA's zero-based
and incompletely printed nucleus numbering onto the atoms of the
coordinate table, and the numerical values of the g-tensor and of
the hyperfine tensors against the quantities that ORCA itself
prints separately in the same logs.

Translated from test_orca_parser.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import gauss2mhz, oparse
from spintropy.demodata import demodata_path
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_orca_parser():
    """magnetic parameters are read from ORCA logs and attached to the correct atoms."""

    # Methyl radical, a vacuum DFT calculation with a g-tensor and hyperfines
    # DIV: ed7371ba1abaad7dda8ffd
    props = oparse(demodata_path('gaussian', 'orca_methyl_radical.out'))
    # GAP: 4864f59ae8cca0dfded0a7
    test_true(
        'version detection',
        props['orca_version'] == '4.1.1',
        'the parser branch is chosen from the ORCA version banner',
    )
    test_close(
        'methyl radical g-tensor',
        props['g_tensor']['matrix'][0, 0],
        2.0022269,
        1e-7,
        1e-7,
        'the g-matrix is read from the electronic g-matrix section',
    )

    # The first proton is the second atom of the coordinate table
    proton_hfc = gauss2mhz(props['hfc']['full']['matrix'][1])
    test_close(
        'methyl radical hyperfine',
        np.trace(proton_hfc) / 3,
        -65.1341,
        1e-4,
        1e-4,
        'the isotropic hyperfine coupling matches the A(iso) printed by ORCA',
    )

    # Copper porphyrin, hyperfine tensors printed for the protons only
    props = oparse(demodata_path('gaussian', 'porphyrine.out'))
    # GAP: 1ceb0f3d9d2945af1b78f4
    tensor_atoms = np.flatnonzero([not _isempty(hfc_tensor) for hfc_tensor in props['hfc']['full']['matrix']])
    proton_atoms = np.flatnonzero([symbol == 'H' for symbol in props['symbols']])
    test_true(
        'skipped nucleus numbering',
        np.array_equal(tensor_atoms, proton_atoms),
        'ORCA numbers printed nuclei from zero and skips the ones it was not asked about',
    )
    test_true(
        'atom count',
        props['natoms'] == 37,
        'the coordinate table sets the length of every per-atom output',
    )


def _isempty(value: object) -> bool:
    """True for an empty slot of the per-atom lists oparse returns.

    Parameters
    ----------
    value : object
        Contents of one per-atom slot: a 3x3 tensor for a nucleus whose
        parameters ORCA printed, and an empty slot for one it skipped.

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
