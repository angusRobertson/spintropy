"""
Builds a small quiet Spinach spin system for tests. Syntax:

    spin_system = test_spin_system(sys, inter, bas)

Parameters:

    sys          - Spinach system specification

    inter        - Spinach interaction specification

    bas          - Spinach basis specification

Outputs:

    spin_system  - Spinach spin system object

Translated from test_spin_system.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

from spintropy.kernel.basis import basis
from spintropy.kernel.create import create


def test_spin_system(sys: dict[str, Any], inter: dict[str, Any], bas: dict[str, Any]) -> dict[str, Any]:
    """Build a quiet spin system and its basis, the way the physics tests do.

    Parameters
    ----------
    sys : dict
        Spinach system specification.

    inter : dict
        Spinach interaction specification.

    bas : dict
        Spinach basis specification.

    Returns
    -------
    dict
        The spin system object, with its basis set.
    """

    # Apply quiet settings used by regression tests
    sys = dict(sys)
    sys['output'] = 'hush'
    if 'disable' in sys:
        sys['disable'] = sorted(set(sys['disable']) | {'hygiene'})
    else:
        sys['disable'] = ['hygiene']
    sys['parallel'] = ['local', 1]
    sys['parprops'] = []

    # Build the Spinach object and basis
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    return spin_system


# Not a test: see the note on test_close.__test__.
test_spin_system.__test__ = False
