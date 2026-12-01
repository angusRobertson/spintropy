"""
Tests conservation in two-site chemical exchange. Syntax:

    test_chemical_exchange_conservation()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test builds a symmetric two-site exchange model and checks that the
kinetics generator conserves the total population over the two sites.

Translated from test_chemical_exchange_conservation.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from spintropy import kinetics
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_chemical_exchange_conservation():
    """closed two-site exchange must conserve total spin population."""

    # Build a symmetric two-site exchange system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H', '1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    inter['chem'] = {}
    inter['chem']['parts'] = [[0], [1]]
    inter['chem']['rates'] = np.array([[-3, 3], [3, -3]], dtype=float)
    inter['chem']['concs'] = [1, 1]
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Build the kinetics generator
    K = kinetics(spin_system)

    # Closed Markov kinetics conserve total population by zero column sums
    # DIV: d325276a350b117322fd83
    col_sums = np.sum(K.toarray(), axis=0)
    test_close(
        'zero column sums',
        col_sums,
        np.zeros(col_sums.shape),
        1e-15,
        1e-15,
        'probability leaving each site must enter the other site',
    )
