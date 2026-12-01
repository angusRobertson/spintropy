"""
Tests powder averaging against explicit weighted summation. Syntax:

    test_ctx_powder_average()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test asks powder() for individual orientation traces and checks that
the default powder average is the same weighted sum.

Translated from test_ctx_powder_average.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import pytest

from spintropy import acquire, powder, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_ctx_powder_average():
    """powder() must sum orientation outputs with grid weights."""

    # Build a one-spin anisotropic Liouville-space system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'eigs': [[-2, -2, 4]], 'euler': [[0, 0, 0]]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    bas['projections'] = [+1]
    spin_system = test_spin_system(sys, inter, bas)

    # Set up a tiny powder acquisition
    parameters = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 2000
    parameters['npoints'] = 3
    parameters['grid'] = 'leb_2ang_rank_5'
    parameters['serial'] = True
    parameters['verbose'] = 0

    # Run the averaged powder calculation
    # DIV: 4de09bf025d599b32cfc1a
    fid_avg = powder(spin_system, acquire, parameters, 'nmr')
    sph_grid = parameters['sph_grid']

    # Run the per-orientation powder calculation
    parameters['sum_up'] = False
    fid_cells = powder(spin_system, acquire, parameters, 'nmr')

    # Assemble the independent weighted sum
    # DIV: 7e231d89ee6c1ad7c22da1
    weights = sph_grid['weights'].ravel(order='F')
    fid_ref = weights[0] * fid_cells[0]
    for n in range(1, len(fid_cells)):
        fid_ref = fid_ref + weights[n] * fid_cells[n]

    # Check the powder average accumulation path
    test_close(
        'weighted powder sum',
        fid_avg,
        fid_ref,
        1e-12,
        1e-12,
        'the powder average must equal the explicit grid-weighted sum of all orientations',
    )
