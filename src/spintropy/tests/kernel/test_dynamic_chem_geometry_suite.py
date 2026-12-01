"""
Tests deterministic chemistry and geometry utility helpers. Syntax:

    test_dynamic_chem_geometry_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks lattice construction, geometric measurements, coupling
extraction, chemical shifts, nearest-neighbour lookup, and tensor helpers.

Translated from test_dynamic_chem_geometry_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import (
    chemshifts,
    cubic_lattice,
    dihedral,
    get_coupling,
    gtensorof,
    nearest_spin,
    offsetof,
    shift_iso,
    spin,
    which_subst,
    xyz2pd,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_chem_geometry_suite():
    """small chemistry and geometry helpers must preserve exact coordinate, tensor, and metadata formulae."""

    # Build a small spin-system descriptor for metadata helpers
    spin_system = local_geometry_spin_system()

    # Check simple cubic lattice construction and periodic vectors
    sys, inter = cubic_lattice('13C', 2, 2)
    test_true(
        'cubic_lattice isotope count',
        len(sys['isotopes']) == 8 and all(isotope == '13C' for isotope in sys['isotopes']),
        'a 2x2x2 cubic lattice must produce eight identical isotope entries',
    )
    # DIV: 1577b48a2a6685889c0846
    test_close(
        'cubic_lattice coordinate order',
        inter['coordinates'][1],
        np.array([0.0, 0.0, 2.0]),
        1e-15,
        1e-15,
        'sub2ind ordering places the second atom one spacing along the z coordinate',
    )
    test_true(
        'cubic_lattice pbc vectors',
        len(inter['pbc']) == 3
        and np.array_equal(inter['pbc'][0], np.array([4.0, 0.0, 0.0]))
        and np.array_equal(inter['pbc'][1], np.array([0.0, 4.0, 0.0]))
        and np.array_equal(inter['pbc'][2], np.array([0.0, 0.0, 4.0])),
        'periodic boundary vectors must be spacing times the number of periods',
    )

    # Check a signed right-angle dihedral from four Cartesian points
    phi = dihedral(
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 1.0, 1.0]),
    )
    test_close(
        'dihedral right angle',
        phi,
        -90,
        1e-12,
        1e-12,
        'the selected A-B-C-D geometry has a minus ninety-degree torsion in Spinach convention',
    )

    # Check Cartesian point-cloud binning on a regular grid
    coords = np.array([[0.25, 0.25, 0.25], [0.75, 0.25, 0.25], [1.5, 0.5, 0.5]])
    density = xyz2pd(coords, np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0]), 2, 2, 2)
    density_ref = np.zeros((2, 2, 2))
    density_ref[0, 0, 0] = 1
    density_ref[1, 0, 0] = 1
    test_close(
        'xyz2pd interior bins',
        density,
        density_ref,
        1e-15,
        1e-15,
        'two in-range points must be counted in their x-axis bins and the out-of-range point discarded',
    )

    # Check nearest-neighbour lookup by Cartesian coordinate distance
    # DIV: 8b6b5763e9b3a48bc6ffb0
    spin_idx, dist = nearest_spin(spin_system, 0)
    test_close(
        'nearest_spin index',
        spin_idx,
        2,
        1e-15,
        1e-15,
        'spin three is the nearest neighbour of spin one in the fixture coordinates',
    )
    test_close(
        'nearest_spin distance',
        dist,
        0.5,
        1e-15,
        1e-15,
        'the nearest-neighbour distance is one half Angstrom',
    )

    # Check chemical-substance ownership lookup
    test_close(
        'which_subst first part',
        which_subst(spin_system, [0, 1]),
        0,
        1e-15,
        1e-15,
        'spins one and two both belong to the first chemical part',
    )
    test_close(
        'which_subst second part',
        which_subst(spin_system, 2),
        1,
        1e-15,
        1e-15,
        'spin three belongs to the second chemical part',
    )

    # Check coupling extraction from forward and backward tensor entries
    coupling = get_coupling(spin_system, 0, 1)
    test_close(
        'get_coupling sum',
        coupling,
        np.diag([5.0, 7.0, 9.0]),
        1e-15,
        1e-15,
        'get_coupling must add the forward and backward coupling tensor cells',
    )

    # Check chemical shifts and Zeeman offsets from isotropic tensor parts
    cs_ppm, cs_hz = chemshifts(spin_system)
    test_close(
        'chemshifts ppm',
        np.array([cs_ppm[0], cs_ppm[1], cs_ppm[2]]),
        np.array([1.0, 2.0, 0.0]),
        1e-9,
        1e-12,
        'ppm shifts are one million times isotropic offsets divided by base frequencies',
    )
    test_close(
        'chemshifts hertz',
        np.array([cs_hz[0], cs_hz[1], cs_hz[2]]),
        np.array([-100.0, -50.0, 0.0]),
        1e-7,
        1e-12,
        'hertz shifts are minus isotropic angular offsets divided by 2*pi',
    )
    test_close(
        'offsetof spin one',
        offsetof(spin_system, 0),
        -100,
        1e-7,
        1e-12,
        'offsetof returns the same hertz offset for an individual spin',
    )

    # Check g-tensor extraction from the stored Zeeman scaling tensor
    spin_system['inter']['zeeman']['ddscal'][0] = 2 * np.eye(3)
    g_ref = (
        -spin_system['inter']['zeeman']['ddscal'][0]
        * spin_system['inter']['gammas'][0]
        * spin_system['tols']['hbar']
        / spin_system['tols']['muB']
    )
    test_close(
        'gtensorof stored tensor',
        gtensorof(spin_system, 0),
        g_ref,
        1e-15,
        1e-15,
        'gtensorof must apply the documented gamma*hbar/muB scaling to ddscal',
    )

    # Check replacement of isotropic tensor components without changing anisotropy
    input_tensors = [np.diag([1.0, 2.0, 6.0]), np.eye(3)]
    shifted = shift_iso(input_tensors, 0, 10)
    test_close(
        'shift_iso diagonal anisotropy',
        shifted[0],
        np.diag([8.0, 9.0, 13.0]),
        1e-12,
        1e-12,
        'replacing an isotropic part of three by ten adds seven to each diagonal component',
    )
    test_close(
        'shift_iso untouched tensor',
        shifted[1],
        np.eye(3),
        1e-15,
        1e-15,
        'tensors whose spin numbers are not requested must remain unchanged',
    )


# Small spin-system descriptor for the chemistry and geometry metadata helpers
def local_geometry_spin_system() -> dict:
    """Build a small spin-system descriptor for the chemistry and geometry helpers."""

    # Create quiet system output settings
    spin_system: dict = {'sys': {}, 'comp': {}, 'inter': {}, 'chem': {}, 'tols': {}}
    spin_system['sys']['output'] = 'hush'
    spin_system['sys']['disable'] = []

    # Define spin identities and labels
    spin_system['comp']['nspins'] = 3
    spin_system['comp']['isotopes'] = ['1H', '13C', '15N']
    spin_system['comp']['labels'] = ['proton', 'carbon', 'nitrogen']
    spin_system['comp']['mults'] = [2, 2, 2]

    # Define Cartesian coordinates and chemical parts
    spin_system['inter']['coordinates'] = [
        np.array([0.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0]),
        np.array([0.5, 0.0, 0.0]),
    ]
    # DIV: cba7eb98cf1714f33b2879
    spin_system['chem']['parts'] = [[0, 1], [2]]

    # Define coupling tensor cells
    spin_system['inter']['coupling'] = {}
    spin_system['inter']['coupling']['matrix'] = [[None] * 3 for _ in range(3)]
    spin_system['inter']['coupling']['matrix'][0][1] = np.diag([1.0, 2.0, 3.0])
    spin_system['inter']['coupling']['matrix'][1][0] = np.diag([4.0, 5.0, 6.0])

    # Define Zeeman frequencies with known isotropic offsets
    basefrqs = 2 * np.pi * np.array([100e6, 25e6, 10e6])
    offsets = 2 * np.pi * np.array([100.0, 50.0, 0.0])
    spin_system['inter']['basefrqs'] = basefrqs
    spin_system['inter']['zeeman'] = {}
    spin_system['inter']['zeeman']['matrix'] = [
        basefrqs[0] * np.eye(3) + offsets[0] * np.eye(3),
        basefrqs[1] * np.eye(3) + offsets[1] * np.eye(3),
        basefrqs[2] * np.eye(3) + offsets[2] * np.eye(3),
    ]

    # Define magnetogyric ratios and fundamental constants
    spin_system['inter']['gammas'] = np.array([spin('1H')[1], spin('13C')[1], spin('15N')[1]])
    spin_system['inter']['zeeman']['ddscal'] = [np.eye(3), np.eye(3), np.eye(3)]
    spin_system['tols']['hbar'] = 1.054571628e-34
    spin_system['tols']['muB'] = 9.274009994e-24

    return spin_system
