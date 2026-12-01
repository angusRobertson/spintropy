"""
Tests voitlander() on an isotropic one-electron field-swept line. Syntax:

    test_dynamic_voitlander()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test uses an isotropic spin-half electron, for which all triangle
vertices and subdivision midpoints have the same transition field.

Translated from test_dynamic_voitlander.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import assume, eigenfields, hamiltonian, orientation, sphtarea, sphtrsubd, state, voitlander
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_voitlander():
    """voitlander() must integrate a constant isotropic transition as triangle area times a Lorentzian line."""

    # Build an isotropic one-electron Hilbert-space system
    sys = {}
    sys['magnet'] = 1
    sys['isotopes'] = ['E']
    inter = {}
    inter['zeeman'] = {'matrix': [2.0023 * np.eye(3)]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Set field-swept EPR parameters with a deliberately loose recursion gate
    parameters: dict = {}
    parameters['spins'] = ['E']
    parameters['mw_freq'] = 9.5e9
    parameters['fwhm'] = 2e-3
    parameters['window'] = [0.33, 0.35]
    parameters['npoints'] = 9
    parameters['tm_tol'] = 0
    parameters['rspt_order'] = np.inf
    parameters['int_tol'] = 1e9
    parameters['pp_tol'] = (parameters['window'][1] - parameters['window'][0]) / (2 * (parameters['npoints'] - 1))
    parameters['orientation'] = [0, 0, 0]
    parameters['rho0'] = -state(spin_system, 'Lz', 'E')

    # Get Zeeman, coupling, and microwave Hamiltonians
    Ic, Qc = hamiltonian(assume(spin_system, 'labframe', 'couplings'), compute_aniso=True)
    Iz, Qz = hamiltonian(assume(spin_system, 'labframe', 'zeeman'), compute_aniso=True)
    Ic = (Ic + Ic.conj().T) / 2
    Iz = (Iz + Iz.conj().T) / 2
    Hmw = (state(spin_system, 'L+', 'E') + state(spin_system, 'L-', 'E')) / 2

    # Find the isotropic transition at one orientation
    Hz = Iz + orientation(Qz, parameters['orientation'])
    Hc = Ic + orientation(Qc, parameters['orientation'])
    tran = eigenfields(spin_system, parameters, Hz, Hc, Hmw)
    tf = tran['tf']
    tm = tran['tm']
    tw = tran['tw']
    pd = tran['pd']
    ti = tran['ti']
    tj = tran['tj']
    test_true(
        'voitlander transition count',
        tf.size == 1,
        'an isolated isotropic electron has one allowed EPR transition in the selected field window',
    )
    # DIV: 36ecb44bcfc30d0344bb17
    test_close(
        'voitlander scaled Jacobian',
        tj,
        np.array([spin_system['tols']['freeg'] / 2.0023]),
        1e-10,
        1e-12,
        'an isotropic electron field-sweep Jacobian must reduce to the free-g over effective-g ratio',
    )

    # Define the positive octant spherical triangle
    r1 = np.array([1.0, 0.0, 0.0])
    r2 = np.array([0.0, 1.0, 0.0])
    r3 = np.array([0.0, 0.0, 1.0])

    # Compute the first-level subdivision areas
    r12, r23, r31 = sphtrsubd(r1, r2, r3)
    area_a = sphtarea(r1, r12, r31)
    area_b = sphtarea(r12, r2, r23)
    area_c = sphtarea(r31, r23, r3)
    area_d = sphtarea(r12, r23, r31)

    # Keep all field points inside the internal six-width support window
    # DIV: a26c5b22205cb2fe4b9d0e
    parameters['b_axis'] = tf + np.linspace(-2 * tw.item(), 2 * tw.item(), parameters['npoints'])

    # Package the triangle vertices
    triangle = [
        {'xyz': r1, 'tf': tf, 'tm': tm, 'tw': tw, 'pd': pd, 'ti': ti, 'tj': tj},
        {'xyz': r2, 'tf': tf, 'tm': tm, 'tw': tw, 'pd': pd, 'ti': ti, 'tj': tj},
        {'xyz': r3, 'tf': tf, 'tm': tm, 'tw': tw, 'pd': pd, 'ti': ti, 'tj': tj},
    ]

    # Integrate the triangle using the production routine
    spec = voitlander(spin_system, parameters, triangle, Ic, Iz, Qc, Qz, Hmw)

    # Build the analytic Lorentzian reference for a constant transition
    line_width = tw / 2
    line_shape = (tm * tj / (np.pi * line_width)) / (1 + ((parameters['b_axis'] - tf) / line_width) ** 2)
    reference = sphtarea(r1, r2, r3) * pd * line_shape

    # Check the returned spectrum against the constant-transition identity
    test_close(
        'voitlander constant line',
        spec,
        reference,
        1e-10,
        1e-12,
        'subdivision of a constant transition must preserve total spherical-triangle area',
    )
    test_true(
        'voitlander finite real spectrum',
        bool(np.all(np.abs(np.imag(spec.ravel(order='F'))) < 1e-14))
        and bool(np.all(np.isfinite(np.real(spec.ravel(order='F')))))
        and bool(np.all(np.real(spec.ravel(order='F')) >= 0)),
        'a positive population difference and transition moment must give a finite non-negative real spectrum',
    )

    # Check that vertex-wise moment-Jacobian products are averaged directly
    # DIV: 5689e73517883aa2e0072a
    tri_corr = [dict(vertex) for vertex in triangle]
    tri_corr[0]['tm'] = tm
    tri_corr[0]['tj'] = 4 * tj
    tri_corr[1]['tm'] = 2 * tm
    tri_corr[1]['tj'] = 2 * tj
    tri_corr[2]['tm'] = 4 * tm
    tri_corr[2]['tj'] = tj
    spec_corr = voitlander(spin_system, parameters, tri_corr, Ic, Iz, Qc, Qz, Hmw)
    prod_area = (4 * (2 * area_a + 2 * area_b + 2 * area_c + area_d) - 4 * sphtarea(r1, r2, r3)) / 3
    line_shape = (tm * tj / (np.pi * line_width)) / (1 + ((parameters['b_axis'] - tf) / line_width) ** 2)
    reference = prod_area * pd * line_shape
    test_close(
        'voitlander vertex product amplitude',
        spec_corr,
        reference,
        1e-10,
        1e-12,
        'the Simpson-Richardson correction must average finite per-vertex products',
    )

    # Unmatched identities must retain their vertex contribution
    tri_unmatched = [dict(vertex) for vertex in triangle]
    for n in range(1, 4):
        tri_unmatched[n - 1]['ti'] = np.array([[100 + n, 200 + n, 1]])
    spec_unmatched = voitlander(spin_system, parameters, tri_unmatched, Ic, Iz, Qc, Qz, Hmw)
    test_close(
        'voitlander unmatched vertex conservation',
        spec_unmatched,
        spec,
        1e-10,
        1e-12,
        'relabelled constant lines must retain the same total area',
    )

    # A missing vertex carries zero intensity rather than erasing its neighbours
    tri_empty = [dict(vertex) for vertex in triangle]
    fields = ['tf', 'tm', 'tw', 'pd', 'tj', 'ti']
    for n in range(len(fields)):
        tri_empty[0][fields[n]] = tri_empty[0][fields[n]][0:0]
    spec_empty = voitlander(spin_system, parameters, tri_empty, Ic, Iz, Qc, Qz, Hmw)
    empty_area = (4 * ((2 / 3) * area_a + area_b + area_c + area_d) - (2 / 3) * sphtarea(r1, r2, r3)) / 3
    reference = empty_area * tm * tj * pd * (line_width / np.pi) / ((parameters['b_axis'] - tf) ** 2 + line_width**2)
    test_close(
        'voitlander missing vertex conservation',
        spec_empty,
        reference,
        1e-10,
        1e-12,
        'a missing corner must suppress only its third of each triangle',
    )

    # Check that singular field-sweep Jacobian vertices are rejected safely
    tri_sing = [dict(vertex) for vertex in triangle]
    # DIV: a25a9c058bfad4a5bc8554
    tri_sing[0]['tj'] = np.array([np.inf])
    tri_sing[1]['tj'] = tj
    tri_sing[2]['tj'] = 2 * tj
    spec_sing = voitlander(spin_system, parameters, tri_sing, Ic, Iz, Qc, Qz, Hmw)
    sing_area = (4 * (area_a + area_b + (4 / 3) * area_c + area_d) - (3 / 2) * sphtarea(r1, r2, r3)) / 3
    line_shape = (tm * tj / (np.pi * line_width)) / (1 + ((parameters['b_axis'] - tf) / line_width) ** 2)
    reference = sing_area * pd * line_shape
    test_close(
        'voitlander finite Jacobian rejection',
        spec_sing,
        reference,
        1e-10,
        1e-12,
        'non-finite per-vertex Jacobian products must be rejected before the Simpson-Richardson correction',
    )
    test_true(
        'voitlander singular Jacobian finite spectrum',
        bool(np.all(np.abs(np.imag(spec_sing.ravel(order='F'))) < 1e-14))
        and bool(np.all(np.isfinite(np.real(spec_sing.ravel(order='F'))))),
        'a singular Jacobian at one vertex must not contaminate the triangle integral',
    )

    # Build a minimal two-level avoided crossing with two resonance roots
    spin_system['sys']['output'] = 'hush'
    spin_system['sys']['enable'] = []
    spin_system['sys']['disable'] = []
    spin_system['bas']['formalism'] = 'zeeman-hilb'
    spin_system['bas']['basis'] = np.zeros((2, 1))
    spin_system['comp']['mults'] = 2
    spin_system['tols']['liouv_zero'] = 1e-12
    spin_system['tols']['prop_chop'] = 1e-12
    spin_system['tols']['dense_matrix'] = 0.5
    spin_system['tols']['small_matrix'] = 10
    parameters = {}
    parameters['mw_freq'] = 1 / (2 * np.pi)
    parameters['window'] = [-0.8, 0.8]
    parameters['pp_tol'] = 1e-20
    parameters['tm_tol'] = 0
    parameters['fwhm'] = 0.01
    parameters['npoints'] = 9
    parameters['orientation'] = [0, 0, 0]
    parameters['rspt_order'] = np.inf
    parameters['rho0'] = np.diag([1.0, 0.0])
    parameters['int_tol'] = 1e9
    Iz = np.diag([-1.0, 1.0])
    Ic = np.array([[0.0, 0.1], [0.1, 0.0]])
    Qz = [None]
    Qz[0] = [[None] * 3 for _ in range(3)]
    Qz[0][1][1] = sps.csc_matrix(([np.finfo(float).tiny], ([0], [0])), shape=(2, 2))
    # DIV: 7bc270a1d5f5d6c17d99cf
    Qc = Qz
    Hmw = np.array([[0.0, 1.0], [1.0, 0.0]])

    # Get the two resonance roots and their generated branch labels
    tran = eigenfields(spin_system, parameters, Iz, Ic, Hmw)
    tf = tran['tf']
    tm = tran['tm']
    tw = tran['tw']
    pd = tran['pd']
    ti = tran['ti']
    tj = tran['tj']
    # DIV: 4710ee141b0ab2e29e90b1
    high_root = 1
    parameters['b_axis'] = tf[high_root] + np.linspace(-2 * tw[high_root], 2 * tw[high_root], parameters['npoints'])

    # Compare stable and locally renumbered branch identities
    # DIV: b3b847cd647319dca6db1a
    high_row = slice(high_root, high_root + 1)
    ti_ref = ti[high_row, :]
    ti_local = np.hstack((ti[high_row, 0:2], np.array([[1]])))
    tri_ref = [
        {
            'xyz': r1,
            'tf': tf[high_row],
            'tm': tm[high_row],
            'tw': tw[high_row],
            'pd': pd[high_row],
            'ti': ti_ref,
            'tj': tj[high_row],
        },
        {'xyz': r2, 'tf': tf, 'tm': tm, 'tw': tw, 'pd': pd, 'ti': ti, 'tj': tj},
        {
            'xyz': r3,
            'tf': tf[high_row],
            'tm': tm[high_row],
            'tw': tw[high_row],
            'pd': pd[high_row],
            'ti': ti_ref,
            'tj': tj[high_row],
        },
    ]
    tri_local = [
        {
            'xyz': r1,
            'tf': tf[high_row],
            'tm': tm[high_row],
            'tw': tw[high_row],
            'pd': pd[high_row],
            'ti': ti_local,
            'tj': tj[high_row],
        },
        {'xyz': r2, 'tf': tf, 'tm': tm, 'tw': tw, 'pd': pd, 'ti': ti, 'tj': tj},
        {
            'xyz': r3,
            'tf': tf[high_row],
            'tm': tm[high_row],
            'tw': tw[high_row],
            'pd': pd[high_row],
            'ti': ti_local,
            'tj': tj[high_row],
        },
    ]
    spec_ref = voitlander(spin_system, parameters, tri_ref, Ic, Iz, Qc, Qz, Hmw)
    spec_local = voitlander(spin_system, parameters, tri_local, Ic, Iz, Qc, Qz, Hmw)

    # Check that local branch renumbering does not drop the continuous sheet
    test_close(
        'voitlander branch relabelling',
        spec_local,
        spec_ref,
        1e-12,
        1e-12,
        'field-continuation matching must ignore local branch ordinal changes at window edges',
    )
