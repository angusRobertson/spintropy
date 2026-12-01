"""
Tests remaining spectral, symmetry, and Fokker-Planck utilities. Syntax:

    test_dynamic_remaining_spectral_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks field-swept eigensystem helpers, rotor-stack assembly,
permutation-symmetry projectors, and one-dimensional Fokker-Planck
operators against compact analytical references.

Translated from test_dynamic_remaining_spectral_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import (
    assume,
    clean_up,
    eigenfields,
    fdmat,
    frqoffset,
    g2fplanck,
    hamiltonian,
    orientation,
    rotor_stack,
    rspt_eig,
    spin,
    symmetry,
    v2fplanck,
)
from spintropy.kernel.overloads.polyadic.inflate import inflate
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = [pytest.mark.physics]


def test_dynamic_remaining_spectral_suite():
    """Small spectral, symmetry, and Fokker-Planck helpers must match analytical matrix references."""

    # Check exact diagonalisation path in rspt_eig against eig()
    spin_system = _local_minimal_system('zeeman-hilb', 2)
    parameters: dict = {}
    parameters['rspt_order'] = np.inf
    parameters['rho0'] = np.diag([0.9, 0.1])
    Hz = np.diag([1.0, 3.0])
    Hc = np.array([[0.0, 0.1], [0.1, 0.0]])
    Hmw = np.array([[0.0, 1.0], [1.0, 0.0]])
    field = 2
    E_obs, _, dE_obs, T_obs, LP_obs = rspt_eig(spin_system, parameters, Hz, Hc, Hmw, field)
    # DIV: a87947c0ad47d5b2ff6df4
    E_ref, V_ref = np.linalg.eigh(field * Hz + Hc)
    sort_idx = np.argsort(E_ref, kind='stable')
    E_ref = E_ref[sort_idx]
    V_ref = V_ref[:, sort_idx]
    dE_ref = np.real(np.diag(V_ref.conj().T @ Hz @ V_ref))
    T_ref = np.abs(V_ref.conj().T @ Hmw @ V_ref) ** 2
    LP_ref = np.real(np.diag(V_ref.conj().T @ parameters['rho0'] @ V_ref))
    test_close(
        'rspt_eig exact energies',
        E_obs,
        E_ref,
        1e-14,
        1e-14,
        'the infinite-order branch must agree with dense Hermitian diagonalisation',
    )
    test_close(
        'rspt_eig Hellmann-Feynman derivatives',
        dE_obs,
        dE_ref,
        1e-14,
        1e-14,
        'dE/dB must be the Zeeman operator expectation value in each eigenstate',
    )
    test_close(
        'rspt_eig transition moments',
        T_obs,
        T_ref,
        1e-14,
        1e-14,
        'transition moments are squared microwave-operator matrix elements',
    )
    test_close(
        'rspt_eig level populations',
        LP_obs,
        LP_ref,
        1e-14,
        1e-14,
        'level populations are equilibrium density-matrix expectations',
    )

    # Check Liouville-space resonance-field extraction for a diagonal pencil
    spin_system = _local_minimal_system('sphten-liouv', 2)
    parameters = {}
    parameters['mw_freq'] = 100
    parameters['window'] = [9, 11]
    parameters['pp_tol'] = 1e-9
    parameters['tm_tol'] = 0.25
    parameters['fwhm'] = 0.01
    parameters['orientation'] = [0, 0, 0]
    Iz = 2 * np.pi * np.diag([10.0, 20.0])
    Ic = np.zeros((2, 2))
    Qz = _local_tiny_rank_one(2)
    Qc = _local_tiny_rank_one(2)
    Hmw = np.array([[1.0], [0.0]])
    # DIV: c9ba414e5935bd4d6de9d7
    Hz = np.asarray(Iz + orientation(Qz, parameters['orientation']))
    Hc = np.asarray(Ic + orientation(Qc, parameters['orientation']))
    tran = eigenfields(spin_system, parameters, Hz, Hc, Hmw)
    tf = tran['tf']
    tm = tran['tm']
    tw = tran['tw']
    pd = tran['pd']
    tj = tran['tj']
    # DIV: 8d9a32c7537d21a1776803
    test_close(
        'eigenfields transition field',
        tf,
        np.array([10.0]),
        1e-8,
        1e-12,
        'a 100 Hz transition under a 10 Hz/T Liouville pencil occurs at 10 T',
    )
    test_close(
        'eigenfields transition moment',
        tm,
        np.array([1.0]),
        1e-14,
        1e-14,
        'the selected normalised dyadic has unit microwave transition moment',
    )
    test_close(
        'eigenfields transition width',
        tw,
        np.array([parameters['fwhm']]),
        1e-14,
        1e-14,
        'Liouville-space eigenfields return the requested phenomenological FWHM',
    )
    test_close(
        'eigenfields population difference',
        pd,
        np.array([1.0]),
        1e-14,
        1e-14,
        'Liouville-space population differences are currently unit placeholders',
    )
    test_close(
        'eigenfields scaled Jacobian',
        tj,
        np.array([abs(spin('E')[1]) / (2 * np.pi * 10)]),
        1e-6,
        1e-12,
        'the field-sweep Jacobian must be scaled by the free-electron angular gyromagnetic ratio',
    )

    # Check two-root Hilbert-space resonance extraction in a curved level gap
    spin_system = _local_minimal_system('zeeman-hilb', 2)
    parameters = {}
    parameters['mw_freq'] = 1 / (2 * np.pi)
    parameters['window'] = [-0.8, 0.8]
    parameters['pp_tol'] = 1e-20
    parameters['tm_tol'] = 0
    parameters['fwhm'] = 0.01
    parameters['orientation'] = [0, 0, 0]
    parameters['rspt_order'] = np.inf
    parameters['rho0'] = np.diag([1.0, 0.0])
    Iz = np.diag([-1.0, 1.0])
    Ic = np.array([[0.0, 0.1], [0.1, 0.0]])
    Qz = _local_tiny_rank_one(2)
    Qc = _local_tiny_rank_one(2)
    Hmw = np.array([[0.0, 1.0], [1.0, 0.0]])
    # DIV: c9ba414e5935bd4d6de9d7
    Hz = np.asarray(Iz + orientation(Qz, parameters['orientation']))
    Hc = np.asarray(Ic + orientation(Qc, parameters['orientation']))
    tran = eigenfields(spin_system, parameters, Hz, Hc, Hmw)
    tf = tran['tf']
    ti = tran['ti']
    tj = tran['tj']
    root_field = np.sqrt(0.25 - 0.01)
    test_close(
        'eigenfields two-root fields',
        tf,
        np.array([-root_field, root_field]),
        1e-8,
        1e-10,
        'a symmetric avoided crossing must produce both resonance fields in the sweep window',
    )
    # DIV: a9f968b90d6fc57a54c0ef
    test_true(
        'eigenfields two-root identities',
        np.array_equal(ti, np.array([[0, 1, 1], [0, 1, 2]])),
        'multiple roots of the same level pair must receive distinct branch identities',
    )
    test_close(
        'eigenfields two-root Jacobians',
        tj,
        abs(spin('E')[1]) / (4 * root_field) * np.array([1.0, 1.0]),
        1e3,
        1e-12,
        'symmetric roots must carry the same absolute field-sweep Jacobian',
    )

    # Check one-dimensional gradient operator construction in Fokker-Planck space
    spin_system = _local_created_system('zeeman-hilb', 1)
    fp_par: dict = {}
    fp_par['dims'] = 2
    fp_par['npts'] = 3
    G = g2fplanck(spin_system, fp_par)
    H, _ = hamiltonian(assume(spin_system, 'labframe', 'zeeman'))
    H = H / spin_system['inter']['magnet']
    # DIV: b4d8364a0d1d3c4521f443
    G_ref = sps.kron(sps.diags(np.array([-1.0, 0.0, 1.0]), 0, shape=(3, 3), format='csc'), H)
    test_close(
        'g2fplanck one-dimensional gradient',
        inflate(G[0]),
        G_ref,
        1e-12,
        1e-12,
        'the 1D gradient operator is the centred spatial coordinate Kronecker H per tesla',
    )
    test_true(
        'g2fplanck empty inactive dimensions',
        (G[1] is None) and (G[2] is None),
        'inactive spatial dimensions must return empty gradient operators',
    )

    # Check one-dimensional velocity generator against the finite-difference derivative
    spin_system = _local_minimal_system('sphten-liouv', 1)
    sp_par: dict = {}
    sp_par['dims'] = 1
    sp_par['npts'] = 10
    sp_par['deriv'] = ['period', 3]
    sp_par['u'] = 0.2 * np.ones((10, 1))
    # DIV: 993685170bb6bd23010233
    F_obs = v2fplanck(spin_system, dict(sp_par))
    Dx = fdmat(sp_par['npts'], sp_par['deriv'][1], 1) / (sp_par['dims'] / sp_par['npts'])
    Fx = -1j * Dx
    u_vec = sp_par['u'].ravel(order='F')
    F_ref = (
        sps.diags(Fx @ u_vec, 0, shape=(10, 10), format='csc') + sps.diags(u_vec, 0, shape=(10, 10), format='csc') @ Fx
    )
    F_ref = clean_up(spin_system, F_ref, spin_system['tols']['liouv_zero'])
    test_close(
        'v2fplanck one-dimensional flow',
        F_obs,
        F_ref,
        1e-12,
        1e-12,
        'a uniform 1D velocity field must assemble the expected finite-difference flow generator',
    )

    # Check rotor-stack rank-zero assembly against direct Hamiltonian generation
    spin_system = _local_created_system('sphten-liouv', 14.1)
    mas_par: dict = {}
    mas_par['axis'] = [0, 0, 1]
    mas_par['offset'] = 0
    mas_par['spins'] = ['1H']
    mas_par['max_rank'] = 0
    mas_par['rframes'] = []
    mas_par['orientation'] = [0, 0, 0]
    mas_par['masframe'] = 'rotor'
    # DIV: 769f35e20b22d335533f5d
    L_stack, rotor_phases = rotor_stack(spin_system, mas_par, 'nmr')
    H_direct, _ = hamiltonian(assume(spin_system, 'nmr'))
    H_direct = frqoffset(spin_system, H_direct, mas_par)
    H_direct = clean_up(spin_system, H_direct, spin_system['tols']['liouv_zero'])
    test_close(
        'rotor_stack rank-zero Hamiltonian',
        L_stack[0],
        H_direct,
        1e-12,
        1e-12,
        'with max_rank zero and no anisotropy, rotor_stack must return the direct Hamiltonian',
    )
    test_close(
        'rotor_stack phase grid',
        rotor_phases,
        np.array([0.0]),
        1e-14,
        1e-14,
        'a rank-zero rotor stack has a single zero rotor phase',
    )

    # Check S2 fully symmetric projector construction on a four-state product basis
    spin_system = _local_minimal_system('sphten-liouv', 4)
    spin_system['comp']['nspins'] = 2
    spin_system['comp']['isotopes'] = ['1H', '1H']
    spin_system['chem'] = {}
    spin_system['chem']['parts'] = [[0, 1]]
    spin_system['inter'] = {}
    spin_system['inter']['zeeman'] = {'matrix': [np.zeros((3, 3)), np.zeros((3, 3))]}
    spin_system['inter']['giant'] = {'coeff': [None, None]}
    spin_system['inter']['coupling'] = {'matrix': [[None, None], [None, None]]}
    spin_system['bas']['basis'] = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    bas: dict = {}
    bas['sym_group'] = ['S2']
    # DIV: e80ea8a4bed07060b9480f
    bas['sym_spins'] = [np.array([0, 1])]
    bas['sym_a1g_only'] = True
    spin_system = symmetry(spin_system, bas)
    # DIV: 3515fec922a25bc1acec1f
    projector = spin_system['bas']['irrep'][0]['projector']
    test_close(
        'symmetry projector orthonormality',
        projector.conj().T @ projector,
        np.eye(3),
        1e-14,
        1e-14,
        'A1g orbit projectors should be orthonormal after orbit normalisation',
    )
    test_close(
        'symmetry mixed orbit',
        abs(projector[:, 1]),
        np.array([[0.0], [1.0], [1.0], [0.0]]) / np.sqrt(2),
        1e-14,
        1e-14,
        'the mixed S2 orbit must symmetrise the two exchanged basis states',
    )
    test_close(
        'symmetry irrep dimension',
        spin_system['bas']['irrep'][0]['dimension'],
        3,
        1e-14,
        1e-14,
        'the four-state basis has three S2 orbit representatives in the A1g irrep',
    )


def _local_created_system(formalism: str, magnet: int | float | np.integer | np.floating) -> dict:
    """Build a quiet one-proton Spinach object in the requested formalism."""

    # Build a quiet one-proton Spinach object in the requested formalism
    sys: dict = {}
    sys['magnet'] = magnet
    sys['isotopes'] = ['1H']
    inter: dict = {}
    inter['zeeman'] = {}
    inter['zeeman']['scalar'] = [0]
    bas: dict = {}
    bas['formalism'] = formalism
    bas['approximation'] = 'none'
    if formalism == 'sphten-liouv':
        bas['projections'] = [+1]
    spin_system = test_spin_system(sys, inter, bas)

    return spin_system


def _local_minimal_system(formalism: str, dim: int) -> dict:
    """Create a quiet minimal descriptor for matrix-only helper calls."""

    # Create a quiet minimal descriptor for matrix-only helper calls
    spin_system: dict = {}
    spin_system['sys'] = {}
    spin_system['sys']['output'] = 'hush'
    spin_system['sys']['enable'] = []
    spin_system['sys']['disable'] = []
    spin_system['bas'] = {}
    spin_system['bas']['formalism'] = formalism
    spin_system['bas']['basis'] = np.zeros((dim, 1))
    spin_system['comp'] = {}
    spin_system['comp']['mults'] = 2
    spin_system['tols'] = {}
    spin_system['tols']['inter_cutoff'] = 1e-10
    spin_system['tols']['liouv_zero'] = 1e-12
    spin_system['tols']['prop_chop'] = 1e-12
    spin_system['tols']['dense_matrix'] = 0.5
    spin_system['tols']['small_matrix'] = 10

    return spin_system


def _local_tiny_rank_one(dim: int) -> list:
    """Create a rank-one rotational-basis cell that evaluates to a tiny zero surrogate."""

    # Create a rank-one rotational-basis cell that evaluates to a tiny zero surrogate
    Q: list = [None]
    Q[0] = [[None] * 3 for _ in range(3)]
    Q[0][1][1] = sps.csc_matrix(([np.finfo(float).tiny], ([0], [0])), shape=(dim, dim))

    return Q
