"""
Tests remaining deterministic utility helpers. Syntax:

    test_dynamic_remaining_core_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks block eliminations, text reporting, spin metadata,
analytical line shapes, pumping terms, kite pruning, trajectory
stitching, and small random-rotation diagnostics.

Translated from test_dynamic_remaining_core_suite.m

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
import scipy.sparse as sps
from scipy.integrate import quad

from spintropy import (
    Polyadic,
    adelim,
    banner,
    cg_fast,
    dipolar,
    euler2dcm,
    fdhess,
    gausscon,
    gaussfun,
    impound,
    intrep,
    isoswap,
    lorentzcon,
    magpump,
    polinfo,
    report,
    rwalk,
    sec2kite,
    sinkhole,
    sorensen,
    spin,
    stitch,
    summary_coordinates,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_remaining_core_suite(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Small hand-written utility calls must preserve documented algebraic and reporting semantics."""

    # Build a minimal Liouville-space descriptor for algebraic utilities
    spin_system = _local_liouvillian_system(3)

    # Check adiabatic elimination against the exact Schur complement term
    L = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]])
    L_slow, R_extra = adelim(spin_system, L, np.array([2]), np.array([0, 1]))
    R_ref = (1j * np.array([[3.0], [6.0]]) * (1 / 10)) @ np.array([[7.0, 8.0]])
    test_close(
        'adelim slow block',
        L_slow,
        np.array([[1.0, 2.0], [4.0, 5.0]]),
        1e-14,
        1e-14,
        'adiabatic elimination must return the slow-space Liouvillian block',
    )
    test_close(
        'adelim induced relaxation',
        R_extra,
        R_ref,
        1e-14,
        1e-14,
        'the eliminated fast block contributes i*L01*(L11\\L10)',
    )

    # Check a textbook Clebsch-Gordan coefficient
    cg_triplet = cg_fast(1, 0, 1 / 2, 1 / 2, 1 / 2, -1 / 2)
    test_close(
        'cg_fast triplet coefficient',
        cg_triplet,
        1 / np.sqrt(2),
        1e-12,
        1e-12,
        'two spin-half states couple to the triplet M=0 state with coefficient 1/sqrt(2)',
    )

    # Check direct console and banner reporting into a file handle
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        # Keep the log under tmp/ at the repository root - the throwaway tier
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        # Fall back to pytest's temporary directory for an installed copy
        scratch_root = tmp_path_factory.mktemp('remaining_core_suite')
    log_fd, log_file = tempfile.mkstemp(suffix='.txt', dir=scratch_root)
    file_id = os.fdopen(log_fd, 'w')
    spin_system['sys']['output'] = file_id
    report(spin_system, 'direct report message')
    banner(spin_system, 'basis_banner')
    file_id.close()
    log_text = Path(log_file).read_text()
    os.remove(log_file)
    test_true(
        'report and banner file output',
        ('direct report message' in log_text) and ('BASIS SET' in log_text),
        'report() must write prefixed messages and banner() must delegate to report()',
    )
    spin_system['sys']['output'] = 'hush'

    # Check polyadic text diagnostics with an explicit label
    polinfo(Polyadic([[sps.eye(2, format='csc'), sps.csc_matrix(np.array([[1.0]]))]]), 1, 'labelled')

    # Check summary traverses coordinate metadata through the silent report path
    spin_system['comp'] = {}
    spin_system['comp']['nspins'] = 1
    spin_system['comp']['isotopes'] = ['1H']
    spin_system['comp']['labels'] = ['proton']
    spin_system['comp']['mults'] = 2
    spin_system['inter'] = {}
    spin_system['inter']['coordinates'] = [np.array([0.0, 0.0, 0.0])]
    summary_coordinates(spin_system, 'coordinate summary')

    # Check impound cell packaging preserves values and types
    payload = impound(17, 'spinach', [sps.eye(2, format='csc')])
    test_true(
        'impound payload',
        isinstance(payload, list)
        and payload[0] == 17
        and payload[1] == 'spinach'
        and np.array_equal(payload[2][0].toarray(), sps.eye(2, format='csc').toarray()),
        'impound() must return all inputs unchanged in a cell array',
    )

    # Check dipolar coupling for two spins one Angstrom apart on the X axis
    dip_system = _local_dipolar_system()
    dip_system = dipolar(dip_system)
    dip_pref = (
        0.5
        * dip_system['inter']['gammas'][0]
        * dip_system['inter']['gammas'][1]
        * dip_system['tols']['hbar']
        * dip_system['tols']['mu0']
        / (4 * np.pi * (1e-10) ** 3)
    )
    dip_ref = dip_pref * np.array([[-2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    test_close(
        'dipolar coupling tensor',
        dip_system['inter']['coupling']['matrix'][0][1],
        dip_ref,
        1e-6,
        1e-12,
        'a unit X-axis internuclear vector gives the traceless diag([-2 1 1]) dipolar tensor',
    )
    test_true(
        'dipolar proximity matrix',
        dip_system['inter']['proxmatrix'].nnz == 2,
        'both directed spin-pair proximities must be detected below the distance cutoff',
    )

    # Check isotope swapping rescales spin-pair couplings and wipes quadratic terms
    sys, inter = _local_isoswap_inputs()
    sys_out, inter_out = isoswap(sys, inter, 0, '2H')
    gamma_ratio = spin('2H')[1] / spin('1H')[1]
    test_true(
        'isoswap isotope replacement',
        sys_out['isotopes'][0] == '2H',
        'isoswap() must replace the requested isotope string',
    )
    test_close(
        'isoswap coupling scaling',
        inter_out['coupling']['matrix'][0][1],
        gamma_ratio * np.eye(3),
        1e-14,
        1e-14,
        'bilinear couplings involving the replaced spin must scale by the gyromagnetic ratio',
    )
    test_true(
        'isoswap quadratic wipe',
        inter_out['coupling']['matrix'][0][0] is None,
        'quadratic self-couplings are not transferable and must be wiped',
    )

    # Check interaction-representation order zero against the perturbation block
    spin_system = _local_liouvillian_system(2)
    H0 = 2 * np.pi * np.diag([0.0, 1.0])
    H = H0 + np.diag([0.05, -0.02])
    Hr = intrep(spin_system, H0, H, 1, 0)
    test_close(
        'intrep zeroth order',
        Hr,
        np.diag([0.05, -0.02]),
        1e-13,
        1e-13,
        'zeroth-order interaction representation returns H-H0 after period validation',
    )

    # Check finite-difference Hessian construction on a constant 3D field
    H = fdhess(np.ones((5, 6, 7)), 3)
    layout_ok = test_true(
        'fdhess output layout',
        len(H) == 3 and all(len(row) == 3 for row in H),
        'fdhess() must return a 3x3 Hessian cell array',
    )

    # Inspect the Hessian blocks only when the layout guard held
    if layout_ok:
        for n in range(1, 4):
            for k in range(1, 4):
                test_close(
                    f'fdhess constant block {n}{k}',
                    H[n - 1][k - 1],
                    np.zeros((5, 6, 7)),
                    1e-14,
                    1e-14,
                    'all Hessian components of a constant field must vanish',
                )

    # Check sinkhole column removal in spherical-tensor Liouville formalism
    spin_system = _local_liouvillian_system(3)
    L = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    L_sink = sinkhole(spin_system, L, [1, 2])
    test_close(
        'sinkhole frozen columns',
        L_sink,
        np.array([[1.0, 0.0, 0.0], [4.0, 0.0, 0.0], [7.0, 0.0, 0.0]]),
        0,
        0,
        'sinkhole() must zero all Liouvillian columns that feed frozen states',
    )

    # Check the normalised Lorentzian branch analytically
    x_axis = np.array([-1.0, 0.0, 1.0])
    line_obs = lorentzcon(0, 2 * np.pi, 2, x_axis)
    line_ref = 2 / (1 + x_axis**2)
    test_close(
        'lorentzcon Lorentzian',
        line_obs,
        line_ref,
        1e-14,
        1e-14,
        'with fwhm two and amplitude 2*pi, the normalised Lorentzian is 2/(1+x^2)',
    )

    # Check the narrow-linewidth Lorentzian peak at exact centre
    tiny_fwhm = 1e-308
    tiny_gam = tiny_fwhm / 2
    line_obs = lorentzcon(0, 1, tiny_fwhm, 0)
    line_ref = 1 / (np.pi * tiny_gam)
    test_close(
        'lorentzcon tiny centre',
        line_obs,
        line_ref,
        0,
        1e-14,
        'exact-centre evaluation must not use a reciprocal-width product that turns zero offset into NaN',
    )

    # Check the narrow-linewidth MEX segment branch at exact offsets, which
    # needs a compiled lorentzcon that Spintropy does not ship
    # DIV: b79160652f3c50f8065bdf
    lorentzcon_is_mex = False
    if lorentzcon_is_mex:
        line_obs = lorentzcon(np.array([0.0, 1.0]), 1, tiny_fwhm, np.array([0.0, 1.0]))
        line_ref = np.array([0.5, 0.5])
        test_close(
            'lorentzcon MEX tiny segment endpoints',
            line_obs,
            line_ref,
            1e-14,
            1e-14,
            'two-argument atan2 must keep exact endpoint segment values finite when reciprocal width overflows',
        )

    # Check the normalised Gaussian branch analytically
    x_axis = np.array([-1.0, 0.0, 1.0])
    line_obs = gausscon(0, 2, 2, x_axis)
    line_ref = 2 * gaussfun(x_axis, 2)
    test_close(
        'gausscon Gaussian',
        line_obs,
        line_ref,
        1e-14,
        1e-14,
        'scalar offset branch must match the normalised Gaussian line shape',
    )

    # Check that coincident triangle vertices collapse to a Gaussian
    line_obs = gausscon(np.array([0.0, 0.0, 0.0]), 2, 2, 0)
    line_ref = 2 * gaussfun(0, 2)
    test_close(
        'gausscon coincident vertices',
        line_obs,
        line_ref,
        1e-14,
        1e-14,
        'three identical triangle vertices must collapse to the scalar-offset Gaussian line shape',
    )

    # Check the Gaussian convolution with a general triangle by quadrature
    offs = np.array([-1.0, 0.25, 2.0])
    x_axis = np.array([-0.5, 0.25, 1.75])
    line_obs = gausscon(offs, 1, 0.6, x_axis)
    line_ref = np.zeros(x_axis.shape)
    for n in range(x_axis.size):
        line_ref[n] = quad(
            lambda offset: (
                (
                    ((offset >= offs[0]) * (offset <= offs[1]))
                    * (2 * (offset - offs[0]) / ((offs[1] - offs[0]) * (offs[2] - offs[0])))
                    + ((offset >= offs[1]) * (offset <= offs[2]))
                    * (2 * (offs[2] - offset) / ((offs[2] - offs[1]) * (offs[2] - offs[0])))
                )
                * gaussfun(x_axis[n] - offset, 0.6)
            ),
            offs[0],
            offs[2],
            points=[offs[1]],
            epsabs=1e-12,
            epsrel=1e-12,
        )[0]
    test_close(
        'gausscon triangle quadrature',
        line_obs,
        line_ref,
        1e-10,
        1e-10,
        'closed-form Gaussian triangle convolution must match direct numerical quadrature',
    )

    # Check magnetic pumping adds only a source column from the unit state
    spin_system = _local_liouvillian_system(3)
    R = np.zeros((3, 3))
    rho = np.array([[0.0], [2.0], [-1.0]])
    R_pumped = magpump(spin_system, R, rho, 0.25)
    test_close(
        'magpump source column',
        R_pumped,
        np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [-0.25, 0.0, 0.0]]),
        1e-14,
        1e-14,
        'magpump() must add rate*rho to the first relaxation-superoperator column only',
    )

    # Check Redfield-kite pruning keeps diagonals and longitudinal cross-relaxation
    spin_system = _local_liouvillian_system(4)
    spin_system['bas']['basis'] = np.array([[0], [1], [2], [3]])
    R = sps.csc_matrix(([2.0, 7.0, 5.0, 9.0], ([0, 1, 1, 3], [2, 1, 3, 3])), shape=(4, 4))
    R_kite = sec2kite(spin_system, R)
    R_ref = sps.csc_matrix(([2.0, 7.0, 9.0], ([0, 1, 3], [2, 1, 3])), shape=(4, 4))
    test_close(
        'sec2kite pruning',
        R_kite,
        R_ref,
        1e-14,
        1e-14,
        'only self-relaxation and longitudinal cross-relaxation rates should survive',
    )

    # Check the Sorensen unitary transfer bound from ordered eigenvalues
    bound = sorensen(np.diag([3.0, 1.0]), np.diag([2.0, 0.0]))
    test_close(
        'sorensen eigenvalue bound',
        bound,
        1.5,
        1e-14,
        1e-14,
        'the bound is the sorted-eigenvalue scalar product divided by trace(rho_targ^2)',
    )

    # Check trajectory stitching for zero Liouvillian and identity midpoint event
    spin_system = _local_liouvillian_system(2)
    rho_stack = np.array([[1.0, 2.0], [3.0, 4.0]])
    coil_stack = np.eye(2)
    t1 = {'nsteps': 2}
    t2 = {'nsteps': 3, 'timestep': 0.1}
    t3 = {'nsteps': 2}
    fid = stitch(spin_system, np.zeros((2, 2)), rho_stack, coil_stack, [np.zeros((2, 2))], [1], t1, t2, t3)
    fid_ref = np.zeros((2, 3, 2))
    for n in range(t2['nsteps']):
        fid_ref[:, n, :] = coil_stack.conj().T @ rho_stack
    test_close(
        'stitch zero dynamics',
        fid,
        fid_ref,
        1e-14,
        1e-14,
        "with zero evolution and identity midpoint propagation, every t2 slice is coil'*rho",
    )

    # Check random SO(3) walks start at the identity orientation and remain finite
    np.random.seed(1)
    eulers = rwalk(5, 1, 1e-6)
    shape_ok = test_true(
        'rwalk trajectory shape',
        eulers.shape == (5, 3) and np.all(np.isfinite(eulers)),
        'rwalk() must return one finite Euler-angle triplet per trajectory point',
    )

    # Inspect the starting orientation only when the shape guard held
    if shape_ok:
        test_close(
            'rwalk initial orientation',
            euler2dcm(eulers[0, :]),
            np.eye(3),
            1e-14,
            1e-14,
            'the first random-walk orientation must reconstruct the starting reference frame',
        )


def _local_liouvillian_system(dim: int) -> dict:
    """Create a quiet spherical-tensor Liouville descriptor."""

    # Create a quiet spherical-tensor Liouville descriptor
    spin_system: dict = {}
    spin_system['sys'] = {}
    spin_system['sys']['output'] = 'hush'
    spin_system['sys']['enable'] = []
    spin_system['sys']['disable'] = []
    spin_system['bas'] = {}
    spin_system['bas']['formalism'] = 'sphten-liouv'
    spin_system['bas']['basis'] = np.zeros((dim, 1))
    spin_system['tols'] = {}
    spin_system['tols']['liouv_zero'] = 1e-12
    spin_system['tols']['prop_chop'] = 1e-12
    spin_system['tols']['dense_matrix'] = 0.5
    spin_system['tols']['small_matrix'] = 10
    return spin_system


def _local_dipolar_system() -> dict:
    """Create a quiet two-spin descriptor with one close internuclear vector."""

    # Create a quiet two-spin descriptor with one close internuclear vector
    spin_system: dict = {}
    spin_system['sys'] = {}
    spin_system['sys']['output'] = 'hush'
    spin_system['sys']['enable'] = []
    spin_system['comp'] = {}
    spin_system['comp']['nspins'] = 2
    spin_system['chem'] = {}
    spin_system['chem']['parts'] = [[0, 1]]
    spin_system['inter'] = {}
    spin_system['inter']['coordinates'] = [np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])]
    spin_system['inter']['pbc'] = []
    spin_system['inter']['gammas'] = np.array([2.0, 3.0])
    spin_system['inter']['coupling'] = {}
    spin_system['inter']['coupling']['matrix'] = [[None] * 2 for _ in range(2)]
    spin_system['tols'] = {}
    spin_system['tols']['prox_cutoff'] = 2
    spin_system['tols']['dd_ncells'] = 0
    spin_system['tols']['hbar'] = 1
    spin_system['tols']['mu0'] = 4 * np.pi
    return spin_system


def _local_isoswap_inputs() -> tuple[dict, dict]:
    """Create two-spin interaction structures with transferable and wiped terms."""

    # Create two-spin interaction structures with transferable and wiped terms
    sys: dict = {}
    sys['isotopes'] = ['1H', '13C']
    inter: dict = {}
    inter['coupling'] = {}
    inter['coupling']['matrix'] = [[None] * 2 for _ in range(2)]
    inter['coupling']['matrix'][0][0] = np.eye(3)
    inter['coupling']['matrix'][0][1] = np.eye(3)
    inter['coupling']['matrix'][1][0] = 2 * np.eye(3)
    inter['coupling']['matrix'][1][1] = None
    return sys, inter
