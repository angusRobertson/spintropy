"""
Tests compact literature-alignment probes for liquid-state NMR
pulse sequences. Syntax:

    test_nmr_liquids_alignment_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test covers compact gCOSY, HMBC, HSQC, and TOCSY paths that
were updated during the nmr_liquids literature-alignment pass.

Translated from test_nmr_liquids_alignment_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import ct_hsqc, gcosy, hmbc, hsqc, liquid, noesyhsqc, state, tocsy
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system

pytestmark = pytest.mark.physics


def test_nmr_liquids_alignment_suite():
    """Updated liquid-state pulse sequence paths must produce finite non-zero compact FIDs."""

    # Build a compact homonuclear system for gCOSY
    sys = {}
    sys['magnet'] = 9.4
    sys['isotopes'] = ['1H', '1H']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [0, 0]}
    inter['coupling'] = {'scalar': [[None] * 2 for _ in range(2)]}
    inter['coupling']['scalar'][0][1] = 8
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Set compact gCOSY parameters
    parameters: dict = {}
    parameters['sweep'] = 100
    parameters['npoints'] = [4, 4]
    parameters['spins'] = ['1H']
    parameters['angle'] = np.pi / 2
    parameters['g_amp'] = 3
    parameters['g_dur'] = 1e-3
    parameters['g_stab_del'] = 0
    parameters['s_len'] = 1.5
    parameters['pathway'] = 'P'

    # Run the P-type gCOSY pathway
    fid_p = liquid(spin_system, gcosy, parameters, 'nmr')

    # Run the N-type gCOSY pathway
    parameters['pathway'] = 'N'
    fid_n = liquid(spin_system, gcosy, parameters, 'nmr')

    # Run the phase-sensitive gCOSY pathway pair
    parameters['pathway'] = 'P+N'
    fid_pn = liquid(spin_system, gcosy, parameters, 'nmr')

    # Check gCOSY outputs
    test_close(
        'gCOSY P finite',
        np.all(np.isfinite(np.ravel(fid_p, order='F'))),
        True,
        0,
        0,
        'the P-type gradient pathway must produce finite data',
    )
    test_close(
        'gCOSY N finite',
        np.all(np.isfinite(np.ravel(fid_n, order='F'))),
        True,
        0,
        0,
        'the N-type gradient pathway must produce finite data',
    )
    test_close(
        'gCOSY pathways non-zero',
        (np.linalg.norm(np.ravel(fid_p, order='F')) > 0) and (np.linalg.norm(np.ravel(fid_n, order='F')) > 0),
        True,
        0,
        0,
        'both gradient-selected pathways must retain observable signal',
    )
    test_close(
        'gCOSY pathways distinct',
        np.linalg.norm(np.ravel(fid_p, order='F') - np.ravel(fid_n, order='F')) > 0,
        True,
        0,
        0,
        'P-type and N-type gradient pathways must not be identical',
    )
    test_close(
        'gCOSY P+N structure',
        isinstance(fid_pn, dict) and ('pos' in fid_pn) and ('neg' in fid_pn),
        True,
        0,
        0,
        'P+N mode must return both gradient-selected pathway components',
    )
    test_close(
        'gCOSY P+N P branch',
        fid_pn['pos'],
        fid_p,
        1e-10,
        1e-10,
        'P+N mode P-type branch must match direct P acquisition',
    )
    test_close(
        'gCOSY P+N N branch',
        fid_pn['neg'],
        fid_n,
        1e-10,
        1e-10,
        'P+N mode N-type branch must match direct N acquisition',
    )

    # Recombine the gCOSY pathways for phase-sensitive processing
    f1_pos = np.fft.fftshift(np.fft.fft(fid_pn['pos'], n=parameters['npoints'][1], axis=0), axes=0)
    f1_neg = np.fft.fftshift(np.fft.fft(fid_pn['neg'], n=parameters['npoints'][1], axis=0), axes=0)
    fid_states = f1_pos + np.conj(f1_neg)
    spec_pn = np.fft.fftshift(np.fft.fft(fid_states, n=parameters['npoints'][0], axis=1), axes=1)

    # Check the recombined gCOSY spectrum
    test_close(
        'gCOSY P+N recombined finite',
        np.all(np.isfinite(np.ravel(spec_pn, order='F')))
        and (np.linalg.norm(np.real(np.ravel(spec_pn, order='F'))) > 0),
        True,
        0,
        0,
        'P+N pathway recombination must produce finite non-zero data',
    )

    # Build a compact heteronuclear system for HMBC and HSQC
    sys['isotopes'] = ['1H', '15N']
    inter['zeeman']['scalar'] = [0, 0]
    inter['coupling']['scalar'] = [[None] * 2 for _ in range(2)]
    inter['coupling']['scalar'][0][1] = 90
    spin_system = test_spin_system(sys, inter, bas)

    # Set compact HMBC parameters
    parameters = {}
    parameters['sweep'] = [100, 100]
    parameters['npoints'] = [4, 4]
    parameters['spins'] = ['15N', '1H']
    parameters['J'] = 90
    parameters['delta_b'] = 5e-3

    # Run HMBC on a non-carbon heteronucleus
    fid_hmbc = liquid(spin_system, hmbc, parameters, 'nmr')

    # Check HMBC output
    # KEEP: bc48fa69cd4bae78e59df3
    test_close(
        'HMBC non-carbon finite',
        np.all(np.isfinite(np.ravel(fid_hmbc, order='F'))) and (np.linalg.norm(np.ravel(fid_hmbc, order='F')) > 0),
        True,
        0,
        0,
        'HMBC coherence selection must follow parameters.spins{1}',
    )

    # Set compact HSQC parameters
    parameters['decouple_f1'] = ['1H']
    parameters['decouple_f2'] = ['15N']

    # Run HSQC
    fid_hsqc = liquid(spin_system, hsqc, parameters, 'nmr')

    # Check HSQC outputs
    test_close(
        'HSQC positive pathway finite',
        np.all(np.isfinite(np.ravel(fid_hsqc['pos'], order='F')))
        and (np.linalg.norm(np.ravel(fid_hsqc['pos'], order='F')) > 0),
        True,
        0,
        0,
        'HSQC positive pathway must produce finite observable data',
    )
    test_close(
        'HSQC negative pathway finite',
        np.all(np.isfinite(np.ravel(fid_hsqc['neg'], order='F')))
        and (np.linalg.norm(np.ravel(fid_hsqc['neg'], order='F')) > 0),
        True,
        0,
        0,
        'HSQC negative pathway must produce finite observable data',
    )

    # Run CT-HSQC
    fid_ct_hsqc = liquid(spin_system, ct_hsqc, parameters, 'nmr')

    # Check CT-HSQC outputs
    test_close(
        'CT-HSQC positive pathway finite',
        np.all(np.isfinite(np.ravel(fid_ct_hsqc['pos'], order='F')))
        and np.shape(fid_ct_hsqc['pos']) == (parameters['npoints'][1], parameters['npoints'][0])
        and (np.linalg.norm(np.ravel(fid_ct_hsqc['pos'], order='F')) > 0),
        True,
        0,
        0,
        'CT-HSQC positive pathway must produce finite observable data',
    )
    test_close(
        'CT-HSQC negative pathway finite',
        np.all(np.isfinite(np.ravel(fid_ct_hsqc['neg'], order='F')))
        and np.shape(fid_ct_hsqc['neg']) == (parameters['npoints'][1], parameters['npoints'][0])
        and (np.linalg.norm(np.ravel(fid_ct_hsqc['neg'], order='F')) > 0),
        True,
        0,
        0,
        'CT-HSQC negative pathway must produce finite observable data',
    )

    # Set compact NOESY-HSQC parameters
    parameters = {}
    parameters['sweep'] = [100, 100, 100]
    parameters['npoints'] = [2, 2, 2]
    parameters['spins'] = ['1H', '15N', '1H']
    parameters['J'] = 90
    parameters['tmix'] = 1e-3

    # Run NOESY-HSQC through the decoupled mixing path
    fid_noesyhsqc = liquid(spin_system, noesyhsqc, parameters, 'nmr')

    # Check NOESY-HSQC outputs
    test_close(
        'NOESY-HSQC finite',
        np.all(np.isfinite(np.ravel(fid_noesyhsqc['pos_pos'], order='F')))
        and np.all(np.isfinite(np.ravel(fid_noesyhsqc['pos_neg'], order='F')))
        and np.all(np.isfinite(np.ravel(fid_noesyhsqc['neg_pos'], order='F')))
        and np.all(np.isfinite(np.ravel(fid_noesyhsqc['neg_neg'], order='F'))),
        True,
        0,
        0,
        'NOESY-HSQC decoupled mixing path must produce finite data',
    )

    # Build a compact direct TOCSY probe
    sys['isotopes'] = ['1H']
    inter['zeeman']['scalar'] = [0]
    inter['coupling']['scalar'] = [[None]]
    spin_system = test_spin_system(sys, inter, bas)
    rho0 = state(spin_system, 'Lz', '1H', 'cheap')
    dim = np.shape(rho0)[0]
    H = sps.csc_matrix((dim, dim))
    R = -sps.eye(dim, format='csc')
    K = sps.csc_matrix((dim, dim))

    # Set compact TOCSY parameters
    parameters = {}
    parameters['sweep'] = [100, 100]
    parameters['npoints'] = [4, 4]
    parameters['spins'] = ['1H']
    parameters['tmix'] = 0
    parameters['lamp'] = 1000
    parameters['rho0'] = rho0

    # Run TOCSY without relaxation time
    fid_ref = tocsy(spin_system, parameters, H, R, K)

    # Run TOCSY with relaxation time
    parameters['tmix'] = 0.2
    fid_rel = tocsy(spin_system, parameters, H, R, K)

    # Check that relaxation acts during the spin-lock interval
    # KEEP: 87d780997a4361493f3b50
    test_close(
        'TOCSY spin-lock relaxation attenuation',
        np.linalg.norm(np.concatenate([np.ravel(fid_rel['cos'], order='F'), np.ravel(fid_rel['sin'], order='F')]))
        < np.linalg.norm(np.concatenate([np.ravel(fid_ref['cos'], order='F'), np.ravel(fid_ref['sin'], order='F')])),
        True,
        0,
        0,
        'TOCSY mixing must include relaxation during the spin-lock interval',
    )
