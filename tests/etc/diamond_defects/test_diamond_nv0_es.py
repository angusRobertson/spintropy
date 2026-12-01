"""Tests for src/spintropy/etc/diamond_defects/diamond_nv0_es.py."""

from __future__ import annotations

import importlib

import numpy as np

import spintropy
from spintropy import diamond_nv0_es

# MATLAB Spinach's diamond_nv0_es, orientation 111, 14N, R2025b, printed with %.17g
ZEEMAN_DIAGONAL = [2.0034999999999998, 2.0034999999999998, 2.0029000000000003]
ZFS_DIAGONAL = [-561666666.66666675, -561666666.66666675, 1123333333.3333335]
HYPERFINE_DIAGONAL = [16966614.643615663, 16966614.643615663, 25449921.965423495]


def test_it_matches_matlab_at_111():
    sys_, inter = diamond_nv0_es({'orientation': '111', 'nitrogen': '14N'})
    assert sys_['isotopes'] == ['E4', '14N']
    assert np.max(np.abs(np.diag(inter['zeeman']['matrix'][0]) - ZEEMAN_DIAGONAL)) < 1e-13
    assert np.max(np.abs(np.diag(inter['coupling']['matrix'][0][0]) - ZFS_DIAGONAL)) < 1e-4
    assert np.max(np.abs(np.diag(inter['coupling']['matrix'][0][1]) - HYPERFINE_DIAGONAL)) < 1e-5


def test_rotmat_align_is_the_flat_namespace_export():
    module = importlib.import_module('spintropy.etc.diamond_defects.diamond_nv0_es')
    assert module.rotmat_align is spintropy.rotmat_align
