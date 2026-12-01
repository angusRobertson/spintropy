"""Tests for src/spintropy/etc/diamond_defects/diamond_gev0.py."""

from __future__ import annotations

import importlib

import numpy as np

import spintropy
from spintropy import diamond_gev0

# MATLAB Spinach's diamond_gev0, orientation 111, 73Ge, R2025b, printed with %.17g
ZEEMAN_DIAGONAL = [2.0027000000000004, 2.0027000000000004, 2.0025000000000004]
ZFS_DIAGONAL = [-750134533.12127841, -750134533.12127841, 1500269066.2425568]
HYPERFINE_DIAGONAL = [45960920.335699737, 45960920.335699737, 45960920.335699737]


def test_it_matches_matlab_at_111():
    sys_, inter = diamond_gev0({'orientation': '111', 'germanium': '73Ge'})
    assert sys_['isotopes'] == ['E3', '73Ge']
    assert np.max(np.abs(np.diag(inter['zeeman']['matrix'][0]) - ZEEMAN_DIAGONAL)) < 1e-13
    assert np.max(np.abs(np.diag(inter['coupling']['matrix'][0][0]) - ZFS_DIAGONAL)) < 1e-4
    assert np.max(np.abs(np.diag(inter['coupling']['matrix'][0][1]) - HYPERFINE_DIAGONAL)) < 1e-5


def test_rotmat_align_is_the_flat_namespace_export():
    module = importlib.import_module('spintropy.etc.diamond_defects.diamond_gev0')
    assert module.rotmat_align is spintropy.rotmat_align
