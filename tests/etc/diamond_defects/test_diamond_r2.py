"""Tests for src/spintropy/etc/diamond_defects/diamond_r2.py."""

from __future__ import annotations

import importlib

import numpy as np

import spintropy
from spintropy import diamond_r2

# MATLAB Spinach's diamond_r2, orientation 111, d_sign 1, R2025b, printed column by column with %.17g
ZEEMAN = [
    2.0020244016935855,
    -3.3333333333107618e-05,
    9.1068360252188896e-05,
    -3.3333333333107618e-05,
    2.0019089316397478,
    -2.4401693585751616e-05,
    9.1068360252299918e-05,
    -2.4401693585751616e-05,
    2.0019666666666671,
]
ZFS = [
    1204641336.6641541,
    -695500000.00000024,
    1900141336.6641545,
    -695500000.00000024,
    -1204641336.6641543,
    -509141336.66415435,
    1900141336.6641545,
    -509141336.66415435,
    1.9868214925130209e-07,
]


def test_it_matches_matlab_at_111():
    sys_, inter = diamond_r2({'orientation': '111', 'd_sign': 1})
    assert sys_['isotopes'] == ['E3']
    assert np.max(np.abs(inter['zeeman']['matrix'][0] - np.array(ZEEMAN).reshape(3, 3, order='F'))) < 1e-13
    assert np.max(np.abs(inter['coupling']['matrix'][0][0] - np.array(ZFS).reshape(3, 3, order='F'))) < 1e-4


def test_rotmat_align_is_the_flat_namespace_export():
    module = importlib.import_module('spintropy.etc.diamond_defects.diamond_r2')
    assert module.rotmat_align is spintropy.rotmat_align
