"""Tests for src/spintropy/etc/diamond_defects/diamond_n2vm.py."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

import spintropy
from spintropy import diamond_n2vm

# MATLAB Spinach's diamond_n2vm, R2025b, printed column by column with %.17g
A_14N_111_SITE_1 = [
    -2696074.8710806058,
    219611.80095056992,
    -31944.813775245799,
    219611.80095056992,
    -2696074.8710806039,
    -31944.813775245333,
    -31944.813775246032,
    -31944.813775245682,
    -3212333.9085518168,
]
A_14N_111_SITE_2 = [
    -3008930.8820346212,
    -93244.210003446206,
    -188372.81925225432,
    -93244.210003446322,
    -3008930.8820346207,
    -188372.81925225316,
    -188372.81925225444,
    -188372.81925225316,
    -2586621.8866437851,
]
A_14N_111_CARBON_1 = [
    297262504.2230404,
    -28717842.443589717,
    -33122330.889725342,
    -28717842.443589702,
    210984632.75439566,
    10016604.844597027,
    -33122330.889725357,
    10016604.844597027,
    213852863.02256417,
]
Q_14N_111_SITE_2 = [
    -555555.55555555655,
    -2222222.2222222225,
    -1111111.1111111119,
    -2222222.2222222225,
    -555555.55555555539,
    -1111111.1111111117,
    -1111111.1111111119,
    -1111111.1111111117,
    1111111.1111111119,
]
A_15N_110_SITE_1 = [
    3924105.4586223681,
    -165894.54137763288,
    -329145.72845129826,
    -165894.54137763265,
    3924105.4586223667,
    -329145.72845129966,
    -329145.72845129773,
    -329145.72845129913,
    4221789.082755263,
]


def _module():
    """The module itself, which the flat namespace's function of the same name hides."""
    return importlib.import_module('spintropy.etc.diamond_defects.diamond_n2vm')


def _close_to_matlab(matrix, column_major_values):
    """Whether a 3x3 tensor agrees with MATLAB's A(:) to well inside rounding of its largest entry."""
    reference = np.array(column_major_values).reshape(3, 3, order='F')
    return np.max(np.abs(np.asarray(matrix) - reference)) < 1e-13 * np.max(np.abs(reference))


def test_the_three_frame_rotations_carry_the_signs_of_the_m(monkeypatch):
    module = _module()
    real_anax2dcm = module.anax2dcm
    calls = []

    # Record each axis and angle on its way to the rotation
    def spy_anax2dcm(axis, angle):
        calls.append((list(axis), angle))
        return real_anax2dcm(axis, angle)

    monkeypatch.setattr(module, 'anax2dcm', spy_anax2dcm)
    diamond_n2vm({'orientation': '111', 'nitrogen': '14N', 'include_13c': True})

    assert [axis for axis, _ in calls] == [[0.0, 0.0, 1.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0]]
    assert [angle for _, angle in calls] == pytest.approx([np.pi, -3.5 * np.pi / 180, 2.0 * np.pi / 180])


def test_it_matches_matlab_with_14n_and_13c():
    sys_, inter = diamond_n2vm({'orientation': '111', 'nitrogen': '14N', 'include_13c': True})
    coupling = inter['coupling']['matrix']
    assert sys_['isotopes'] == ['E', '14N', '14N', '13C', '13C']
    assert _close_to_matlab(coupling[0][1], A_14N_111_SITE_1)
    assert _close_to_matlab(coupling[0][2], A_14N_111_SITE_2)
    assert _close_to_matlab(coupling[0][3], A_14N_111_CARBON_1)
    assert _close_to_matlab(coupling[2][2], Q_14N_111_SITE_2)


def test_it_matches_matlab_with_15n():
    sys_, inter = diamond_n2vm({'orientation': '110', 'nitrogen': '15N', 'include_13c': False})
    assert sys_['isotopes'] == ['E', '15N', '15N']
    assert _close_to_matlab(inter['coupling']['matrix'][0][1], A_15N_110_SITE_1)


def test_rotmat_align_is_the_flat_namespace_export():
    assert _module().rotmat_align is spintropy.rotmat_align
