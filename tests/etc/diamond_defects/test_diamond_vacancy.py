"""Tests for src/spintropy/etc/diamond_defects/diamond_vacancy.py."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

import spintropy
from spintropy import diamond_vacancy

# The sum of each tabulated ZFS triple, Hz, added up by hand from the .m's table
ZFS_TRACES = {
    'r4_w6': -1e6,
    'w29': 0.0,
    'r5': 3e6,
    'o1': -1e6,
    'r6': 1e6,
    'r10': -1e6,
    'r11': 1e6,
}

# MATLAB Spinach's diamond_vacancy, centre r5, orientation 110, R2025b, printed with %.17g
R5_110_ZEEMAN = np.array(
    [
        [2.0026999999999999, -5.0000000000105516e-05, -2.0341226377579055e-16],
        [-5.0000000000105516e-05, 2.0026999999999999, -2.0341226377579055e-16],
        [-9.2389961313274894e-17, -9.2389961313274894e-17, 2.0020499999999992],
    ]
)
R5_110_ZFS = np.array(
    [
        [262499999.99999988, -19499999.99999997, -1.2026664255804622e-07],
        [-19499999.99999997, 262499999.99999988, -1.2026664255804622e-07],
        [-1.2026664255804622e-07, -1.2026664255804622e-07, -524999999.99999976],
    ]
)


def _module():
    """The module itself, which the flat namespace's function of the same name hides."""
    return importlib.import_module('spintropy.etc.diamond_defects.diamond_vacancy')


def test_six_of_the_seven_tabulated_zfs_triples_are_not_traceless(monkeypatch):
    module = _module()
    real_mat2ias = module.mat2ias
    traces = {}
    current: dict[str, str] = {}

    # Record the trace of what reaches the traceless projection, centre by centre
    def spy_mat2ias(matrix):
        traces[current['centre']] = float(np.trace(matrix))
        return real_mat2ias(matrix)

    monkeypatch.setattr(module, 'mat2ias', spy_mat2ias)
    for centre in ZFS_TRACES:
        current['centre'] = centre
        diamond_vacancy({'centre': centre, 'orientation': '110'})

    # A rotation keeps the trace, so each one is the sum of its tabulated triple
    assert traces == pytest.approx(ZFS_TRACES, rel=1e-9, abs=1e-3)
    assert sum(abs(trace) > 1.0 for trace in traces.values()) == 6


@pytest.mark.parametrize('centre', sorted(ZFS_TRACES))
def test_the_returned_zfs_tensor_is_traceless(centre):
    _, inter = diamond_vacancy({'centre': centre, 'orientation': '110'})
    assert abs(np.trace(inter['coupling']['matrix'][0][0])) < 1e-6


def test_it_matches_matlab_on_one_centre():
    _, inter = diamond_vacancy({'centre': 'r5', 'orientation': '110'})
    assert np.max(np.abs(inter['zeeman']['matrix'][0] - R5_110_ZEEMAN)) < 1e-13
    assert np.max(np.abs(inter['coupling']['matrix'][0][0] - R5_110_ZFS)) < 1e-5


def test_rotmat_align_is_the_flat_namespace_export(monkeypatch):
    module = _module()
    assert module.rotmat_align is spintropy.rotmat_align

    # The function really goes through it
    calls = []

    def spy_rotmat_align(*args):
        calls.append(args)
        return spintropy.rotmat_align(*args)

    monkeypatch.setattr(module, 'rotmat_align', spy_rotmat_align)
    diamond_vacancy({'centre': 'r5', 'orientation': '110'})
    assert len(calls) == 1
