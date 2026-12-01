"""
Tests indexing helper inverses. Syntax:

    test_indexing_inverse_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks serpentine matrix indexing, spin-state L,M indexing,
and Wigner-function L,M,N indexing over complete low-rank domains.

Translated from test_indexing_inverse_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import kq2lin, lin2kq, lin2lm, lin2lmn, lm2lin, lmn2lin, serpentine
from spintropy.tests.lib.test_close import test_close

pytestmark = pytest.mark.physics


def test_indexing_inverse_suite():
    """indexing helpers must be exact inverses on their finite integer domains."""

    # Check the documented base-one serpentine matrix
    # fmt: off
    s_ref = np.array([[1,  3,  6, 10],
                      [2,  5,  9, 13],
                      [4,  8, 12, 15],
                      [7, 11, 14, 16]])
    # fmt: on
    s = serpentine(4, 1)
    test_close(
        'serpentine base one',
        s,
        s_ref,
        0,
        0,
        'base-one serpentine indexing follows anti-diagonals from lower to upper rows',
    )

    # Check the documented base-zero serpentine matrix
    s = serpentine(4, 0)
    test_close(
        'serpentine base zero',
        s,
        s_ref - 1,
        0,
        0,
        'base-zero serpentine indexing is the base-one table shifted by one',
    )

    # Check k,q to linear and back in base-one indexing
    k_grid, q_grid = np.meshgrid(np.arange(1, 5), np.arange(1, 5), indexing='ij')
    lin_idx = kq2lin(4, k_grid, q_grid, 1)
    k_obs, q_obs = lin2kq(4, lin_idx, 1)
    test_close(
        'kq2lin lin2kq base one K',
        k_obs,
        k_grid,
        0,
        0,
        'every base-one row index must survive a serpentine round-trip',
    )
    test_close(
        'kq2lin lin2kq base one Q',
        q_obs,
        q_grid,
        0,
        0,
        'every base-one column index must survive a serpentine round-trip',
    )
    test_close(
        'kq2lin base one table',
        lin_idx,
        s_ref,
        0,
        0,
        'kq2lin must look up entries in the base-one serpentine table',
    )

    # Check k,q to linear and back in base-zero indexing
    k_grid, q_grid = np.meshgrid(np.arange(0, 4), np.arange(0, 4), indexing='ij')
    lin_idx = kq2lin(4, k_grid, q_grid, 0)
    k_obs, q_obs = lin2kq(4, lin_idx, 0)
    test_close(
        'kq2lin lin2kq base zero K',
        k_obs,
        k_grid,
        0,
        0,
        'every base-zero row index must survive a serpentine round-trip',
    )
    test_close(
        'kq2lin lin2kq base zero Q',
        q_obs,
        q_grid,
        0,
        0,
        'every base-zero column index must survive a serpentine round-trip',
    )
    test_close(
        'kq2lin base zero table',
        lin_idx,
        s_ref - 1,
        0,
        0,
        'kq2lin must look up entries in the base-zero serpentine table',
    )

    # Build a complete low-rank L,M domain in documented order
    l_list: list[int] = []
    m_list: list[int] = []
    for rank in range(0, 6):
        for left_proj in range(rank, -rank - 1, -1):
            l_list.append(rank)
            m_list.append(left_proj)
    l_vals = np.array(l_list)
    m_vals = np.array(m_list)

    # Check L,M linear indexing and inverse conversion
    lin_idx = lm2lin(l_vals, m_vals)
    l_obs, m_obs = lin2lm(lin_idx)
    n_states = np.asarray(lin_idx).size
    test_close(
        'lm2lin documented ordering',
        lin_idx,
        np.arange(0, n_states),
        0,
        0,
        'linear spin-state indices increase rank by rank and projection by decreasing M',
    )
    test_close(
        'lm2lin lin2lm L inverse',
        l_obs,
        l_vals,
        0,
        0,
        'every L rank must survive an L,M indexing round-trip',
    )
    test_close(
        'lm2lin lin2lm M inverse',
        m_obs,
        m_vals,
        0,
        0,
        'every M projection must survive an L,M indexing round-trip',
    )

    # Build a complete low-rank L,M,N Wigner-function domain in documented order
    l_list = []
    m_list = []
    n_list: list[int] = []
    for rank in range(0, 4):
        for left_proj in range(rank, -rank - 1, -1):
            for right_proj in range(rank, -rank - 1, -1):
                l_list.append(rank)
                m_list.append(left_proj)
                n_list.append(right_proj)
    l_vals = np.array(l_list)
    m_vals = np.array(m_list)
    n_vals = np.array(n_list)

    # Check L,M,N linear indexing and inverse conversion
    lin_idx = lmn2lin(l_vals, m_vals, n_vals)
    l_obs, m_obs, n_obs = lin2lmn(lin_idx)
    n_wigner = np.asarray(lin_idx).size
    # DIV: 3f66dbb56df9e9dd50fde9
    test_close(
        'lmn2lin documented ordering',
        lin_idx,
        np.arange(0, n_wigner),
        0,
        0,
        'Wigner-function indices start at one and then increase rank by rank',
    )
    test_close(
        'lmn2lin lin2lmn L inverse',
        l_obs,
        l_vals,
        0,
        0,
        'every Wigner rank must survive an L,M,N indexing round-trip',
    )
    test_close(
        'lmn2lin lin2lmn M inverse',
        m_obs,
        m_vals,
        0,
        0,
        'every Wigner left projection must survive an L,M,N indexing round-trip',
    )
    test_close(
        'lmn2lin lin2lmn N inverse',
        n_obs,
        n_vals,
        0,
        0,
        'every Wigner right projection must survive an L,M,N indexing round-trip',
    )
