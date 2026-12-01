"""
Tests trajectory-analysis dynamic front-end kernels. Syntax:

    test_dynamic_trajectory_frontends()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test exercises trajan() plotting branches and trajsimil() scoring
branches on a compact two-spin spherical-tensor trajectory.

Translated from test_dynamic_trajectory_frontends.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps
from matplotlib.axes import Axes

from spintropy import kfigure, state, trajan, trajsimil, unit_state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_trajectory_frontends():
    """trajectory plotting and similarity helpers must expose deterministic branch outputs."""

    # Force invisible figures during plotting checks
    # DIV: aa264e4f986332e350278c
    old_visibility = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)

    # Restore figure state after success or failure
    try:
        # Build the trajectory used by plotting and similarity checks
        spin_system, traj = local_test_trajectory()

        # Check all trajan() property branches
        local_test_trajan(spin_system, traj)

        # Check all trajsimil() scoring families
        local_test_trajsimil(spin_system, traj)

    finally:
        local_cleanup(old_visibility)


def local_test_trajan(spin_system: dict, traj: sps.spmatrix) -> None:
    """Check all trajan() property branches."""

    # Check correlation-order analysis with an explicit time axis
    # DIV: a756511572f37c713dbd2f
    fig = kfigure(visible=False)
    time_axis = np.array([0.0, 1.0, 2.0])
    trajan(spin_system, traj, 'correlation_order', time_axis)
    line_obj = _findobj_line(plt.gca())
    count_ok = test_true(
        'trajan correlation-order lines',
        len(line_obj) == 2,
        'trajan() correlation-order mode must plot one-spin and two-spin orders',
    )

    # Inspect the plotted time axis only when the line count guard held
    if count_ok:
        test_close(
            'trajan explicit time axis',
            np.sort(np.asarray(line_obj[0].get_xdata(), dtype=float)),
            time_axis,
            1e-14,
            1e-14,
            'trajan() must use the supplied time axis for plotted trajectory points',
        )
    plt.close(fig)

    # Check coherence-order analysis
    fig = kfigure(visible=False)
    trajan(spin_system, traj, 'coherence_order')
    line_obj = _findobj_line(plt.gca())
    test_true(
        'trajan coherence-order lines',
        len(line_obj) == 5,
        'trajan() coherence-order mode must plot orders from -2 to +2 for two spins',
    )
    plt.close(fig)

    # Check total population touching each spin
    fig = kfigure(visible=False)
    trajan(spin_system, traj, 'total_each_spin')
    line_obj = _findobj_line(plt.gca())
    test_true(
        'trajan total-each-spin lines',
        len(line_obj) == 2,
        'trajan() total_each_spin mode must plot one trace per spin',
    )
    plt.close(fig)

    # Check local population on each spin
    fig = kfigure(visible=False)
    trajan(spin_system, traj, 'local_each_spin')
    line_obj = _findobj_line(plt.gca())
    test_true(
        'trajan local-each-spin lines',
        len(line_obj) == 2,
        'trajan() local_each_spin mode must plot one local trace per spin',
    )
    plt.close(fig)

    # Check Zeeman level-population branch
    fig = kfigure(visible=False)
    trajan(spin_system, traj, 'level_populations')
    line_obj = _findobj_line(plt.gca())
    test_true(
        'trajan level-population lines',
        len(line_obj) == 4,
        'trajan() level_populations mode must plot one trace per Zeeman energy level',
    )
    plt.close(fig)


def local_test_trajsimil(spin_system: dict, traj: sps.spmatrix) -> None:
    """Check all trajsimil() scoring families."""

    # Use identical trajectories for exact similarity references
    traj_ref = traj
    score_obs = trajsimil(spin_system, traj, traj_ref, 'RSP')
    # DIV: dcfc246efa2212d6b9bce5
    score_ref = np.asarray(traj.conj().multiply(traj_ref).sum(axis=0)).ravel()
    test_close(
        'trajsimil running scalar product',
        score_obs,
        score_ref,
        1e-14,
        1e-14,
        'trajsimil() RSP mode must return pointwise trajectory scalar products',
    )

    # Check running difference norm for identical trajectories
    score_obs = trajsimil(spin_system, traj, traj_ref, 'RDN')
    test_close(
        'trajsimil running difference norm',
        score_obs,
        np.ones(traj.shape[1]),
        1e-14,
        1e-14,
        'trajsimil() RDN mode must return unit similarity for identical trajectories',
    )

    # Check sign-grouped and broad-state-grouped difference norms
    score_obs = trajsimil(spin_system, traj, traj_ref, 'SG-RDN')
    test_close(
        'trajsimil sign-grouped norm',
        score_obs,
        np.ones(traj.shape[1]),
        1e-14,
        1e-14,
        'trajsimil() SG-RDN mode must preserve identity under sign grouping',
    )
    score_obs = trajsimil(spin_system, traj, traj_ref, 'BSG-RDN')
    test_close(
        'trajsimil broad-grouped norm',
        score_obs,
        np.ones(traj.shape[1]),
        1e-14,
        1e-14,
        'trajsimil() BSG-RDN mode must preserve identity under broad state grouping',
    )


def local_test_trajectory() -> tuple[dict, sps.spmatrix]:
    """Build the trajectory used by plotting and similarity checks."""

    # Build a two-spin spherical-tensor Liouville-space system
    sys = {}
    sys['magnet'] = 14.1
    sys['isotopes'] = ['1H', '13C']
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [1.0, 2.0]}
    nspins = 2
    inter['coupling'] = {'scalar': [[None] * nspins for _ in range(nspins)]}
    inter['coupling']['scalar'][0][1] = 10.0
    inter['coupling']['scalar'][1][1] = 0.0
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Assemble a deterministic mixed-order trajectory from physical states
    # DIV: ec93b619d53c66d02cc92b
    rho_a = (
        unit_state(spin_system)
        + 0.2 * state(spin_system, 'Lz', '1H')
        + 0.1 * state(spin_system, 'Lz', '13C')
        + state(spin_system, 'Lx', '1H')
        + 0.5 * state(spin_system, 'Ly', '13C')
        + 0.25 * state(spin_system, ['L+', 'L-'], [0, 1])
    )
    # DIV: 5d04e9b0cc8d8f1e5fac27
    traj = sps.hstack([rho_a, 2 * rho_a, 0.5 * rho_a], format='csc')

    return spin_system, traj


def local_cleanup(old_visibility: str) -> None:
    """Restore figure state after success or failure."""

    # Restore figure state after success or failure
    plt.close('all')
    matplotlib.use(old_visibility, force=True)


# DIV: 42f2a2d1b93dc36a0c7852
def _findobj_line(axes_obj: Axes) -> list:
    """The axes' lines, most recently created first."""

    # The checks index the children of an axes most recently created first
    return list(reversed(list(axes_obj.lines)))
