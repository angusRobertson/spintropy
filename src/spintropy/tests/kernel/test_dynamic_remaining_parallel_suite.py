"""
Tests remaining parallel, stochastic, and diagnostic utilities. Syntax:

    test_dynamic_remaining_parallel_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks distributed-array reconstruction, zero stochastic
Redfield integration, and Fokker-Planck overwinding diagnostics.

Translated from test_dynamic_remaining_parallel_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sps

import spintropy
from spintropy import distrib_dim, ngce, overwound
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_remaining_parallel_suite() -> None:
    """Parallel and stochastic helper utilities must preserve compact reference cases."""

    # Check dimension-specific distributed array construction when the package exports the distributed array classes
    if local_have_distributed():
        dense_array = np.reshape(np.arange(1, 13), (3, 4), order='F')
        # DIV: 4b3369d709af5a19611449
        distributed_array = distrib_dim(dense_array, 1)
        test_close(
            'distrib_dim reconstruction',
            _gather(distributed_array),
            dense_array,
            1e-14,
            1e-14,
            'gathering a codistributed array must reproduce the original dense array',
        )
    else:
        test_true(
            'distrib_dim toolbox unavailable',
            True,
            'distributed-array coverage is blocked because the Parallel Computing Toolbox is unavailable',
        )

    # Check numerical Redfield integration gives zero relaxation for zero stochastic Hamiltonians
    spin_system = local_liouvillian_system(1)
    H0 = sps.csc_matrix((np.array([1e-3]), (np.array([0]), np.array([0]))), shape=(1, 1))
    H1 = [sps.csc_matrix((1, 1)) for _ in range(2001)]
    # DIV: 71b8e0c4a9d3f2610e5b7c
    R, dR = ngce(spin_system, H0, H1, 1, 10, 0, calc_err=True)
    test_close(
        'ngce zero stochastic Hamiltonian',
        R,
        sps.csc_matrix((1, 1)),
        1e-14,
        1e-14,
        'a zero stochastic Hamiltonian trajectory must integrate to a zero relaxation superoperator',
    )
    test_close(
        'ngce zero stochastic uncertainty',
        dR,
        sps.csc_matrix((1, 1)),
        1e-14,
        1e-14,
        'a zero stochastic Hamiltonian trajectory must have zero relaxation uncertainty',
    )

    # Check overwinding diagnostics complete and draw a spectrum for a safe one-dimensional grid
    # DIV: cbe772a13eb42afedfaef5
    old_visibility = plt.isinteractive()
    plt.ioff()
    try:
        figures_before = len(plt.get_fignums())
        rho = np.ones((10, 1))
        overwound(rho, [10, 1, 1], 1)
        figures_after = len(plt.get_fignums())
        plt.close('all')
    finally:
        matplotlib.interactive(old_visibility)
    test_true(
        'overwound one-dimensional diagnostic',
        figures_after >= figures_before + 1,
        'a resolved one-dimensional Fokker-Planck state should produce one diagnostic spectrum',
    )


def local_liouvillian_system(dim: int) -> dict:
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


def local_have_distributed() -> bool:
    """True when the package exports both the distributed and codistributor1d classes.

    DIV: 7538b107cf06081e41065a
    """

    # The top-level package is where either class would be exported
    return hasattr(spintropy, 'distributed') and hasattr(spintropy, 'codistributor1d')


def _gather(distributed_array: np.ndarray) -> np.ndarray:
    """Return a host-resident array unchanged.

    DIV: 6716cbc19cf24789ca2a5c
    """

    # Nothing in this tree is ever device- or worker-resident
    return distributed_array
