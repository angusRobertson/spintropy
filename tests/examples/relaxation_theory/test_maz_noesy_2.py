"""Tests for examples/relaxation_theory/maz_noesy_2.py (SCOPE31-PARTIAL).

The example declares its SRSK source the way `maz_noesy_2.m` does,
`inter.srsk_sources=4`: a scalar, which MATLAB treats as a 1x1 array, so the
source loop of `relaxation.m`, `for k=spin_system.rlx.srsk_sources`, runs once.
Here the index is 3, still a scalar, and the source loop of `relaxation()` must
take it as one source.

The example itself is `minutes` tier and cannot run here. Its IK-2 basis has
N = 19314 states, larger than maz_pulse_acquire's 12429, on which the example's
own two `state()` calls take over six minutes. So the example's `create()`
inputs are captured without building anything, and the declared source and the
declared scalar couplings drive the SRSK branch of `relaxation()` on the
example's first five spins, full basis. The source relaxes by `t1_t2`, which is
diagonal, so T1 and T2 of the 14N are known exactly and every SRSK rate follows
from Abragam's expressions in `relaxation.m`. The SRFK term the example also
declares is not part of this drive.

Coverage: the SRSK source declaration only. The spectrum is not checked here.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, relaxation, state
from spintropy.examples.relaxation_theory import maz_noesy_2 as module

SOURCE_RATE = 2000.0
KEPT_SPINS = 5


class _Captured(Exception):
    """Raised by the stand-in create() once the example's inputs are recorded."""


@pytest.fixture(scope='module')
def declared():
    """The (sys, inter) the example hands to create(), with nothing built."""

    box = {}

    def capturing_create(sys, inter):
        box['sys'] = copy.deepcopy(sys)
        box['inter'] = copy.deepcopy(inter)
        raise _Captured()

    real_create = module.create
    module.create = capturing_create
    try:
        with pytest.raises(_Captured):
            module.maz_noesy_2()
    finally:
        module.create = real_create

    return box['sys'], box['inter']


def test_the_srsk_source_is_matlabs_scalar_rebased_to_the_14n(declared):
    """maz_noesy_2.m declares `inter.srsk_sources=4;`, the 14N, as a scalar."""

    sys, inter = declared

    assert inter['relaxation'] == ['redfield', 'SRFK', 'SRSK']
    assert np.ndim(inter['srsk_sources']) == 0
    assert inter['srsk_sources'] == 3
    assert sys['isotopes'][inter['srsk_sources']] == '14N'


def test_the_declared_source_drives_the_srsk_branch(declared):
    """The SRSK source loop of relaxation.m on the example's declared source and J(1H,14N) values.

    Spins 0, 2 and 4 are J-coupled to the 14N at [3][0], [3][2] and [3][4], so
    each receives R2 = (1/3)*A^2*Sk*(Sk+1)*(T1k + T2k/(1+dw^2*T2k^2)) with
    A = 2*pi*J and Sk = 1. Spin 1 is not coupled to it and receives nothing.
    """

    sys, inter = declared
    source = inter['srsk_sources']
    scalar = [row[:KEPT_SPINS] for row in inter['coupling']['scalar'][:KEPT_SPINS]]
    reduced = {
        'zeeman': {'matrix': inter['zeeman']['matrix'][:KEPT_SPINS]},
        'coupling': {'scalar': scalar},
        'relaxation': ['t1_t2', 'SRSK'],
        'r1_rates': [SOURCE_RATE if n == source else 0.0 for n in range(KEPT_SPINS)],
        'r2_rates': [SOURCE_RATE if n == source else 0.0 for n in range(KEPT_SPINS)],
        'srsk_sources': source,
        'equilibrium': 'zero',
        'rlx_keep': 'labframe',
    }
    spin_system = create({'magnet': sys['magnet'], 'isotopes': sys['isotopes'][:KEPT_SPINS], 'output': 'hush'}, reduced)
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})

    R = relaxation(spin_system)
    R = R.toarray() if sps.issparse(R) else np.asarray(R)

    def rate(oper, spin):
        rho = state(spin_system, [oper], [spin])
        rho = (rho.toarray() if sps.issparse(rho) else np.asarray(rho)).ravel()
        rho = rho / np.linalg.norm(rho, 2)
        return -np.real(rho.conj() @ (R @ rho))

    # relaxation.m's closing R=complex(clean_up(spin_system,R,spin_system.tols.rlx_zero)) rounds
    # every element of R to the rlx_zero grid, in MATLAB and here alike, so one grid step bounds
    # the comparison
    grid = spin_system['tols']['rlx_zero']
    Tk = 1 / SOURCE_RATE
    basefrqs = spin_system['inter']['basefrqs']
    for n, J in ((0, 4.4), (2, 5.2), (4, 44.8)):
        assert scalar[source][n] == J
        A = 2 * np.pi * J
        delta_omega = basefrqs[n] - basefrqs[source]
        expected = (1 / 3) * A**2 * 1 * (1 + 1) * (Tk + Tk / (1 + delta_omega**2 * Tk**2))
        assert rate('L+', n) == pytest.approx(expected, rel=0, abs=grid)

    assert rate('L+', 1) == 0.0
    assert rate('Lz', source) == pytest.approx(SOURCE_RATE, rel=0, abs=grid)
