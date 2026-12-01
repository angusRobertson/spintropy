"""Tests for examples/optimal_control/static_powder_control.py (SCOPE31-PARTIAL).

The ensemble's resonance-offset generator. `static_powder_control.m` builds it as

    Dz=operator(spin_system,'Lz','2H');

and hands it to `optimcon` as `control.off_ops={Dz}` beside
`control.offsets={linspace(-1e3,1e3,5)}`. `ens_block` then adds
`2*pi*offset*off_ops{k}` to every drift, so the pulse is optimised for
robustness against a +/-1 kHz offset of the 2H resonance. Built from `'Ly'`,
the ensemble would be a +/-1 kHz transverse field instead, which is a
different objective and so a different optimised waveform, while every run
would still converge and plot without error.

The example is `minutes` tier: it averages 100 powder orientations through
`parfor` and then runs a 100-iteration Newton-GRAPE optimisation. Nothing here
runs either. `drifts` is replaced by a stub, so no powder average and no pool,
and `optimcon` by a recorder that raises once it has the control structure, so
the example stops before the optimisation. `create`, `basis` and `operator` run
for real on the example's own single 2H.

Two independent checks on the offset generator:

- it is the object `static_powder_control.m` builds, `operator(...,'Lz','2H')`;
- it is diagonal in the spherical tensor basis with the projection number `m`
  of each basis state on its diagonal, because [Lz, T(l,m)] = m T(l,m). That
  identity does not go through `operator()` at all, and `ad(Ly)` fails it.

Coverage: the control and offset operators and the offset grid handed to
`optimcon`. The optimisation and the echo are not checked here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import lin2lm, operator
from spintropy.examples.optimal_control import static_powder_control as module


class _Captured(Exception):
    """Raised by the stand-in optimcon() once the control structure is recorded."""


@pytest.fixture(scope='module')
def handed_to_optimcon():
    """The (spin_system, control) the example hands to optimcon(), before any optimisation."""

    box = {}

    def stub_drifts(spin_system, context, parameters, assumptions):
        box['drifts_args'] = (context, parameters, assumptions)
        return [], 1

    def recording_optimcon(spin_system, control):
        box['spin_system'] = spin_system
        box['control'] = control
        raise _Captured()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, 'drifts', stub_drifts)
        mp.setattr(module, 'optimcon', recording_optimcon)
        with pytest.raises(_Captured):
            module.static_powder_control()

    return box['spin_system'], box['control']


def _dense(matrix):
    """A dense copy of a sparse or dense operator."""

    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def test_the_offset_generator_is_lz(handed_to_optimcon):
    """`control.off_ops={Dz}`, with `Dz` built from 'Lz' as static_powder_control.m builds it.

    A generator built from 'Ly' fails this comparison on every element that
    ad(Ly) couples.
    """

    spin_system, control = handed_to_optimcon

    assert len(control['off_ops']) == 1
    expected = _dense(operator(spin_system, 'Lz', '2H'))
    np.testing.assert_array_equal(_dense(control['off_ops'][0]), expected)


def test_the_offset_generator_is_diagonal_in_the_projection_numbers(handed_to_optimcon):
    """[Lz, T(l,m)] = m T(l,m): the offset commutation superoperator is diag(m) in the IST basis.

    For one spin-1 the nine basis states carry m = 0; 1, 0, -1; 2, 1, 0, -1, -2.
    The diagonal is read off the basis table through lin2lm, not through
    operator(), so this holds the generator to physics rather than to itself.
    """

    spin_system, control = handed_to_optimcon

    generator = _dense(control['off_ops'][0])
    _, projections = lin2lm(_dense(spin_system['bas']['basis']).ravel())

    np.testing.assert_allclose(generator, np.diag(projections.astype(float)), rtol=0, atol=1e-12)
    assert sorted(projections.tolist()) == [-2, -1, -1, 0, 0, 0, 1, 1, 2]


def test_the_offset_grid_is_five_points_over_one_kilohertz(handed_to_optimcon):
    """`control.offsets={linspace(-1e3,1e3,5)}` as the .m sets it, the generator's partner."""

    _, control = handed_to_optimcon

    assert len(control['offsets']) == 1
    np.testing.assert_array_equal(control['offsets'][0], np.array([-1000.0, -500.0, 0.0, 500.0, 1000.0]))


def test_the_controls_are_lx_and_ly(handed_to_optimcon):
    """`control.operators={Dx,Dy}`, built from 'Lx' and 'Ly' as static_powder_control.m builds them.

    The transverse pair, which must stay transverse while the offset generator
    is longitudinal.
    """

    spin_system, control = handed_to_optimcon

    assert len(control['operators']) == 2
    np.testing.assert_array_equal(_dense(control['operators'][0]), _dense(operator(spin_system, 'Lx', '2H')))
    np.testing.assert_array_equal(_dense(control['operators'][1]), _dense(operator(spin_system, 'Ly', '2H')))
