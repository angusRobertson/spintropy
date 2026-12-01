"""Tests for examples/fitting/nmr_kinetics/glucose_exsy_b.py.

glucose_exsy_b.m fits a simulated 2D spectrum to an experimental one that it
loads and reorients with Spinach's anti-diagonal transpose:

    load('glucose_expt_b.mat','spec');
    expt_spec=atranspose(spec);

``kernel/utilities/atranspose.m`` is ``M=transpose(rot90(M,2))``, so
``expt_spec(i,j) == spec(N+1-j,N+1-i)``. A plain ``.T`` drops the
``rot90(.,2)``: its fit target would be MATLAB's turned through 180 degrees,
with both frequency axes reversed, and nothing would raise because the shapes
agree.

The example is in the hours tier, so the fit is not run. The optimiser and the
capture are replaced by recorders; the fake ``fmin`` never evaluates the
objective, so no spin system is built. ``expt_spec`` is read out of the
objective it was handed, whose closure carries it, so what is checked is the
array the example actually fits against.

Ground truth is MATLAB R2026a: Spinach's glucose_expt_b.mat, byte-identical to
the shipped copy, loaded and passed through Spinach's own ``atranspose.m``. It
printed, among others::

    glu_size 1024 1024 isreal 1 class double
    glu expt_spec(1,1)=159.4263916015625 spec(1,1)=-78.3511962890625
    glu expt_spec(4,701)=-166.8922119140625 spec(4,701)=203.7861328125
    glu norm 323876.71484906279 reldiff_vs_plain_transpose 1.389330459332381

Coverage: SCOPE31-PARTIAL -- the fit target only. The simulation and the fit
are covered only by the corpus run.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.io import loadmat

from spintropy.demodata import demodata_path
from spintropy.examples.fitting.nmr_kinetics import glucose_exsy_b as module

# MATLAB R2026a's expt_spec(i,j) after atranspose, keyed by the 1-based (i,j) it printed
MATLAB_EXPT_SPEC = {
    (1, 1): 159.4263916015625,
    (1, 1024): -147.64599609375,
    (1024, 1): 73.77099609375,
    (4, 701): -166.8922119140625,
    (300, 800): 23.611328125,
    (512, 513): -170.5975341796875,
    (700, 200): -77.8746337890625,
    (1024, 1024): -78.3511962890625,
}


@pytest.fixture(scope='module')
def spec():
    """The shipped experimental spectrum, loaded independently of the example."""
    return loadmat(demodata_path('expt', 'glucose_expt_b.mat'))['spec']


@pytest.fixture(scope='module')
def expt_spec():
    """Run glucose_exsy_b() once with the fit replaced; return the `expt_spec` its objective closes over."""
    seen: dict = {}

    def fake_fmin(func, x0, **kwargs):
        seen['objective'] = func
        return np.asarray(x0, dtype=float)

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'fmin', fake_fmin)
    patch.setattr(module, 'spinach_capture', lambda **outputs: None)
    patch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    try:
        module.glucose_exsy_b()
    finally:
        plt.close('all')
        patch.undo()

    objective = seen['objective']
    free = dict(zip(objective.__code__.co_freevars, (cell.cell_contents for cell in objective.__closure__)))
    return np.asarray(free['expt_spec'])


def test_the_fit_target_has_matlab_shape_and_type(expt_spec):
    """MATLAB: glu_size 1024 1024 isreal 1 class double."""
    assert expt_spec.shape == (1024, 1024)
    assert expt_spec.dtype == np.float64


@pytest.mark.parametrize('ij', sorted(MATLAB_EXPT_SPEC), ids=lambda ij: f'{ij[0]}-{ij[1]}')
def test_the_fit_target_matches_matlab_point_by_point(expt_spec, ij):
    """expt_spec(i,j) after the .m's atranspose, as MATLAB R2026a printed it.

    A transpose only moves values, so agreement is exact: every one of these
    is a short binary fraction that %.17g printed in full.
    """
    i, j = ij

    assert expt_spec[i - 1, j - 1] == MATLAB_EXPT_SPEC[ij]


def test_the_fit_target_is_the_anti_diagonal_transpose_everywhere(expt_spec, spec):
    """atranspose.m: M=transpose(rot90(M,2)), i.e. expt_spec[i, j] == spec[N-1-j, N-1-i] (0-based)."""
    n = spec.shape[0]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')

    assert np.array_equal(expt_spec, spec[n - 1 - j, n - 1 - i])


def test_the_fit_target_is_as_far_from_a_plain_transpose_as_matlab_s(expt_spec, spec):
    """MATLAB: reldiff_vs_plain_transpose 1.389330459332381, Frobenius norms.

    A plain transpose would give zero here, so this is also the measure of how
    far a plain transpose would be from the target.
    """
    reldiff = np.linalg.norm(expt_spec - spec.T) / np.linalg.norm(expt_spec)

    np.testing.assert_allclose(reldiff, 1.389330459332381, rtol=1e-12, atol=0)
