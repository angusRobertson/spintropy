"""Tests for examples/fitting/fluoroalkanes/anti_difluorobutane.py.

anti_difluorobutane.m broadens the experimental spectrum with a 100-tap
Gaussian before fitting to it:

    filter=exp(-10*linspace(-1,1,100).^2);
    expt_data=conv(expt_data,filter,'same')/sum(filter);

MATLAB's ``conv(u,v,'same')`` is the central part of the full convolution
starting at 0-based offset ``floor(numel(v)/2)``. numpy's
``np.convolve(u, v, mode='same')`` starts at ``(len(v)-1)//2``. The two agree
for an odd-length kernel and are one sample apart for an even one, so with 100
taps ``np.convolve(..., mode='same')`` would shift the fit target by one point
(0.021 Hz) against an axis that is not shifted.

The example is in the hours tier, so the fit is not run. The optimiser and the
capture are replaced by recorders; everything before the fit -- loading,
normalisation, concatenation and the filter -- runs for real on the shipped
anti_dfb_proton.mat, which is byte-identical to Spinach's.

Ground truth is MATLAB R2026a, running the .m's data preparation, from the
``load`` through the filter, verbatim apart from ``load`` taking a full path,
on Spinach's copy of the .mat. It printed, among others::

    doc_conv_same [15 5 -9 7 6 7 -1]
    adfb_size 7502 1 isreal 1 class double
    adfb expt_data(1)=-0.00048745193484890902
    adfb expt_data(7000)=0.24564798143351926
    adfb argmax 5815 argmin 604 norm 8.6495809632472032

Coverage: SCOPE31-PARTIAL -- the preparation of the fit target only. The fit
itself is covered only by the corpus run.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.io import loadmat

from spintropy.demodata import demodata_path
from spintropy.examples.fitting.fluoroalkanes import anti_difluorobutane as module

# The .m's starting guess
GUESS = [24.08, 6.49, 1.44, 3.59, 15.73, 47.76, -13.58, 26.56, 1.7]

# MATLAB R2026a's expt_data(k) after the filter, keyed by the 1-based k it printed
MATLAB_EXPT_DATA = {
    1: -0.00048745193484890902,
    2: -0.00052069242666271482,
    3: -0.00055324965472017967,
    50: -0.00074212139439989284,
    51: -0.00074739154515080972,
    100: -0.0010268839657143916,
    1000: 0.058653674554363183,
    3751: 0.021983568452685103,
    3752: 0.022169674463280383,
    5000: 0.0013921404186120684,
    7000: 0.24564798143351926,
    7501: 0.008409842254628699,
    7502: 0.007867745983989519,
}
MATLAB_ARGMAX_1BASED = 5815
MATLAB_ARGMIN_1BASED = 604
MATLAB_NORM = 8.6495809632472032

# Measured agreement is 3.4e-16 relative at worst; the one-sample shift is 4e-3 at best
RTOL = 1e-12


@pytest.fixture(scope='module')
def recorded():
    """Run anti_difluorobutane() once with the fit replaced; return what reached the optimiser and the capture.

    The fake `fmin` never evaluates the objective, so no spin system is built.
    It hands back `x0 * 1.01`, a vector nothing else produces.
    """
    seen: dict = {}

    def fake_fmin(func, x0, **kwargs):
        seen['fmin_x0'] = np.array(x0, dtype=float, copy=True)
        seen['fmin_kwargs'] = dict(kwargs)
        return np.asarray(x0, dtype=float) * 1.01

    def fake_capture(**outputs):
        seen['capture'] = {name: np.array(value, copy=True) for name, value in outputs.items()}

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'fmin', fake_fmin)
    patch.setattr(module, 'spinach_capture', fake_capture)
    plt.close('all')
    try:
        module.anti_difluorobutane()
    finally:
        plt.close('all')
        patch.undo()
    return seen


def _normalised_concatenated_data() -> np.ndarray:
    """The .m's loading, normalisation and concatenation, rebuilt here independently of the example."""
    data = loadmat(demodata_path('mat', 'fluoroalkanes', 'anti_dfb_proton.mat'))
    ch = data['ch_expt_data'].ravel(order='F')
    me = data['me_expt_data'].ravel(order='F')
    ch = -2 * ch / np.trapezoid(ch, data['ch_axis_hz'].ravel(order='F'))
    me = -6 * me / np.trapezoid(me, data['me_axis_hz'].ravel(order='F'))
    return np.concatenate([ch, me])


def test_the_premise_matlab_and_numpy_centre_an_even_kernel_differently():
    """MATLAB's documented conv example, measured in R2026a: conv(u,v,'same') == [15 5 -9 7 6 7 -1].

    numpy's 'same' starts one sample earlier for this 4-tap kernel. This holds
    whatever the example does -- it is why the example cannot use numpy's 'same'.
    """
    u = np.array([-1, 2, 3, -2, 0, 1, 2])
    v = np.array([2, 4, -1, 1])
    full = np.convolve(u, v)

    assert np.array_equal(full[len(v) // 2 : len(v) // 2 + len(u)], [15, 5, -9, 7, 6, 7, -1])
    assert np.array_equal(np.convolve(u, v, mode='same'), [0, 15, 5, -9, 7, 6, 7])


def test_the_fit_target_has_matlab_shape_and_type(recorded):
    """MATLAB: adfb_size 7502 1 isreal 1 class double -- a real column of 5001 + 2501 points."""
    expt_data = recorded['capture']['expt_data']

    assert expt_data.shape == (7502,)
    assert expt_data.dtype == np.float64


@pytest.mark.parametrize('k', sorted(MATLAB_EXPT_DATA))
def test_the_fit_target_matches_matlab_sample_by_sample(recorded, k):
    """expt_data(k) after the .m's filter, as MATLAB R2026a printed it."""
    expt_data = recorded['capture']['expt_data']

    np.testing.assert_allclose(expt_data[k - 1], MATLAB_EXPT_DATA[k], rtol=RTOL, atol=0)


def test_the_fit_target_peaks_where_matlab_puts_them(recorded):
    """MATLAB: argmax 5815 argmin 604 norm 8.6495809632472032 (1-based indices).

    A one-sample shift moves both extrema one index to the right.
    """
    expt_data = recorded['capture']['expt_data']

    assert int(np.argmax(expt_data)) + 1 == MATLAB_ARGMAX_1BASED
    assert int(np.argmin(expt_data)) + 1 == MATLAB_ARGMIN_1BASED
    np.testing.assert_allclose(np.linalg.norm(expt_data), MATLAB_NORM, rtol=RTOL, atol=0)


def test_the_fit_target_is_the_floor_centred_slice_everywhere(recorded):
    """Every sample, not only the thirteen MATLAB printed: full convolution from offset floor(100/2) = 50."""
    x = _normalised_concatenated_data()
    filt = np.exp(-10 * np.linspace(-1, 1, 100) ** 2)
    expected = np.convolve(x, filt)[50 : 50 + len(x)] / np.sum(filt)

    np.testing.assert_allclose(recorded['capture']['expt_data'], expected, rtol=RTOL, atol=0)


def test_the_axis_is_not_shifted_with_it(recorded):
    """The .m's axis_hz=[ch_axis_hz; me_axis_hz], untouched by the filter."""
    data = loadmat(demodata_path('mat', 'fluoroalkanes', 'anti_dfb_proton.mat'))
    expected = np.concatenate([data['ch_axis_hz'].ravel(order='F'), data['me_axis_hz'].ravel(order='F')])

    assert np.array_equal(recorded['capture']['axis_hz'], expected)


def test_the_fit_starts_at_the_m_guess_and_its_result_is_captured(recorded):
    """The .m's fminsearch from `guess`; the returned vector is the answer."""
    np.testing.assert_array_equal(recorded['fmin_x0'], GUESS)
    np.testing.assert_allclose(recorded['capture']['answer'], np.array(GUESS) * 1.01, rtol=1e-15, atol=0)
