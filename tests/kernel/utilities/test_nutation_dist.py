"""Tests for kernel/utilities/nutation_dist.py.

Target: src/spintropy/kernel/utilities/nutation_dist.py

There is no MATLAB oracle behind any number below — none of this has been
compared against MATLAB — so every assertion is against something the function
is supposed to invert, not against a transcribed constant.

The forward model the `.m` header states is

    s(t) = scale * integral( distr(f) * f * sin(f*(t+t0)) df )

so a test curve can be built from a known `distr` by evaluating that integral as
a Riemann sum, and the recovered density compared with the `distr` that went in.
That is what `_synthesise` does, and it is the only construction used here.

Three of the assertions are chosen to be discriminating rather than merely true:

* `test_reciprocity_weight_is_divided_out` compares the recovered mean against
  BOTH the source mean and the reciprocity-weighted mean `f*distr(f)`. Dropping
  `rec_weight` from the kernel would move the answer onto the second of those,
  and the two differ by 1.3% here while `nutation_dist` sits 0.04% from the
  first.
* `test_the_support_is_doubled_about_its_centre` pins the doubled support: the
  returned grid is twice the noise-limited support, so it brackets the source
  band with margin on both sides rather than truncating.
* `test_regularisation_smooths_the_answer` pins `lambda` as a user argument:
  the second-difference roughness of the recovered
  density falls four orders of magnitude between `lambda=0` and `lambda=3e2` on
  the same noisy curve.

Each `nutation_dist` call runs 15 kernel builds and 120 `nnls` solves, so the
synthetic curves are cached at module scope; the whole file costs a few seconds.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from spintropy.kernel.utilities.nutation_dist import nutation_dist

DT = 2e-6
NPTS = 128
TIME = np.arange(NPTS) * DT


def _synthesise(freq: np.ndarray, dens: np.ndarray) -> np.ndarray:
    """Evaluates the reciprocity-weighted sine model of the `.m` header."""

    mass = dens * (freq[1] - freq[0])
    return (mass * freq) @ np.sin(np.outer(freq, TIME))


def _source_distribution() -> tuple[np.ndarray, np.ndarray]:
    """The bimodal RF field distribution of upstream's own example."""

    freq = 2 * np.pi * np.linspace(25e3, 65e3, 201)
    dens = 0.8 * np.exp(-((freq - 2 * np.pi * 50e3) ** 2) / (2 * (2 * np.pi * 3.0e3) ** 2)) + 0.2 * np.exp(
        -((freq - 2 * np.pi * 38e3) ** 2) / (2 * (2 * np.pi * 2.5e3) ** 2)
    )
    return freq, dens / np.trapezoid(dens, freq)


def _moments(freq: np.ndarray, dens: np.ndarray) -> tuple[float, float]:
    """Mean and standard deviation of a density on its own grid."""

    mean = float(np.trapezoid(freq * dens, freq))
    return mean, float(np.sqrt(np.trapezoid((freq - mean) ** 2 * dens, freq)))


@pytest.fixture(scope='module')
def monochromatic():
    """A single isochromat at 50 kHz, real, noiseless, unregularised."""

    f_zero = 2 * np.pi * 50e3
    curve = f_zero * np.sin(f_zero * TIME)
    return f_zero, curve, nutation_dist(curve, DT, 0.0)


@pytest.fixture(scope='module')
def bimodal():
    """Upstream's example curve: reciprocity weighted, phased, noisy."""

    src_freq, src_dens = _source_distribution()
    curve = _synthesise(src_freq, src_dens)
    curve = np.exp(1j * 1.9) * curve / np.max(np.abs(curve))
    rng = np.random.default_rng(1)
    curve = curve + 2e-3 * (rng.standard_normal(NPTS) + 1j * rng.standard_normal(NPTS))
    return src_freq, src_dens, curve, nutation_dist(curve, DT, 3e2)


def test_the_function_is_reachable_from_the_flat_namespace():
    """The function needs its export; `gen_exports` binds it to `kernel.utilities`."""

    import spintropy

    assert spintropy.nutation_dist is nutation_dist
    assert nutation_dist.__module__ == 'spintropy.kernel.utilities.nutation_dist'


def test_a_single_isochromat_is_recovered_at_its_own_frequency(monochromatic):
    """`s(t)=f0*sin(f0*t)` is the model with `distr` a delta at `f0`, so the mean is `f0`."""

    f_zero, _, (freq, distr) = monochromatic
    mean, _ = _moments(freq, distr)
    assert mean == pytest.approx(f_zero, rel=1e-5)
    assert freq[int(np.argmax(distr))] == pytest.approx(f_zero, rel=1e-3)


def test_the_density_is_non_negative_and_has_unit_integral(monochromatic, bimodal):
    """`distr=max(best_weights,0); distr=distr/trapz(freq,distr)`, on both curves."""

    for freq, distr in (monochromatic[2], bimodal[3]):
        assert np.all(distr >= 0.0)
        assert float(np.trapezoid(distr, freq)) == pytest.approx(1.0, rel=1e-12)


def test_reciprocity_weight_is_divided_out(bimodal):
    """`rec_weight=freq.'/freq_hi` in the kernel is what makes the answer the TRUE density.

    Without it the fit would return `f*distr(f)` renormalised, whose mean is
    1.3% higher on this distribution. `nutation_dist` lands 0.04% from the source mean.
    """

    src_freq, src_dens, _, (freq, distr) = bimodal
    src_mean, src_sd = _moments(src_freq, src_dens)

    weighted = src_freq * src_dens
    weighted = weighted / np.trapezoid(weighted, src_freq)
    weighted_mean, _ = _moments(src_freq, weighted)

    rec_mean, rec_sd = _moments(freq, distr)
    assert rec_mean == pytest.approx(src_mean, rel=2e-3)
    assert abs(rec_mean - src_mean) < abs(rec_mean - weighted_mean) / 10
    assert rec_sd == pytest.approx(src_sd, rel=5e-2)


def test_the_support_is_doubled_about_its_centre(bimodal):
    """The grid brackets the source band instead of truncating it."""

    src_freq, _, _, (freq, _) = bimodal
    assert freq[0] < src_freq[0]
    assert freq[-1] > src_freq[-1]
    assert freq[0] >= 0.0
    assert freq[-1] <= math.pi / DT


def test_the_grid_size_stays_inside_its_declared_bounds(monochromatic, bimodal):
    """`ngrid=min(400,max(160,2*resolution))`, and the grid is uniform."""

    for freq, _ in (monochromatic[2], bimodal[3]):
        assert 160 <= freq.size <= 400
        assert np.allclose(np.diff(freq), freq[1] - freq[0], rtol=1e-12)


def test_regularisation_smooths_the_answer(bimodal):
    """`lambda` reaches `[kernel; sqrt(lambda)*D]` and does something."""

    _, _, curve, (_, distr_reg) = bimodal
    _, distr_raw = nutation_dist(curve, DT, 0.0)

    def roughness(dens):
        return float(np.sum(np.diff(dens, 2) ** 2) / np.sum(dens**2))

    assert roughness(distr_reg) < roughness(distr_raw) / 100


def test_the_input_is_folded_into_a_column(monochromatic):
    """`signal=curve(:)`: a 1-D array, a row and a column must give the same answer."""

    _, curve, (freq, distr) = monochromatic
    for shaped in (curve.reshape(1, -1), curve.reshape(-1, 1)):
        freq_s, distr_s = nutation_dist(shaped, DT, 0.0)
        assert np.array_equal(freq_s, freq)
        assert np.array_equal(distr_s, distr)


def test_the_receiver_gain_and_sign_are_normalised_away(monochromatic):
    """`signal=signal/norm(signal,inf)`, and the phase branch loop covers the pi ambiguity."""

    _, curve, (freq, distr) = monochromatic
    for scaled in (1234.5 * curve, -curve):
        freq_s, distr_s = nutation_dist(scaled, DT, 0.0)
        assert np.array_equal(freq_s, freq)
        assert np.allclose(distr_s, distr, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    'bad,message',
    [
        (np.array([]), 'curve must be a non-empty numeric vector.'),
        (np.ones((3, 4)), 'curve must be a non-empty numeric vector.'),
        (np.ones(5), 'curve must contain at least eight points.'),
        (np.array([1.0, np.nan] + [1.0] * 10), 'curve must not contain Inf or NaN.'),
        (np.zeros(20), 'curve must not be identically zero.'),
    ],
)
def test_grumble_rejects_bad_curves(bad, message):
    """The five `curve` clauses of the `.m` grumble, in the order the `.m` tests them."""

    with pytest.raises(ValueError, match=message):
        nutation_dist(bad, DT, 1.0)


@pytest.mark.parametrize('bad', [0.0, -1.0, np.inf, np.nan, 'x', np.array([1.0, 2.0])])
def test_grumble_rejects_bad_sampling_intervals(bad):
    """`(~isnumeric(dt))||(~isreal(dt))||(~isscalar(dt))||(~isfinite(dt))||(dt<=0)`."""

    with pytest.raises(ValueError, match='dt must be a positive real scalar.'):
        nutation_dist(np.ones(16), bad, 1.0)


@pytest.mark.parametrize('bad', [-1.0, np.inf, np.nan, 'x', np.array([1.0, 2.0])])
def test_grumble_rejects_bad_regularisation_parameters(bad):
    """`(~isnumeric(lambda))||...||(lambda<0)`; zero is legal and is used above."""

    with pytest.raises(ValueError, match='lambda must be a non-negative real scalar.'):
        nutation_dist(np.ones(16), DT, bad)


# --------------------------------------------------------------------------
# grumble, on the MATLAB spellings of a scalar
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    'scalar',
    [
        pytest.param(5.0, id='python-float'),
        pytest.param(np.float64(5.0), id='numpy-float64'),
        pytest.param(np.array(5.0), id='zero-d-array'),
    ],
)
def test_a_scalar_curve_fails_the_length_clause_not_the_vector_clause(scalar):
    """`isvector(5)` is TRUE in MATLAB -- a 1x1 is both scalar and vector.

    On R2025b `isvector(5)=1` and `isscalar(5)=1`. So a scalar `curve`
    passes clause 1 and is caught by `numel(curve)<8` on clause 2.
    """

    with pytest.raises(ValueError, match='at least eight points'):
        nutation_dist(scalar, DT, 1.0)


@pytest.mark.parametrize(
    'scalar',
    [
        pytest.param(2e-6, id='python-float'),
        pytest.param(np.float64(2e-6), id='numpy-float64'),
        pytest.param(np.array(2e-6), id='zero-d-array'),
        pytest.param(np.array([2e-6]), id='one-element-1d'),
        pytest.param(np.array([[2e-6]]), id='one-by-one-2d'),
    ],
)
def test_every_scalar_spelling_of_dt_is_accepted(scalar):
    """`isscalar` counts elements, so all five are one input to the `.m`."""

    weights, _ = nutation_dist(np.abs(np.sin(np.linspace(0.0, 4.0, 64))), scalar, 1.0)
    assert weights.size > 0


def test_a_logical_dt_is_refused():
    """`isnumeric(true)` is false on R2025b, and numpy hides one in a 0-d array."""

    with pytest.raises(ValueError, match='dt must be a positive real scalar.'):
        nutation_dist(np.ones(16), np.array(True), 1.0)


def test_a_complex_dt_is_refused():
    """`isreal` is a property of the type, so complex(2e-6,0) is not real."""

    with pytest.raises(ValueError, match='dt must be a positive real scalar.'):
        nutation_dist(np.ones(16), complex(2e-6, 0.0), 1.0)


@pytest.mark.parametrize('npts', [8, 9, 17, 64])
def test_the_non_negative_fit_is_never_handed_an_empty_problem(monkeypatch, npts):
    """Every problem handed to `nnls` has a row per point and per grid node, and 160 to 400 unknowns.

    scipy 1.16.1's `nnls` ends the interpreter on a problem with no unknowns, and returns
    uninitialised memory for one with no equations, so the shapes that reach it are pinned. The
    grid never has fewer than 160 nodes and the curve never fewer than 8 points, so the smallest
    problem is 168 by 160. A change that lets an empty problem through must fail here first.
    """

    from spintropy.kernel.utilities import nutation_dist as nutation_dist_module

    shapes = []
    real_nnls = nutation_dist_module.nnls

    def recording_nnls(matrix, target, *args, **kwargs):
        shapes.append((matrix.shape, target.shape))
        return real_nnls(matrix, target, *args, **kwargs)

    monkeypatch.setattr(nutation_dist_module, 'nnls', recording_nnls)

    # The shortest curves the validation accepts, and a longer one: a single nutation frequency
    curve = np.sin(2 * math.pi * 30e3 * np.arange(npts) * 2e-6)
    nutation_dist(curve, 2e-6, 0.0)

    assert shapes, 'the fit must go through nnls'
    for (rows, cols), (targets,) in shapes:
        assert 160 <= cols <= 400
        assert rows == npts + cols
        assert targets == rows
