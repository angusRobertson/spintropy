"""Quantifies the k-space regridding divergence in experiments/imaging/spiral.py.

**This file fixes nothing.** It measures a divergence that is not being
closed, so that its size is on record and cannot drift unnoticed.

`spiral.m` regrids the spiral trajectory onto a Cartesian grid with
`griddata(spiral_kx,spiral_ky,spiral_z,X,Y,'cubic')`, and spiral.py calls
`scipy.interpolate.griddata(..., method='cubic')`. Against MATLAB R2025b's
values in `tests/reference_data/convention_reference.json` the two are
not alike:

| scattered geometry | method | max abs difference | scale | median |
|---|---|---:|---:|---:|
| well-spread disc | `linear` | 1.1e-16 | 0.560 | 0 |
| well-spread disc | `cubic` | 2.9e-3 | 0.575 | 6.5e-4 |
| **spiral** | `linear` | 3.1e-16 | 0.668 | 1.3e-17 |
| **spiral** | `cubic` | **0.80** | 0.738 | 0.077 |

Three things follow, and the first two are why this is a real finding rather
than noise.

- **It is not a defect of spiral.py.** `linear` agrees to machine precision on
  both geometries, which exercises the same triangulation, the same grid
  orientation and the same column-major storage. Only `cubic` differs.
- **The NaN masks agree exactly**, on both geometries, so the convex-hull
  containment test is identical too.
- **The geometry `spiral.m` actually uses is the bad one.** A spiral is a
  curve, so its Delaunay triangulation is full of slivers, and scipy's C1
  cubic, built on slivers, is dominated by its gradient estimates. The
  well-spread control disagrees by 0.5%; the real trajectory disagrees by 108%
  of its own amplitude at the worst grid point, with a median of 10%.

The golden was captured on the gradient-amplitude spiral, and `spiral.m`
regrids on the *integral* of the same waveform -- still a spiral, still a
curve, still sliver-triangulated -- so the measurement above characterises the
interpolant on the geometry this sequence uses. It is a statement about
`griddata`, not about which of the two spirals is fed to it.

**No numerical parity claim may be made for a spiral-imaging example** while
the divergence stands.
"""

from __future__ import annotations

import itertools

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import scipy.sparse as sps  # noqa: E402
from scipy.interpolate import griddata  # noqa: E402

from _reference import load_reference  # noqa: E402
from _device_standin import DeviceArray, install_device_backend, to_host
from spintropy import basis, create, imaging, kxlabel, kylabel, spin, state  # noqa: E402
from spintropy.experiments.imaging import spiral as spiral_module  # noqa: E402

# matplotlib's own text sizes, whatever an earlier test left in rcParams
MATPLOTLIB_TEXT_SIZES = {
    'font.size': 10.0,
    'xtick.labelsize': 'medium',
    'ytick.labelsize': 'medium',
    'axes.labelsize': 'medium',
}


@pytest.fixture(scope='module')
def ref():
    return load_reference('convention_reference')


def _regrid(ref, xs, ys, zs, method):
    """Reproduce spiral.m's `griddata` call, on the golden's own grid."""
    grid_x = np.asarray(ref['spiral']['x_grid'], dtype=float)
    grid_y = np.asarray(ref['spiral']['y_grid'], dtype=float)
    X, Y = np.meshgrid(grid_x, grid_y, indexing='ij')
    points = np.column_stack([np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)])
    return griddata(points, np.asarray(zs, dtype=float), (X, Y), method=method)


def _matlab(ref, key, field):
    ng = ref['spiral']['ngrid']
    return np.asarray(ref[key][field], dtype=float).reshape((ng, ng), order='F')


GEOMETRIES = [
    ('spiral', 'spiral', 'spiral_x', 'spiral_y', 'spiral_z'),
    ('blob', 'blob', 'x', 'y', 'z'),
]


class TestTheRegriddingIsWiredCorrectly:
    """The control. If these fail, the cubic numbers below mean nothing."""

    @pytest.mark.parametrize('label, key, fx, fy, fz', GEOMETRIES)
    def test_linear_regridding_matches_matlab_exactly(self, ref, label, key, fx, fy, fz):
        want = _matlab(ref, key, 'fid_linear')
        got = _regrid(ref, ref[key][fx], ref[key][fy], ref[key][fz], 'linear')
        both = np.isfinite(want) & np.isfinite(got)
        assert np.array_equal(np.isfinite(want), np.isfinite(got))
        assert np.max(np.abs(want[both] - got[both])) < 1e-14

    @pytest.mark.parametrize('label, key, fx, fy, fz', GEOMETRIES)
    def test_the_convex_hull_containment_agrees(self, ref, label, key, fx, fy, fz):
        """Both languages return NaN outside the hull of the scattered data,
        and they choose the same points."""
        want = _matlab(ref, key, 'fid')
        got = _regrid(ref, ref[key][fx], ref[key][fy], ref[key][fz], 'cubic')
        assert np.array_equal(np.isfinite(want), np.isfinite(got))

    def test_the_spiral_grid_is_partly_outside_the_hull(self, ref):
        """Guard on the test above: an all-finite grid would make it vacuous."""
        ng = ref['spiral']['ngrid']
        assert 0 < ref['spiral']['n_nan'] < ng**2
        assert ref['spiral']['n_nan'] == 84


class TestTheCubicDivergenceIsBounded:
    """Not a fix. A tripwire with the measured numbers in it."""

    def test_the_well_spread_case_is_within_one_percent(self, ref):
        want = _matlab(ref, 'blob', 'fid')
        got = _regrid(ref, ref['blob']['x'], ref['blob']['y'], ref['blob']['z'], 'cubic')
        both = np.isfinite(want) & np.isfinite(got)
        relative = np.max(np.abs(want[both] - got[both])) / np.max(np.abs(want[both]))
        assert relative < 1e-2

    def test_the_spiral_case_is_not(self, ref):
        """Asserted from BELOW as well as above. If a future scipy release, or
        a reimplementation, brings this down, the assertion fails and the
        numbers recorded for this gap have to be revisited -- which is the
        point of recording it rather than leaving it unmeasured.
        """
        want = _matlab(ref, 'spiral', 'fid')
        got = _regrid(ref, ref['spiral']['spiral_x'], ref['spiral']['spiral_y'], ref['spiral']['spiral_z'], 'cubic')
        both = np.isfinite(want) & np.isfinite(got)
        scale = np.max(np.abs(want[both]))
        worst = np.max(np.abs(want[both] - got[both])) / scale
        median = np.median(np.abs(want[both] - got[both])) / scale
        assert 0.5 < worst < 2.0
        assert 0.05 < median < 0.5

    def test_the_spiral_triangulation_really_is_degenerate(self, ref):
        """The explanation, checked rather than asserted: the spiral's
        Delaunay triangles are far more eccentric than the disc's."""
        from scipy.spatial import Delaunay

        def worst_aspect(xs, ys):
            points = np.column_stack([np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)])
            tri = Delaunay(points)
            ratios = []
            for simplex in tri.simplices:
                a, b, c = points[simplex]
                sides = np.array(
                    [
                        np.linalg.norm(b - a),
                        np.linalg.norm(c - b),
                        np.linalg.norm(a - c),
                    ]
                )
                # 2-D cross product by hand: np.cross deprecated it in numpy 2
                area = 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                if area > 0:
                    ratios.append(sides.max() ** 2 / area)
            return float(np.median(ratios))

        spiral = worst_aspect(ref['spiral']['spiral_x'], ref['spiral']['spiral_y'])
        blob = worst_aspect(ref['blob']['x'], ref['blob']['y'])
        assert spiral > 5.0 * blob


# ---------------------------------------------------------------------------
# What is handed to `griddata`: the k-space trajectory, not the instantaneous
# gradient amplitudes, and an image with no transpose-and-flip
# ---------------------------------------------------------------------------

# sqrt(400)/2 = 10, so the query grid is 10x10 and 56 of its 100 points fall
# inside the convex hull of the trajectory. A smaller count leaves the grid
# entirely outside the hull, every value NaN, and the comparison vacuous.
SPIRAL_NPTS = 400


def _toy_step():
    """A deterministic stand-in for `step()`, bounded so the FID has a scale.

    `spiral()` calls it twice for the two pulses and once per trajectory point,
    always with the same state vector shape, so a call counter reproduces the
    whole sequence exactly. Bounded rather than growing: an unbounded factor
    puts the image at 1e77 and makes every relative number below unreadable.
    """
    counter = itertools.count(1)

    def step(spin_system, generator, rho, duration):
        n = next(counter)
        return rho * np.exp(1j * 0.017 * n) * (1.0 + 0.2 * np.cos(0.03 * n))

    return step


def _toy_parameters():
    """`imaging/spiral_2d.py`'s own gradient settings, at a testable size.

    `rho0` and `coil` are deliberately NOT orthogonal: with `coil'*rho0 == 0`
    the toy step only rescales, every detected point is zero, and the image is
    identically zero however it is reconstructed.
    """
    return {
        'spins': ['1H'],
        'npts': [1, 1],
        'rho0': np.array([[1.0 + 0j], [0.5 + 0j]]),
        'coil': np.array([[1.0 + 0j], [3.0 - 1.0j]]),
        't_echo': 1e-3,
        'spiral_frq': 5e4,
        'spiral_dur': 5e-3,
        'spiral_npts': SPIRAL_NPTS,
        'grad_amp': 5e-2,
    }


SPIN_SYSTEM_TOY = {'bas': {'formalism': 'sphten-liouv'}}


def _run_spiral(monkeypatch):
    """Drive `spiral()` with every Spinach call replaced by a stand-in."""
    monkeypatch.setattr(
        spiral_module, 'operator', lambda ss, op, sp: sps.csc_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    )
    monkeypatch.setattr(spiral_module, 'step', _toy_step())
    monkeypatch.setattr(spiral_module, 'evolution', lambda ss, L, d, rho, t, n, mode: rho)
    monkeypatch.setattr(spiral_module, 'apodisation', lambda ss, fid, kernels: fid)
    monkeypatch.setattr(spiral_module, 'kfigure', plt.figure)
    monkeypatch.setattr(spiral_module, 'report', lambda *a, **k: None)
    matrix = sps.csc_matrix((2, 2))
    gradients = [sps.eye(2, format='csc'), sps.eye(2, format='csc')]
    return spiral_module.spiral(SPIN_SYSTEM_TOY, _toy_parameters(), matrix, matrix, matrix, gradients, matrix)


def _transcribed(gam=None, k_space=True, flip=False, merge=True, return_samples=False):
    """An independent transcription of spiral.m, written from the .m.

    Deliberately not routed through `spiral.py`: this is what spiral.py is
    checked against. `gam`, `k_space` and `flip` each turn one feature back
    into the gradient-amplitude reconstruction, one deviation at a time.
    """
    p = _toy_parameters()
    step = _toy_step()

    rho = p['rho0']
    # The 90-degree pulse, then the 180-degree pulse
    rho = step(None, None, rho, None)
    rho = step(None, None, rho, None)

    # The gradient waveform, sampled on the propagator's own grid of step
    # dur/npts, the step that time_step uses below
    time_grid = np.arange(p['spiral_npts']) * (p['spiral_dur'] / p['spiral_npts'])
    spiral_x = time_grid * (p['grad_amp'] / p['spiral_dur']) * np.cos(p['spiral_frq'] * time_grid)
    spiral_y = time_grid * (p['grad_amp'] / p['spiral_dur']) * np.sin(p['spiral_frq'] * time_grid)

    # The k-space trajectory in cycles per metre
    time_step = p['spiral_dur'] / p['spiral_npts']
    if gam is None:
        gam = spin(p['spins'][0])[1]
    spiral_kx = (gam / (2 * np.pi)) * time_step * np.concatenate(([0.0], np.cumsum(spiral_x[:-1])))
    spiral_ky = (gam / (2 * np.pi)) * time_step * np.concatenate(([0.0], np.cumsum(spiral_y[:-1])))

    # Detect, then propagate
    spiral_z = np.zeros(p['spiral_npts'], dtype=complex)
    for n in range(p['spiral_npts']):
        spiral_z[n] = (p['coil'].conj().T @ rho).ravel()[0]
        rho = step(None, None, rho, None)

    # Resample onto the square grid
    if k_space:
        sample_x, sample_y = spiral_kx, spiral_ky
        extent = np.max(np.hypot(spiral_kx, spiral_ky))
    else:
        sample_x, sample_y = spiral_x, spiral_y
        extent = p['grad_amp']
    size = int(np.sqrt(p['spiral_npts']) / 2)
    X, Y = np.meshgrid(np.linspace(-extent, extent, size), np.linspace(-extent, extent, size), indexing='ij')
    points = np.column_stack([sample_x, sample_y])
    values = spiral_z
    if return_samples:
        return spiral_kx, spiral_ky, spiral_z
    if merge:
        # Average the samples that sit exactly on one another, one at a time, keeping first-appearance order
        kept_points: list[np.ndarray] = []
        kept_values: list[list[complex]] = []
        for point, value in zip(points, values):
            for kept_idx, kept_point in enumerate(kept_points):
                if kept_point[0] == point[0] and kept_point[1] == point[1]:
                    kept_values[kept_idx].append(value)
                    break
            else:
                kept_points.append(point)
                kept_values.append([value])
        points = np.array(kept_points)
        values = np.array([sum(group) / len(group) for group in kept_values])
    fid = griddata(points, values, (X, Y), method='cubic')
    fid[np.isnan(fid)] = 0

    # Transform the regridded k-space into the image
    mri = np.real(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(fid))))
    return np.fliplr(mri.T) if flip else mri


def _text_sizes(axes):
    """The sizes, in points, of a drawn axes' x tick labels, its y tick labels and its two axis labels."""

    axes.figure.canvas.draw()
    return (
        {label.get_fontsize() for label in axes.get_xticklabels()},
        {label.get_fontsize() for label in axes.get_yticklabels()},
        axes.xaxis.label.get_fontsize(),
        axes.yaxis.label.get_fontsize(),
    )


def _labelled_reference(by_the_helpers):
    """The text sizes of a fresh axes holding one line, labelled by kxlabel and kylabel or by matplotlib."""

    # One line on a fresh axes
    figure = plt.figure()
    axes = figure.add_subplot()
    axes.plot([0.0, 1.0], [0.0, 1.0])

    # Its labels, through the helpers or through matplotlib's own setters
    if by_the_helpers:
        kxlabel('x', ax=axes)
        kylabel('y', ax=axes)
    else:
        axes.set_xlabel('x')
        axes.set_ylabel('y')

    # The sizes once drawn
    sizes = _text_sizes(axes)
    plt.close(figure)
    return sizes


class TestTheReconstructionIsOnTheKSpaceTrajectory:
    """The image is reconstructed on the k-space trajectory, and is not flipped.

    `spiral.m` integrates the gradient into a k-space trajectory in cycles per
    metre, regrids on that trajectory's own extent, and returns the image
    unflipped. The tests price this against the gradient-amplitude
    reconstruction, which regridded the FID onto instantaneous gradient
    amplitudes in T/m and then transposed and mirrored the image.
    """

    def test_the_image_matches_a_transcription_of_the_new_m(self, monkeypatch):
        """Bit-for-bit, not to a tolerance: the two evaluate the same
        expressions on the same operands in the same order."""
        got = _run_spiral(monkeypatch)
        plt.close('all')
        assert np.array_equal(got, _transcribed())

    def test_the_grid_is_not_the_gradient_amplitude_grid(self, monkeypatch):
        """The gradient-amplitude coordinates, priced. `k_max` is of order 1e1
        cycles/m against a `grad_amp` of 5e-2 T/m, so this is not a rescaling
        of the same picture -- the trajectory is the INTEGRAL of the waveform
        and is a different curve."""
        got = _run_spiral(monkeypatch)
        plt.close('all')
        was = _transcribed(k_space=False, flip=True)
        assert np.max(np.abs(got - was)) > 1.0 * np.max(np.abs(got))

    def test_the_transpose_and_flip_is_gone(self, monkeypatch):
        """No `mri=fliplr(mri');` is applied. Guarded from below:
        an image that happened to be symmetric under it would make this
        vacuous, and the toy FID is not."""
        got = _run_spiral(monkeypatch)
        plt.close('all')
        assert not np.array_equal(got, np.fliplr(got.T))
        assert np.max(np.abs(got - np.fliplr(got.T))) > 1.0 * np.max(np.abs(got))

    def test_the_gyromagnetic_ratio_is_taken_and_not_the_multiplicity(self):
        """`gam=spin(parameters.spins{1})` takes MATLAB's FIRST output.

        Spinach declares `[gamma,multiplicity,data]=spin(name)` and spintropy's
        `spin` returns `(multiplicity, gamma, data)`, so a transcription of that
        line that takes the first output binds `gam = 2`. This pins spiral.py's
        `_, gam, _ = spin(...)` against the value, not against the shape.
        """
        multiplicity, gamma, _ = spin('1H')
        assert multiplicity == 2
        assert gamma > 2.6e8

    def test_a_wrong_gam_cannot_move_the_image(self, monkeypatch):
        """Recorded so nobody hunts an image difference `gam` cannot cause.

        The trajectory, its extent `k_max` and hence the query grid all carry
        the same positive factor, and both the Delaunay triangulation and the
        interpolant are invariant under a uniform isotropic scaling. Taking
        the multiplicity instead of the magnetogyric ratio therefore corrupts
        only the PLOTTED k-space axis.

        The tolerance is 1e-6, and the reason is conditioning rather than a
        weaker claim. Swept over nine decades of `gam`, the relative residual is
        3.3e-15 at the true value and NON-MONOTONIC elsewhere -- identical at
        gam=1 and gam=2 (2.3e-7), identical again at 1e3 and 1e6 (9.8e-11),
        1.1e-9 at 2.675e9. A broken invariance would grow with the scale factor;
        a triangulation whose only sensitivity is tie-breaking lands in buckets,
        which is what this is.
        """
        got = _run_spiral(monkeypatch)
        plt.close('all')
        wrong = _transcribed(gam=2.0)
        assert np.max(np.abs(got - wrong)) < 1e-6 * np.max(np.abs(got))

    def test_the_axes_are_labelled_in_cycles_per_metre(self, monkeypatch):
        """The plotted spiral is the k-space trajectory, so 'X gradient
        amplitude, T/m' would be the wrong label on the right curve."""
        _run_spiral(monkeypatch)
        axes = plt.gcf().axes[0]
        assert axes.get_xlabel() == '$k_x$, cycles per metre'
        assert axes.get_ylabel() == '$k_y$, cycles per metre'
        plt.close('all')

    def test_the_axes_are_labelled_by_kxlabel_and_kylabel(self, monkeypatch):
        """spiral.m labels the sampling spiral with kxlabel and kylabel, which set the text sizes of the axes."""

        # The two ways of labelling, and the spiral's figure, all from matplotlib's own sizes
        with matplotlib.rc_context(MATPLOTLIB_TEXT_SIZES):
            by_the_helpers = _labelled_reference(True)
            by_matplotlib = _labelled_reference(False)
            _run_spiral(monkeypatch)
            drawn = _text_sizes(plt.gcf().axes[0])
        plt.close('all')

        # The helpers set sizes of their own, so the two ways of labelling can be told apart
        assert by_the_helpers != by_matplotlib

        # The spiral's axes are labelled as the helpers label an axes
        assert drawn == by_the_helpers


class TestCoincidingSamplesAreAveragedBeforeRegridding:
    """Two samples of the trajectory sit exactly at k=0, and are merged first."""

    @staticmethod
    def _record_griddata(monkeypatch):
        recorded = {}
        real_griddata = spiral_module.spi.griddata

        def recording_griddata(points, values, xi, method):
            recorded['points'] = np.array(points)
            recorded['values'] = np.array(values)
            return real_griddata(points, values, xi, method=method)

        monkeypatch.setattr(spiral_module.spi, 'griddata', recording_griddata)
        return recorded

    def test_the_two_k_zero_samples_reach_griddata_as_their_mean(self, monkeypatch):
        """The merged sample carries the mean of the two, real and imaginary parts alike."""
        recorded = self._record_griddata(monkeypatch)
        _run_spiral(monkeypatch)
        plt.close('all')
        kx, ky, z = _transcribed(return_samples=True)
        assert kx[0] == 0.0 and ky[0] == 0.0 and kx[1] == 0.0 and ky[1] == 0.0
        assert z[0] != z[1]
        at_origin = np.all(recorded['points'] == 0.0, axis=1)
        assert at_origin.sum() == 1
        merged = recorded['values'][at_origin][0]
        assert merged.real == (z[0].real + z[1].real) / 2
        assert merged.imag == (z[0].imag + z[1].imag) / 2

    def test_the_regridded_value_at_k_zero_is_the_mean(self, monkeypatch):
        """Evaluated at the origin, the regridding returns the mean of the two samples."""
        recorded = self._record_griddata(monkeypatch)
        _run_spiral(monkeypatch)
        plt.close('all')
        _, _, z = _transcribed(return_samples=True)
        at_origin = griddata(recorded['points'], recorded['values'], np.array([[0.0, 0.0]]), method='cubic')
        assert abs(at_origin[0] - (z[0] + z[1]) / 2) < 1e-12 * np.max(np.abs(z))

    def test_every_other_sample_is_passed_through_unchanged_and_in_order(self, monkeypatch):
        """Only the second k=0 sample is dropped: the rest keep their values and their order."""
        recorded = self._record_griddata(monkeypatch)
        _run_spiral(monkeypatch)
        plt.close('all')
        kx, ky, z = _transcribed(return_samples=True)
        assert recorded['points'].shape == (SPIRAL_NPTS - 1, 2)
        assert np.array_equal(recorded['points'][1:], np.column_stack([kx, ky])[2:])
        assert np.array_equal(recorded['values'][1:], z[2:])

    def test_the_merge_moves_the_image(self, monkeypatch):
        """The unmerged transcription differs from spiral.py's image: the merge is not a no-op."""
        got = _run_spiral(monkeypatch)
        plt.close('all')
        assert not np.array_equal(got, _transcribed(merge=False))


# ---------------------------------------------------------------------------
# The formalism gate: spiral.m accepts zeeman-liouv as well as sphten-liouv
# ---------------------------------------------------------------------------

IMAGE_NPTS = [12, 11]


def _spin_system(formalism):
    """One 1H at 3 T with a 1 Hz offset, in the given formalism."""
    sys = {'magnet': 3.0, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [1.0]}}
    return basis(create(sys, inter), {'formalism': formalism, 'approximation': 'none'})


def _real_run(formalism, monkeypatch):
    """Run the real spiral() through imaging() on a deterministic, asymmetric phantom.

    Hands back the image and the samples that reach the regridding, which are what the sequence
    measured before the interpolation.
    """
    spin_system = _spin_system(formalism)
    x, y = np.meshgrid(np.arange(IMAGE_NPTS[0]), np.arange(IMAGE_NPTS[1]), indexing='ij')
    parameters = {
        'spins': ['1H'],
        'decouple': [],
        'offset': 0.0,
        'grad_amp': 5e-2,
        'spiral_dur': 5e-3,
        'spiral_npts': SPIRAL_NPTS,
        'spiral_frq': 5e4,
        't_echo': 5e-3,
        'dims': [0.30, 0.25],
        'npts': list(IMAGE_NPTS),
        'deriv': ['period', 3],
        'rlx_ph': [],
        'rlx_op': [],
        'rho0_ph': [0.5 + np.mod(3 * x + 7 * y, 10) / 10],
        'rho0_st': [state(spin_system, 'Lz', '1H')],
        'coil_ph': [np.ones(IMAGE_NPTS)],
        'coil_st': [state(spin_system, 'L+', '1H')],
        'u': np.zeros(IMAGE_NPTS),
        'v': np.zeros(IMAGE_NPTS),
        'diff': 0,
    }

    # Keep the samples that reach the regridding
    recorded = {}
    real_griddata = spiral_module.spi.griddata

    def recording_griddata(points, values, xi, method):
        recorded['values'] = np.array(values)
        return real_griddata(points, values, xi, method=method)

    monkeypatch.setattr(spiral_module.spi, 'griddata', recording_griddata)
    mri = imaging(spin_system, spiral_module.spiral, parameters)
    plt.close('all')
    return mri, recorded['values']


def test_a_zeeman_liouv_system_is_accepted_and_its_samples_are_twice_the_sphten_liouv_ones(monkeypatch):
    """The formalisms normalise state vectors differently.

    MATLAB R2025b, spiral.m on this problem: the zeeman-liouv image is 2 times the sphten-liouv one to 1.8e-13
    on a scale of 5.17.

    The scipy cubic regridding amplifies a rounding difference of the samples on this sliver triangulation
    to 4e-6 of the image, so the identity is pinned on the samples that reach it.
    """
    sphten_image, sphten_samples = _real_run('sphten-liouv', monkeypatch)
    zeeman_image, zeeman_samples = _real_run('zeeman-liouv', monkeypatch)
    assert sphten_image.shape == (10, 10) == zeeman_image.shape
    scale = np.abs(sphten_samples).max()
    assert scale > 0
    np.testing.assert_allclose(zeeman_samples, 2 * sphten_samples, rtol=0, atol=1e-10 * scale)


def test_a_formalism_that_is_neither_is_refused_with_the_message_of_the_m():
    wrong = {'bas': {'formalism': 'zeeman-hilb'}}
    matrix = sps.csc_matrix((2, 2))
    with pytest.raises(ValueError, match='only available in sphten-liouv and zeeman-liouv formalisms'):
        spiral_module._grumble(wrong, {}, matrix, matrix, matrix, [matrix, matrix], matrix)


def test_a_device_state_is_detected_on_the_device_and_only_each_point_is_gathered(monkeypatch):
    """Under 'gpu', `step()` returns device states, and `spiral.m` computes coil'*rho on the device and gathers each
    point on its store into the host FID. The first point detects `evolution()`'s host state; from the second on,
    spiral.py moves the coil to the device once and gathers only the point, never the whole state. The image is the
    host image."""
    host = _run_spiral(monkeypatch)
    install_device_backend(monkeypatch)
    toy_step = _toy_step()
    monkeypatch.setattr(
        spiral_module,
        'step',
        lambda spin_system, generator, rho, duration: DeviceArray(
            toy_step(spin_system, generator, to_host(rho), duration)
        ),
    )
    monkeypatch.setattr(spiral_module, 'evolution', lambda ss, L, d, rho, t, n, mode: to_host(rho))
    gathered = []

    def recording_to_cpu(value):
        gathered.append(value)
        return to_host(value)

    monkeypatch.setattr(spiral_module, 'to_cpu', recording_to_cpu)
    matrix = sps.csc_matrix((2, 2))
    gradients = [sps.eye(2, format='csc'), sps.eye(2, format='csc')]
    device = spiral_module.spiral(SPIN_SYSTEM_TOY, _toy_parameters(), matrix, matrix, matrix, gradients, matrix)
    np.testing.assert_array_equal(np.asarray(device), np.asarray(host))
    device_gathers = [value for value in gathered if isinstance(value, DeviceArray)]
    assert len(device_gathers) == SPIRAL_NPTS - 1
    assert all(np.size(value) == 1 for value in gathered)
