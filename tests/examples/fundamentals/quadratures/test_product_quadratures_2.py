"""Tests for examples/fundamentals/quadratures/product_quadratures_2.py.

The example follows the live .m: an RKMK-DP8 reference on 2^12 points, a
benchmark grid of ceil(2.^linspace(8,11,10)), seven methods per grid size,
LG4A among them, and the empirical convergence-order printout. A port of an
older revision gives every captured key (time_axis, mu_traj, bench) the wrong
shape and prints no orders, with nothing raised.

The example has never been timed and sits in no runtime tier, so it is not run
here with the real integrators. ``iserstep`` is replaced by a recorder whose
"integration" is exact by construction: the reference run leaves the state
alone, and a sweep of method number m (1..7, the .m's column order) on an
np-point grid adds, in equal steps along y, a total error of

    exp(-m*L + (L - 6.5)^2),    L = log(np)

``mu0`` has a y component of exactly zero, so bench(k, m) is that error divided
by norm(mu0). The curvature term makes the fitted slope depend on exactly which
grid points the fit uses, so an off-by-one in the .m's ``idx`` shows up.

Checked against the live .m:

- the reference is 4095 RKMK-DP8 steps of 0.5/4095, at t = (n-2)*dt_ref;
- the grid is ceil(2.^linspace(8,11,10)), as MATLAB printed it;
- each grid size runs the seven methods in the .m's order, each from mu0 and
  each at t = (n-2)*dt;
- bench is 10 x 7 and column m belongs to method m;
- the printout matches, line for line, what MATLAB R2026a printed running the
  .m's convergence-order block verbatim on the same synthetic bench;
- G is the live .m's Bloch-Maxwell generator, with its -mu(1) -mu(2) z-row;
- the captured keys have the live .m's shapes;
- the figure is scaled [1.8 1.0] and its right-hand legend names seven curves.

The store of each reference step into the real trajectory is checked as well.
Under the GPU backend step() returns its answers on the device and complex,
where on the CPU it drops an all-zero imaginary part; the example gathers each
answer and stores it as the CPU path would have returned it: real when the
imaginary part is all zero, either sign, and, when it is not, into a trajectory
made complex, as MATLAB makes an array complex when a complex value is stored
into it. A nonzero imaginary part is never dropped.

Coverage: SCOPE31-PARTIAL -- everything the example itself decides. The
integrators it calls are not exercised here.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from types import SimpleNamespace

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy.examples.fundamentals.quadratures import product_quadratures_2 as module
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES

# The .m's reference grid: np_ref=2^12; dt_ref=0.5/(np_ref-1)
NP_REF = 2**12
DT_REF = 0.5 / (NP_REF - 1)

# The column order of bench, as the .m's benchmarking loop sweeps the methods
METHODS = ['PWCL', 'LG2', 'LG4', 'LG4A', 'RKMK4', 'RKMK-DP5', 'RKMK-DP8']

# ceil(2.^linspace(8,11,10)), printed by MATLAB R2026a
GRID_MATLAB = [256, 323, 407, 512, 646, 813, 1024, 1291, 1626, 2048]

# euler2dcm(0,pi*178/180,0)*[0 0 1]', printed by MATLAB R2026a with %.17g
MU0_MATLAB = np.array([0.034899496702500699, 0.0, -0.99939082701909576])

# What MATLAB R2026a printed running the .m's convergence-order block verbatim on
# np=ceil(2.^linspace(8,11,10)) and the synthetic bench L=log(np'); bench(:,m)=exp(-m*L+(L-6.5).^2), m=1..7
PRINTOUT_MATLAB = [
    '',
    'Empirical convergence orders (slope of log-log error curve):',
    '------------------------------------------------------------',
    'PWCL       : -0.325',
    'LG2        :  0.675',
    'LG4        :  1.675',
    'LG4A       :  2.675',
    'RKMK4      :  3.675',
    'RKMK-DP5   :  4.675',
    'RKMK-DP8   :  5.675',
    '------------------------------------------------------------',
]


def _synthetic_error(method: str, npts: int) -> float:
    """The total error a sweep of `method` on an npts-point grid is made to accumulate."""
    L = np.log(npts)
    m = METHODS.index(method) + 1
    return float(np.exp(-m * L + (L - 6.5) ** 2))


@pytest.fixture(scope='module')
def example_run():
    """Run product_quadratures_2() once with iserstep() replaced by a recorder."""
    record: dict = {'method': [], 't': [], 'dt': [], 'start': {}, 'G': []}
    per_step: dict = {}

    def fake_iserstep(spin_system, ltm, rho_a, dt):
        G, t, method = ltm
        record['method'].append(method)
        record['t'].append(t)
        record['dt'].append(dt)
        if t == 0:
            record['start'][len(record['t']) - 1] = np.array(rho_a, copy=True)
        if not record['G']:
            record['G'].append(G)
        rho_b = np.array(rho_a, dtype=float, copy=True)
        npts = int(round(0.5 / dt)) + 1
        if npts != NP_REF:
            if (method, npts) not in per_step:
                per_step[(method, npts)] = _synthetic_error(method, npts) / (npts - 1)
            rho_b.flat[1] += per_step[(method, npts)]
        return rho_b

    captured: dict = {}
    stdout = io.StringIO()
    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'iserstep', fake_iserstep)
    patch.setattr(module, 'spinach_capture', lambda **outputs: captured.update(outputs))
    patch.setattr(module.plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    try:
        with contextlib.redirect_stdout(stdout):
            module.product_quadratures_2()
        figures = [plt.figure(n) for n in plt.get_fignums()]
        legends = [
            [text.get_text() for text in ax.get_legend().get_texts()]
            for fig in figures
            for ax in fig.axes
            if ax.get_legend() is not None
        ]
        sizes = [tuple(fig.get_size_inches()) for fig in figures]
        default = tuple(_MATLAB_FIGURE_INCHES)
    finally:
        plt.close('all')
        patch.undo()

    # Cut the call log into sweeps: every sweep starts at t = 0
    starts = sorted(record['start'])
    bounds = starts + [len(record['t'])]
    sweeps = [
        SimpleNamespace(
            methods=set(record['method'][a:b]),
            t=np.array(record['t'][a:b]),
            dt=set(record['dt'][a:b]),
            start=record['start'][a],
        )
        for a, b in zip(bounds[:-1], bounds[1:])
    ]
    return SimpleNamespace(
        sweeps=sweeps,
        G=record['G'][0],
        captured=captured,
        stdout=stdout.getvalue(),
        legends=legends,
        sizes=sizes,
        default=default,
    )


def test_the_reference_is_4095_rkmk_dp8_steps_on_a_2_to_the_12_grid(example_run):
    """The .m's reference run: RKMK-DP8, np_ref=2^12, t_curr=(n-2)*dt_ref for n=2:np_ref."""
    reference = example_run.sweeps[0]

    assert reference.methods == {'RKMK-DP8'}
    assert reference.dt == {DT_REF}
    assert reference.t.size == NP_REF - 1
    np.testing.assert_array_equal(reference.t, np.arange(NP_REF - 1) * DT_REF)
    np.testing.assert_allclose(reference.start.ravel(), MU0_MATLAB, rtol=0, atol=1e-15)


def test_the_benchmark_grid_is_the_live_one(example_run):
    """The .m's np=ceil(2.^linspace(8,11,10)), each size swept by seven methods."""
    benchmark = example_run.sweeps[1:]

    assert len(benchmark) == 7 * len(GRID_MATLAB)
    for k, npts in enumerate(GRID_MATLAB):
        for sweep in benchmark[7 * k : 7 * k + 7]:
            assert sweep.dt == {0.5 / (npts - 1)}
            assert sweep.t.size == npts - 1


def test_each_grid_size_runs_the_seven_methods_in_order_each_from_mu0(example_run):
    """The .m's benchmarking loop: mu=mu0; for n=2:np(k), t_curr=(n-2)*dt; ... once per method."""
    benchmark = example_run.sweeps[1:]

    for k, npts in enumerate(GRID_MATLAB):
        group = benchmark[7 * k : 7 * k + 7]
        assert [sweep.methods for sweep in group] == [{method} for method in METHODS]
        for sweep in group:
            np.testing.assert_allclose(sweep.start.ravel(), MU0_MATLAB, rtol=0, atol=1e-15)
            np.testing.assert_array_equal(sweep.t, np.arange(npts - 1) * (0.5 / (npts - 1)))


def test_bench_is_ten_by_seven_and_column_m_is_method_m(example_run):
    """The .m's bench=zeros(numel(np),7); bench(k,m)=norm(mu-mu_ref)/norm(mu_ref)."""
    bench = example_run.captured['bench']
    expected = np.array([[_synthetic_error(method, npts) for method in METHODS] for npts in GRID_MATLAB])

    assert bench.shape == (10, 7)
    np.testing.assert_allclose(bench, expected / np.linalg.norm(MU0_MATLAB), rtol=1e-9, atol=0)


def test_the_printout_is_what_matlab_printed(example_run):
    """The .m's convergence-order printout, compared with MATLAB's own output on the same bench."""
    lines = example_run.stdout.splitlines()

    assert lines[-len(PRINTOUT_MATLAB) :] == PRINTOUT_MATLAB


def test_the_synthetic_bench_tells_the_fit_window_apart():
    """The oracle can fail: moving idx by one row changes every printed order.

    The .m's idx=floor(2*numel(np)/3):numel(np) is rows 6..10 of 10, which is
    0-based rows 5..9. Rows 4..9 and 6..9 must print differently, or the
    printout test above could not see an off-by-one.
    """
    log_np = np.log(GRID_MATLAB)

    def printed(first_row: int, method: str) -> str:
        rows = slice(first_row, len(GRID_MATLAB))
        log_err = np.log([_synthetic_error(method, npts) for npts in GRID_MATLAB])[rows]
        return '%-10s : %6.3f' % (method, -np.polyfit(log_np[rows], log_err, 1)[0])

    for method, line in zip(METHODS, PRINTOUT_MATLAB[3:10]):
        assert printed(5, method) == line
        assert printed(4, method) != line
        assert printed(6, method) != line


def test_the_generator_is_the_live_bloch_maxwell_one(example_run):
    """The .m's Bloch-Maxwell generator G, with the -mu(1) -mu(2) z-row."""
    cr, r1, r2, rrd, t = 2 * np.pi * 400, 10, 10, 40, 0.1
    mu = np.array([0.3, -0.2, 0.9])
    expected = -1j * np.array([[r2, cr * t, 0], [-cr * t, r2, 0], [0, 0, r1]]) - 1j * rrd * np.array(
        [[0.9, 0, 0], [0, 0.9, 0], [-0.3, 0.2, 0]]
    )

    np.testing.assert_allclose(example_run.G(t, mu), expected, rtol=1e-15, atol=0)


def test_the_captured_keys_have_the_live_shapes(example_run):
    """time_axis=linspace(0,0.5,np_ref); mu_traj=zeros(3,np_ref); bench=zeros(numel(np),7)."""
    captured = example_run.captured

    assert set(captured) == {'time_axis', 'mu_traj', 'bench'}
    np.testing.assert_array_equal(captured['time_axis'], np.linspace(0, 0.5, NP_REF))
    assert captured['mu_traj'].shape == (3, NP_REF)
    np.testing.assert_allclose(captured['mu_traj'][:, 0], MU0_MATLAB, rtol=0, atol=1e-15)
    assert captured['bench'].shape == (10, 7)


def test_the_figure_is_scaled_and_names_seven_curves(example_run):
    """The .m's scale_figure([1.8 1.0]) and its two legends, the second of seven."""
    assert len(example_run.sizes) == 1
    np.testing.assert_allclose(
        example_run.sizes[0], (1.8 * example_run.default[0], 1.0 * example_run.default[1]), rtol=1e-12
    )
    assert example_run.legends == [
        ['x-magnetisation', 'y-magnetisation', 'z-magnetisation'],
        ['LP', 'LG-2', 'LG-4', 'LG-4A', 'RKMK4', 'RKMK-DP5', 'RKMK-DP8'],
    ]


def _with_imaginary(values: np.ndarray, imaginary: float) -> np.ndarray:
    """The real `values` as a complex array whose every imaginary part is `imaginary`, signed zero included."""
    answer = np.empty(values.shape, dtype=complex)
    answer.real = values
    answer.imag = imaginary
    return answer


def _run_with_reference_answers(make_answer) -> tuple[dict, list]:
    """Run product_quadratures_2() with iserstep() replaced: reference step n advances y by 1e-4 and returns
    make_answer(n, advanced state), and the sweeps add the synthetic errors as above. Returns the captured outputs
    and the warnings raised from the example's own file."""
    per_step: dict = {}
    reference_steps = [0]

    def fake_iserstep(spin_system, ltm, rho_a, dt):
        _, _, method = ltm
        rho_b = np.array(rho_a, copy=True)
        npts = int(round(0.5 / dt)) + 1
        if npts == NP_REF:
            reference_steps[0] += 1
            rho_b[1] += 1e-4
            return make_answer(reference_steps[0], rho_b)
        if (method, npts) not in per_step:
            per_step[(method, npts)] = _synthetic_error(method, npts) / (npts - 1)
        rho_b[1] += per_step[(method, npts)]
        return rho_b

    captured: dict = {}
    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'iserstep', fake_iserstep)
    patch.setattr(module, 'spinach_capture', lambda **outputs: captured.update(outputs))
    patch.setattr(module.plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    try:
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter('always')
            module.product_quadratures_2()
    finally:
        plt.close('all')
        patch.undo()
    assert reference_steps[0] == NP_REF - 1
    own = [f'{entry.category.__name__}: {entry.message}' for entry in caught if entry.filename == module.__file__]
    return captured, own


@pytest.fixture(scope='module')
def real_reference_run():
    """The run whose reference answers are real, as step() returns them on the CPU."""
    return _run_with_reference_answers(lambda n, advanced: advanced)


@pytest.mark.parametrize('imaginary', [0.0, -0.0], ids=['plus-zero', 'minus-zero'])
def test_an_answer_with_an_all_zero_imaginary_part_is_stored_real(real_reference_run, imaginary):
    """step()'s device answer stays complex with a zero imaginary part where the CPU path's is real. The stored
    trajectory is the CPU path's, byte for byte, and no ComplexWarning is raised at the store."""
    real_captured, real_warnings = real_reference_run
    captured, own = _run_with_reference_answers(lambda n, advanced: _with_imaginary(advanced, imaginary))

    assert real_warnings == []
    assert own == []
    assert real_captured['mu_traj'].dtype == np.float64
    assert captured['mu_traj'].dtype == np.float64
    assert captured['mu_traj'].tobytes() == real_captured['mu_traj'].tobytes()
    assert captured['bench'].tobytes() == real_captured['bench'].tobytes()


def test_a_nonzero_imaginary_part_makes_the_trajectory_complex_and_is_kept(real_reference_run):
    """A complex answer with a nonzero imaginary part, at reference step 7, is stored whole: the trajectory becomes
    complex from there on, its real part is the real run's, and its imaginary part is the one returned, not dropped."""
    real_captured, _ = real_reference_run
    captured, own = _run_with_reference_answers(lambda n, advanced: advanced + 1j * 1e-9 if n == 7 else advanced)
    mu_traj = captured['mu_traj']

    assert own == []
    assert mu_traj.dtype == np.complex128
    assert mu_traj.real.tobytes() == real_captured['mu_traj'].tobytes()
    assert not np.any(mu_traj[:, :7].imag)
    assert np.array_equal(mu_traj[:, 7:].imag, np.full((3, NP_REF - 7), 1e-9))
