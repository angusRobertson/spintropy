"""Integral-sign tests for src/spintropy/kernel/plotting/int_2d.py.

int_2d.m integrates each box with

    I=integral2(fhandle,ranges{n,1}(1),ranges{n,1}(2),...
                        ranges{n,2}(1),ranges{n,2}(2),'RelTol',1e-3,'AbsTol',1e-3);

and reports num2str(I) in both branches: the sign of the spectrum over the
box, and the orientation of the box as clicked, both survive. Printing abs(I)
would print a negative cross-peak as positive, and sorting the corners before
integrating would print the opposite sign from MATLAB's for every box whose
corners have exactly one pair descending.

Ground truth measured in MATLAB R2026a by calling int_2d.m's file branch on
the spectrum built by _spectrum() below, with spin_system.sys.output=1,
spin_system.sys.disable={}, spin_system.inter.magnet=14.1, the parameters in
_parameters(), ncont=4, delta=[0.1 0.8 0.1 0.8], k=1, ncol=32, m=2 and
signs='both':

    ranges {[-100;100],[-80;80]}      I = -24481.756085517369
    ranges {[100;-100],[-80;80]}      I = +24481.756085517372
    ranges {[100;-100],[80;-80]}      I = -24481.756085517372
    ranges {[-150;50],[-200;120]}     I = -48945.736665750359
    ranges {[150;290],[200;390]}      I = +10260.311414421943
    ranges {[290;150],[200;390]}      I = -10260.311414421943
    ranges {[290;150],[390;200]}      I = +10260.31141442194

MATLAB's interactive branch calls the identical integral2 on the ginput
corners and reports ['integral: ' num2str(I)], so the same numbers are what
it prints for the same clicks. int_2d agrees to within 3.1e-6 relative on
every box, which sizes RTOL.

griddedInterpolant extrapolates with its method when no extrapolation method is
named, so a box that reaches past the axis grid integrates to a number, not NaN.
Ground truth for those boxes and for the interpolant measured in MATLAB R2025b,
by building the same interpolant on _spectrum() with no figure drawn and calling
integral2 with the .m's own tolerances. griddedInterpolant refused a
descending axis in that measurement
(MATLAB:griddedInterpolant:NonMonotonicCompVecsErrId).

Coverage: SCOPE31-PARTIAL -- this pins the sign and orientation of the
reported integral and the interpolant and nothing else. The contour plot is
plot_2d's contract and the ranges file format is a known divergence.
"""

from __future__ import annotations

import importlib
import json
import re
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from spintropy import int_2d  # noqa: E402

int_2d_module = importlib.import_module('spintropy.kernel.plotting.int_2d')

# Repository scratch tier; the project keeps scratch files out of /tmp
SCRATCH_ROOT = Path(__file__).resolve().parents[3] / 'tmp'

# Quadrature agreement with MATLAB, measured 3.1e-6 at worst
RTOL = 1e-4

# MATLAB R2026a int_2d.m integrals for the boxes below, in the same order
BOXES = [
    ([-100.0, 100.0], [-80.0, 80.0]),
    ([100.0, -100.0], [-80.0, 80.0]),
    ([100.0, -100.0], [80.0, -80.0]),
    ([-150.0, 50.0], [-200.0, 120.0]),
    ([150.0, 290.0], [200.0, 390.0]),
    ([290.0, 150.0], [200.0, 390.0]),
    ([290.0, 150.0], [390.0, 200.0]),
]
MATLAB_INTEGRALS = [
    -24481.756085517369,
    24481.756085517372,
    -24481.756085517372,
    -48945.736665750359,
    10260.311414421943,
    -10260.311414421943,
    10260.31141442194,
]


# Boxes that reach past the axes, x from -400 to 300 and y from -500 to 400, with MATLAB's integrals
OUTSIDE_BOXES = [
    ([-600.0, 100.0], [-80.0, 80.0]),
    ([-450.0, 0.0], [-80.0, 80.0]),
    ([-100.0, 100.0], [-600.0, 80.0]),
    ([-600.0, -450.0], [450.0, 600.0]),
]
MATLAB_OUTSIDE_INTEGRALS = [
    -45982.321591483495,
    -29889.961393429625,
    -53135.146187474107,
    137.11169392099609,
]

# griddedInterpolant at (f1, f2, value), the grid's inside first, then past each edge and past a corner
MATLAB_INTERPOLANT = [
    (0.0, 0.0, -0.87460036253560303),
    (100.0, -50.0, -0.47355345717033082),
    (-600.0, 0.0, -0.54597242536999446),
    (500.0, 0.0, -0.77614872651850542),
    (0.0, -700.0, -0.021814126016603826),
    (0.0, 600.0, -0.11399048181806297),
    (-600.0, -700.0, -0.013555747168882153),
    (450.0, 450.0, -0.080203145560556646),
]


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


@pytest.fixture
def scratch() -> Iterator[Path]:
    """A fresh directory under the repository's tmp/, never tmp_path."""
    SCRATCH_ROOT.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix='int_2d-', dir=SCRATCH_ROOT))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _spectrum() -> np.ndarray:
    """A small positive peak in one corner and a larger negative peak in the middle."""
    rows, cols = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 10), indexing='ij')
    return 0.5 * np.exp(-8 * ((rows - 0.7) ** 2 + (cols - 0.7) ** 2)) - np.exp(-4 * (rows**2 + cols**2))


def _parameters() -> dict:
    """Heteronuclear axes in Hz: x from -400 to 300, y from -500 to 400."""
    return {'spins': ['1H', '13C'], 'offset': [0, 0], 'sweep': [1000, 800], 'axis_units': 'Hz'}


def _spin_system() -> dict:
    """The fields plot_2d and report read, with the console hushed."""
    return {'sys': {'output': 'hush', 'disable': []}, 'inter': {'magnet': 14.1}}


def _run(filename: Path) -> None:
    """Call int_2d with the arguments used for the MATLAB measurement."""
    plt.figure()
    int_2d(_spin_system(), _spectrum(), _parameters(), 4, [0.1, 0.8, 0.1, 0.8], 1, 32, 2, 'both', str(filename))


def _fake_ginput(boxes: list) -> object:
    """A plt.ginput stand-in that clicks each box's corners, then returns nothing to end the loop."""
    clicks = [[(x[0], y[0]), (x[1], y[1])] for x, y in boxes]

    def ginput(n: int = 1, *args: object, **kwargs: object) -> list:
        assert n == 2
        return clicks.pop(0) if clicks else []

    return ginput


@pytest.fixture
def messages(monkeypatch) -> list[str]:
    """What int_2d itself sends to report, in order; plot_2d keeps its own binding."""
    reported: list[str] = []
    monkeypatch.setattr(int_2d_module, 'report', lambda spin_system, text: reported.append(text))
    return reported


def _interactive_integrals(reported: list[str]) -> list[float]:
    """The numbers reported on the interactive branch's integral lines."""
    return [float(m) for m in re.findall(r'^integral:\s*(\S+)\s*$', '\n'.join(reported), flags=re.MULTILINE)]


def _file_integrals(reported: list[str]) -> list[float]:
    """The numbers reported after the file branch's last header line."""
    start = len(reported) - 1 - reported[::-1].index('found the ranges file, integrals:')
    return [float(line) for line in reported[start + 1 :]]


def test_interactive_branch_prints_the_signed_integral(scratch, monkeypatch, messages):
    """A box clicked around a negative peak reports a negative integral, as MATLAB's num2str(I) does."""
    monkeypatch.setattr(plt, 'ginput', _fake_ginput(BOXES[:1]))
    _run(scratch / 'ranges.json')
    printed = _interactive_integrals(messages)
    assert len(printed) == 1
    assert printed[0] < 0
    np.testing.assert_allclose(printed[0], MATLAB_INTEGRALS[0], rtol=RTOL, atol=0)


def test_interactive_branch_follows_click_order(scratch, monkeypatch, messages):
    """integral2 receives the corners in click order, so the sign follows the box's orientation."""
    monkeypatch.setattr(plt, 'ginput', _fake_ginput(BOXES))
    _run(scratch / 'ranges.json')
    printed = _interactive_integrals(messages)
    np.testing.assert_allclose(printed, MATLAB_INTEGRALS, rtol=RTOL, atol=0)


def test_file_branch_follows_stored_order(scratch, messages):
    """Replaying the stored corners reproduces MATLAB's signed integrals, reversed boxes included."""
    filename = scratch / 'ranges.json'
    filename.write_text(json.dumps([{'x': x, 'y': y} for x, y in BOXES]))
    _run(filename)
    printed = _file_integrals(messages)
    np.testing.assert_allclose(printed, MATLAB_INTEGRALS, rtol=RTOL, atol=0)


def test_a_box_past_the_axes_integrates_the_splines_continuation(scratch, messages):
    """A box that reaches past the grid prints MATLAB's number, not nan."""
    filename = scratch / 'ranges.json'
    filename.write_text(json.dumps([{'x': x, 'y': y} for x, y in OUTSIDE_BOXES]))
    _run(filename)
    printed = _file_integrals(messages)
    np.testing.assert_allclose(printed, MATLAB_OUTSIDE_INTEGRALS, rtol=RTOL, atol=0)


def _spline_interpolant(*arguments: object) -> object:
    """The module's private interpolant, imported here so that a module without it fails one test at a time."""
    from spintropy.kernel.plotting.int_2d import _spline_interpolant as module_interpolant

    return module_interpolant(*arguments)


def _axes() -> tuple[np.ndarray, np.ndarray]:
    """The axis grids plot_2d returns for _parameters(), as f1 and f2."""
    return -400.0 + 100.0 * np.arange(8), -500.0 + 100.0 * np.arange(10)


def test_the_interpolant_is_griddedinterpolants_inside_and_outside_the_grid():
    """On a grid with two different extents, in both directions, to griddedInterpolant's own digits."""
    f1, f2 = _axes()
    interpolant = _spline_interpolant(f1, f2, _spectrum())
    for x, y, value in MATLAB_INTERPOLANT:
        np.testing.assert_allclose(float(interpolant((x, y))), value, rtol=1e-11, atol=0)


def test_the_interpolant_reproduces_a_bicubic_outside_a_large_grid():
    """A not-a-knot spline is exact on a cubic, so its continuation is too, whatever the grid's size."""
    f1 = np.linspace(-1.0, 1.0, 256)
    f2 = np.linspace(-2.0, 2.0, 128)

    def bicubic(x, y):
        return (1 + x - 2 * x**3) * (3 - y + y**3)

    interpolant = _spline_interpolant(f1, f2, bicubic(*np.meshgrid(f1, f2, indexing='ij')))

    # Rounding grows with the continuation: the far corner read 1.2e-09 on numpy 2.3.2 and scipy 1.16.1, and
    # 1.4e-08 on numpy 2.0.2 and scipy 1.15.3, where a natural boundary misses these points by a factor of 3 or more
    for x, y in [(1.5, 0.3), (-1.5, 0.3), (0.3, 3.0), (0.3, -3.0), (2.0, 4.0)]:
        np.testing.assert_allclose(float(interpolant((x, y))), bicubic(x, y), rtol=1e-6, atol=0)


@pytest.mark.parametrize('flip_f1, flip_f2', [(True, False), (False, True), (True, True)])
def test_a_descending_axis_is_refused(flip_f1, flip_f2):
    """griddedInterpolant raises on a descending axis, so int_2d does not sort one for itself."""
    f1, f2 = _axes()
    with pytest.raises(ValueError):
        _spline_interpolant(f1[::-1] if flip_f1 else f1, f2[::-1] if flip_f2 else f2, _spectrum())


def _antiderivative_in_f1(x: float) -> float:
    """An antiderivative of 1 + u - 2 u^3 in x, for u = x / 400."""
    u = x / 400
    return 400 * (u + u**2 / 2 - u**4 / 2)


def _antiderivative_in_f2(y: float) -> float:
    """An antiderivative of 3 - v + v^3 in y, for v = y / 500."""
    v = y / 500
    return 500 * (3 * v - v**2 / 2 + v**4 / 4)


@pytest.mark.parametrize(
    'x_range, y_range',
    [([-600.0, -450.0], [450.0, 600.0]), ([350.0, 500.0], [-700.0, -550.0]), ([-500.0, 400.0], [-600.0, 500.0])],
    ids=['past_low_high', 'past_high_low', 'around_the_grid'],
)
def test_a_box_past_the_axes_of_a_bicubic_integrates_to_the_calculus_answer(scratch, messages, x_range, y_range):
    """A not-a-knot spline is exact on a cubic, so the printed integral is the polynomial's, in closed form."""
    f1, f2 = _axes()
    rows, cols = np.meshgrid(f1, f2, indexing='ij')
    spectrum = (1 + rows / 400 - 2 * (rows / 400) ** 3) * (3 - cols / 500 + (cols / 500) ** 3)

    # The same axes and contour arguments as every other test here
    filename = scratch / 'ranges.json'
    filename.write_text(json.dumps([{'x': x_range, 'y': y_range}]))
    plt.figure()
    int_2d(_spin_system(), spectrum, _parameters(), 4, [0.1, 0.8, 0.1, 0.8], 1, 32, 2, 'both', str(filename))
    printed = _file_integrals(messages)

    # Each direction integrates on its own, because the polynomial is a product
    in_f1 = _antiderivative_in_f1(x_range[1]) - _antiderivative_in_f1(x_range[0])
    in_f2 = _antiderivative_in_f2(y_range[1]) - _antiderivative_in_f2(y_range[0])
    np.testing.assert_allclose(printed, [in_f1 * in_f2], rtol=1e-6, atol=0)


def test_both_branches_report_the_same_integral(scratch, monkeypatch, messages):
    """The file written by the interactive branch replays to the numbers it printed."""
    filename = scratch / 'ranges.json'
    monkeypatch.setattr(plt, 'ginput', _fake_ginput(BOXES))
    _run(filename)
    interactive = _interactive_integrals(messages)
    plt.close('all')
    _run(filename)
    replayed = _file_integrals(messages)
    assert len(interactive) == len(BOXES)
    np.testing.assert_allclose(replayed, interactive, rtol=1e-12, atol=0)


def _file_branch_spin_system(scratch: Path, output: object) -> tuple[dict, str]:
    """A spin system with the given output, and a ranges file holding one box."""
    filename = scratch / 'ranges.json'
    filename.write_text(json.dumps([{'x': BOXES[0][0], 'y': BOXES[0][1]}]))
    spin_system = _spin_system()
    spin_system['sys']['output'] = output
    return spin_system, str(filename)


def test_a_hushed_run_prints_nothing_in_the_file_branch(scratch, capsys):
    """report(spin_system,...) honours 'hush', so neither the header nor the integral reaches the console."""
    spin_system, filename = _file_branch_spin_system(scratch, 'hush')
    plt.figure()
    int_2d(spin_system, _spectrum(), _parameters(), 4, [0.1, 0.8, 0.1, 0.8], 1, 32, 2, 'both', filename)
    assert capsys.readouterr().out == ''


def test_a_hushed_run_prints_nothing_in_the_interactive_branch(scratch, monkeypatch, capsys):
    """The same on the branch that reads clicks."""
    monkeypatch.setattr(plt, 'ginput', _fake_ginput(BOXES[:1]))
    _run(scratch / 'ranges.json')
    assert capsys.readouterr().out == ''


def test_a_run_logging_to_a_file_sends_the_integral_there(scratch, capsys):
    """A file handle in sys.output takes the integral, in num2str's form, and the console takes nothing of it."""
    with open(scratch / 'run.log', 'w') as log_file:
        spin_system, filename = _file_branch_spin_system(scratch, log_file)
        plt.figure()
        int_2d(spin_system, _spectrum(), _parameters(), 4, [0.1, 0.8, 0.1, 0.8], 1, 32, 2, 'both', filename)
    logged = (scratch / 'run.log').read_text().splitlines()
    assert 'found the ranges file, integrals:' in logged[-2]
    np.testing.assert_allclose(float(logged[-1].split(']')[-1]), MATLAB_INTEGRALS[0], rtol=RTOL, atol=0)
    assert 'integrals' not in capsys.readouterr().out
