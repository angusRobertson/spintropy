"""Tests for karplus_fit: the parallelisation of its parsing loop, and the figure it draws.

Target: src/spintropy/interfaces/gaussian/karplus_fit.py

The requirement the loop tests discharge: the serial and the parallel path
must agree numerically. Both paths run the same function object, so what is
actually under test is the wiring -- item order, the absence of
write-through into the broadcast, and picklability of the result.

The expensive inner call (gparse, a regex scan of a ~250 kB Gaussian log) is
replaced by a deterministic stand-in. Setting the attribute on the package
shadows its lazy __getattr__ rather than racing it.

The figure tests run the whole function on a stand-in scan, in process, and
read the axes it leaves: karplus_fit.m draws the scan points and the fitted
curve on one axes with kgrid, labels the axes with kxlabel and kylabel, and
ends with `axis tight`.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
import pytest  # noqa: E402
from conftest import needs_a_pool, worker_cannot_see_a_patch  # noqa: E402

from spintropy import karplus_fit, parfor  # noqa: E402
from spintropy.interfaces.gaussian.karplus_fit import _karplus_fit_algorithm  # noqa: E402

# Enough items that min(poolsize(), len(items)) can exceed one on any box
# the suite runs on
LOGFILES = [f'/nowhere/scan_{n:03d}.log' for n in range(8)]

# The repository scratch tier; pytest's tmp_path resolves under /tmp, which is forbidden here
_SCRATCH_ROOT = Path(__file__).resolve().parents[3] / 'tmp'

# Dihedral angles of the stand-in scan, in degrees, one per log file
SCAN_ANGLES = np.arange(15.0, 360.0, 30.0)

# Karplus coefficients A, B and C that the stand-in couplings follow
SCAN_KARPLUS = (9.0, -1.5, 1.0)

# The grid colour kgrid.m sets, as an RGB triplet
KGRID_COLOUR = (0.85, 0.85, 0.85)


def _fake_gparse(filename):
    """Deterministic stand-in for gparse: derives its payload from the name."""
    n = int(os.path.basename(filename).split('_')[1].split('.')[0])
    return {
        'std_geom': np.arange(12, dtype=float).reshape(4, 3) + n,
        'j_couplings': np.full((4, 4), float(n)),
        'symbols': ['C', 'C', 'H', 'H'],
    }


@pytest.fixture
def patched_gparse(monkeypatch):
    """Bind the stand-in where the loop body looks it up."""
    import spintropy

    monkeypatch.setattr(spintropy, 'gparse', _fake_gparse, raising=False)
    return LOGFILES


def _same(a, b):
    """Structural equality for the props dictionaries the body returns."""
    if a.keys() != b.keys():
        return False
    for key in a:
        if isinstance(a[key], np.ndarray):
            if not np.array_equal(a[key], b[key]):
                return False
        elif a[key] != b[key]:
            return False
    return True


@worker_cannot_see_a_patch
@needs_a_pool
def test_serial_and_parallel_paths_agree_element_by_element(patched_gparse):
    """The two paths return identical results, in item order.

    Guarded: without a reachable pool this would run the serial path twice
    and pass having compared nothing.
    """
    serial = parfor(_karplus_fit_algorithm, range(len(LOGFILES)), (LOGFILES,), serial=True)
    parallel = parfor(_karplus_fit_algorithm, range(len(LOGFILES)), (LOGFILES,), serial=False)

    assert len(serial) == len(LOGFILES)
    assert len(parallel) == len(LOGFILES)
    for n, (s, p) in enumerate(zip(serial, parallel)):
        assert _same(s, p), f'item {n} differs between the serial and parallel paths'


@worker_cannot_see_a_patch
def test_results_come_back_in_item_order(patched_gparse):
    """Result n is the parse of logfile n, not of whichever worker finished first."""
    for serial in (True, False):
        got = parfor(_karplus_fit_algorithm, range(len(LOGFILES)), (LOGFILES,), serial=serial)
        for n, props in enumerate(got):
            assert props['j_couplings'][0, 0] == float(n), f'item {n} out of order on serial={serial}'


@worker_cannot_see_a_patch
def test_the_body_does_not_write_through_into_its_broadcast(patched_gparse):
    """The caller's logfiles list is untouched on BOTH paths.

    This is the check that catches a body mutating a broadcast entry: the
    parallel path would only ever corrupt a fork-time copy, so a defect
    here is visible on the serial path alone.
    """
    before = list(LOGFILES)
    for serial in (True, False):
        parfor(_karplus_fit_algorithm, range(len(LOGFILES)), (LOGFILES,), serial=serial)
        assert LOGFILES == before, f'the broadcast list was mutated on serial={serial}'


def test_the_body_output_survives_the_pickled_return_path(patched_gparse):
    """Results cross back from a worker by pickling, so they must pickle."""
    import pickle

    one = _karplus_fit_algorithm(0, LOGFILES)
    assert _same(pickle.loads(pickle.dumps(one)), one)


def test_the_body_is_a_module_level_function():
    """parfor() refuses lambdas and closures; the body must stay importable."""
    assert _karplus_fit_algorithm.__name__ == '_karplus_fit_algorithm'
    assert '<locals>' not in _karplus_fit_algorithm.__qualname__


def _scan_gparse(filename):
    """Stand-in for gparse: a four-atom fragment whose dihedral angle the file name sets.

    Atoms 0-1-2-3 make the dihedral angle SCAN_ANGLES[n] of file n, and the
    coupling between atoms 0 and 3 follows the Karplus curve SCAN_KARPLUS.
    """
    n = int(os.path.basename(filename).split('_')[1].split('.')[0])
    angle = np.deg2rad(SCAN_ANGLES[n])
    geometry = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [np.cos(angle), np.sin(angle), 1.0]])
    couplings = np.zeros((4, 4))
    couplings[0, 3] = SCAN_KARPLUS[0] * np.cos(angle) ** 2 + SCAN_KARPLUS[1] * np.cos(angle) + SCAN_KARPLUS[2]
    return {'std_geom': geometry, 'j_couplings': couplings}


@pytest.fixture
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


@pytest.fixture
def scan_dir(monkeypatch, close_figures):
    """A directory under tmp/ holding one empty log per scan point, parsed by the stand-in in process."""
    import spintropy

    # The parsing loop runs in this process, where the stand-in is bound
    monkeypatch.setenv('SPINTROPY_SERIAL', '1')
    monkeypatch.setattr(spintropy, 'gparse', _scan_gparse, raising=False)

    # One empty file per scan point, for karplus_fit's glob
    _SCRATCH_ROOT.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='karplus-', dir=_SCRATCH_ROOT))
    for n in range(len(SCAN_ANGLES)):
        (scratch / f'scan_{n:03d}.log').touch()
    yield scratch
    shutil.rmtree(scratch, ignore_errors=True)


def _drawn_axes(scan_dir):
    """Run karplus_fit on the stand-in scan and return the one axes of the figure it draws, after a draw."""
    karplus_fit(str(scan_dir), [np.array([0, 1, 2, 3])])
    figure = plt.gcf()
    assert len(figure.axes) == 1
    figure.canvas.draw()
    return figure.axes[0]


def test_the_axes_labels_are_the_m_s_text(scan_dir):
    """kxlabel('dihedral angle, degrees') and kylabel('$J$-coupling, Hz'), the J set in maths italic."""
    axes = _drawn_axes(scan_dir)
    assert axes.get_xlabel() == 'dihedral angle, degrees'
    assert axes.get_ylabel() == '$J$-coupling, Hz'


def test_the_grid_is_kgrid_s_under_the_data(scan_dir):
    """kgrid: a light grey grid at the major ticks of both axes, drawn under the data, and the box."""
    axes = _drawn_axes(scan_dir)
    for axis in (axes.xaxis, axes.yaxis):
        grid_lines = axis.get_gridlines()
        assert len(grid_lines) > 0
        assert all(line.get_visible() for line in grid_lines)
        assert to_rgb(grid_lines[0].get_color()) == pytest.approx(KGRID_COLOUR)
    assert axes.get_axisbelow() is True
    assert all(spine.get_visible() for spine in axes.spines.values())


def test_the_panel_holds_the_scan_points_and_the_fitted_curve_at_tight_limits(scan_dir):
    """plot(phi,J,'ro'), then the fitted curve on linspace(0,360,128), then axis tight."""
    axes = _drawn_axes(scan_dir)
    lines = axes.get_lines()
    assert len(lines) == 2
    points, curve = lines

    # The scan points: markers with no connecting line, one at each scan angle
    assert points.get_marker() == 'o'
    assert points.get_linestyle() == 'None'
    np.testing.assert_allclose(np.sort(points.get_xdata()), SCAN_ANGLES, atol=1e-9)

    # The fitted curve: a solid line of 128 samples from 0 to 360 degrees
    assert curve.get_linestyle() == '-'
    curve_x = np.asarray(curve.get_xdata())
    assert curve_x.size == 128
    assert (curve_x[0], curve_x[-1]) == (0.0, 360.0)

    # axis tight: the limits are the range of everything drawn, and neither axis is reversed
    every_y = np.concatenate([points.get_ydata(), curve.get_ydata()])
    assert axes.get_xlim() == pytest.approx((0.0, 360.0))
    assert axes.get_ylim() == pytest.approx((every_y.min(), every_y.max()))
    assert not axes.xaxis_inverted()
    assert not axes.yaxis_inverted()
