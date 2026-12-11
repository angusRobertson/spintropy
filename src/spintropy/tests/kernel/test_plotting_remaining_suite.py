"""
Tests remaining Spinach plotting helper gaps under offscreen graphics. Syntax:

    test_plotting_remaining_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test exercises deterministic axis, contour, cropping, molecular,
tensor-display, ultrafast, and guarded interactive plotting helpers under
invisible figures without relying on image comparison.

Translated from test_plotting_remaining_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.contour import ContourSet
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from spintropy import (
    axis_1d,
    bwr_cmap,
    contspacing,
    crop_2d,
    cst_display,
    cylgrid,
    efg_display,
    fft_freq_axis,
    ft_axis,
    hfc_display,
    ifft_time_axis,
    int_2d,
    molplot,
    plot_uf,
    slice_2d,
    spin,
    sweep2ticks,
    write_movie,
    zoom_3d,
)
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_plotting_remaining_suite(tmp_path_factory: pytest.TempPathFactory) -> None:
    """remaining plotting helpers must return deterministic arrays, graphics objects, or guarded validation errors."""

    # Locate a scratch root - this project keeps every throwaway file under
    # tmp/ at the repository root, and pytest's own temporary directory is
    # the fallback for an installed copy that has no repository around it
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('plotting_remaining_suite')

    # Matplotlib backends never display a figure without an explicit show
    # call, so the .m's invisible-figure and warning bookkeeping reduces to
    # closing every figure on the way out
    try:
        # Build a minimal spin-system structure used by plotting routines
        spin_system = local_plot_system()

        # Exercise deterministic one-dimensional and transform axes
        local_test_axes(spin_system)

        # Exercise colour maps, contour levels, cropping, and volume zooming
        local_test_arrays(spin_system)

        # Exercise ordinary graphics helpers under invisible figures
        local_test_graphics(spin_system)

        # Exercise tensor-display graphics under invisible figures
        local_test_tensors()

        # Exercise non-interactive integration and guarded interactive paths
        local_test_interactive_guards(spin_system, scratch_root)

    finally:
        # Restore graphics state after success or failure
        plt.close('all')


def local_test_axes(spin_system: dict) -> None:
    """Deterministic one-dimensional and transform axes."""

    # Check even-point Fourier axis folding
    axis_even = ft_axis(1, 8, 4)
    test_close(
        'ft_axis even points',
        axis_even,
        np.array([-3, -1, 1, 3]),
        1e-12,
        1e-12,
        'even Fourier axes drop the folded edge frequency',
    )

    # Check odd-point Fourier axis centring
    axis_odd = ft_axis(2, 10, 5)
    test_close(
        'ft_axis odd points',
        axis_odd,
        np.array([-2, 0, 2, 4, 6]),
        1e-12,
        1e-12,
        'odd Fourier axes are centred between the sampled edge points',
    )

    # Check sweep-to-ticks conversion
    sweep_axis = sweep2ticks(10, 8, 5)
    test_close(
        'sweep2ticks axis',
        sweep_axis,
        np.array([14, 12, 10, 8, 6]),
        1e-12,
        1e-12,
        'sweep2ticks returns descending NMR-style column ticks in Hz',
    )

    # Check FFT frequency axes with zero filling
    f_shift, f_axis, df = fft_freq_axis(4, 0.5, 2)
    test_close(
        'fft_freq_axis df',
        df,
        1 / 3,
        1e-12,
        1e-12,
        'FFT frequency resolution is sampling frequency divided by zero-filled length',
    )
    test_close(
        'fft_freq_axis unshifted',
        f_axis,
        np.arange(6) / 3,
        1e-12,
        1e-12,
        'unshifted FFT axes start at zero and increase by df',
    )
    test_close(
        'fft_freq_axis shifted',
        f_shift,
        np.arange(-3, 3) / 3,
        1e-12,
        1e-12,
        'shifted FFT axes place negative frequencies before non-negative frequencies',
    )

    # Check IFFT time axes with symmetric zero filling
    t_shift, t_axis, dt = ifft_time_axis(4, 0.5, 1)
    test_close('ifft_time_axis dt', dt, 1 / 3, 1e-12, 1e-12, 'IFFT time resolution is reciprocal spectral width')
    test_close(
        'ifft_time_axis unshifted',
        t_axis,
        np.arange(6) / 3,
        1e-12,
        1e-12,
        'unshifted IFFT axes start at zero and increase by dt',
    )
    test_close(
        'ifft_time_axis shifted',
        t_shift,
        np.arange(-3, 3) / 3,
        1e-12,
        1e-12,
        'shifted IFFT axes are centred around zero time',
    )

    # Check one-dimensional plotting axis in raw frequency units
    parameters: dict = {}
    parameters['spins'] = ['1H']
    parameters['offset'] = 100
    parameters['sweep'] = 800
    parameters['zerofill'] = 8
    parameters['axis_units'] = 'Hz'
    axis_hz, axis_label = axis_1d(spin_system, parameters)
    test_close(
        'axis_1d Hz values',
        axis_hz,
        np.array([-300, -200, -100, 0, 100, 200, 300, 400]),
        1e-12,
        1e-12,
        'axis_1d delegates scalar sweep specifications to ft_axis',
    )
    test_true(
        'axis_1d Hz label',
        'offset frequency / Hz' in axis_label,
        'axis_1d labels raw rotating-frame frequency axes',
    )

    # Check one-dimensional plotting axis in point units
    parameters['axis_units'] = 'points'
    axis_points, axis_label = axis_1d(spin_system, parameters)
    test_close(
        'axis_1d point values',
        axis_points,
        np.arange(1, parameters['zerofill'] + 1),
        1e-12,
        1e-12,
        'axis_1d returns digitisation indices for point axes',
    )
    test_true(
        'axis_1d point label',
        axis_label == 'digitisation points',
        'axis_1d labels point-count axes explicitly',
    )

    # Check explicit two-bound sweep specification
    range_params: dict = {}
    range_params['spins'] = ['13C']
    range_params['sweep'] = [-200, 300]
    range_params['zerofill'] = 6
    range_params['axis_units'] = 'Hz'
    range_axis, range_label = axis_1d(spin_system, range_params)
    test_close(
        'axis_1d range values',
        range_axis,
        np.linspace(-200, 300, 6),
        1e-12,
        1e-12,
        'axis_1d preserves explicit two-bound sweep specifications',
    )
    test_true(
        'axis_1d range label',
        'offset frequency / Hz' in range_label,
        'axis_1d still labels explicit Hz ranges as offset frequencies',
    )


def local_test_arrays(spin_system: dict) -> None:
    """Colour maps, contour levels, cropping, and volume zooming."""

    # Check blue-white-red colour map anchors
    colour_map = bwr_cmap()
    size_ok = test_true('bwr_cmap size', colour_map.shape == (255, 3), 'bwr_cmap returns a 255-by-3 MATLAB colour map')

    # Inspect the colour map anchors only when the size guard held
    if size_ok:
        test_close(
            'bwr_cmap blue end', colour_map[0, :], np.array([0, 0, 1]), 1e-12, 1e-12, 'bwr_cmap starts at pure blue'
        )
        test_close(
            'bwr_cmap white centre',
            colour_map[127, :],
            np.array([1, 1, 1]),
            1e-12,
            1e-12,
            'bwr_cmap maps zero to white at the centre row',
        )
        test_close(
            'bwr_cmap red end',
            colour_map[-1, :],
            np.array([1, 0, 0]),
            1e-12,
            1e-12,
            'bwr_cmap ends at pure red',
        )

    # Check adaptive contour spacing for mixed-sign data
    all_conts, pos_conts, neg_conts = contspacing(10, -4, [0.1, 0.3, 0.2, 0.4], 2, 'both', 4)
    pos_ref = (0.3 - 0.1) * 10 * np.linspace(0, 1, 4) ** 2 + 10 * 0.1
    neg_ref = (0.4 - 0.2) * (-4) * np.linspace(0, 1, 4) ** 2 + (-4) * 0.2
    test_close(
        'contspacing positive',
        pos_conts,
        pos_ref,
        1e-12,
        1e-12,
        'positive contours follow the documented non-linear spacing law',
    )
    test_close(
        'contspacing negative',
        neg_conts,
        neg_ref,
        1e-12,
        1e-12,
        'negative contours follow the documented non-linear spacing law',
    )
    test_close(
        'contspacing merged',
        all_conts,
        np.concatenate((neg_ref[::-1], pos_ref)),
        1e-12,
        1e-12,
        'merged contours list negative levels from outside in, followed by positives',
    )

    # Check positive-only contour requests
    all_pos, pos_only, neg_only = contspacing(5, -3, [0.1, 0.2, 0.1, 0.2], 1, 'positive', 3)
    test_true(
        'contspacing no negative',
        neg_only.size == 0,
        'positive-only contour requests suppress negative contours',
    )
    test_close(
        'contspacing positive-only merge',
        all_pos,
        pos_only,
        1e-12,
        1e-12,
        'positive-only merged contours equal the positive contour list',
    )

    # Build deterministic two-dimensional data for cropping
    spec = np.reshape(np.arange(1, 81), (8, 10), order='F')
    parameters: dict = {}
    parameters['spins'] = ['1H', '13C']
    parameters['offset'] = [0, 0]
    parameters['sweep'] = [1000, 800]
    crop_ranges = [[-0.5, 0.3], [-1.0, 0.4]]
    crop_spec, crop_params = crop_2d(spin_system, spec, dict(parameters), crop_ranges)

    # Compute the expected crop indices independently from the same public inputs
    axis_f1_hz = ft_axis(parameters['offset'][0], parameters['sweep'][0], spec.shape[0])
    axis_f2_hz = ft_axis(parameters['offset'][1], parameters['sweep'][1], spec.shape[1])
    _, gamma_f1, _ = spin(parameters['spins'][0])
    _, gamma_f2, _ = spin(parameters['spins'][1])
    axis_f1_ppm = 1e6 * (2 * np.pi) * axis_f1_hz / (gamma_f1 * spin_system['inter']['magnet'])
    axis_f2_ppm = 1e6 * (2 * np.pi) * axis_f2_hz / (gamma_f2 * spin_system['inter']['magnet'])
    left_f1 = int(np.flatnonzero(axis_f1_ppm > crop_ranges[0][0])[0])
    right_f1 = int(np.flatnonzero(axis_f1_ppm > crop_ranges[0][1])[0])
    left_f2 = int(np.flatnonzero(axis_f2_ppm > crop_ranges[1][0])[0])
    right_f2 = int(np.flatnonzero(axis_f2_ppm > crop_ranges[1][1])[0])
    ref_spec = spec[left_f1 : right_f1 + 1, left_f2 : right_f2 + 1]
    ref_zerofill = np.array([right_f1 - left_f1 + 1, right_f2 - left_f2 + 1])
    dres_f1 = parameters['sweep'][0] / spec.shape[0]
    dres_f2 = parameters['sweep'][1] / spec.shape[1]
    ref_sweep = np.array([ref_zerofill[0] * dres_f1, ref_zerofill[1] * dres_f2])
    ref_offset = np.array(
        [
            axis_f1_hz[left_f1] + ref_sweep[0] / 2 - (ref_zerofill[0] % 2) * dres_f1 / 2,
            axis_f2_hz[left_f2] + ref_sweep[1] / 2 - (ref_zerofill[1] % 2) * dres_f2 / 2,
        ]
    )
    test_close(
        'crop_2d spectrum',
        crop_spec,
        ref_spec,
        1e-12,
        1e-12,
        'crop_2d extracts the digital bins selected by ppm bounds',
    )
    test_close(
        'crop_2d offset',
        crop_params['offset'],
        ref_offset,
        1e-12,
        1e-12,
        'crop_2d recentres offsets on the retained digital range',
    )
    test_close(
        'crop_2d sweep',
        crop_params['sweep'],
        ref_sweep,
        1e-12,
        1e-12,
        'crop_2d updates sweep widths to the retained digital range',
    )
    test_close(
        'crop_2d zerofill',
        crop_params['zerofill'],
        ref_zerofill,
        1e-12,
        1e-12,
        'crop_2d updates point counts to the retained digital range',
    )
    test_close(
        'crop_2d axis reconstruction F1',
        ft_axis(crop_params['offset'][0], crop_params['sweep'][0], crop_params['zerofill'][0]),
        axis_f1_hz[left_f1 : right_f1 + 1],
        1e-12,
        1e-12,
        'the returned parameters must reproduce the retained F1 axis points on the ft_axis grid',
    )
    test_close(
        'crop_2d axis reconstruction F2',
        ft_axis(crop_params['offset'][1], crop_params['sweep'][1], crop_params['zerofill'][1]),
        axis_f2_hz[left_f2 : right_f2 + 1],
        1e-12,
        1e-12,
        'the returned parameters must reproduce the retained F2 axis points on the ft_axis grid',
    )

    # Check three-dimensional fractional zooming
    volume = np.reshape(np.arange(1, 1001), (10, 10, 10), order='F')
    ext = [0, 9, 10, 19, -5, 4]
    zoom_ranges = [0.2, 0.6, 0.3, 0.8, 0.1, 0.5]
    zoom_volume, zoom_ext = zoom_3d(volume, ext, zoom_ranges)
    test_close(
        'zoom_3d volume',
        zoom_volume,
        volume[1:6, 2:8, 0:5],
        1e-12,
        1e-12,
        'zoom_3d extracts the subcube implied by fractional bounds',
    )
    test_close(
        'zoom_3d extents',
        zoom_ext,
        np.array([1, 5, 12, 17, -5, -1]),
        1e-12,
        1e-12,
        'zoom_3d maps retained indices back to physical extents',
    )


def local_test_graphics(spin_system: dict) -> None:
    """Ordinary graphics helpers under invisible figures."""

    # Exercise molecular stick plotting with supplied connectivity
    fig = plt.figure()
    fig.add_subplot(111, projection='3d')
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    conmatrix = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=bool)
    molplot(xyz, conmatrix)
    line_obj = [line for ax in fig.axes for line in ax.lines]
    x_data = np.asarray(line_obj[0].get_data_3d()[0])
    test_true(
        'molplot line count',
        len(line_obj) == 1,
        'molplot renders supplied connectivity as one line object with NaN-separated bonds',
    )
    test_true(
        'molplot bond separators',
        np.count_nonzero(np.isnan(x_data)) == 2,
        'molplot separates two supplied bonds by NaN coordinates',
    )
    plt.close(fig)

    # Exercise cylindrical grid drawing under invisible graphics
    fig = plt.figure()
    cylgrid(-1, 2, 3)
    line_obj = [line for ax in fig.axes for line in ax.lines]
    text_obj = [text for ax in fig.axes for text in ax.texts]
    axes_obj = fig.axes
    test_true('cylgrid line objects', len(line_obj) >= 57, 'cylgrid draws spokes, rings, and vertical tick marks')
    test_true('cylgrid text objects', len(text_obj) >= 19, 'cylgrid draws azimuth and vertical tick labels')
    test_true(
        'cylgrid hidden axes',
        not axes_obj[0].axison,
        'cylgrid hides default Cartesian axes after drawing the grid',
    )
    plt.close(fig)

    # Exercise ultrafast 2D plotting with consistent compact dimensions
    uf_params = local_uf_params()
    uf_rows = local_uf_rows(uf_params)
    row_grid, col_grid = np.meshgrid(
        np.linspace(-1, 1, uf_rows), np.linspace(-1, 1, uf_params['nloops']), indexing='ij'
    )
    uf_spectrum = np.exp(-(row_grid**2) - col_grid**2) - 0.2 * np.exp(
        -6 * ((row_grid - 0.3) ** 2 + (col_grid + 0.2) ** 2)
    )
    plot_uf(spin_system, uf_spectrum, uf_params)
    fig = plt.gcf()
    contour_obj = [art for ax in fig.axes for art in ax.collections if isinstance(art, ContourSet)]
    axes_obj = fig.axes
    test_true(
        'plot_uf contour object',
        len(contour_obj) == 1,
        'plot_uf creates one contour object for compact ultrafast spectra',
    )
    test_true(
        'plot_uf reversed axes',
        axes_obj[0].xaxis_inverted() and axes_obj[0].yaxis_inverted(),
        'plot_uf applies NMR-style reversed axes in both dimensions',
    )
    plt.close(fig)


def local_test_tensors() -> None:
    """Tensor-display graphics under invisible figures."""

    # Build minimal tensor-display input structures
    props = local_tensor_props()
    options: dict = {}
    options['style'] = 'ellipsoids'
    options['kill_iso'] = False
    options['numbers'] = False
    options['symbols'] = False
    conmatrix = np.zeros((2, 2), dtype=bool)

    # Exercise chemical shielding tensor display
    fig = cst_display(props, np.array([0]), 0.05, conmatrix, options)
    surf_obj = [coll for ax in fig.axes for coll in ax.collections if isinstance(coll, Poly3DCollection)]
    line_obj = [line for ax in fig.axes for line in ax.lines]
    test_true('cst_display surface', len(surf_obj) >= 1, 'cst_display draws at least one tensor ellipsoid surface')
    test_true(
        'cst_display eigenvectors',
        len(line_obj) >= 3,
        'cst_display draws tensor eigensystem vectors as line objects',
    )
    plt.close(fig)

    # Exercise electric field gradient tensor display
    fig = efg_display(props, np.array([0]), 0.05, conmatrix, options)
    surf_obj = [coll for ax in fig.axes for coll in ax.collections if isinstance(coll, Poly3DCollection)]
    line_obj = [line for ax in fig.axes for line in ax.lines]
    test_true('efg_display surface', len(surf_obj) >= 1, 'efg_display draws at least one tensor ellipsoid surface')
    test_true(
        'efg_display eigenvectors',
        len(line_obj) >= 3,
        'efg_display draws tensor eigensystem vectors as line objects',
    )
    plt.close(fig)

    # Exercise hyperfine coupling tensor display
    fig = hfc_display(props, np.array([0]), 0.05, conmatrix, options)
    surf_obj = [coll for ax in fig.axes for coll in ax.collections if isinstance(coll, Poly3DCollection)]
    line_obj = [line for ax in fig.axes for line in ax.lines]
    test_true('hfc_display surface', len(surf_obj) >= 1, 'hfc_display draws at least one tensor ellipsoid surface')
    test_true(
        'hfc_display eigenvectors',
        len(line_obj) >= 3,
        'hfc_display draws tensor eigensystem vectors as line objects',
    )
    plt.close(fig)


def local_test_interactive_guards(spin_system: dict, scratch_root: Path) -> None:
    """Non-interactive integration and guarded interactive paths."""

    # Build deterministic data for non-interactive 2D integration
    parameters: dict = {}
    parameters['spins'] = ['1H', '13C']
    parameters['offset'] = [0, 0]
    parameters['sweep'] = [1000, 800]
    parameters['zerofill'] = [8, 10]
    parameters['axis_units'] = 'Hz'
    row_grid, col_grid = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 10), indexing='ij')
    spectrum = np.exp(-(row_grid**2) - col_grid**2) - 0.3 * np.exp(-8 * ((row_grid - 0.4) ** 2 + (col_grid + 0.3) ** 2))

    # Save a temporary integration-range file to avoid mouse input
    range_handle, range_file = tempfile.mkstemp(dir=scratch_root, suffix='.json')
    os.close(range_handle)
    ranges = [{'x': [-100.0, 100.0], 'y': [-80.0, 80.0]}]
    with open(range_file, 'w') as range_stream:
        json.dump(ranges, range_stream)
    try:
        # Exercise int_2d through the file-driven path
        fig = plt.figure()
        int_2d(spin_system, spectrum, parameters, 4, [0.1, 0.8, 0.1, 0.8], 1, 32, 2, 'both', range_file)
        contour_obj = [art for ax in fig.axes for art in ax.collections if isinstance(art, ContourSet)]
        test_true(
            'int_2d contour object',
            len(contour_obj) == 1,
            'int_2d reuses plot_2d while integrating ranges from a file without mouse input',
        )
        test_true(
            'int_2d range file retained',
            os.path.isfile(range_file),
            'int_2d consumes an existing range file without replacing it interactively',
        )
        plt.close(fig)

        # Guard slice_2d by checking its validation path before mouse input
        bad_call = lambda: slice_2d(spin_system, spectrum, parameters, 0, [0.1, 0.8, 0.1, 0.8], 1, 32, 2, 'both')
        local_expect_error(
            'slice_2d invalid ncont',
            bad_call,
            'ncont parameter must be a positive integer',
            'slice_2d rejects invalid contour counts before entering its mouse-driven loop',
        )

        # Supply one click at (3,2) without putting the fixture on the usual test path
        # DIV: 8878e99e2872771b7ff4aa
        parameters['axis_units'] = 'points'
        for n in (10, 8):
            # Use two distinct axes on the rectangle and shared parameters on the square
            parameters['zerofill'] = [n, 8]
            if n == 8:
                parameters['spins'] = ['1H']
                parameters['offset'] = 0
                parameters['sweep'] = 1000
                parameters['zerofill'] = 8

            # Plot the spectrum and supply the one click
            spectrum = np.arange(1, 8 * n + 1, dtype=float).reshape((8, n), order='F')
            slice_2d(spin_system, spectrum, parameters, 4, [0.1, 0.8, 0.1, 0.8], 1, 32, 2, 'positive')
            fig = plt.gcf()
            _supply_click(fig, 3, 2)

            # The F1 slice follows row three and the F2 slice follows column two
            (f1,) = fig.axes[1].get_lines()
            (f2,) = fig.axes[2].get_lines()
            test_close(
                'slice_2d F1',
                np.asarray(f1.get_ydata()),
                spectrum[2, :],
                1e-12,
                0,
                'the horizontal click position selects the row',
            )
            test_close(
                'slice_2d F2',
                np.asarray(f2.get_ydata()),
                spectrum[:, 1],
                1e-12,
                0,
                'the vertical click position selects the column',
            )
            plt.close(fig)

        # Guard write_movie cheaply through input validation
        movie_bad_call = lambda: write_movie(17)
        local_expect_error(
            'write_movie invalid filename',
            movie_bad_call,
            'file_name must be a character string',
            'write_movie rejects non-character filenames before opening VideoWriter',
        )

        # Optionally exercise the slow movie writer only when explicitly requested
        if os.environ.get('SPINACH_RUN_SLOW_PLOTTING') == '1':
            local_test_write_movie(scratch_root)
        else:
            print(
                'SKIP: write_movie full MP4 generation is slow, codec-dependent, '
                'and gated by SPINACH_RUN_SLOW_PLOTTING=1.'
            )

    finally:
        # Delete the range file if it survived the test body
        local_delete_file(range_file)


def local_test_write_movie(scratch_root: Path) -> None:
    """Slow MP4 movie writing, gated behind SPINACH_RUN_SLOW_PLOTTING."""

    # Prepare a tiny three-dimensional figure for movie capture
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot([0, 1], [0, 1], [0, 1], 'k-')
    movie_handle, movie_file = tempfile.mkstemp(dir=scratch_root, suffix='.mp4')
    os.close(movie_handle)
    os.remove(movie_file)
    try:
        # Run the movie writer and check that it produced data
        write_movie(movie_file)
        test_true(
            'write_movie file created',
            os.path.isfile(movie_file) and os.path.getsize(movie_file) > 0,
            'write_movie writes a non-empty MPEG-4 file when the graphics backend and codec are available',
        )
        plt.close(fig)
    finally:
        # Delete the movie file if it survived the test body
        local_delete_file(movie_file)


def _supply_click(fig: Figure, x: float, y: float) -> None:
    """Supply one click in digitisation points to the click handlers of the figure."""

    # Press the left button where the contour panel draws the requested point
    contour_axes = fig.axes[0]
    fig.canvas.draw()
    pixel_x, pixel_y = contour_axes.transData.transform((x, y))
    click = MouseEvent('button_press_event', fig.canvas, pixel_x, pixel_y, 1)

    # Select different row and column indices to distinguish the traces
    click.xdata = x
    click.ydata = y
    fig.canvas.callbacks.process('button_press_event', click)


def local_expect_error(label: str, call_handle: Callable[[], object], message_part: str, why: str) -> None:
    """Run the supplied call and require a matching failure."""

    # Run the supplied call and require a matching failure
    try:
        call_handle()
        got_error = False
        err_msg = ''
    except Exception as err:
        got_error = True
        err_msg = str(err)

    # Check that the failure was the expected validation error
    test_true(label, got_error and (message_part in err_msg), why)


def local_plot_system() -> dict:
    """Provide the minimal fields used by plotting utilities."""

    # Provide the minimal fields used by plotting utilities
    spin_system: dict = {'comp': {}, 'inter': {}, 'sys': {}, 'tols': {}}
    spin_system['comp']['isotopes'] = ['1H', '13C']
    spin_system['inter']['magnet'] = 14.1
    spin_system['sys']['disable'] = []
    spin_system['sys']['output'] = 'hush'
    spin_system['tols']['freeg'] = 2.00231930436256

    return spin_system


def local_tensor_props() -> dict:
    """Provide compact geometry and tensor data for display helpers."""

    # Provide compact geometry and tensor data for display helpers
    props: dict = {}
    props['std_geom'] = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    props['symbols'] = ['C', 'H']
    props['cst'] = [np.diag([1.0, 2.0, 3.0]), np.diag([-1.0, 0.5, 2.0])]
    props['efg'] = [np.diag([1.0, -2.0, 1.0]), np.diag([2.0, -1.0, -1.0])]
    props['nqi'] = [None, None]
    props['hfc'] = {'full': {'matrix': [np.diag([1.0, 2.0, 3.0]), np.diag([-1.0, 2.0, 4.0])]}}

    return props


def local_uf_params() -> dict:
    """Provide compact ultrafast plotting parameters with integer k-space rows."""

    # Provide compact ultrafast plotting parameters with integer k-space rows
    parameters: dict = {}
    parameters['spins'] = ['1H', '13C']
    parameters['dims'] = 0.002
    parameters['deltat'] = 1e-4
    parameters['npoints'] = 10
    parameters['Ga'] = 0.1
    parameters['offset'] = [0, 0]
    parameters['axis_units'] = 'Hz'
    parameters['offset_uf_cov'] = 0
    parameters['nloops'] = 8
    parameters['Te'] = 1e-3

    return parameters


def local_uf_rows(parameters: dict) -> int:
    """Compute the required ultrafast dimension size from plot_uf's public formula."""

    # Compute the required ultrafast dimension size from plot_uf's public formula
    Ta = parameters['deltat'] * parameters['npoints']
    _, gamma, _ = spin(parameters['spins'][0])
    k_max = gamma * parameters['Ga'] * Ta / (2 * np.pi)
    rows = round(parameters['dims'] * k_max)

    return rows


def local_delete_file(file_name: str) -> None:
    """Delete a temporary file if it survived the test body."""

    # Delete a temporary file if it survived the test body
    if os.path.isfile(file_name):
        os.remove(file_name)
