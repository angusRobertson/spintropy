"""
Tests compact dynamic example-stage execution with plotting. Syntax:

    test_dynamic_examples_smoke()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test runs short liquid-state NMR calculations adapted from plotting
examples, processes the deterministic signals, and verifies the plotted
graphics objects under invisible offscreen figures.
Proton carriers are fixed at the original regression values,
3772062842.904 and 1578380905.8960001 rad/s (nominally 14.1 and 5.9 T),
independently of isotope-data revisions; all spectral targets remain fixed.

Translated from test_dynamic_examples_smoke.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.contour import ContourSet
from matplotlib.figure import Figure

from spintropy import acquire, ct_cosy, kfigure, liquid, plot_1d, plot_2d, scale_figure, spin, state
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_spin_system import test_spin_system
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_examples_smoke():
    """compact example-stage calculations must run, process, and plot deterministic spectra."""

    # Force invisible figures during the test
    # DIV: e1541a4c370d1ae2421f19
    old_visibility = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)

    # Restore figure state after success or failure
    try:
        # Run and plot a compact one-dimensional acquisition path
        local_test_acquire_1d()

        # Run and plot a compact two-dimensional CT-COSY path
        local_test_ct_cosy_2d()

    finally:
        local_cleanup(old_visibility)


def local_test_acquire_1d() -> None:
    """Run and plot a compact one-dimensional acquisition path."""

    # Build a zero-offset one-spin Liouville-space system
    sys = {}
    sys['magnet'] = 3772062842.904 / spin('1H')[1]
    sys['isotopes'] = ['1H']
    inter = {}
    inter['zeeman'] = {'scalar': [0]}
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Set up a compact free-induction acquisition
    parameters: dict = {}
    parameters['spins'] = ['1H']
    parameters['rho0'] = state(spin_system, 'L+', '1H')
    parameters['coil'] = state(spin_system, 'L+', '1H')
    parameters['decouple'] = []
    parameters['offset'] = 0
    parameters['sweep'] = 1000
    parameters['npoints'] = 8
    parameters['zerofill'] = 8
    parameters['axis_units'] = 'Hz'
    parameters['invert_axis'] = 0

    # Run the production liquid-state acquisition pathway
    fid = liquid(spin_system, acquire, parameters, 'nmr')
    # DIV: e811841cdfdfc33cf86ac8
    spectrum = np.fft.fftshift(np.fft.fft(fid, n=parameters['zerofill'], axis=0))

    # The zero-offset signal is constant and Fourier-transforms to DC only
    fid_ref = 0.5 * np.ones(parameters['npoints'])
    spectrum_ref = np.zeros(parameters['zerofill'])
    spectrum_ref[parameters['zerofill'] // 2] = parameters['zerofill'] * fid_ref[0]
    test_close(
        'one-spin FID',
        fid,
        fid_ref,
        1e-12,
        1e-12,
        'zero-offset transverse magnetisation remains constant during acquisition',
    )
    test_close(
        'one-spin spectrum',
        spectrum,
        spectrum_ref,
        1e-12,
        1e-12,
        'the Fourier transform of a constant FID has only the centred DC point',
    )

    # Plot the deterministic one-dimensional spectrum
    fig = kfigure(visible=False)
    plot_1d(spin_system, np.real(spectrum), parameters, color='k', linestyle='-')
    line_obj = _findobj_line(fig)
    # DIV: 2992f0e71e6b3b5ddfeff0
    y_data = line_obj[0].get_ydata()
    test_close(
        'one-spin plotted spectrum',
        y_data,
        np.real(spectrum),
        1e-12,
        1e-12,
        'plot_1d receives the processed one-spin spectrum from the dynamic pathway',
    )
    plt.close(fig)


def local_test_ct_cosy_2d() -> None:
    """Run and plot a compact two-dimensional CT-COSY path."""

    # Build the two-spin system used in the CT-COSY plotting example
    sys = {}
    sys['isotopes'] = ['1H', '1H']
    sys['magnet'] = 1578380905.8960001 / spin('1H')[1]
    inter: dict[str, Any] = {}
    inter['zeeman'] = {'scalar': [1.00, 3.00]}
    nspins = 2
    inter['coupling'] = {'scalar': [[None] * nspins for _ in range(nspins)]}
    inter['coupling']['scalar'][0][1] = 7.0
    inter['coupling']['scalar'][1][1] = 0
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    spin_system = test_spin_system(sys, inter, bas)

    # Use compact point counts while preserving the production example stages
    parameters: dict = {}
    parameters['offset'] = 500
    parameters['sweep'] = [2000, 2000]
    parameters['npoints'] = [8, 8]
    parameters['zerofill'] = [16, 16]
    parameters['spins'] = ['1H']
    parameters['axis_units'] = 'Hz'

    # Run the production CT-COSY pulse sequence through liquid()
    fid = liquid(spin_system, ct_cosy, parameters, 'nmr')
    spectrum = np.fft.fftshift(np.fft.fft2(fid, s=(parameters['zerofill'][1], parameters['zerofill'][0])))
    abs_spectrum = np.abs(spectrum)

    # Check deterministic sizes and numerical invariants from the compact run
    test_true(
        'CT-COSY FID size',
        np.array_equal(np.shape(fid), parameters['npoints']),
        'the compact CT-COSY pathway returns the requested time-domain matrix',
    )
    test_true(
        'CT-COSY spectrum size',
        np.array_equal(np.shape(spectrum), parameters['zerofill']),
        'the compact CT-COSY pathway returns the requested zero-filled spectrum',
    )
    test_close(
        'CT-COSY FID norm',
        np.linalg.norm(np.asarray(fid).ravel(order='F'), 2),
        5.6305493030431162e00,
        1e-10,
        1e-10,
        'the compact CT-COSY time-domain matrix is deterministic',
    )
    test_close(
        'CT-COSY spectrum norm',
        np.linalg.norm(spectrum.ravel(order='F'), 2),
        9.0088788848689859e01,
        1e-10,
        1e-10,
        'the compact CT-COSY spectrum norm is deterministic',
    )
    test_close(
        'CT-COSY spectrum sum',
        np.sum(abs_spectrum.ravel(order='F')),
        6.3367922545678312e02,
        1e-9,
        1e-10,
        'the compact CT-COSY absolute spectrum sum is deterministic',
    )
    # DIV: ba9799b62bd2000509e4cc
    test_close(
        'CT-COSY spectrum maximum',
        np.nanmax(abs_spectrum.ravel(order='F')),
        3.1850510896725737e01,
        1e-10,
        1e-10,
        'the compact CT-COSY peak amplitude is deterministic',
    )

    # Plot the processed two-dimensional spectrum
    fig = kfigure(visible=False)
    scale_figure(np.array([1.5, 2.0]))
    axis_f1, axis_f2, plot_spectrum = plot_2d(
        spin_system, abs_spectrum, parameters, 6, [0.10, 0.50, 0.10, 0.50], 2, 64, 4, 'positive'
    )
    contour_obj = _findobj_contour(fig)
    test_close(
        'CT-COSY plotted spectrum',
        plot_spectrum,
        np.transpose(abs_spectrum),
        1e-12,
        1e-12,
        'plot_2d receives the processed compact CT-COSY spectrum',
    )
    test_true(
        'CT-COSY plot axes',
        np.size(axis_f1) == parameters['zerofill'][1] and np.size(axis_f2) == parameters['zerofill'][0],
        'plot_2d returns axes matching the compact CT-COSY zero-filled dimensions',
    )
    test_true(
        'CT-COSY contour object',
        len(contour_obj) == 1,
        'plot_2d creates one contour object for the compact CT-COSY spectrum',
    )
    plt.close(fig)


def local_cleanup(old_visibility: str) -> None:
    """Restore figure state after success or failure."""

    # Restore figure state after success or failure
    plt.close('all')
    matplotlib.use(old_visibility, force=True)


# DIV: 7ae4c4454a5955645c6148
def _findobj_colourbar(fig: Figure) -> list:
    """The colour bars of a figure, those of the most recently created axes first."""

    # matplotlib hangs the colour bar off the mappable it was built from
    colour_objs: list = []
    for axes_obj in reversed(fig.axes):
        for mappable in list(axes_obj.images) + list(axes_obj.collections):
            colour_obj = getattr(mappable, 'colorbar', None)
            if colour_obj is not None and colour_obj not in colour_objs:
                colour_objs.append(colour_obj)

    return colour_objs


def _findobj_axes(fig: Figure) -> list:
    """The axes of a figure, colour bars left out, the most recently created first."""

    # A colour bar is its own object type, though matplotlib draws it in an axes
    colourbar_axes = [id(colour_obj.ax) for colour_obj in _findobj_colourbar(fig)]

    # List the axes most recently created first
    return [axes_obj for axes_obj in reversed(fig.axes) if id(axes_obj) not in colourbar_axes]


def _findobj_line(fig: Figure) -> list:
    """The lines of a figure, the most recently created axes first and the latest line first in each."""

    # Walk the axes and their lines in reverse creation order
    line_objs: list = []
    for axes_obj in _findobj_axes(fig):
        line_objs.extend(reversed(list(axes_obj.lines)))

    return line_objs


def _findobj_contour(fig: Figure) -> list:
    """The contour sets of a figure, the most recently created axes first and the latest set first in each."""

    # A matplotlib contour set is a single collection artist
    contour_objs: list = []
    for axes_obj in _findobj_axes(fig):
        contour_objs.extend(obj for obj in reversed(list(axes_obj.collections)) if isinstance(obj, ContourSet))

    return contour_objs
