"""Tests for examples/visualisation/cst_peptide_bond.py (SCOPE31-PARTIAL).

`cst_peptide_bond.m` draws one figure of three panels, the 13C, 1H and 15N
shielding tensors of alanine, and gives each panel the same camera:

    set(gca,'CameraPosition',[40 40 40]);

`cst_display` leaves the axes in perspective, so the camera is a point in data
coordinates through which every ray of the panel's projection passes.
matplotlib places its eye from an elevation, an azimuth and a focal length in
the box units of the drawn axes. The test does not read those three: it finds
the eye as the null vector of the x, y and w rows of the panel's own projection
matrix, in data coordinates, and checks that it is the point the .m names.
That is a property of the projection matplotlib draws, whatever arithmetic the
example used to set it up.

Coverage: SCOPE31-PARTIAL -- the figure's panels, their titles and each
panel's camera. The shielding tensors themselves are not checked here.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.examples.visualisation import cst_peptide_bond as module

# The camera position the .m sets on every panel, in Angstroms
MATLAB_CAMERA_POSITION = np.array([40.0, 40.0, 40.0])

# The .m's panel titles, left to right
MATLAB_TITLES = ['$^{13}$C CST', '$^{1}$H CST', '$^{15}$N CST']


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def drawn_figures():
    """Run the example and return every figure it leaves open, drawn as when saved."""
    import matplotlib.pyplot as plt

    plt.close('all')
    module.cst_peptide_bond()
    figures = [plt.figure(number) for number in plt.get_fignums()]
    for figure in figures:
        figure.canvas.draw()
    yield figures
    plt.close('all')


def _eye_in_data_coordinates(axes):
    """Return the point every ray of a 3D axes' projection passes through, in data coordinates."""
    projection = axes.get_proj()

    # The x, y and w rows of the projection all vanish at the eye
    _, _, right_singular = np.linalg.svd(projection[[0, 1, 3], :])
    eye_homogeneous = right_singular[-1]

    # An orthographic projection has its eye at infinity, where w is zero
    assert abs(eye_homogeneous[3]) > 1e-12, 'the projection has no finite eye: it is orthographic'
    return eye_homogeneous[:3] / eye_homogeneous[3]


def test_the_example_draws_one_figure_of_three_3d_panels(drawn_figures):
    """kfigure() and subplot(1,3,k): one figure, three panels side by side, each a 3D axes."""
    assert len(drawn_figures) == 1
    panels = drawn_figures[0].get_axes()
    assert len(panels) == 3
    for k, panel in enumerate(panels):
        assert panel.name == '3d'
        assert panel.get_subplotspec().get_geometry() == (1, 3, k, k)


def test_each_panel_carries_the_title_of_the_m(drawn_figures):
    """ktitle sets the .m's three titles, in the .m's order."""
    titles = [panel.get_title() for panel in drawn_figures[0].get_axes()]
    assert titles == MATLAB_TITLES


@pytest.mark.parametrize('panel_index', [0, 1, 2])
def test_each_panel_looks_from_the_camera_position_of_the_m(drawn_figures, panel_index):
    """set(gca,'CameraPosition',[40 40 40]) under perspective: the eye of the drawn projection is that point."""
    panel = drawn_figures[0].get_axes()[panel_index]
    eye = _eye_in_data_coordinates(panel)
    np.testing.assert_allclose(eye, MATLAB_CAMERA_POSITION, rtol=0, atol=1e-6)
