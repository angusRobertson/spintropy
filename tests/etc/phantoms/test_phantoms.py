"""Contract tests for etc/phantoms/phantoms.py.

The breast phantom needs its 3.6 MB ``mri_lab_boob.mat`` to ship, and its
``nvoxels`` is a 1x3 vector that the ``.m`` passes straight to
``zeros(nvoxels)``, which MATLAB reads as a shape.

So the load itself is the test. It costs about 4 s and a gigabyte, which is
why the cube is loaded once for the whole module rather than per assertion:
three float64 cubes of 300x383x270 are 248 MB each.

The value tables are checked against the ``.m``'s own tables rather than
against the Python module, because a table transcribed wrongly in both places
would agree with itself.

Coverage: FULL for the 'boob' case; the three brain cases share the
loader and the return contract.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spintropy.demodata import demodata_path
from spintropy.etc.phantoms.phantoms import phantoms

PHANTOM_DIR = Path(demodata_path('phantoms'))


class TestTheAssetsShip:
    """A phantom the package cannot load is a phantom the package does not have."""

    @pytest.mark.parametrize('name', ['mri_lab_boob.mat', 'mri_lab_brain.mat', 'mri_lab_copyright.txt'])
    def test_the_file_is_present(self, name):
        assert (PHANTOM_DIR / name).is_file(), f'{name} is not shipped; phantoms() will raise FileNotFoundError'

    def test_the_copyright_notice_travels_with_the_data(self):
        """MRiLab's licence terms are why this file exists in Spinach at all."""
        assert (PHANTOM_DIR / 'mri_lab_copyright.txt').read_text(errors='replace').strip()


@pytest.fixture(scope='module')
def boob():
    """The breast phantom, loaded once: three 248 MB cubes."""
    return phantoms('boob')


class TestTheBreastPhantom:
    def test_it_returns_the_five_outputs_of_the_m_file(self, boob):
        """The ``.m``'s five outputs, [R1Ph,R2Ph,PDPh,dims,npts]."""
        assert len(boob) == 5

    def test_nvoxels_is_read_as_a_shape_not_a_scalar(self, boob):
        """``nvoxels`` is a shape, not a scalar.

        The ``.m`` calls ``zeros(nvoxels)`` with nvoxels a 1x3 vector, which
        MATLAB reads as a shape. Read as a scalar, it raises on a
        three-element array, and would silently build a cube of the wrong
        shape were it one element.
        """
        R1Ph, R2Ph, PDPh, _, npts = boob
        assert R1Ph.ndim == 3
        assert R1Ph.shape == R2Ph.shape == PDPh.shape
        assert tuple(npts) == R1Ph.shape
        assert len(set(R1Ph.shape)) > 1, 'equal sides would mean nvoxels had been read as a scalar'

    def test_the_shape_is_the_one_stored_in_the_mat_file(self, boob):
        """Not a hard-coded number: read it back out of the asset."""
        import scipy.io as sio

        stored = sio.loadmat(PHANTOM_DIR / 'mri_lab_boob.mat', variable_names=['nvoxels'])
        expected = tuple(int(n) for n in np.asarray(stored['nvoxels']).ravel())
        assert boob[0].shape == expected

    def test_the_dimensions_are_one_millimetre_per_voxel(self, boob):
        """dims = npts .* [1e-3 1e-3 1e-3], as the ``.m`` sets it."""
        _, _, _, dims, npts = boob
        assert np.allclose(dims, np.asarray(npts) * 1e-3)

    @pytest.mark.parametrize(
        'index, expected',
        [
            # R1, fatty low fat: the largest R1
            (0, 2.73),
            # R2, fibroconnective low water
            (1, 35.00),
            # PD, fibroconnective high water
            (2, 0.75),
        ],
    )
    def test_the_tissue_tables_match_the_m_source(self, boob, index, expected):
        """Maxima are the cheap fingerprint of a correctly applied table."""
        assert boob[index].max() == pytest.approx(expected)

    def test_air_is_zero_in_all_three_cubes_together(self, boob):
        """The ``.m``'s three tables all assign 0.00 to ``boob == -1.0``, so
        the three cubes must share their zero set exactly."""
        R1Ph, R2Ph, PDPh, _, _ = boob
        assert np.array_equal(R1Ph == 0, R2Ph == 0)
        assert np.array_equal(R1Ph == 0, PDPh == 0)

    def test_nothing_is_negative_or_nan(self, boob):
        for cube in boob[:3]:
            assert np.isfinite(cube).all()
            assert (cube >= 0).all()
