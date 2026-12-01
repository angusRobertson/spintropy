"""Tests for kernel/pulses/bruker_write.py: the amplitude scale and the header extrema.

bruker_write.m rescales the amplitude column to the Bruker 0-100 scale,
100*amp/max(amp), before the header's MINX/MAXX are taken, and leaves an
all-zero waveform at zero rather than dividing by its zero maximum.

Expected values were printed by bruker_write.m under MATLAB R2026a at upstream
94507779 on the same inputs; the operand-order values are MATLAB's in-memory
amplitudes printed with %.17g. Numbers are compared as floats, never as text:
bruker_write writes Python reprs where MATLAB writes num2str/writematrix text, a
formatting difference.

Coverage: SCOPE31-PARTIAL -- the amplitude scaling, the header extrema and the
phase column. The date/time lines and _grumble are not covered.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

from spintropy import bruker_write

# Repository scratch space, never the system /tmp
SCRATCH = Path(__file__).resolve().parents[3] / 'tmp'


def _write(X, Y):
    """Write a shape file into the repository's tmp/ and parse it back."""
    SCRATCH.mkdir(exist_ok=True)
    handle, file_name = tempfile.mkstemp(suffix='.txt', dir=SCRATCH)
    os.close(handle)
    try:
        bruker_write(np.array(X, dtype=float), np.array(Y, dtype=float), 2.5e-6, file_name)
        lines = Path(file_name).read_text().splitlines()
    finally:
        os.remove(file_name)

    header = {}
    for line in lines[: lines.index('##XYPOINTS= (XY..XY..)')]:
        key, _, value = line.partition('=')
        header[key] = value
    rows = lines[lines.index('##XYPOINTS= (XY..XY..)') + 1 : lines.index('##END')]
    data = np.array([[float(v) for v in row.split()] for row in rows])
    return header, data


def test_amplitudes_are_on_the_bruker_percentage_scale():
    """Raw radii 3, 4, 1.5 Hz become 75, 100, 37.5; the header extrema are taken after scaling."""
    header, data = _write([3.0, 0.0, -1.5], [0.0, 4.0, 0.0])

    assert data[:, 0].tolist() == [75.0, 100.0, 37.5]
    assert float(header['##MINX']) == 37.5
    assert float(header['##MAXX']) == 100.0
    assert data[:, 1].tolist() == [0.0, 90.0, 180.0], 'the phase column must not be scaled'
    assert float(header['##MINY']) == 0.0 and float(header['##MAXY']) == 180.0


@pytest.mark.parametrize(
    ('X', 'matlab_first'),
    [
        # amp/max(amp)*100 gives 33.33333333333333 here
        ([1.0, 0.0, 3.0], 33.333333333333336),
        # amp*(100/max(amp)), amp *= 100/max(amp) and amp/max(amp)*100 all give 16.666666666666664 here
        ([1.5, 0.0, 9.0], 16.666666666666668),
    ],
    ids=['amp_1_0_3', 'amp_1.5_0_9'],
)
def test_scaling_multiplies_before_it_divides(X, matlab_first):
    """100*amp/max(amp) is (100*amp)/max: the first amplitude is the value MATLAB holds, to the last bit."""
    header, data = _write(X, [0.0, 0.0, 0.0])

    assert data[0, 0] == matlab_first
    assert data[:, 0].tolist()[1:] == [0.0, 100.0]
    assert float(header['##MINX']) == 0.0 and float(header['##MAXX']) == 100.0


def test_all_zero_waveform_stays_at_zero():
    """max(amp) is 0, so the scaling is skipped: zeros throughout, no NaN anywhere."""
    header, data = _write([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    assert not np.any(np.isnan(data))
    assert data[:, 0].tolist() == [0.0, 0.0, 0.0]
    assert float(header['##MINX']) == 0.0 and float(header['##MAXX']) == 0.0


@pytest.mark.parametrize('X', [[3.0, 0.0, -1.5], [0.0, 0.0, 0.0]])
def test_header_extrema_match_the_written_column(X):
    """MINX and MAXX describe the amplitude column actually written."""
    header, data = _write(X, [0.0, 4.0, 0.0] if any(X) else [0.0, 0.0, 0.0])

    assert float(header['##MINX']) == data[:, 0].min()
    assert float(header['##MAXX']) == data[:, 0].max()


def test_a_nan_amplitude_is_omitted_from_the_scale_and_the_extrema():
    """MATLAB R2026a on X=[1;NaN;3], Y=0: rows 33.33 0, NaN NaN, 100 0, MINX 33.3333, MAXX 100, MINY 0, MAXY 0."""
    header, data = _write([1.0, np.nan, 3.0], [0.0, 0.0, 0.0])

    assert data[0, 0] == pytest.approx(100 / 3, rel=1e-15)
    assert data[2, 0] == 100.0
    assert np.isnan(data[1, :]).all()
    assert data[0, 1] == 0.0 and data[2, 1] == 0.0
    assert float(header['##MINX']) == pytest.approx(100 / 3, rel=1e-15)
    assert float(header['##MAXX']) == 100.0
    assert float(header['##MINY']) == 0.0 and float(header['##MAXY']) == 0.0


def test_an_all_nan_waveform_keeps_nan_extrema_without_a_warning():
    """max of nothing but NaN is NaN and the guard is false: no scaling, and no warning about the slice."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        header, data = _write([np.nan, np.nan], [0.0, 0.0])

    assert np.isnan(data).all()
    assert all(np.isnan(float(header[key])) for key in ('##MINX', '##MAXX', '##MINY', '##MAXY'))


def test_a_nan_row_leaves_the_phase_extrema_of_the_others():
    """By hand from the .m on X=[-3;NaN;1], Y=0: amp [3;NaN;1] scales to [100;NaN;100/3], phi is [180;NaN;0] degrees."""
    header, data = _write([-3.0, np.nan, 1.0], [0.0, 0.0, 0.0])

    assert data[0, :] == pytest.approx([100.0, 180.0], rel=1e-15)
    assert np.isnan(data[1, :]).all()
    assert data[2, :] == pytest.approx([100 / 3, 0.0], rel=1e-15)
    assert float(header['##MAXX']) == 100.0
    assert float(header['##MINX']) == pytest.approx(100 / 3, rel=1e-15)
    assert float(header['##MINY']) == 0.0
    assert float(header['##MAXY']) == pytest.approx(180.0, rel=1e-15)
