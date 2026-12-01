"""Tests for kernel/plotting/write_movie.py.

A stand-in writer records the frame rate it is given and the camera azimuth at
every grabbed frame, so no encoder is needed.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import write_movie


class _RecordingWriter(animation.AbstractMovieWriter):
    """A movie writer that keeps the azimuth of each frame instead of encoding it."""

    instances: list = []

    def __init__(self, fps=5, metadata=None, codec=None, bitrate=None):
        super().__init__(fps=fps, metadata=metadata, codec=codec, bitrate=bitrate)
        self.azimuths = []
        self.figure = None
        _RecordingWriter.instances.append(self)

    def setup(self, fig, outfile, dpi=None):
        super().setup(fig, outfile, dpi=dpi)
        self.figure = fig

    def grab_frame(self, **savefig_kwargs):
        self.azimuths.append(self.figure.axes[0].azim)

    def finish(self):
        return None


@pytest.fixture
def recorder(monkeypatch):
    """Replace the ffmpeg writer by the recorder, and hand back the list of recorders made."""
    _RecordingWriter.instances = []
    monkeypatch.setattr(animation, 'FFMpegWriter', _RecordingWriter)
    yield _RecordingWriter.instances
    plt.close('all')


def _three_d_figure(azimuth=-60.0, elevation=30.0):
    """A figure whose only axes is 3-D, at the given view."""
    figure = plt.figure()
    axes = figure.add_subplot(projection='3d')
    axes.view_init(elev=elevation, azim=azimuth)
    return figure, axes


def test_the_movie_runs_at_thirty_frames_per_second(recorder, tmp_path):
    """VideoWriter's FrameRate is 30 and write_movie.m never sets it."""
    figure, _ = _three_d_figure()
    write_movie(str(tmp_path / 'orbit'), figure)
    assert recorder[0].fps == 30


def test_the_first_frame_is_the_callers_view_and_each_step_is_one_degree(recorder, tmp_path):
    """MATLAB grabs a frame and then orbits: frame k shows the view orbited k degrees, k = 0 to 358."""
    figure, _ = _three_d_figure(azimuth=-60.0)
    write_movie(str(tmp_path / 'orbit'), figure)
    azimuths = recorder[0].azimuths
    assert len(azimuths) == 359
    assert azimuths == pytest.approx([-60.0 + frame for frame in range(359)])


def test_the_axes_is_left_orbited_359_degrees(recorder, tmp_path):
    """MATLAB's loop calls camorbit(1,0) 359 times, so the view ends 359 degrees on, at the same elevation."""
    figure, axes = _three_d_figure(azimuth=-60.0, elevation=25.0)
    write_movie(str(tmp_path / 'orbit'), figure)
    assert axes.azim == pytest.approx(-60.0 + 359)
    assert axes.elev == pytest.approx(25.0)


def test_the_orbit_starts_from_a_view_the_caller_chose(recorder, tmp_path):
    """Whatever view the caller left, the first frame is that view and the elevation never moves."""
    figure, axes = _three_d_figure(azimuth=17.0, elevation=-40.0)
    write_movie(str(tmp_path / 'orbit.mp4'), figure)
    azimuths = recorder[0].azimuths
    assert azimuths[0] == pytest.approx(17.0)
    assert azimuths[-1] == pytest.approx(17.0 + 358)
    assert np.diff(azimuths) == pytest.approx(np.ones(358))
    assert axes.azim == pytest.approx(17.0 + 359)
    assert axes.elev == pytest.approx(-40.0)


def test_a_figure_without_a_three_d_axes_is_refused(recorder, tmp_path):
    """No 3-D axes, no movie."""
    figure = plt.figure()
    figure.add_subplot()
    with pytest.raises(ValueError, match='no 3D axes'):
        write_movie(str(tmp_path / 'orbit'), figure)
