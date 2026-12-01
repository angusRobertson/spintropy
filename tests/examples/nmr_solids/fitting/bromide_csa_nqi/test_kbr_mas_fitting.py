"""Contract tests for examples/nmr_solids/fitting/bromide_csa_nqi/kbr_mas_fitting.py.

The example is a Nelder-Mead fit whose every objective evaluation is a
200-orientation MAS powder simulation, and its own header declares
`Calculation time: hours`, so nothing here runs the fit. The optimiser, the
simulation, the plotting and the capture are replaced by recorders; the data
loading, `create`, `basis`, `state`, `apodisation` and the error functional run
for real, on the example's own 3 x 79Br IK-0 system.

Two things are pinned:

- **The experimental spectrum is flipped on loading.**
  `KBr_400MHz_2kHz.txt` lists its points from +56033 Hz DOWN to -43964 Hz,
  while `fftshift(fft(...))` and `ft_axis` run UP. Without the flip the error
  functional compares the data against a frequency-mirrored simulation, and
  nothing raises. Upstream's own probe: without the flip the experimental
  peak (file frequency 6042.6 Hz) lands at ft_axis 6025.8 Hz, with it at
  6041.1 Hz. Those two numbers are asserted below.

- **The `fminsearch` result is kept and `errfun` is called once more at it**,
  so the last plot and printout describe the returned optimum rather than the
  optimiser's last trial point. The fake `fmin` returns a vector it never
  evaluated, so only the extra call can print it.

`plot_1d` is replaced rather than wrapped: Spintropy's
`plot_1d(spin_system, spectrum, parameters, **kwargs)` cannot take the `.m`'s
positional line-spec (`'r.'`, `'b-'`), a known defect that is not this file's
subject.
"""

from __future__ import annotations

import numpy as np
import pytest

import spintropy.examples.nmr_solids.fitting.bromide_csa_nqi.kbr_mas_fitting as module
from spintropy import ft_axis
from spintropy.demodata import demodata_path

# The eleven entries of `guess` in the .m, in order
GUESS = [60.0933, 13.7569, 1.6424, 4.0779, 4.5179, 1.5885, 0.9449, 263.9835, 40, 32, 28]

# Upstream 7ef55a0e's probe of the flip, rounded as its commit message prints them (Hz)
UPSTREAM_FILE_PEAK_HZ = 6042.6
UPSTREAM_PATCHED_PEAK_HZ = 6041.1
UPSTREAM_STOCK_PEAK_HZ = 6025.8


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def data():
    """The demodata file, loaded independently of the example."""
    return np.loadtxt(demodata_path('txt', 'KBr_400MHz_2kHz.txt'), delimiter=',')


@pytest.fixture(scope='module')
def recorded():
    """Run the example once with the optimiser and the simulation replaced.

    The fake `fmin` calls the objective exactly once, at `x0`, records what it
    returned, and hands back `x0 * 1.01` -- a vector it never evaluated. The
    fake `singlerot` returns `arange`, which is deliberately not symmetric, so
    a mirrored experimental spectrum gives a different error functional from
    an unmirrored one. The real `apodisation` runs, wrapped so that its output
    is kept: the simulated trace can then be rebuilt with the `.m`'s own
    formula instead of being read back from the plot it is checked against.
    Every recorder appends to one ordered event log. `plt.pause` is replaced
    as well, because pyplot's own `pause` calls `show(block=False)` and would
    otherwise log a show inside every `errfun`.
    """
    import matplotlib.pyplot as plt

    seen: dict = {'events': [], 'singlerot': [], 'apodised': [], 'plots': [], 'prints': []}
    events = seen['events']

    real_fmin = module.fmin
    real_singlerot = module.singlerot
    real_apodisation = module.apodisation
    real_plot_1d = module.plot_1d
    real_capture = module.spinach_capture
    real_show = plt.show
    real_pause = plt.pause

    def fake_fmin(func, x0, **kwargs):
        seen['fmin_x0'] = np.array(x0, dtype=float, copy=True)
        seen['fmin_kwargs'] = dict(kwargs)
        seen['err_at_x0'] = func(np.asarray(x0, dtype=float))
        seen['best'] = np.asarray(x0, dtype=float) * 1.01
        events.append(('fmin_return',))
        return seen['best']

    def fake_singlerot(spin_system, pulse_sequence, parameters, assumptions):
        seen['singlerot'].append({'parameters': dict(parameters), 'assumptions': assumptions})
        events.append(('singlerot',))
        return np.arange(parameters['npoints'], dtype=complex) + 1.0

    def recording_apodisation(*args, **kwargs):
        apodised = real_apodisation(*args, **kwargs)
        seen['apodised'].append(np.array(apodised, copy=True))
        return apodised

    def fake_plot_1d(spin_system, spectrum, parameters, *args, **kwargs):
        # An N x 1 column would broadcast against the 1-D trace to N x N in the error functional
        assert np.ndim(spectrum) == 1
        seen['plots'].append((np.array(spectrum, copy=True), args))
        events.append(('plot', args))

    def fake_print(*args, **kwargs):
        seen['prints'].append(np.array(args[0], dtype=float, copy=True))
        events.append(('print',))

    def fake_capture(**outputs):
        seen['capture'] = {name: np.array(value, copy=True) for name, value in outputs.items()}
        events.append(('capture',))

    def fake_show(*args, **kwargs):
        events.append(('show',))

    def fake_pause(interval):
        events.append(('pause',))

    module.fmin = fake_fmin
    module.singlerot = fake_singlerot
    module.apodisation = recording_apodisation
    module.plot_1d = fake_plot_1d
    module.spinach_capture = fake_capture
    module.print = fake_print
    plt.show = fake_show
    plt.pause = fake_pause
    try:
        module.kbr_mas_fitting()
    finally:
        module.fmin = real_fmin
        module.singlerot = real_singlerot
        module.apodisation = real_apodisation
        module.plot_1d = real_plot_1d
        module.spinach_capture = real_capture
        del module.print
        plt.show = real_show
        plt.pause = real_pause
        plt.close('all')

    return seen


def plots_with(recorded, linespec):
    """The spectra handed to `plot_1d` with the given line-spec, in order."""
    return [spectrum for spectrum, args in recorded['plots'] if args == (linespec,)]


class TestTheExperimentalSpectrumIsFlipped:
    """The .m's `spec_expt=flipud(kbr_data(:,2))/100;`."""

    def test_spec_expt_is_the_data_column_reversed(self, recorded, data):
        """MATLAB column 2 is numpy index 1, and `flipud` on an N x 1 column
        is `np.flipud` on the 1-D slice. Both the captured array and every
        experimental trace plotted must be the reversed column."""
        expected = np.flipud(data[:, 1]) / 100
        assert np.array_equal(recorded['capture']['spec_expt'], expected)
        experimental = plots_with(recorded, 'r.')
        assert experimental
        for spectrum in experimental:
            assert np.array_equal(spectrum, expected)

    def test_the_premise_the_file_runs_down_in_frequency(self, recorded, data):
        """Why the flip is right, from the file's own Hz column and the
        parameters `singlerot` was handed. Reversed, that column matches
        `ft_axis` to within half a bin; unreversed it is off by the whole
        sweep. This holds with or without the flip in the example -- it is the
        premise, not the proof."""
        p = recorded['singlerot'][0]['parameters']
        assert (p['offset'], p['sweep'], p['zerofill']) == (6034.96, 1e5, 32768)
        ax = ft_axis(p['offset'], p['sweep'], p['zerofill'])
        half_bin = p['sweep'] / p['zerofill'] / 2
        assert np.max(np.abs(np.flipud(data[:, 2]) - ax)) < half_bin
        assert np.max(np.abs(data[:, 2] - ax)) > p['sweep'] / 2

    def test_the_peak_lands_where_upstream_says(self, recorded, data):
        """Upstream's probe, reproduced: the file puts its maximum at
        6042.6 Hz; the flipped data place it at 6041.1 Hz on `ft_axis`, the
        unflipped data at 6025.8 Hz. One bin is 3.05 Hz, so the flipped
        position is the file's own frequency and the unflipped one is five bins
        off."""
        p = recorded['singlerot'][0]['parameters']
        ax = ft_axis(p['offset'], p['sweep'], p['zerofill'])
        peak_row = int(np.argmax(data[:, 1]))
        assert round(data[peak_row, 2], 1) == UPSTREAM_FILE_PEAK_HZ
        where = int(np.argmax(recorded['capture']['spec_expt']))
        assert where == 16386
        assert round(ax[where], 1) == UPSTREAM_PATCHED_PEAK_HZ
        assert abs(ax[where] - data[peak_row, 2]) < p['sweep'] / p['zerofill']
        assert round(ax[int(np.argmax(data[:, 1]))], 1) == UPSTREAM_STOCK_PEAK_HZ

    def test_the_objective_compares_the_flipped_data(self, recorded, data):
        """The flip matters only through the error functional, so that is
        what is asserted: the value the optimiser saw is the squared 2-norm of
        the flipped data minus the simulated trace. The trace is rebuilt from
        the apodised FID with the `.m`'s own
        `spec_theo=real(fftshift(fft(fid,parameters.zerofill)));`, never read
        back from the plot, so flipping the simulation as well -- which
        restores the mirrored objective exactly -- fails here. So does flipping
        only at the display and capture sites, which would pass every other
        test in this class."""
        zerofill = recorded['singlerot'][0]['parameters']['zerofill']
        assert recorded['apodised']
        theory = np.real(np.fft.fftshift(np.fft.fft(recorded['apodised'][0], zerofill)))
        assert not np.array_equal(theory, np.flipud(theory))
        assert np.array_equal(plots_with(recorded, 'b-')[0], theory)
        flipped = np.flipud(data[:, 1]) / 100
        unflipped = data[:, 1] / 100
        assert recorded['err_at_x0'] == pytest.approx(np.linalg.norm(flipped - theory, 2) ** 2, rel=1e-12)
        assert np.linalg.norm(flipped - theory, 2) ** 2 != pytest.approx(
            np.linalg.norm(unflipped - theory, 2) ** 2, rel=1e-6
        )


class TestTheFitIsEvaluatedAtTheOptimum:
    """The .m's `best_fit=fminsearch(@errfun,guess,options); errfun(best_fit);`."""

    def test_errfun_runs_once_more_at_the_returned_vector(self, recorded):
        """The fake `fmin` evaluated only `x0`, so the second printed vector
        can only come from the final `errfun(best_fit)` call."""
        prints = recorded['prints']
        assert len(prints) == 2
        assert np.array_equal(prints[0], np.asarray(GUESS, dtype=float))
        assert np.array_equal(prints[1], recorded['best'])
        assert len(recorded['singlerot']) == 2
        assert len(plots_with(recorded, 'r.')) == 2
        assert len(plots_with(recorded, 'b-')) == 2

    def test_the_final_evaluation_follows_fmin_and_precedes_the_show(self, recorded):
        """The `.m` calls `errfun(best_fit)` straight after `fminsearch`
        returns; `plt.show()` and `spinach_capture` are the example's own
        closing lines and come after it."""
        names = [event[0] for event in recorded['events']]
        returned = names.index('fmin_return')
        last_print = len(names) - 1 - names[::-1].index('print')
        last_plot = len(names) - 1 - names[::-1].index('plot')
        assert returned < last_plot < last_print < names.index('show') < names.index('capture')
        assert names.count('fmin_return') == 1

    def test_the_last_experimental_trace_is_drawn_after_fmin_returned(self, recorded):
        """The final picture is the fit, not the last simplex trial."""
        events = recorded['events']
        returned = [e[0] for e in events].index('fmin_return')
        assert any(e == ('plot', ('r.',)) for e in events[returned:])
        assert any(e == ('plot', ('b-',)) for e in events[returned:])


class TestTheOptimiserSettings:
    """`optimset('Display','iter','MaxIter',5000,'MaxFunEvals',Inf)`."""

    def test_fmin_gets_the_m_limits(self, recorded):
        assert recorded['fmin_kwargs'] == {'maxiter': 5000, 'maxfun': np.inf}

    def test_fmin_starts_from_the_m_guess(self, recorded):
        assert np.array_equal(recorded['fmin_x0'], np.asarray(GUESS, dtype=float))
