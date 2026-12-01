"""Contract tests for examples/nmr_solids/case_studies/mathies_carbonate/cp_mas_powder_mhc_fplanck_exchange.py.

The example records a cross-polarisation contact curve at six chemical
exchange rates. Each curve is a powder average that `singlerot()` computes
over an 800-point grid in a spherical-tensor Liouville space with chemical
kinetics, and the whole run takes hours and tens of gigabytes, so nothing
here runs it. What is tested is what the example does around `singlerot()`:
`create`, `basis`, `state` and `singlerot` are replaced by stand-ins, and
`spinach_capture` by a recorder. The CASTEP file is read for real, and the
plotting runs for real into an off-screen buffer.

The hazards, and why each check fails if the example is wrong:

- **The contact curve is complex.** It is the overlap of an `L+` coil with
  the evolving state, so its imaginary part is the `Ly` component of the
  carbon-13 signal. MATLAB's `zeros()` preallocation becomes complex as soon
  as a complex row is assigned into it. numpy instead casts the row to the
  array's float type, keeps the real part and only warns. The stand-in
  curves carry an imaginary part as large as their real part, so a dropped
  one shows, and so does the warning.
- **MATLAB's array becomes complex only on a non-zero imaginary part.**
  MATLAB stores a result whose imaginary part is all zero as real, so such
  curves leave its array real. Preallocating a complex array whatever
  arrives would not, and curves that arrive complex with every imaginary
  part zero must be stored without a warning.
- **The rows stored before the array turns complex survive it.** In one case
  only the fourth curve is complex, so building a fresh complex array at that
  point would lose the first three.
- **The loop index is not an output.** After its loop MATLAB's `n` is 6 and
  Python's is 5, so a captured index would compare the two languages' loop
  conventions rather than the simulation. Only `time_axis` and
  `contact_curves` are recorded.
- **The six rates arrive in order**, each as the two-site exchange matrix
  `rate * [[-1, 1], [1, -1]]`, with the `L+` coil on carbon-13 built for
  each new spin system, and `singlerot` is asked for `cp_contact_soft` under
  the `'nmr'` assumptions.
- **The plot shows the real part of each curve**, six lines against the
  contact time in milliseconds.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import spintropy.examples.nmr_solids.case_studies.mathies_carbonate.cp_mas_powder_mhc_fplanck_exchange as module
from spintropy import cp_contact_soft

# The exchange rate constants of the .m, in Hz, in loop order
EXCH_RATES = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]

# The points of one contact curve, nsteps + 1, and the contact time step in seconds
NPOINTS = 1001
TIMESTEP = 1e-5

# The legend of the .m, one entry per exchange rate
LEGEND = ['10 Hz', '100 Hz', '1 kHz', '10 kHz', '100 kHz', '1 MHz']


def complex_curve(k):
    """The k-th stand-in curve: complex, different for every k, its imaginary part as large as its real part."""
    points = np.arange(NPOINTS)
    return (k + 1) * (points + 1j * (NPOINTS - 1 - points))


def real_curve(k):
    """The k-th stand-in curve as a real array."""
    return np.real(complex_curve(k)).copy()


def zero_imaginary_curve(k):
    """The k-th stand-in curve held complex with every imaginary part zero, as numpy can return a real result."""
    return real_curve(k).astype(complex)


def complex_warnings(record):
    """The ComplexWarnings among the warnings a run raised."""
    return [caught for caught in record['warnings'] if issubclass(caught.category, np.exceptions.ComplexWarning)]


def run_example(patcher, curves):
    """Run the example with the stand-ins, and return what each of them saw.

    `curves` are what the stand-in `singlerot()` hands back, one per exchange
    rate, in order. Every warning the run raises is recorded.
    """
    import matplotlib.pyplot as plt

    record: dict = {'create': [], 'basis': [], 'state': [], 'singlerot': [], 'captures': []}

    def fake_create(sys, inter):
        record['create'].append({'rates': np.array(inter['chem']['rates']), 'isotopes': list(sys['isotopes'])})
        return {'stand_in': 'spin_system', 'index': len(record['create']) - 1}

    def fake_basis(spin_system, bas):
        record['basis'].append({'spin_system': spin_system, 'bas': dict(bas)})
        return spin_system

    def fake_state(spin_system, operators, spins):
        coil = {'stand_in': 'coil', 'spin_system': spin_system, 'operators': operators, 'spins': spins}
        record['state'].append(coil)
        return coil

    def fake_singlerot(spin_system, pulse_sequence, parameters, assumptions):
        record['singlerot'].append(
            {
                'spin_system': spin_system,
                'pulse_sequence': pulse_sequence,
                'coil': parameters['coil'],
                'assumptions': assumptions,
            }
        )
        return np.array(curves[len(record['singlerot']) - 1], copy=True)

    def fake_capture(**outputs):
        record['captures'].append({key: np.array(value, copy=True) for key, value in outputs.items()})

    def snapshot(*args, **kwargs):
        axes = plt.gca()
        record['lines'] = [(np.asarray(line.get_xdata()), np.asarray(line.get_ydata())) for line in axes.get_lines()]
        record['legend'] = [text.get_text() for text in axes.get_legend().get_texts()]

    patcher.setattr(module, 'create', fake_create)
    patcher.setattr(module, 'basis', fake_basis)
    patcher.setattr(module, 'state', fake_state)
    patcher.setattr(module, 'singlerot', fake_singlerot)
    patcher.setattr(module, 'spinach_capture', fake_capture)
    patcher.setattr(plt, 'show', snapshot)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            module.cp_mas_powder_mhc_fplanck_exchange()
    finally:
        plt.close('all')
    record['warnings'] = list(caught)
    return record


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def complex_run(headless_backend):
    """One run in which every curve has a non-zero imaginary part."""
    with pytest.MonkeyPatch.context() as patcher:
        return run_example(patcher, [complex_curve(k) for k in range(len(EXCH_RATES))])


class TestTheCurvesKeepTheirImaginaryPart:
    """`contact_curves(n,:)=singlerot(...)` into `zeros(...)` makes MATLAB's array complex."""

    def test_the_captured_curves_are_the_six_complex_curves(self, complex_run):
        captured = complex_run['captures'][-1]['contact_curves']
        assert np.iscomplexobj(captured)
        assert np.array_equal(captured, np.vstack([complex_curve(k) for k in range(len(EXCH_RATES))]))

    def test_the_imaginary_part_is_really_there(self):
        """Guard on the premise: every stand-in curve has an imaginary part a cast to float would lose."""
        for k in range(len(EXCH_RATES)):
            assert np.max(np.abs(np.imag(complex_curve(k)))) == np.max(np.abs(np.real(complex_curve(k))))

    def test_no_imaginary_part_is_cast_away(self, complex_run):
        assert complex_warnings(complex_run) == []


class TestTheArrayTurnsComplexOnlyOnANonZeroImaginaryPart:
    """MATLAB stores a result whose imaginary part is all zero as real, so its array stays real."""

    def test_real_curves_leave_the_array_real(self, monkeypatch):
        record = run_example(monkeypatch, [real_curve(k) for k in range(len(EXCH_RATES))])
        captured = record['captures'][-1]['contact_curves']
        assert captured.dtype == np.float64
        assert np.array_equal(captured, np.vstack([real_curve(k) for k in range(len(EXCH_RATES))]))
        assert complex_warnings(record) == []

    def test_curves_with_no_imaginary_part_leave_the_array_real_without_a_warning(self, monkeypatch):
        record = run_example(monkeypatch, [zero_imaginary_curve(k) for k in range(len(EXCH_RATES))])
        captured = record['captures'][-1]['contact_curves']
        assert captured.dtype == np.float64
        assert np.array_equal(captured, np.vstack([real_curve(k) for k in range(len(EXCH_RATES))]))
        assert complex_warnings(record) == []

    def test_the_rows_stored_before_the_array_turns_complex_survive(self, monkeypatch):
        curves = [real_curve(k) if k != 3 else complex_curve(k) for k in range(len(EXCH_RATES))]
        record = run_example(monkeypatch, curves)
        captured = record['captures'][-1]['contact_curves']
        assert np.iscomplexobj(captured)
        assert np.array_equal(captured, np.vstack(curves))
        assert complex_warnings(record) == []


class TestEveryNonZeroImaginaryPartCounts:
    """MATLAB's array turns complex on any non-zero imaginary element, wherever it sits and whatever its sum."""

    def test_one_imaginary_point_in_the_middle_of_the_last_curve_is_kept(self, monkeypatch):
        curves = [real_curve(k) for k in range(len(EXCH_RATES))]
        lone_point = real_curve(5).astype(complex)
        lone_point[NPOINTS // 2] += 1j
        curves[5] = lone_point
        record = run_example(monkeypatch, curves)
        captured = record['captures'][-1]['contact_curves']
        assert np.iscomplexobj(captured)
        assert np.array_equal(captured, np.vstack(curves))
        assert np.count_nonzero(np.imag(captured)) == 1
        assert np.imag(captured)[5, NPOINTS // 2] == 1.0
        assert complex_warnings(record) == []

    def test_an_imaginary_part_that_sums_to_zero_is_kept(self, monkeypatch):
        curves = [real_curve(k) for k in range(len(EXCH_RATES))]
        antisymmetric = np.arange(NPOINTS) - (NPOINTS - 1) / 2
        assert np.sum(antisymmetric) == 0.0
        curves[2] = real_curve(2) + 1j * antisymmetric
        record = run_example(monkeypatch, curves)
        captured = record['captures'][-1]['contact_curves']
        assert np.iscomplexobj(captured)
        assert np.array_equal(captured, np.vstack(curves))
        assert complex_warnings(record) == []


class TestWhatIsCaptured:
    """The example declares its two outputs, and not its loop index."""

    def test_the_capture_is_made_once(self, complex_run):
        assert len(complex_run['captures']) == 1

    def test_only_the_time_axis_and_the_contact_curves_are_captured(self, complex_run):
        assert set(complex_run['captures'][-1]) == {'time_axis', 'contact_curves'}

    def test_the_time_axis_spans_the_contact_time(self, complex_run):
        time_axis = complex_run['captures'][-1]['time_axis']
        assert time_axis.shape == (NPOINTS,)
        assert time_axis[0] == 0.0
        assert time_axis[-1] == TIMESTEP * (NPOINTS - 1)
        assert np.allclose(np.diff(time_axis), TIMESTEP, rtol=1e-9, atol=0.0)

    def test_the_curves_are_one_row_per_exchange_rate(self, complex_run):
        assert complex_run['captures'][-1]['contact_curves'].shape == (len(EXCH_RATES), NPOINTS)


class TestWhatTheLoopDoes:
    """Each pass builds the spin system for one rate and hands it to `singlerot`."""

    def test_the_exchange_matrices_arrive_in_order(self, complex_run):
        rates = [call['rates'] for call in complex_run['create']]
        assert len(rates) == len(EXCH_RATES)
        for rate_matrix, rate in zip(rates, EXCH_RATES):
            assert np.array_equal(rate_matrix, rate * np.array([[-1, 1], [1, -1]]))

    def test_the_basis_is_the_full_spherical_tensor_liouville_space(self, complex_run):
        for call in complex_run['basis']:
            assert call['bas'] == {'formalism': 'sphten-liouv', 'approximation': 'none'}

    def test_the_coil_is_l_plus_on_carbon_13_of_each_new_spin_system(self, complex_run):
        assert len(complex_run['state']) == len(EXCH_RATES)
        for k, (coil, call) in enumerate(zip(complex_run['state'], complex_run['singlerot'])):
            assert (coil['operators'], coil['spins']) == ('L+', '13C')
            assert coil['spin_system']['index'] == k
            assert call['coil'] is coil

    def test_singlerot_runs_cp_contact_soft_under_nmr_assumptions(self, complex_run):
        assert len(complex_run['singlerot']) == len(EXCH_RATES)
        for k, call in enumerate(complex_run['singlerot']):
            assert call['pulse_sequence'] is cp_contact_soft
            assert call['assumptions'] == 'nmr'
            assert call['spin_system']['index'] == k


class TestThePlot:
    """`plot(1e3*time_axis,real(contact_curves))` draws one line per row."""

    def test_each_line_is_the_real_part_of_one_curve(self, complex_run):
        lines = complex_run['lines']
        time_axis = complex_run['captures'][-1]['time_axis']
        assert len(lines) == len(EXCH_RATES)
        for k, (x_data, y_data) in enumerate(lines):
            assert np.array_equal(x_data, 1e3 * time_axis)
            assert np.array_equal(y_data, np.real(complex_curve(k)))

    def test_the_legend_names_the_rates(self, complex_run):
        assert complex_run['legend'] == LEGEND
