"""
Tests Spinach-facing JCAMP export of native magnetic resonance results.
Syntax:

    test_jcamp_spinach()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test checks dimensions, quadratures, coordinates, technique metadata,
scanner results, and refusal of ambiguous shapes.

Translated from test_jcamp_spinach.m

MATLAB implementation author(s):

    talos@spindynamics.org

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from spintropy import ft_axis, jcamp_epr, jcamp_nmr, jcamp_signal, marange, spin
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_jcamp_spinach():
    """native array layouts, quadratures, and physical coordinates survive export."""

    # Check consistency
    _grumble()

    # Prepare the conventional Spinach parameter and metadata structures
    # DIV: 711d33d7e330aaad8b6559
    spin_system: dict[str, Any] = {'inter': {'magnet': 14.1}}
    parameters: dict[str, Any] = {'spins': ['1H'], 'sweep': 800.0, 'offset': 100.0, 'npoints': 5, 'zerofill': 5}
    info: dict[str, Any] = {
        'title': 'Pulse acquire',
        'origin': 'Spinach',
        'owner': 'Test',
        'filename': '',
        'sequence': 'Pulse acquire',
        'metadata': [],
        'delay': np.array([[0.0, 0.0]]),
        'acquisition': 'SIMULTANEOUS',
    }
    fid = np.array([[1 + 2j], [-3 + 4j], [5 - 6j], [-7 - 8j], [9 + 10j]])
    text = jcamp_nmr(spin_system, parameters, fid, ['time'], info)
    pairs = read_pairs(text)
    dwell = local_column(marange(0, 1, 4)) / 800
    test_true(
        '1D complex FID',
        np.array_equal(pairs, np.vstack([np.hstack([dwell, np.real(fid)]), np.hstack([dwell, np.imag(fid)])])),
        'dwell, real channel, and imaginary channel retain their original values',
    )
    observe = abs(spin('1H')[1] * 14.1 / (2 * np.pi)) * 1e-6
    test_true(
        'observation frequency',
        ('##.OBSERVE FREQUENCY=' + '%.17g' % observe) in text,
        'frequency is derived from the isotope and field in MHz',
    )

    # Use odd and even FFT grids without adding a duplicated edge frequency
    for n in [5, 6]:
        spectrum = local_column(marange(1, 1, n))
        text = jcamp_nmr(spin_system, parameters, spectrum, ['frequency'], info)
        expected = 100 + local_column(marange(-np.floor(n / 2), 1, np.ceil(n / 2) - 1)) * 800 / n
        test_true(
            'FFT grid ' + str(n),
            np.array_equal(read_pairs(text), np.hstack([expected, spectrum])),
            'frequency coordinates match the shifted FFT bins and Spinach plotting convention',
        )

    # Preserve the [F2,F1] shape and both States components of a 2D FID
    parameters['spins'] = ['13C', '1H']
    parameters['sweep'] = np.array([[200.0, 800.0]])
    parameters['offset'] = np.array([[20.0, 100.0]])
    values = local_reshape(marange(1, 1, 12), (4, 3)) + 1j * local_reshape(marange(13, 1, 24), (4, 3))
    fid_states: dict[str, np.ndarray] = {'pos': values, 'neg': -values}
    text = jcamp_nmr(spin_system, parameters, fid_states, ['time', 'time'], info)
    pairs = read_pairs(text)
    expected_rows: list[np.ndarray] = []
    for channel in [1, -1]:
        for n in range(3):
            expected_rows.append(
                np.vstack(
                    [
                        np.hstack([local_column(marange(0, 1, 3)) / 800, channel * np.real(values[:, [n]])]),
                        np.hstack([local_column(marange(0, 1, 3)) / 800, channel * np.imag(values[:, [n]])]),
                    ]
                )
            )
    expected_pairs = np.vstack(expected_rows)
    test_true(
        '2D States amplitudes',
        np.array_equal(pairs, expected_pairs),
        'pos and neg are separate LINK blocks without conjugation or recombination',
    )
    test_true(
        '2D dimension mapping',
        '##VAR_NAME=F2 1H time, F1 13C time, Real signal, Imaginary signal' in text
        and '##PAGE=X2=0.005' in text
        and '##$SPINACH COMPONENT=neg' in text,
        'rows map to F2 and columns to F1, with component identity retained',
    )
    fid_states = {'cos': values, 'sin': 2 * values}
    text = jcamp_nmr(spin_system, parameters, fid_states, ['time', 'time'], info)
    test_true(
        'States cosine/sine',
        '##TITLE=Pulse acquire/cos' in text and '##TITLE=Pulse acquire/sin' in text,
        'NOESY cosine and sine channels remain separately named',
    )

    # Accept the scalar homonuclear specifications used by COSY examples
    parameters['spins'] = ['1H']
    parameters['sweep'] = 800.0
    parameters['offset'] = 100.0
    text = jcamp_nmr(spin_system, parameters, np.real(values), ['frequency', 'frequency'], info)
    pairs = read_pairs(text)
    test_true(
        'homonuclear 2D grid',
        np.array_equal(pairs[:, [0]], np.tile(local_column(ft_axis(100, 800, 4)), (3, 1))),
        'scalar nuclear, offset, and sweep specifications apply to both physical dimensions',
    )

    # Preserve mixed domains without mislabelling a tabulated frequency as time
    text = jcamp_nmr(spin_system, parameters, values, ['time', 'frequency'], info)
    test_true(
        'mixed-domain NMR',
        '##DATA TYPE=NMR SPECTRUM' in text
        and '##UNITS=HZ, SECONDS' in text
        and '##.ACQUISITION MODE=SIMULTANEOUS' in text
        and '##.DELAY=(0, 0)' in text,
        'tabulated-axis type and fixed time coordinates describe a partly transformed array',
    )

    # Preserve the [F1,F2,F3] shape used by protein triple-resonance examples
    parameters['spins'] = ['15N', '13C', '1H']
    parameters['sweep'] = np.array([[100.0, 200.0, 800.0]])
    parameters['offset'] = np.array([[10.0, 20.0, 100.0]])
    values = local_reshape(marange(1, 1, 24), (2, 3, 4)) + 1j * local_reshape(marange(25, 1, 48), (2, 3, 4))
    fid_states = {'pos_pos': values, 'pos_neg': 2 * values, 'neg_pos': 3 * values, 'neg_neg': 4 * values}
    text = jcamp_nmr(spin_system, parameters, fid_states, ['time', 'time', 'time'], info)
    pairs = read_pairs(text)
    expected_rows = []
    for channel in range(1, 5):
        for n in range(12):
            # DIV: e0687a7a33f253d7e4eb1f
            samples = values.ravel(order='F')[n * 2 + np.arange(2)].reshape(-1, 1)
            expected_rows.append(
                np.vstack(
                    [
                        np.hstack([local_column(marange(0, 1, 1)) / 100, channel * np.real(samples)]),
                        np.hstack([local_column(marange(0, 1, 1)) / 100, channel * np.imag(samples)]),
                    ]
                )
            )
    expected_pairs = np.vstack(expected_rows)
    test_true(
        '3D four-component amplitudes',
        np.array_equal(pairs, expected_pairs),
        'all four HNCO/HNCA branches and every tensor sample retain their original values',
    )
    test_true(
        '3D coordinates',
        ('##PAGE=X2=' + '%.17g' % 0.005 + ', X3=' + '%.17g' % 0.00125) in text
        and '##$AXIS NUCLEI=15N, 13C, 1H' in text,
        'F2 and F3 coordinates follow MATLAB tensor indices and physical isotope order',
    )
    values = local_reshape(marange(1, 1, 60), (3, 4, 5))
    text = jcamp_nmr(spin_system, parameters, values, ['frequency', 'frequency', 'frequency'], info)
    test_true(
        '3D spectrum',
        '##DATA TYPE=NMR SPECTRUM' in text
        and np.array_equal(
            read_pairs(text),
            np.hstack([np.tile(local_column(ft_axis(10, 100, 3)), (20, 1)), values.ravel(order='F').reshape(-1, 1)]),
        ),
        'a processed triple-resonance spectrum follows the plot_3d layout',
    )

    # Export native field-swept and ENDOR row outputs without axis fitting
    emr: dict[str, Any] = {
        'title': 'EMR result',
        'origin': 'Spinach',
        'owner': 'Test',
        'filename': '',
        'detection': 'CW',
        'method': 'SPECTRUM',
        'description': 'Test physical parameters',
        'metadata': [],
    }
    parameters = {'b_axis': np.array([[0.3, 0.31, 0.333, 0.34]]), 'mw_freq': 9e9}
    scan = np.array([[1 + 2j, -3 + 4j, 5 - 6j, -7 - 8j]])
    text = jcamp_epr(spin_system, parameters, scan, 'field', emr)
    test_true(
        'field-swept EPR',
        np.array_equal(
            read_pairs(text),
            np.vstack(
                [
                    np.hstack([parameters['b_axis'].T, np.real(scan).T]),
                    np.hstack([parameters['b_axis'].T, np.imag(scan).T]),
                ]
            ),
        )
        and '##.MICROWAVE FREQUENCY=9000000000' in text,
        'returned irregular tesla coordinates and complex amplitudes are retained',
    )
    parameters['n_frq'] = np.array([[-20e6, -2e6, 3e6, 40e6]])
    emr['detection'] = 'PULSE'
    emr['method'] = 'ENDOR'
    text = jcamp_epr(spin_system, parameters, np.real(scan), 'endor', emr)
    test_true(
        'ENDOR scan',
        np.array_equal(read_pairs(text), np.hstack([parameters['n_frq'].T, np.real(scan).T])),
        'RF offsets remain signed Hz coordinates rather than folded frequencies',
    )

    # Export pulse-acquire and HYSCORE arrays with native sequence parameters
    parameters = {'sweep': 20e6, 'offset': 0.0, 'nsteps': np.array([[3.0, 4.0]]), 'zerofill': np.array([[5.0, 6.0]])}
    values = local_reshape(marange(1, 1, 12), (4, 3))
    emr['method'] = 'HYSCORE'
    text = jcamp_epr(spin_system, parameters, values, 'time', emr)
    test_true(
        'HYSCORE time grid',
        np.array_equal(
            read_pairs(text),
            np.hstack([np.tile(local_column(marange(0, 1, 3)) / 20e6, (3, 1)), values.ravel(order='F').reshape(-1, 1)]),
        ),
        'nsteps sets dimensionality and sweep sets both dwell times',
    )
    values = local_reshape(marange(1, 1, 30), (6, 5))
    text = jcamp_epr(spin_system, parameters, values, 'frequency', emr)
    test_true(
        'HYSCORE frequency grid',
        np.array_equal(
            read_pairs(text),
            np.hstack([np.tile(local_column(ft_axis(0, 20e6, 6)), (5, 1)), values.ravel(order='F').reshape(-1, 1)]),
        ),
        'processed array lengths include zero filling without applying another transform',
    )
    parameters = {'sweep': 8e6, 'offset': 1e6, 'npoints': 5, 'zerofill': 5}
    emr['method'] = 'FID'
    text = jcamp_epr(spin_system, parameters, local_column(marange(1, 1, 5)), 'time', emr)
    test_true(
        'EPR pulse acquire',
        np.array_equal(
            read_pairs(text), np.hstack([local_column(marange(0, 1, 4)) / 8e6, local_column(marange(1, 1, 5))])
        ),
        'one-dimensional electron acquisition uses seconds',
    )

    # Explicit pulse-delay axes cover DEER/ESEEM and non-uniform trajectories
    axes = [local_column([0, 1e-8, 4e-8, 9e-8])]
    emr['method'] = 'ELDOR'
    text = jcamp_signal(spin_system, axes, scan.T, ['SECOND'], ['DEER delay'], emr)
    test_true(
        'explicit delay axis',
        np.array_equal(
            read_pairs(text),
            np.vstack([np.hstack([axes[0], np.real(scan).T]), np.hstack([axes[0], np.imag(scan).T])]),
        ),
        'non-uniform pulse delays and phase-sensitive signals remain unchanged',
    )

    # Reject shape changes and inconsistent component dimensions before writing
    parameters = {'spins': ['1H'], 'sweep': 800.0, 'offset': 0.0}
    test_throws(
        'row NMR input',
        lambda: jcamp_nmr(spin_system, parameters, marange(1, 1, 5).reshape(1, -1), ['time'], info),
        'one-dimensional NMR signals must be columns',
    )
    fid_states = {'pos': np.zeros((4, 3)), 'neg': np.zeros((3, 4))}
    test_throws(
        'inconsistent components',
        lambda: jcamp_nmr(spin_system, parameters, fid_states, ['time', 'time'], info),
        'quadrature component dimensions must agree',
    )
    numeric_info = copy.deepcopy(info)
    numeric_info['sequence'] = 42.0
    test_throws(
        'numeric pulse description',
        lambda: jcamp_nmr(spin_system, parameters, local_column(marange(1, 1, 5)), ['time'], numeric_info),
        'pulse sequences must be described with text rather than a numeric label',
    )
    parameters['spins'] = ['E']
    test_throws(
        'electron in NMR wrapper',
        lambda: jcamp_nmr(spin_system, parameters, local_column(marange(1, 1, 5)), ['time'], info),
        'electron observations belong in the EPR wrapper',
    )
    test_throws(
        'explicit coordinate mismatch',
        lambda: jcamp_signal(spin_system, axes, local_column(marange(1, 1, 5)), ['SECOND'], ['Time'], emr),
        'an explicit axis must match the signal length',
    )
    parameters = {'b_axis': np.array([[0.3, 0.4]]), 'mw_freq': 9e9}
    test_throws(
        'column field-sweep input',
        lambda: jcamp_epr(spin_system, parameters, local_column([1, 2]), 'field', emr),
        'the native row scan contract is explicit rather than shape-adapted',
    )


def read_pairs(text: str) -> np.ndarray:
    """Read uncompressed numerical pairs independently of the wrapper construction.

    Parameters
    ----------
    text : str
        A JCAMP file, records separated by CR LF.

    Returns
    -------
    pairs : np.ndarray
        One row per numerical record inside a data table, two columns.
    """

    # Retain only table rows, excluding headers and comments
    # DIV: 7d18b9861819df134f6b59
    rows = text.split('\r\n')
    pairs = np.zeros((len(rows), 2))
    count = 0
    active = False
    for n in range(len(rows)):
        if rows[n].startswith('##'):
            active = (
                rows[n].startswith('##XYDATA=')
                or rows[n].startswith('##XYPOINTS=')
                or rows[n].startswith('##DATA TABLE=')
            )
        elif active and rows[n] != '' and not rows[n].startswith('$$'):
            values = local_sscanf_floats(rows[n].replace(',', ' '))
            if len(values) != 2:
                raise AssertionError('uncompressed pair row must have two values.')
            pairs[count, :] = values
            count = count + 1
    return pairs[0:count, :]


def test_throws(label: str, operation: Callable[[], Any], why: str) -> None:
    """Record a repeated refusal check without interrupting the remaining tests.

    Parameters
    ----------
    label : str
        Check label.

    operation : callable
        The production call, taking no arguments, that must refuse.

    why : str
        Explanation of the right answer.
    """

    # Call the production path and require a refusal
    failed = False
    try:
        operation()
    except Exception:
        failed = True
    test_true(label, failed, why)


# pytest collects a module-level name matching test_*, and this one is a helper
# DIV: f37f82d946cebd661a620d
test_throws.__test__ = False


def local_column(values: Any) -> np.ndarray:
    """A MATLAB column of doubles: shape (N, 1), float64."""

    # MATLAB numeric literals are doubles, written down a column
    return np.array(values, dtype=float).reshape(-1, 1)


def local_reshape(values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """MATLAB's reshape of a vector of doubles, filled down the columns."""

    # MATLAB arrays are stored column-major
    return np.asarray(values, dtype=float).reshape(shape, order='F')


def local_sscanf_floats(text: str) -> list[float]:
    """MATLAB's sscanf(text,'%f'): the leading run of numbers, read until one does not parse."""

    # Numbers separated by white space, read until the first that is not one
    values: list[float] = []
    for token in text.split():
        try:
            values.append(float(token))
        except ValueError:
            break
    return values


def _grumble() -> None:
    """Consistency enforcement: the test takes no arguments, so nothing is checked."""
