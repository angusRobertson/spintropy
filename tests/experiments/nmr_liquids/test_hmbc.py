"""Tests for experiments/nmr_liquids/hmbc.py: the value and type clauses of its input check, and the forms of sweep and
npoints it takes.

Every refusal below is raised before the spin system is used, so those calls pass a stand-in spin system that carries
only the formalism and the isotope list, and small matrices. The forms run on a real two-spin system.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import basis, create, hmbc, liquid
from spintropy.experiments.nmr_liquids import hmbc as hmbc_module


def call_with(**changes) -> object:
    """Runs the sequence on a stand-in spin system with the parameters changed as given."""

    spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'comp': {'isotopes': ['1H', '13C']}}
    parameters = {
        'sweep': [10000, 3000],
        'spins': ['13C', '1H'],
        'npoints': [4, 4],
        'J': 140,
        'delta_b': 0.06,
    }
    parameters.update(changes)
    matrix = np.eye(2)
    return hmbc(spin_system, parameters, matrix, matrix, matrix)


@pytest.mark.parametrize(
    'sweep',
    [[-10000, 3000], [10000, -3000], [0, 3000], [np.inf, 3000], [np.nan, 3000], [10000 + 1j, 3000], ['a', 'b']],
)
def test_a_sweep_that_is_not_two_positive_real_numbers_is_refused(sweep):
    """A negative, zero, infinite, undefined, complex or textual sweep is refused."""

    with pytest.raises(ValueError, match='must contain two positive real numbers'):
        call_with(sweep=sweep)


@pytest.mark.parametrize(
    ('spins', 'message'),
    [
        ([3, 4], 'two-element cell array of character strings'),
        (('13C', '1H'), 'two-element cell array of character strings'),
        (['13C', '13C'], 'two different isotopes'),
        (['13C', '15N'], 'not present in the system'),
        (['19F', '15N'], 'not present in the system'),
        (['13C'], 'exactly two elements'),
    ],
)
def test_spins_the_reference_refuses_are_refused(spins, message):
    """Non-text, repeated and absent isotopes are refused with the reference's message."""

    with pytest.raises(ValueError, match=message):
        call_with(spins=spins)


@pytest.mark.parametrize('npoints', [[0, 4], [4, 0], [2.5, 4], [4, 2.5], [4 + 1j, 4], [-3, 4], ['a', 'b']])
def test_npoints_that_are_not_two_positive_integers_are_refused(npoints):
    """A zero, negative, fractional, complex or textual point count is refused."""

    with pytest.raises(ValueError, match='must contain two positive integers'):
        call_with(npoints=npoints)


@pytest.mark.parametrize('coupling', [0, 0.0, np.inf, np.nan, 140 + 1j, 'a'])
def test_a_coupling_that_is_not_a_non_zero_finite_real_is_refused(coupling):
    """A zero, infinite, undefined, complex or textual coupling is refused."""

    with pytest.raises(ValueError, match='must be a non-zero real scalar'):
        call_with(J=coupling)


@pytest.mark.parametrize('delay', [-0.06, 0.0, np.inf, np.nan, 0.06 + 1j, 'a'])
def test_a_second_delay_that_is_not_a_positive_finite_real_is_refused(delay):
    """A negative, zero, infinite, undefined, complex or textual second delay is refused before it is evolved for."""

    with pytest.raises(ValueError, match='delta_b.* must be a positive real scalar'):
        call_with(delta_b=delay)


def test_the_element_count_messages_are_kept():
    """A scalar sweep and a vector coupling still get the element-count messages, not a type error."""

    with pytest.raises(ValueError, match='sweep.* exactly two elements'):
        call_with(sweep=5)
    with pytest.raises(ValueError, match='J.* exactly one element'):
        call_with(J=[1, 2])


def test_the_accepted_forms_pass_the_clauses():
    """Arrays, whole floats, numpy scalars and a zero imaginary part are not refused by the clauses."""

    spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'comp': {'isotopes': ['1H', '13C']}}
    matrix = np.eye(2)
    for sweep, npoints, coupling, delay in [
        ([10000, 3000], [4, 4], 140, 0.06),
        (np.array([10000.0, 3000.0]), np.array([4.0, 8.0]), np.float64(-140.0), np.float64(0.06)),
        (np.array([10000 + 0j, 3000 + 0j]), np.array([4, 4]), np.array([140.0]), np.array([0.06])),
    ]:
        parameters = {
            'sweep': sweep,
            'spins': ['13C', '1H'],
            'npoints': npoints,
            'J': coupling,
            'delta_b': delay,
        }
        hmbc_module._grumble(spin_system, parameters, matrix, matrix, matrix)


@pytest.mark.parametrize(
    ('changes', 'message'),
    [
        ({'J': 0}, 'parameters["J"] must be a non-zero real scalar.'),
        ({'J': np.inf}, 'parameters["J"] must be a non-zero real scalar.'),
        ({'delta_b': 0}, 'parameters["delta_b"] must be a positive real scalar.'),
        ({'delta_b': -0.06}, 'parameters["delta_b"] must be a positive real scalar.'),
        ({'spins': ['1H', '1H']}, 'parameters["spins"] must specify two different isotopes.'),
        ({'spins': ['1H', '15N']}, 'parameters["spins"] contains isotopes that are not present in the system.'),
        ({'spins': ['1H', 3]}, 'parameters["spins"] must be a two-element cell array of character strings.'),
        ({'npoints': [2.5, 4]}, 'parameters["npoints"] must contain two positive integers.'),
    ],
)
def test_the_refusals_measured_in_the_reference_read_as_it_reads(changes, message):
    """Each input and its message as MATLAB R2025b gives them, with the field spelled as hmbc.py spells it."""

    with pytest.raises(ValueError) as refusal:
        call_with(**changes)
    assert str(refusal.value) == message


# What hmbc.m returned through liquid() in MATLAB R2025b for the row, the column and the [3+0i 4] of
# operands() below; each inner list is one column of the 4 x 3 answer
MATLAB_FID = np.array(
    [
        [
            0,
            -0.094651412183743747 + 0.076888771766963668j,
            -0.23645777291489709 - 0.027207043756866695j,
            -0.20992437739352787 - 0.27078397461191145j,
        ],
        [
            0,
            -0.088446582377385716 + 0.083952219255773827j,
            -0.23785105333316159 - 0.0089094348960345078j,
            -0.23016172578693217 - 0.25380658997249417j,
        ],
        [
            0,
            -0.081716024132570744 + 0.090516652899752664j,
            -0.23783054183891747 + 0.009441131842530516j,
            -0.24903098780053481 - 0.23532057335850293j,
        ],
    ]
).T


def _capture_operands(spin_system, parameters, H, R, K):
    """A pulse sequence stand-in: hands the context's own operands back to the test."""

    return spin_system, parameters, H, R, K


@pytest.fixture(scope='module')
def operands() -> tuple:
    """13C and 1H with parameters['J'] unequal to the coupling, so that the two-spin signal is not zero by symmetry."""

    sys_data = {'isotopes': ['13C', '1H'], 'magnet': 5.9, 'output': 'hush'}
    inter = {'zeeman': {'scalar': [1.00, 3.00]}, 'coupling': {'scalar': [[None, 140.0], [None, None]]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    spin_system = basis(create(sys_data, inter), bas)
    parameters = {
        'offset': [100, 500],
        'sweep': [3000, 2000],
        'npoints': [3, 4],
        'spins': ['13C', '1H'],
        'J': 100,
        'delta_b': 0.06,
    }
    return liquid(spin_system, _capture_operands, parameters, 'nmr')


@pytest.mark.parametrize(
    ('sweep', 'npoints'),
    [
        pytest.param(np.array([[3000, 2000]]), [3, 4], id='sweep-row'),
        pytest.param(np.array([[3000], [2000]]), [3, 4], id='sweep-column'),
        pytest.param([3000, 2000], np.array([[3, 4]]), id='npoints-row'),
        pytest.param([3000, 2000], np.array([[3], [4]]), id='npoints-column'),
        pytest.param(np.array([[3000.0, 2000.0]]), np.array([[3.0, 4.0]]), id='both-float-rows'),
        pytest.param([3000 + 0j, 2000], [3 + 0j, 4], id='zero-imaginary-lists'),
        pytest.param(np.array([3000.0, 2000.0]), np.array([3.0, 4.0]), id='flat-float-arrays'),
    ],
)
def test_any_form_of_two_elements_gives_what_the_reference_gives(operands, sweep, npoints):
    """numel takes a row or a column of two elements, sweep(1) reads either by linear index, and 3+0i is real there."""

    spin_system, parameters, H, R, K = operands
    fid = hmbc(spin_system, dict(parameters, sweep=sweep, npoints=npoints), H, R, K)
    assert fid.shape == (4, 3)
    np.testing.assert_allclose(fid, MATLAB_FID, rtol=0, atol=1e-13)


def test_the_flat_lists_that_always_worked_give_the_references_answer(operands):
    """The form every caller uses gives what the reference gives, before and after rows were read."""

    spin_system, parameters, H, R, K = operands
    np.testing.assert_allclose(hmbc(spin_system, parameters, H, R, K), MATLAB_FID, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ('sweep', 'npoints'),
    [
        pytest.param(np.array([[3000, 2000]]), np.array([[3, 4]]), id='rows'),
        pytest.param(np.array([[3000], [2000]]), np.array([[3], [4]]), id='columns'),
    ],
)
def test_the_whole_context_takes_a_row_or_a_column(sweep, npoints):
    """The context hands the sequence what the caller gave it, so a form that reaches liquid() reaches hmbc()."""

    spin_system = create(
        {'isotopes': ['13C', '1H'], 'magnet': 5.9, 'output': 'hush'},
        {'zeeman': {'scalar': [1.00, 3.00]}, 'coupling': {'scalar': [[None, 140.0], [None, None]]}},
    )
    spin_system = basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})
    parameters = {
        'offset': [100, 500],
        'sweep': sweep,
        'npoints': npoints,
        'spins': ['13C', '1H'],
        'J': 100,
        'delta_b': 0.06,
    }
    np.testing.assert_allclose(liquid(spin_system, hmbc, parameters, 'nmr'), MATLAB_FID, rtol=0, atol=1e-13)


def test_a_row_gives_the_same_bits_as_the_flat_lists(operands):
    """A row is the same input as the flat lists, so nothing in the run can tell them apart."""

    spin_system, parameters, H, R, K = operands
    flat = hmbc(spin_system, parameters, H, R, K)
    row = hmbc(spin_system, dict(parameters, npoints=np.array([[3, 4]]), sweep=np.array([[3000, 2000]])), H, R, K)
    np.testing.assert_array_equal(flat, row)


def test_a_negative_coupling_passes_the_clauses_as_it_does_in_the_reference():
    """J of -140 gets through the check, as it does in R2025b, because the clause refuses only zero."""

    spin_system = {'bas': {'formalism': 'sphten-liouv'}, 'comp': {'isotopes': ['1H', '13C']}}
    parameters = {'sweep': [10000, 3000], 'spins': ['13C', '1H'], 'npoints': [4, 4], 'J': -140, 'delta_b': 0.06}
    matrix = np.eye(2)
    hmbc_module._grumble(spin_system, parameters, matrix, matrix, matrix)
