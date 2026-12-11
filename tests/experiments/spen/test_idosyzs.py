"""Tests for experiments/spen/idosyzs.py: the returned intensity has MATLAB's shape.

idosyzs.m computes its intensity as inten=abs(parameters.coil'*rho). For one
initial state both operands are columns in MATLAB, so the product is 1x1 and
idosyzs returns a real scalar; idosyzs_test_1.m then stores twenty of them in a
vector. Here imaging() builds the coil out of phantoms as a 1-D array, and the
final step() returns rho as a dense (N,1) column, so idosyzs must reduce the
product to a scalar for idosyzs_test_1.py's inten[:]=parfor(...) to store
twenty of them.

For an N-by-k stack of initial states MATLAB's product is 1-by-k, one intensity
per column: nothing in idosyzs.m or imaging.m restricts rho0 to one column. So
the stack is pinned here too, against the identity that entry j of the stacked
result is the intensity of column j run alone.

The spin system here is idosyzs_test_1's, one 1H in sphten-liouv, on a 40-point
grid instead of 4000 so that one call takes well under a second.

Coverage: SCOPE31-PARTIAL -- the shape and type of the returned intensity for
one state and for a stack, and its independence from how the coil vector is
stored. The value itself has no MATLAB oracle here: imaging() needs create(),
which this suite does not run in MATLAB. _grumble is not covered.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from _device_standin import device_step, install_device_backend
from spintropy import Opium, Polyadic, basis, create, idosyzs, imaging, state
from spintropy.experiments.spen.idosyzs import _grumble


@pytest.fixture(scope='module')
def spin_system():
    """One 1H at 11.7426 T in sphten-liouv, as in idosyzs_test_1."""
    sys = {'magnet': 11.7426, 'isotopes': ['1H'], 'disable': ['pt'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [4.6]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return basis(create(sys, inter), bas)


def _parameters(spin_system, g_amp):
    """idosyzs_test_1's sequence parameters on a 40-point sample."""
    npts = 40
    return {
        'dims': 0.015,
        'npts': npts,
        'deriv': ['period', 7],
        'diff': 18e-10,
        'rlx_ph': [],
        'rlx_op': [],
        'rho0_ph': [np.concatenate([np.zeros((10, 1)), np.ones((20, 1)), np.zeros((10, 1))])],
        'rho0_st': [state(spin_system, 'Lz', '1H')],
        'coil_ph': [np.ones((npts, 1))],
        'coil_st': [state(spin_system, 'L+', '1H')],
        'spins': ['1H'],
        'offset': 2500,
        'rf_phi': np.pi,
        'filename': 'gaussian_1000.pk',
        'pulse_npoints': 100,
        'rf_dur': 0.045,
        'delta_sml': 0.002,
        'delta_big': 0.1,
        'sel_g_amp': 0.0053,
        'g_amp': g_amp,
    }


def _phantom_vector(phantom, st):
    """The 1-D vector imaging() builds out of one phantom and one spin state."""
    st = np.asarray(st.toarray()).ravel() if sps.issparse(st) else np.asarray(st).ravel()
    return np.kron(phantom.ravel(order='F'), st)


def _phantom_coil(spin_system, parameters):
    """The coil imaging() builds out of the phantoms, as a 1-D vector."""
    return _phantom_vector(parameters['coil_ph'][0], parameters['coil_st'][0])


def _with_coil(spin_system, parameters, layout):
    """Supply the phantom coil as a 1-D vector, a dense column or a sparse column."""
    if layout == 'vector':
        return parameters
    coil = _phantom_coil(spin_system, parameters).reshape(-1, 1)
    parameters['coil'] = sps.csc_matrix(coil) if layout == 'sparse column' else coil
    return parameters


def test_intensity_is_a_real_scalar(spin_system):
    """MATLAB's coil'*rho is 1x1, so abs() of it is a real scalar, not a length-1 array."""
    inten = imaging(spin_system, idosyzs, _parameters(spin_system, 0.01))

    assert np.ndim(inten) == 0
    assert np.isrealobj(inten)
    assert np.isfinite(inten)
    assert inten > 0.0


def test_intensities_fill_a_vector_as_in_idosyzs_test_1(spin_system):
    """idosyzs_test_1 stores one intensity per gradient amplitude in a preallocated vector."""
    grad_amps = np.array([0.01, 0.40])
    inten = np.zeros(len(grad_amps))
    inten[:] = [imaging(spin_system, idosyzs, _parameters(spin_system, g)) for g in grad_amps]

    assert np.all(np.isfinite(inten))
    assert np.all(inten > 0.0)


@pytest.mark.parametrize('layout', ['column', 'sparse column'])
def test_intensity_does_not_depend_on_how_the_coil_is_stored(spin_system, layout):
    """A user-supplied column coil gives the same scalar as the phantom-built 1-D coil."""
    parameters = _parameters(spin_system, 0.01)
    reference = imaging(spin_system, idosyzs, parameters)

    inten = imaging(spin_system, idosyzs, _with_coil(spin_system, parameters, layout))

    assert np.ndim(inten) == 0
    assert inten == pytest.approx(reference, rel=1e-12, abs=0.0)


@pytest.mark.parametrize('layout', ['vector', 'column', 'sparse column'])
def test_a_stack_of_initial_states_gives_one_intensity_per_column(spin_system, layout):
    """MATLAB's coil'*rho of an N-by-k stack is 1-by-k, and entry j is the intensity of column j alone.

    Every kernel call in the sequence (step, coherence, evolution, shaped_pulse_xy)
    takes a horizontal stack of states and acts on each column, and neither
    idosyzs.m's grumble nor imaging.m restricts rho0 to one column.
    """
    ph = _parameters(spin_system, 0.01)
    columns = [
        _phantom_vector(ph['rho0_ph'][0], ph['rho0_st'][0]),
        0.5 * _phantom_vector(np.concatenate([np.zeros((20, 1)), np.ones((20, 1))]), ph['rho0_st'][0]),
    ]
    expected: list[float] = []
    for column in columns:
        parameters = _with_coil(spin_system, _parameters(spin_system, 0.01), layout)
        parameters['rho0'] = column
        expected.append(float(imaging(spin_system, idosyzs, parameters)))
    assert abs(expected[0] - expected[1]) > 1e-2 * max(expected)

    parameters = _with_coil(spin_system, _parameters(spin_system, 0.01), layout)
    parameters['rho0'] = np.column_stack(columns)
    inten = imaging(spin_system, idosyzs, parameters)

    assert np.shape(inten) == (2,)
    assert np.isrealobj(inten)
    assert inten == pytest.approx(np.array(expected), rel=1e-12, abs=0.0)


@pytest.fixture(scope='module')
def polyadic_spin_system():
    """The same proton with polyadic enabled, so that imaging() leaves H, R and K polyadic."""
    sys = {'magnet': 11.7426, 'isotopes': ['1H'], 'disable': ['pt'], 'enable': ['polyadic'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [4.6]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return basis(create(sys, inter), bas)


def test_imaging_hands_polyadic_operators_when_polyadic_is_enabled(polyadic_spin_system):
    """The premise of the next test: a polyadic run hands the sequence polyadic H, R and K."""
    received = {}

    # A sequence that records its operands instead of running
    def recording_sequence(spin_system, parameters, H, R, K, G, F):
        received['operands'] = (H, R, K)

    imaging(polyadic_spin_system, recording_sequence, _parameters(polyadic_spin_system, 0.01))
    assert all(isinstance(operand, Polyadic) for operand in received['operands'])


def test_a_polyadic_run_gives_the_intensity_of_the_default_run(spin_system, polyadic_spin_system):
    """MATLAB's isnumeric() and ismatrix() are true for a polyadic, so idosyzs.m's grumble passes it."""
    default_inten = imaging(spin_system, idosyzs, _parameters(spin_system, 0.01))
    polyadic_inten = imaging(polyadic_spin_system, idosyzs, _parameters(polyadic_spin_system, 0.01))
    assert np.isfinite(default_inten) and default_inten > 0
    assert polyadic_inten == pytest.approx(default_inten, rel=1e-9, abs=0.0)

    # MATLAB R2025b, idosyzs.m with sys.enable={'polyadic'} on this problem
    assert polyadic_inten == pytest.approx(0.12788771647849564, rel=1e-9, abs=0.0)


@pytest.mark.parametrize('slot', range(4))
def test_a_polyadic_operand_is_accepted_in_each_of_h_r_k_and_f(slot):
    matrix = sps.eye(2, format='csc')
    operands = [matrix, matrix, matrix, matrix]
    operands[slot] = Polyadic([[Opium(1, 1), sps.csc_matrix(np.eye(2))]])

    # With no parameters the grumbler goes past the operand clauses to the first missing field
    with pytest.raises(ValueError, match='the initial state should be specified'):
        _grumble(
            {'bas': {'formalism': 'sphten-liouv'}},
            {},
            operands[0],
            operands[1],
            operands[2],
            operands[3],
            [matrix, matrix, matrix],
        )


def test_a_scalar_h_passes_the_matrix_clause():
    """isnumeric(1) and ismatrix(1) are true, so the grumbler goes on to the first missing field."""
    matrix = sps.eye(2, format='csc')
    with pytest.raises(ValueError, match='the initial state should be specified'):
        _grumble({'bas': {'formalism': 'sphten-liouv'}}, {}, 1.0, 1.0, 1.0, 1.0, [matrix, matrix, matrix])


@pytest.mark.parametrize(
    'operand',
    [
        pytest.param('abc', id='character'),
        pytest.param(np.ones((2, 2), dtype=bool), id='dense-logical'),
        pytest.param(sps.csc_matrix(np.ones((2, 2), dtype=bool)), id='sparse-logical'),
        pytest.param(np.ones((2, 2, 1)), id='three-dimensional'),
        pytest.param([[1.0, 0.0], [0.0, 1.0]], id='list'),
    ],
)
@pytest.mark.parametrize('slot', range(4))
def test_an_operand_that_is_not_a_numeric_matrix_is_refused(slot, operand):
    matrix = sps.eye(2, format='csc')
    operands = [matrix, matrix, matrix, matrix]
    operands[slot] = operand
    with pytest.raises(ValueError, match='H, R, K and F arguments must be matrices.'):
        _grumble(
            {'bas': {'formalism': 'sphten-liouv'}},
            {},
            operands[0],
            operands[1],
            operands[2],
            operands[3],
            [matrix, matrix, matrix],
        )


def test_a_device_state_gives_the_host_intensity_as_a_host_scalar(spin_system, monkeypatch):
    """Under 'gpu', `step()` hands the detection a device state. `idosyzs.m` computes abs(coil'*rho) on the device;
    idosyzs moves the coil there and gathers only the intensity, which stays a 0-d NumPy value."""
    import spintropy.experiments.spen.idosyzs as idosyzs_module

    host = imaging(spin_system, idosyzs, _parameters(spin_system, 0.01))
    install_device_backend(monkeypatch)
    monkeypatch.setattr(idosyzs_module, 'step', device_step(idosyzs_module.step))
    device = imaging(spin_system, idosyzs, _parameters(spin_system, 0.01))
    assert isinstance(device, (np.ndarray, np.generic)) and np.ndim(device) == 0
    assert device == host
