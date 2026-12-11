"""Tests for the gradient-operator clause of psyche's grumble.

Target: src/spintropy/experiments/spen/psyche.py

The clause under test is psyche.m's

    if (~isnumeric(G{1}))||(~isnumeric(G{2}))||(~isnumeric(G{3}))

`imaging()` hands the sequence the list that `g2fplanck()` builds, and for a
one-dimensional sample that list is `[csc_matrix, None, None]`: an absent
dimension is None here, where MATLAB's `complex(inflate(G))` keeps its empty
`[]` an empty numeric that `isnumeric` accepts. The clause must accept the
None, and a scipy sparse array and a Polyadic, both of which MATLAB's isnumeric
accepts, or both shipped psyche examples stop at the grumble.

The claims pinned here:

- **The operands imaging() builds are accepted**, both by `_grumble` and by
  the whole sequence run on a one-spin, ten-voxel sample.
- **Each member passes when MATLAB's isnumeric() would pass it**: None (the
  empty dimension), a sparse matrix or sparse array, a dense numeric array, a
  numeric scalar, and a Polyadic, whose class overloads isnumeric() to true.
- **Each member fails when isnumeric() would fail it**: character data, a
  string whose own str.isnumeric() is true, logical arrays dense or sparse, an
  object array, and a Python list, which stands for a cell array.
- **None computes what MATLAB's empty computes**: g2fplanck.m starts from
  `Gx=[]; Gy=[]; Gz=[];` and imaging.m hands the sequence
  `complex(inflate(G))`, so MATLAB's absent dimensions arrive as 0x0 complex
  doubles. psyche.m reads `G{1}` alone, so `[Gx, None, None]` here and
  MATLAB's `[Gx, 0x0, 0x0]` must give one fid, of MATLAB's shape
  npoints(2) x npoints(1).

Coverage: the G clause and one end-to-end run of the sequence. The other
clauses of `_grumble` are exercised only on their accepting side, and the
sequence's physics is checked by the corpus examples nmr_spen/psyche_rotenone
and nmr_spen/psyche_strychnine, not here.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic, basis, create, imaging, psyche, state
from spintropy.experiments.spen.psyche import _grumble

# A one-dimensional sample of ten voxels, the fewest v2fplanck allows,
# holding one proton, and point counts that differ so the fid's
# orientation is visible
NPTS = 10
NPOINTS = [3, 5]


@pytest.fixture(scope='module')
def spin_system() -> dict:
    """One proton in the spherical-tensor Liouville space formalism."""

    # Magnet, isotope and chemical shift
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [4.0]}}

    # Spherical tensor basis, as every psyche example asks for
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    return basis(spin_system, bas)


def _sequence_parameters() -> dict:
    """The parameters the grumble checks, at psyche_strychnine's values with fewer points."""
    return {
        'g_amp': 0.015,
        'dims': 0.015,
        'npts': NPTS,
        'spins': ['1H'],
        'diff': 0,
        'npoints': list(NPOINTS),
        'pulsenpoints': 250,
        'duration': 0.015,
        'bandwidth': 10000,
        'smfactor': 20,
        'chirptype': 'smoothed',
        'beta': 20,
        'timestep1': 1 / 100,
        'timestep2': 1 / 5000,
        'delta': (1 / 100) / 4,
    }


def _imaging_parameters(spin_system: dict) -> dict:
    """Sample geometry and phantoms for imaging(), plus the sequence's parameters."""
    parameters = _sequence_parameters()

    # Sample geometry, with neither flow nor diffusion
    parameters['deriv'] = ['period', 3]
    parameters['u'] = np.zeros((NPTS, 1))
    parameters['offset'] = 0

    # No relaxation, uniform initial and detection state phantoms
    parameters['rlx_ph'] = []
    parameters['rlx_op'] = []
    parameters['rho0_ph'] = [np.ones((NPTS, 1))]
    parameters['rho0_st'] = [state(spin_system, 'Lz', '1H')]
    parameters['coil_ph'] = [np.ones((NPTS, 1))]
    parameters['coil_st'] = [state(spin_system, 'L+', '1H')]
    return parameters


@pytest.fixture(scope='module')
def imaging_operands(spin_system: dict) -> tuple:
    """(H, R, K, G, F, parameters) exactly as imaging() hands them to a sequence."""
    received = {}

    # A sequence that records its operands instead of running
    def recording_sequence(spin_system, parameters, H, R, K, G, F):
        received['operands'] = (H, R, K, G, F, parameters)
        return None

    imaging(spin_system, recording_sequence, _imaging_parameters(spin_system))
    return received['operands']


def _small_operands(dim: int = 4) -> tuple:
    """Hand-built H, R, K, F and parameters of one consistent dimension."""

    # Four sparse complex matrices of the same shape
    H, R, K, F = (sps.csc_matrix((dim, dim), dtype=complex) for _ in range(4))

    # The state vectors must match H, everything else is the examples' values
    parameters = _sequence_parameters()
    parameters['rho0'] = np.ones(dim, dtype=complex)
    parameters['coil'] = np.ones(dim, dtype=complex)
    return H, R, K, F, parameters


def _formalism() -> dict:
    """The only part of a spin system the grumble reads."""
    return {'bas': {'formalism': 'sphten-liouv'}}


def test_imaging_hands_a_sparse_gradient_and_two_absent_ones(imaging_operands):
    """The premise: a one-dimensional sample gives [sparse, None, None]."""
    _, _, _, G, _, _ = imaging_operands
    assert isinstance(G, list) and len(G) == 3
    assert sps.issparse(G[0]) and np.issubdtype(G[0].dtype, np.complexfloating)
    assert G[1] is None and G[2] is None


def test_the_grumble_accepts_what_imaging_builds(spin_system, imaging_operands):
    """The failing call of both psyche examples, at ten voxels."""
    H, R, K, G, F, parameters = imaging_operands
    _grumble(spin_system, parameters, H, R, K, F, G)


def test_the_sequence_runs_through_imaging(spin_system):
    """psyche() runs to the end and returns one F2 trace per F1 increment."""
    fid = imaging(spin_system, psyche, _imaging_parameters(spin_system))

    # MATLAB's fid is npoints(2) x npoints(1), and the signal is finite
    assert np.shape(fid) == (NPOINTS[1], NPOINTS[0])
    assert np.all(np.isfinite(fid))
    assert np.any(np.abs(fid) > 0)


def _polyadic_gradient(dim: int) -> Polyadic:
    """A Polyadic of the given dimension, as g2fplanck builds without inflation."""
    return Polyadic([[Opium(1, 1), sps.csc_matrix(np.eye(dim))]])


@pytest.mark.parametrize(
    'member',
    [
        pytest.param(None, id='absent-dimension'),
        pytest.param(sps.csc_matrix(np.eye(4), dtype=complex), id='csc_matrix'),
        pytest.param(sps.csc_array(np.eye(4)), id='csc_array'),
        pytest.param(np.eye(4, dtype=complex), id='dense-complex'),
        pytest.param(np.eye(4, dtype=np.int64), id='dense-integer'),
        pytest.param(2.5, id='numeric-scalar'),
        pytest.param(np.zeros((0, 0)), id='empty-numeric'),
        pytest.param(_polyadic_gradient(4), id='polyadic'),
    ],
)
def test_a_member_that_matlab_calls_numeric_is_accepted(member):
    H, R, K, F, parameters = _small_operands()
    G = [sps.csc_matrix(np.eye(4), dtype=complex), None, None]

    # The member under test goes into each of the three slots in turn
    for slot in range(3):
        trial = list(G)
        trial[slot] = member
        _grumble(_formalism(), parameters, H, R, K, F, trial)


@pytest.mark.parametrize(
    'member',
    [
        pytest.param('abc', id='character'),
        pytest.param('1', id='digit-string'),
        pytest.param(np.ones((4, 4), dtype=bool), id='dense-logical'),
        pytest.param(sps.csc_matrix(np.ones((4, 4), dtype=bool)), id='sparse-logical'),
        pytest.param(np.array([[object()]]), id='object-array'),
        pytest.param([[1.0, 0.0], [0.0, 1.0]], id='list-as-cell'),
        pytest.param(True, id='logical-scalar'),
    ],
)
def test_a_member_that_matlab_calls_non_numeric_is_refused(member):
    H, R, K, F, parameters = _small_operands()
    G = [sps.csc_matrix(np.eye(4), dtype=complex), None, None]

    # The member under test goes into each of the three slots in turn
    for slot in range(3):
        trial = list(G)
        trial[slot] = member
        with pytest.raises(ValueError, match='gradient operators must be numeric matrices.'):
            _grumble(_formalism(), parameters, H, R, K, F, trial)


def test_a_g_that_is_not_a_list_is_refused():
    H, R, K, F, parameters = _small_operands()
    G = (sps.csc_matrix(np.eye(4), dtype=complex), None, None)
    with pytest.raises(ValueError, match='the G must be a 1x3 cell array.'):
        _grumble(_formalism(), parameters, H, R, K, F, G)


def test_a_g_of_the_wrong_length_is_refused():
    H, R, K, F, parameters = _small_operands()
    G = [sps.csc_matrix(np.eye(4), dtype=complex), None]
    with pytest.raises(ValueError, match='G must contain three gradient operators.'):
        _grumble(_formalism(), parameters, H, R, K, F, G)


# ---------------------------------------------------------------------------
# H, R, K and F: MATLAB's isnumeric() and ismatrix() are overloaded true for a Polyadic
# ---------------------------------------------------------------------------


@pytest.fixture(scope='module')
def polyadic_spin_system() -> dict:
    """The same proton, with polyadic enabled, so that imaging() leaves H, R and K polyadic."""
    sys = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush', 'enable': ['polyadic']}
    inter = {'zeeman': {'scalar': [4.0]}}
    return basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})


def test_imaging_hands_polyadic_operators_when_polyadic_is_enabled(polyadic_spin_system):
    """The premise: the failing call of every polyadic run."""
    received = {}

    # A sequence that records its operands instead of running
    def recording_sequence(spin_system, parameters, H, R, K, G, F):
        received['operands'] = (H, R, K, F)

    imaging(polyadic_spin_system, recording_sequence, _imaging_parameters(polyadic_spin_system))
    H, R, K, F = received['operands']
    assert isinstance(H, Polyadic) and isinstance(R, Polyadic) and isinstance(K, Polyadic)


@pytest.mark.parametrize('slot', range(4))
def test_a_polyadic_operand_is_accepted_in_each_of_h_r_k_and_f(slot):
    H, R, K, F, parameters = _small_operands()
    G = [sps.csc_matrix(np.eye(4), dtype=complex), None, None]
    operands = [H, R, K, F]
    operands[slot] = _polyadic_gradient(4)
    _grumble(_formalism(), parameters, operands[0], operands[1], operands[2], operands[3], G)


@pytest.mark.parametrize('field', ['rho0', 'coil'])
@pytest.mark.parametrize(
    'value',
    [
        pytest.param([1.0, 1.0, 1.0, 1.0], id='list'),
        pytest.param([[1.0], [1.0], [1.0], [1.0]], id='nested-list'),
        pytest.param((1.0, 1.0, 1.0, 1.0), id='tuple'),
    ],
)
def test_a_python_sequence_of_numbers_is_refused_as_matlab_refuses_a_cell(field, value):
    """MATLAB R2025b: psyche.m called with rho0={1,1,1,1} stops at 'parameters.rho0 must be a state vector ...'."""
    H, R, K, F, parameters = _small_operands()
    G = [sps.csc_matrix(np.eye(4), dtype=complex), None, None]
    parameters[field] = value
    with pytest.raises(ValueError, match=rf'parameters\["{field}"\] must be a state vector'):
        _grumble(_formalism(), parameters, H, R, K, F, G)


@pytest.mark.parametrize('field', ['rho0', 'coil'])
@pytest.mark.parametrize(
    'value',
    [
        pytest.param(np.ones(4, dtype=complex), id='flat'),
        pytest.param(np.ones((4, 1), dtype=complex), id='dense-column'),
        pytest.param(sps.csc_matrix(np.ones((4, 1), dtype=complex)), id='sparse-column'),
    ],
)
def test_a_state_in_any_column_form_is_still_accepted(field, value):
    """The forms that passed before this clause asked for an array still pass."""
    H, R, K, F, parameters = _small_operands()
    G = [sps.csc_matrix(np.eye(4), dtype=complex), None, None]
    parameters[field] = value
    _grumble(_formalism(), parameters, H, R, K, F, G)


def test_a_scalar_h_passes_the_matrix_clause_and_stops_at_the_state():
    """isnumeric(1) and ismatrix(1) are true, and a four-element state is not of size(1,1) rows."""
    _, _, _, _, parameters = _small_operands()
    G = [sps.csc_matrix(np.eye(4), dtype=complex), None, None]
    with pytest.raises(ValueError, match=r'parameters\["rho0"\] must be a state vector'):
        _grumble(_formalism(), parameters, 1.0, 1.0, 1.0, 1.0, G)


@pytest.mark.parametrize(
    'operand',
    [
        pytest.param('abc', id='character'),
        pytest.param(np.ones((4, 4), dtype=bool), id='dense-logical'),
        pytest.param(sps.csc_matrix(np.ones((4, 4), dtype=bool)), id='sparse-logical'),
        pytest.param(np.ones((4, 4, 1)), id='three-dimensional'),
        pytest.param([[1.0, 0.0], [0.0, 1.0]], id='list'),
    ],
)
@pytest.mark.parametrize('slot', range(4))
def test_an_operand_that_is_not_a_numeric_matrix_is_refused(slot, operand):
    H, R, K, F, parameters = _small_operands()
    G = [sps.csc_matrix(np.eye(4), dtype=complex), None, None]
    operands = [H, R, K, F]
    operands[slot] = operand
    with pytest.raises(ValueError, match='H, R, K and F must be matrices.'):
        _grumble(_formalism(), parameters, operands[0], operands[1], operands[2], operands[3], G)


def test_a_polyadic_run_gives_the_fid_of_the_default_run(spin_system, polyadic_spin_system):
    default_fid = imaging(spin_system, psyche, _imaging_parameters(spin_system))
    polyadic_fid = imaging(polyadic_spin_system, psyche, _imaging_parameters(polyadic_spin_system))

    # The default run carries signal, and the polyadic run agrees with it to rounding
    scale = np.abs(default_fid).max()
    assert np.isfinite(scale) and scale > 0
    np.testing.assert_allclose(polyadic_fid, default_fid, rtol=0, atol=1e-10 * scale)


def test_a_polyadic_run_gives_matlabs_fid(polyadic_spin_system):
    """MATLAB R2025b, psyche.m with sys.enable={'polyadic'} on this problem: sum of moduli 1.3572805735957667."""
    polyadic_fid = imaging(polyadic_spin_system, psyche, _imaging_parameters(polyadic_spin_system))
    assert polyadic_fid.shape == (NPOINTS[1], NPOINTS[0])
    np.testing.assert_allclose(np.abs(polyadic_fid).sum(), 1.3572805735957667, rtol=1e-10)


def test_none_computes_what_matlabs_empty_computes(spin_system):
    """imaging()'s [Gx, None, None] gives the fid of MATLAB's [Gx, 0x0, 0x0]."""
    fids: dict[str, np.ndarray] = {}

    # A sequence that runs psyche on imaging()'s own operands in both spellings
    def both_spellings(spin_system, parameters, H, R, K, G, F):
        assert sps.issparse(G[0]) and G[1] is None and G[2] is None
        matlab_empty = np.zeros((0, 0), dtype=complex)
        matlab_g = [G[0], matlab_empty, matlab_empty]
        fids['matlab'] = psyche(spin_system, dict(parameters), H, R, K, matlab_g, F)
        fids['port'] = psyche(spin_system, dict(parameters), H, R, K, G, F)

    imaging(spin_system, both_spellings, _imaging_parameters(spin_system))

    # MATLAB's fid is npoints(2) x npoints(1), and it carries signal
    assert np.shape(fids['matlab']) == (NPOINTS[1], NPOINTS[0])
    scale = np.max(np.abs(fids['matlab']))
    assert np.isfinite(scale) and scale > 0

    # The absent slots are never read, so the two fids agree to rounding
    np.testing.assert_allclose(fids['port'], fids['matlab'], rtol=0, atol=1e-12 * scale)
