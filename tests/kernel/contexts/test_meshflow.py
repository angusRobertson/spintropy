"""A multi-column phantom state keeps its columns through the kron.

Target: src/spintropy/kernel/contexts/meshflow.py

`meshflow.m` builds `rho0` and `coil` as a sum of `kron(ph(:),st)`, and an
N-by-k `st` gives an (ncells*N)-by-k stack. Flattened row by row first, a stack
would become one long vector of the wrong length, and the pulse sequence would
raise at its first product with the Liouvillian. A single column reaches the
sequence as a 1-D vector, and that must not move.

What is asserted here:

- **A stack reaches the pulse sequence with its columns**, dense or sparse, and
  a sum of a single column and a stack expands as MATLAB's implicit expansion
  does.
- **The numbers are MATLAB's.** The reference values were read from MATLAB
  R2025b running `meshflow.m` on this input.
- **Nothing moves for a single column**: the values and the 1-D shape are those
  of `np.kron(ph.ravel(order='F'), st.ravel())`.

Coverage: SCOPE31-PARTIAL -- this pins the behaviour above. It is not full coverage
of src/spintropy/kernel/contexts/meshflow.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, evolution, meshflow, operator, state

PHANTOM_RHO = np.array([[1.0], [3.0]])
PHANTOM_COIL = np.array([[2.0], [1.0]])

# fmt: off
MATLAB_COIL_STACK = np.array([
    1.250000000000000e+00+0.000000000000000e+00j, 3.750000000000000e+00+0.000000000000000e+00j,
    1.243099390200044e+00-1.253951849378891e-01j, 3.736198780400138e+00-2.507903698757782e-01j,
    1.222494721503811e+00-2.491840321558096e-01j, 3.694989443007722e+00-4.983680643116191e-01j,
    1.188475989780680e+00-3.697840718064070e-01j, 3.626951979561509e+00-7.395681436128141e-01j,
])
MATLAB_RHO_STACK = np.array([
    1.250000000000000e+00+0.000000000000000e+00j, 1.243099390200044e+00-1.253951849378891e-01j,
    1.222494721503811e+00-2.491840321558096e-01j, 1.188475989780680e+00-3.697840718064070e-01j,
    6.250000000000001e-01-1.250000000000000e+00j, 4.961545101621330e-01-1.305796982668989e+00j,
    3.620633285960962e-01-1.347086737581716e+00j, 2.244539230839329e-01-1.373368025683883e+00j,
])
# fmt: on


@pytest.fixture(autouse=True)
def _isolated_cache(isolated_cache: Path) -> None:
    """Nothing here writes a cache record, but keep any that appears out of /tmp."""


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def _proton():
    """One proton in the full Liouville space, with a two-cell Voronoi mesh attached."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'matrix': [np.diag([10.0, 20.0, -30.0])]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    spin_system = basis(create(sys_spec, inter), bas)
    spin_system['mesh'] = {
        'idx': {'active': np.array([0, 1]), 'triangles': np.array([[0, 1, 2]])},
        'vor': {
            'ncells': 2,
            'weights': np.array([1.0, 1.0]),
            'cells': [[0, 1, 2], [1, 0, 3]],
            'vertices': np.array([[0.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]]),
        },
        'x': np.array([0.0, 1.0]),
        'y': np.array([0.0, 0.0]),
        'u': np.array([0.0, 0.0]),
        'v': np.array([0.0, 0.0]),
    }
    return spin_system


def _states(spin_system):
    """The fixture's states, as dense columns, and the two stacks built from them."""
    Lz = _dense(state(spin_system, 'Lz', '1H'))
    Lp = _dense(state(spin_system, 'L+', '1H'))
    Lx = _dense(state(spin_system, 'Lx', '1H'))
    Ly = _dense(state(spin_system, 'Ly', '1H'))
    return {
        'rho': Lz + Lx,
        'coil': Lp,
        'rho_stack': np.hstack([Lx, Ly + 0.5 * Lx]),
        'coil_stack': np.hstack([Lp, Lz + 2 * Lp]),
    }


def _parameters(spin_system, rho0_st, coil_st, coil_ph=None):
    return {
        'H_ph': [np.array([[1.0], [2.0]])],
        'H_op': [2 * np.pi * 1000 * operator(spin_system, 'Lz', '1H')],
        'R_ph': [np.zeros((2, 1))],
        'R_op': [sps.csc_matrix((4, 4))],
        'K_ph': [np.zeros((2, 1))],
        'K_op': [sps.csc_matrix((4, 4))],
        'diff': 1e-8,
        'rho0_ph': [PHANTOM_RHO],
        'rho0_st': rho0_st,
        'coil_ph': [PHANTOM_COIL] if coil_ph is None else coil_ph,
        'coil_st': coil_st,
    }


def _received(spin_system, parameters, H, R, K, G, F):
    """Pulse sequence stand-in: hands back the states the context built."""
    return {'rho0': parameters['rho0'], 'coil': parameters['coil']}


def _multichannel(spin_system, parameters, H, R, K, G, F):
    """Pulse sequence stand-in: one trajectory per column of the coil."""
    L = H + 1j * F + 1j * R + 1j * K
    return evolution(spin_system, L, parameters['coil'], parameters['rho0'], 1e-5, 3, 'multichannel')


def _observable(spin_system, parameters, H, R, K, G, F):
    """Pulse sequence stand-in: one trajectory per column of rho0."""
    L = H + 1j * F + 1j * R + 1j * K
    return evolution(spin_system, L, parameters['coil'], parameters['rho0'], 1e-5, 3, 'observable')


class TestAStack:
    """kron(ph(:),st) of an N-by-k state is an (ncells*N)-by-k stack."""

    def test_a_coil_stack_keeps_its_columns(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(spin_system, [states['rho']], [states['coil_stack']])
        received = meshflow(spin_system, _received, parameters)
        assert received['coil'].shape == (8, 2)
        assert np.array_equal(received['coil'], np.kron(PHANTOM_COIL, states['coil_stack']))

    def test_a_rho0_stack_keeps_its_columns(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(spin_system, [states['rho_stack']], [states['coil']])
        received = meshflow(spin_system, _received, parameters)
        assert received['rho0'].shape == (8, 2)
        assert np.array_equal(received['rho0'], np.kron(PHANTOM_RHO, states['rho_stack']))

    def test_a_sparse_stack_gives_what_a_dense_one_gives(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(spin_system, [states['rho']], [sps.csc_matrix(states['coil_stack'])])
        received = meshflow(spin_system, _received, parameters)
        assert np.array_equal(received['coil'], np.kron(PHANTOM_COIL, states['coil_stack']))

    def test_a_single_column_beside_a_stack_expands_to_every_column(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(
            spin_system,
            [states['rho']],
            [states['coil'], states['coil_stack']],
            coil_ph=[PHANTOM_COIL, PHANTOM_RHO],
        )
        received = meshflow(spin_system, _received, parameters)
        expected = np.kron(PHANTOM_COIL, states['coil']) + np.kron(PHANTOM_RHO, states['coil_stack'])
        assert received['coil'].shape == (8, 2)
        assert np.array_equal(received['coil'], expected)

    def test_a_coil_stack_gives_matlab_s_trajectories(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(spin_system, [states['rho']], [states['coil_stack']])
        answer = meshflow(spin_system, _multichannel, parameters)
        assert np.allclose(np.asarray(answer).ravel(order='F'), MATLAB_COIL_STACK, rtol=0.0, atol=1e-12)

    def test_a_rho0_stack_gives_matlab_s_trajectories(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(spin_system, [states['rho_stack']], [states['coil']])
        answer = meshflow(spin_system, _observable, parameters)
        assert np.allclose(np.asarray(answer).ravel(order='F'), MATLAB_RHO_STACK, rtol=0.0, atol=1e-12)


class TestASingleColumnDoesNotMove:
    """The spellings that worked before give the same 1-D vector, to the bit."""

    @pytest.mark.parametrize(
        'spell',
        [
            lambda column: column,
            lambda column: column.ravel(),
            lambda column: column.T,
            lambda column: sps.csc_matrix(column),
        ],
        ids=['column', 'one_dimensional', 'row', 'sparse'],
    )
    def test_each_spelling_gives_the_same_vector(self, spell):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(spin_system, [spell(states['rho'])], [spell(states['coil'])])
        received = meshflow(spin_system, _received, parameters)
        assert received['rho0'].ndim == 1
        assert received['coil'].ndim == 1
        assert np.array_equal(received['rho0'], np.kron(PHANTOM_RHO.ravel(order='F'), states['rho'].ravel()))
        assert np.array_equal(received['coil'], np.kron(PHANTOM_COIL.ravel(order='F'), states['coil'].ravel()))


class TestTheCallersParameters:
    """meshflow.m writes its dimensions and states on its own copy of the structure."""

    def test_the_callers_dict_gets_nothing(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(spin_system, [states['rho']], [states['coil']])
        keys_before = set(parameters)
        meshflow(spin_system, _received, parameters)
        assert set(parameters) == keys_before

    def test_a_write_by_the_sequence_does_not_reach_the_caller(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(spin_system, [states['rho']], [states['coil']])

        def writing(_spin_system, sequence_parameters, H, R, K, G, F):
            sequence_parameters['written_by_the_sequence'] = True

        meshflow(spin_system, writing, parameters)
        assert 'written_by_the_sequence' not in parameters

    def test_the_sequence_still_receives_the_dimensions(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _parameters(spin_system, [states['rho']], [states['coil']])

        def reading(_spin_system, sequence_parameters, H, R, K, G, F):
            return sequence_parameters['spc_dim'], sequence_parameters['spn_dim']

        assert meshflow(spin_system, reading, parameters) == (2, 4)
