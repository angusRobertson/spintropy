"""Phantom-consistency parity for kernel/contexts/imaging.py.

imaging.m's grumble enforces that every phantom matches ``parameters.npts``
and that all phantoms agree with each other in both ``ndims`` and ``size``,
and so does imaging's. With only the presence, list-type and length checks:

  * a wrong-TOTAL-SIZE phantom would fail late and cryptically inside sps.diags;
  * a TRANSPOSED phantom of the right element count would raise nothing at all
    and silently produce a transposed relaxation / initial-state map — exactly
    the failure MATLAB's size test exists to catch.

MATLAB arrays are never 1-D, so ``size``/``ndims`` are mirrored by the
``_mat_size`` / ``_mat_ndims`` helpers rather than by raw ``np.shape``. This
is also why a scalar ``npts`` normalises to ``(npts, 1)``, as in imaging.m.

Separately, ``imaging.m`` builds ``rho0`` and ``coil`` as a sum of
``kron(ph(:),st)``, and an N-by-k ``st`` gives an (nvox*N)-by-k stack, which a
row-by-row flattening of ``st`` would turn into one long vector of the wrong
length. The stack tests below pin the columns, with reference values read from
MATLAB R2025b running ``imaging.m`` on this input, and pin that a single column
still reaches the pulse sequence as the same 1-D vector.

Coverage: SCOPE31-PARTIAL — this pins the specific behaviours described
above. It is not full coverage of src/spintropy/kernel/contexts/imaging.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Polyadic, basis, create, evolution, imaging, state
from spintropy.kernel.contexts.imaging import _grumble, _mat_ndims, _mat_size

PHANTOM_RHO = np.arange(1.0, 11.0).reshape(-1, 1)
PHANTOM_COIL = np.array([[1.0], [1.0], [2.0], [2.0], [3.0], [3.0], [4.0], [4.0], [5.0], [5.0]])

# fmt: off
MATLAB_COIL_STACK = np.array([
    5.125000000000001e+01+0.000000000000000e+00j, 1.537500000000000e+02+0.000000000000000e+00j,
    5.125000000025001e+01-5.000000000150555e-08j, 1.537500000007500e+02-1.500000000045166e-07j,
    5.125000000100001e+01-1.000000000123623e-07j, 1.537500000030000e+02-3.000000000371412e-07j,
    5.125000000225000e+01-1.500000000419894e-07j, 1.537500000067500e+02-4.500000001259681e-07j,
])
MATLAB_RHO_STACK = np.array([
    5.125000000000001e+01+0.000000000000000e+00j, 5.125000000025001e+01-5.000000000149877e-08j,
    5.125000000100001e+01-1.000000000123488e-07j, 5.125000000225000e+01-1.500000000419894e-07j,
    2.562500000000001e+01-5.125000000000001e+01j, 2.562499995012501e+01-5.125000002525001e+01j,
    2.562499990050000e+01-5.125000005100001e+01j, 2.562499985112500e+01-5.125000007725001e+01j,
])
MATLAB_MIXED_COIL_SUM = np.array([
    1.475000000000000e+02+0.000000000000000e+00j, 3.400000000000001e+02+0.000000000000000e+00j,
    1.475000000007500e+02-1.500000000045302e-07j, 3.400000000017500e+02-3.500000000105524e-07j,
    1.475000000030000e+02-3.000000000371412e-07j, 3.400000000070000e+02-7.000000000866448e-07j,
    1.475000000067500e+02-4.500000001259681e-07j, 3.400000000157501e+02-1.050000000293871e-06j,
])
# fmt: on


def _system():
    return {'comp': {'sym_group': None}}


def _parameters(npts=(4, 3), rlx=None, rho0=None, coil=None):
    shape = tuple(npts) if not np.isscalar(npts) else (npts, 1)
    rlx = np.ones(shape) if rlx is None else rlx
    rho0 = np.ones(shape) if rho0 is None else rho0
    coil = np.ones(shape) if coil is None else coil
    return {
        'npts': npts,
        'rlx_ph': [rlx],
        'rlx_op': [np.eye(2)],
        'rho0_ph': [rho0],
        'rho0_st': [np.ones(2)],
        'coil_ph': [coil],
        'coil_st': [np.ones(2)],
    }


class TestMatlabSizeSemantics:
    """MATLAB size() has >= 2 entries and drops trailing singletons."""

    def test_one_dimensional_reads_as_a_column(self):
        assert _mat_size(np.ones(7)) == (7, 1)
        assert _mat_ndims(np.ones(7)) == 2

    def test_two_dimensional_unchanged(self):
        assert _mat_size(np.ones((4, 3))) == (4, 3)
        assert _mat_ndims(np.ones((4, 3))) == 2

    def test_trailing_singleton_dropped(self):
        assert _mat_size(np.ones((4, 3, 1))) == (4, 3)
        assert _mat_ndims(np.ones((4, 3, 1))) == 2

    def test_three_dimensional_preserved(self):
        assert _mat_size(np.ones((4, 3, 2))) == (4, 3, 2)
        assert _mat_ndims(np.ones((4, 3, 2))) == 3


class TestConsistentPhantomsAccepted:
    """Every shipped example already satisfies these checks."""

    def test_two_dimensional_case(self):
        _grumble(_system(), _parameters())

    def test_scalar_npts_with_column_phantoms(self):
        """1-D examples pass a scalar npts and (npts, 1) phantoms."""
        _grumble(_system(), _parameters(npts=6))

    def test_three_dimensional_case(self):
        _grumble(_system(), _parameters(npts=(4, 3, 2)))


class TestInconsistentPhantomsRejected:
    def test_transposed_phantom(self):
        """The silent-wrong-physics case: right element count, wrong shape."""
        with pytest.raises(ValueError, match='the size of all initial state phantoms must match'):
            _grumble(_system(), _parameters(rho0=np.ones((3, 4))))

    def test_wrong_size_coil_phantom(self):
        with pytest.raises(ValueError, match='the size of all coil phantoms must match'):
            _grumble(_system(), _parameters(coil=np.ones((5, 5))))

    def test_wrong_size_relaxation_phantom(self):
        """The standalone rlx-vs-npts check of imaging.m's grumble.

        It is only reachable when rho0 and coil are supplied directly, since
        otherwise the rlx-vs-rho0 comparison inside the rho0 block fires
        first — MATLAB's ordering, mirrored here.
        """
        parameters = _parameters(npts=(4, 3), rlx=np.ones((4, 4)))
        parameters['rho0'] = np.ones(2)
        parameters['coil'] = np.ones(2)
        with pytest.raises(ValueError, match='the size of all relaxation phantoms must match'):
            _grumble(_system(), parameters)

    def test_dimension_count_mismatch(self):
        """rlx is 3-D while rho0/coil are 2-D — MATLAB rejects on ndims.

        rho0 must still match npts, otherwise the earlier rho0-vs-npts check
        fires first; only rlx is allowed to differ at this point because its
        own npts comparison comes last.
        """
        parameters = _parameters(npts=(4, 3), rlx=np.ones((4, 3, 2)))
        with pytest.raises(ValueError, match='same number of dimensions.'):
            _grumble(_system(), parameters)


def test_the_check_fires_in_the_default_configuration():
    """A transposed phantom must be rejected with no fixture in play.

    This once asserted the opposite: GRIPE_CHECK gated _grumble off by
    default, so the size test above ran only under the gripe_on
    fixture and never in a real simulation. The gate is gone; this is the
    guard against it returning.
    """
    with pytest.raises(ValueError, match='must match parameters.npts'):
        _grumble(_system(), _parameters(rho0=np.ones((3, 4))))


@pytest.fixture
def _isolated(isolated_cache: Path) -> None:
    """Nothing here writes a cache record, but keep any that appears out of /tmp."""


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def _proton():
    """One proton with an anisotropic shielding tensor, in the full Liouville space."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H'], 'output': 'hush'}
    inter = {'zeeman': {'matrix': [np.diag([10.0, 20.0, -30.0])]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return basis(create(sys_spec, inter), bas)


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


def _phantom_parameters(rho0_st, coil_st, coil_ph=None):
    return {
        'spins': ['1H'],
        'decouple': [],
        'offset': 0,
        'dims': 0.01,
        'npts': 10,
        'deriv': ['period', 3],
        'u': 1e-3 * np.ones((10, 1)),
        'diff': 1e-9,
        'rlx_ph': [np.zeros((10, 1))],
        'rlx_op': [sps.csc_matrix((4, 4))],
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


def _handing_back_relaxation(spin_system, parameters, H, R, K, G, F):
    """Pulse sequence stand-in: hands back the relaxation superoperator."""
    return R


def _with_and_without_a_zero_core(spin_system, parameters, H, R, K, G, F):
    """Pulse sequence stand-in: the same evolution with R as built, and with an all-zero core back in front of it."""
    spc_dim, spn_dim = parameters['spc_dim'], parameters['spn_dim']
    zero_core = [sps.csc_matrix((spc_dim, spc_dim), dtype=complex), sps.csc_matrix((spn_dim, spn_dim), dtype=complex)]
    padded = Polyadic([zero_core] + R.cores)
    answers = []
    for relaxation in (R, padded):
        L = H + 1j * F + 1j * relaxation + 1j * K
        answers.append(evolution(spin_system, L, parameters['coil'], parameters['rho0'], 1e-5, 3, 'observable'))
    return answers


def _polyadic_proton():
    """The fixture's proton with the relaxation superoperator left polyadic."""
    spin_system = _proton()
    spin_system['sys']['enable'] = ['polyadic']
    return spin_system


@pytest.mark.usefixtures('_isolated')
class TestTheRelaxationCores:
    """polyadic_cores{n}=... writes over the seed's zero core at n=1, and with no phantom the seed is all there is."""

    @pytest.mark.parametrize('phantom_count', [1, 2, 3])
    def test_each_phantom_is_one_core_and_no_zero_core_stays(self, phantom_count):
        spin_system = _polyadic_proton()
        states = _states(spin_system)
        parameters = _phantom_parameters([states['rho']], [states['coil']])
        operators = [sps.identity(4, format='csc', dtype=complex) * (n + 1) for n in range(phantom_count)]
        parameters['rlx_ph'] = [PHANTOM_RHO * (n + 2) for n in range(phantom_count)]
        parameters['rlx_op'] = operators
        relaxation = imaging(spin_system, _handing_back_relaxation, parameters)
        assert len(relaxation.cores) == phantom_count
        for core, operator in zip(relaxation.cores, operators):
            assert core[1] is operator
            assert core[0].nnz > 0

    def test_no_phantom_leaves_the_seed(self):
        spin_system = _polyadic_proton()
        states = _states(spin_system)
        parameters = _phantom_parameters([states['rho']], [states['coil']])
        parameters['rlx_ph'] = []
        parameters['rlx_op'] = []
        relaxation = imaging(spin_system, _handing_back_relaxation, parameters)
        assert len(relaxation.cores) == 1
        assert relaxation.cores[0][0].nnz == 0 and relaxation.cores[0][1].nnz == 0
        assert relaxation.cores[0][0].shape == (10, 10) and relaxation.cores[0][1].shape == (4, 4)

    def test_the_zero_core_held_up_no_number(self):
        """The measurement behind the change: an evolution through R with and without the core, equal in every bit."""
        spin_system = _polyadic_proton()
        states = _states(spin_system)
        parameters = _phantom_parameters([states['rho']], [states['coil']])
        parameters['rlx_ph'] = [PHANTOM_RHO, 2 * PHANTOM_COIL]
        parameters['rlx_op'] = [sps.identity(4, format='csc', dtype=complex), 3 * sps.identity(4, format='csc')]
        answers: Any = imaging(spin_system, _with_and_without_a_zero_core, parameters)
        without_core, with_core = answers
        assert np.array_equal(without_core, with_core)
        assert np.any(without_core)

    def test_the_first_core_is_the_first_phantom_as_the_m_indexes_it(self):
        """polyadic_cores{1}{1}=spdiags(rlx_ph{1}(:),...), with phantoms that differ so that a swap would show."""
        spin_system = _polyadic_proton()
        states = _states(spin_system)
        parameters = _phantom_parameters([states['rho']], [states['coil']])
        parameters['rlx_ph'] = [PHANTOM_RHO, 2 * PHANTOM_COIL]
        parameters['rlx_op'] = [sps.identity(4, format='csc'), 3 * sps.identity(4, format='csc')]
        relaxation = imaging(spin_system, _handing_back_relaxation, parameters)
        assert np.array_equal(relaxation.cores[0][0].diagonal(), PHANTOM_RHO.ravel())
        assert np.array_equal(relaxation.cores[1][0].diagonal(), 2 * PHANTOM_COIL.ravel())

    def test_real_cores_alone_evolve_as_they_did_beside_the_complex_zero_core(self):
        """The seed was the only complex core when every phantom is real: the evolution must not notice it has gone."""
        spin_system = _polyadic_proton()
        states = _states(spin_system)
        parameters = _phantom_parameters([states['rho']], [states['coil']])
        parameters['rlx_ph'] = [PHANTOM_RHO]
        parameters['rlx_op'] = [3 * sps.identity(4, format='csc')]
        answers: Any = imaging(spin_system, _with_and_without_a_zero_core, parameters)
        without_core, with_core = answers
        assert without_core.dtype == with_core.dtype
        assert np.array_equal(without_core, with_core)
        assert np.any(without_core)

    def test_the_inflated_relaxation_is_the_sum_of_the_phantoms_krons_and_complex(self):
        """Outside the polyadic path: R=sum of kron(diag(ph{n}(:)),op{n}), derived by hand, whatever the seed did."""
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _phantom_parameters([states['rho']], [states['coil']])
        parameters['rlx_ph'] = [PHANTOM_RHO, 2 * PHANTOM_COIL]
        parameters['rlx_op'] = [sps.identity(4, format='csc'), 3 * sps.identity(4, format='csc')]
        relaxation = imaging(spin_system, _handing_back_relaxation, parameters)
        expected = np.kron(np.diag(PHANTOM_RHO.ravel()), np.eye(4))
        expected = expected + np.kron(np.diag(2 * PHANTOM_COIL.ravel()), 3 * np.eye(4))
        assert np.iscomplexobj(relaxation.toarray())
        assert np.array_equal(relaxation.toarray(), expected)


@pytest.mark.usefixtures('_isolated')
class TestAPhantomStack:
    """kron(ph(:),st) of an N-by-k state is an (nvox*N)-by-k stack."""

    def test_a_coil_stack_keeps_its_columns(self):
        spin_system = _proton()
        states = _states(spin_system)
        received = imaging(spin_system, _received, _phantom_parameters([states['rho']], [states['coil_stack']]))
        assert received['coil'].shape == (40, 2)
        assert np.array_equal(received['coil'], np.kron(PHANTOM_COIL, states['coil_stack']))

    def test_a_rho0_stack_keeps_its_columns(self):
        spin_system = _proton()
        states = _states(spin_system)
        received = imaging(spin_system, _received, _phantom_parameters([states['rho_stack']], [states['coil']]))
        assert received['rho0'].shape == (40, 2)
        assert np.array_equal(received['rho0'], np.kron(PHANTOM_RHO, states['rho_stack']))

    def test_a_sparse_stack_gives_what_a_dense_one_gives(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _phantom_parameters([states['rho']], [sps.csc_matrix(states['coil_stack'])])
        received = imaging(spin_system, _received, parameters)
        assert np.array_equal(received['coil'], np.kron(PHANTOM_COIL, states['coil_stack']))

    def test_a_coil_stack_gives_matlab_s_trajectories(self):
        spin_system = _proton()
        states = _states(spin_system)
        answer = imaging(spin_system, _multichannel, _phantom_parameters([states['rho']], [states['coil_stack']]))
        assert np.allclose(np.asarray(answer).ravel(order='F'), MATLAB_COIL_STACK, rtol=0.0, atol=1e-11)

    def test_a_rho0_stack_gives_matlab_s_trajectories(self):
        spin_system = _proton()
        states = _states(spin_system)
        answer = imaging(spin_system, _observable, _phantom_parameters([states['rho_stack']], [states['coil']]))
        assert np.allclose(np.asarray(answer).ravel(order='F'), MATLAB_RHO_STACK, rtol=0.0, atol=1e-11)

    def test_a_single_column_beside_a_stack_expands_as_matlab_expands_it(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _phantom_parameters(
            [states['rho']],
            [states['coil'], states['coil_stack']],
            coil_ph=[PHANTOM_COIL, PHANTOM_RHO],
        )
        answer = imaging(spin_system, _multichannel, parameters)
        assert np.allclose(np.asarray(answer).ravel(order='F'), MATLAB_MIXED_COIL_SUM, rtol=0.0, atol=1e-11)


@pytest.mark.usefixtures('_isolated')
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
        parameters = _phantom_parameters([spell(states['rho'])], [spell(states['coil'])])
        received = imaging(spin_system, _received, parameters)
        assert received['rho0'].ndim == 1
        assert received['coil'].ndim == 1
        assert np.array_equal(received['rho0'], np.kron(PHANTOM_RHO.ravel(order='F'), states['rho'].ravel()))
        assert np.array_equal(received['coil'], np.kron(PHANTOM_COIL.ravel(order='F'), states['coil'].ravel()))

    def test_a_user_supplied_state_is_handed_over_as_received(self):
        spin_system = _proton()
        states = _states(spin_system)
        parameters = _phantom_parameters([states['rho']], [states['coil']])
        user_stack = np.ones((40, 3))
        parameters['coil'] = user_stack
        received = imaging(spin_system, _received, parameters)
        assert received['coil'] is user_stack
