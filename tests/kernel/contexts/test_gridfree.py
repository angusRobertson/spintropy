"""Every non-empty spherical rank couples, and the 3x3 tau_c is inverted.

Target: src/spintropy/kernel/contexts/gridfree.py

A giant-spin system is accepted, and the anisotropy loop runs over every
non-empty spherical rank in `Q`, requesting matching spatial operators from
`sle_operators`. The anisotropic rotational diffusion tensor is the matrix
inverse `inv(6*tau_c)`, not the element-wise reciprocal `1./(6*tau_c)`.

What is asserted here:

- **The rank-2-only result is the second-rank assembly's.** Every SLE example in
  the corpus is rank-2 only, so the loop over ranks has to give them what the
  hard-wired 5x5 second-rank loop gives. That loop is rebuilt here, and the
  answers must match element for element.
- **The higher ranks are genuinely coupled, and each one is load-bearing.**
  A giant-spin fixture carrying ranks 1, 2 and 3 is run three ways -- whole,
  with the rank-3 coefficients removed, and with the rank-1 coefficients removed
  -- and the Hamiltonian must move both times. Deleting a rank from the fixture
  is what a skipped branch would look like, so a green run of the whole fixture
  alone would prove nothing.
- **The 3x3 tau_c branch produces finite numbers.** Under the element-wise
  reciprocal an ordinary diagonal correlation-time tensor gives `inf` off the
  diagonal and takes the whole relaxation superoperator with it.
- **The `grumble` clauses fire**, with the `.m`'s message strings.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import (
    Polyadic,
    assume,
    basis,
    clean_up,
    create,
    evolution,
    frqoffset,
    gridfree,
    hamiltonian,
    sle_operators,
    state,
)

GRABBED: dict = {}

# Crystal-field coefficients of spherical ranks 1, 2 and 3 for one spin-3/2 centre
RANK1 = [1e6, 2e6, 3e6]
RANK2 = [1e7, 0.0, -4.65e8, 0.0, 2e7]
RANK3 = [1e7, 0.0, 0.0, 2e7, 0.0, 0.0, 1e7]


@pytest.fixture(autouse=True)
def _isolated_cache(isolated_cache: Path) -> None:
    """Send every sle_operators cache write to a directory the test starts empty."""


def _grab(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: keeps the Liouvillian the context handed it."""
    GRABBED['H'] = H
    GRABBED['R'] = R
    return np.zeros(1)


def _max_abs(left, right) -> float:
    diff = left - right
    diff = diff.toarray() if sps.issparse(diff) else np.asarray(diff)
    return float(np.abs(diff).max())


def _dipolar_pair():
    """Two dipole-coupled protons: rank-2 anisotropy and nothing else."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H', '1H'], 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': [5.0, -2.0]},
        'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 3.9, 0.1])],
    }
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [+1]}
    return basis(create(sys_spec, inter), bas)


def _giant_spin(coeff, output='hush'):
    """One spin-3/2 centre with a giant spin Hamiltonian of the given ranks."""
    sys_spec = {'magnet': 1.0, 'isotopes': ['E4'], 'output': output}
    inter = {
        'zeeman': {'scalar': [2.0023]},
        'giant': {'coeff': [coeff], 'euler': [[[0, 0, 0]] * len(coeff)]},
    }
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none'}
    return basis(create(sys_spec, inter), bas)


def _run(spin_system, spins, max_rank=3, **extra):
    parameters = {
        'max_rank': max_rank,
        'offset': [0.0],
        'spins': [spins],
        'rho0': state(spin_system, 'Lz', spins),
        'coil': state(spin_system, 'L+', spins),
        'verbose': 0,
    }
    parameters.update(extra)
    assumptions = 'nmr' if spins == '1H' else 'esr'
    gridfree(spin_system, _grab, parameters, assumptions)
    return GRABBED['H'], GRABBED['R']


def test_rank_two_only_assembly_is_unchanged():
    """A dipolar pair must give exactly the Hamiltonian of the 5x5 second-rank assembly."""

    spin_system = _dipolar_pair()
    max_rank = 3
    H_new, _ = _run(spin_system, '1H', max_rank=max_rank)

    # The second-rank assembly: a flat 5x5 D indexed straight, and Q{2} only
    Lx, _, _, D, _ = sle_operators(max_rank, [2])
    tilted = assume(spin_system, 'nmr')
    H, Q = hamiltonian(tilted, compute_aniso=True)
    H = frqoffset(tilted, H, {'offset': [0.0], 'spins': ['1H']})
    spc_dim = Lx.shape[0]
    H_poly = Polyadic([[sps.eye(spc_dim, format='csc'), H]])
    for k in range(5):
        for m in range(5):
            H_poly = H_poly + Polyadic([[D[1][k][m], Q[1][k][m]]])
    H_old = clean_up(tilted, H_poly.inflate(), tilted['tols']['liouv_zero'])

    assert _max_abs(H_new, H_old) == 0.0


def test_giant_spin_no_longer_rejected_and_every_rank_contributes():
    """Ranks 1, 2 and 3 all couple; removing either end moves the Hamiltonian."""

    whole = _giant_spin([RANK1, RANK2, RANK3])
    no_rank_3 = _giant_spin([RANK1, RANK2])
    no_rank_1 = _giant_spin([[0.0, 0.0, 0.0], RANK2, RANK3])

    H_whole, _ = _run(whole, 'E4')
    H_no_3, _ = _run(no_rank_3, 'E4')
    H_no_1, _ = _run(no_rank_1, 'E4')

    # A giant-spin guard would refuse this fixture, so merely getting an answer
    # is part of the claim
    assert H_whole.shape[0] > 0

    # Mutation: delete a rank from the fixture and the answer must move
    assert _max_abs(H_whole, H_no_3) > 1e6
    assert _max_abs(H_whole, H_no_1) > 1e6


def test_detected_ranks_are_reported_and_truncation_warns(capsys: pytest.CaptureFixture[str]):
    """The two report() lines say which ranks were found and when they truncate."""

    spin_system = _giant_spin([RANK1, RANK2, RANK3], output='console')
    capsys.readouterr()
    _run(spin_system, 'E4', max_rank=2)
    printed = capsys.readouterr().out

    assert 'non-empty spherical ranks in Q: 1  2  3' in printed
    assert 'WARNING - max_rank is below an interaction rank, its anisotropy is truncated.' in printed


def test_anisotropic_tau_c_goes_through_a_matrix_inverse():
    """inv(6*tau_c), not 1./(6*tau_c), which made every off-diagonal element inf."""

    spin_system = _dipolar_pair()
    tau_c = np.diag([1e-9, 2e-9, 3e-9])
    _, R = _run(spin_system, '1H', tau_c=tau_c)

    dense = R.toarray() if sps.issparse(R) else np.asarray(R)
    assert np.all(np.isfinite(dense))

    # The element-wise reciprocal this replaced is infinite off the diagonal
    with np.errstate(divide='ignore'):
        assert np.isinf(1.0 / (6.0 * tau_c)).sum() == 6


@pytest.mark.parametrize(
    ('extra', 'message'),
    [
        ({'rate': np.inf, 'axis': [1, 1, 1]}, 'parameters.rate must be a finite real number.'),
        ({'rate': np.nan, 'axis': [1, 1, 1]}, 'parameters.rate must be a finite real number.'),
        (
            {'rate': 1e3, 'axis': [0, 0, 0]},
            'parameters.axis must be a row vector of three finite real numbers with a non-zero norm.',
        ),
        (
            {'rate': 1e3, 'axis': [1, np.inf, 1]},
            'parameters.axis must be a row vector of three finite real numbers with a non-zero norm.',
        ),
        ({'rate': 1e3}, 'a non-zero parameters.rate requires parameters.axis to be specified.'),
        ({'tau_c': 0.0}, 'parameters.tau_c must be positive.'),
        (
            {'tau_c': np.array([[1e-9, 3e-9, 0.0], [0.0, 2e-9, 0.0], [0.0, 0.0, 3e-9]])},
            '3x3 parameters.tau_c must be symmetric positive definite.',
        ),
        ({'tau_c': np.diag([1e-9, -2e-9, 3e-9])}, '3x3 parameters.tau_c must be symmetric positive definite.'),
    ],
)
def test_grumble_rejects_what_upstream_now_rejects(extra, message):
    """Message strings are the .m's, byte for byte."""

    spin_system = _dipolar_pair()
    with pytest.raises(ValueError, match=message.replace('.', r'\.').replace('(', r'\(').replace(')', r'\)')):
        _run(spin_system, '1H', max_rank=2, **extra)


def test_zero_rate_still_needs_no_axis():
    """The elseif fires only when the rate is actually non-zero."""

    spin_system = _dipolar_pair()
    H, _ = _run(spin_system, '1H', max_rank=2, rate=0.0)
    assert H.shape[0] > 0


# ---------------------------------------------------------------------------
# add_terms is validated, and its coefficient is a scalar
#
# grumble checks the cell-array shape of `.add_terms` and what its elements are, a finite
# numeric scalar and a spn_dim-square numeric matrix. That settles the question of
# `DIV: 95a02893e98c2c2ec23b1c`: a matrix coefficient is outside the contract.
# ---------------------------------------------------------------------------


def _spn_dim(spin_system) -> int:
    """The state space dimension the operator must match, as gridfree.m takes it."""

    return int(spin_system['bas']['basis'].shape[0])


def test_a_scalar_add_term_reaches_the_hamiltonian():
    """The whole clause is worth nothing if the arithmetic behind it is dead."""

    spin_system = _dipolar_pair()
    spn_dim = _spn_dim(spin_system)

    H_bare, _ = _run(spin_system, '1H', max_rank=2)
    H_term, _ = _run(spin_system, '1H', max_rank=2, add_terms=[[3.0, np.eye(spn_dim)]])

    # c*A with c = 3 and A = I moves every diagonal element by exactly 3
    assert _max_abs(H_term, H_bare) == pytest.approx(3.0, rel=1e-12)


def test_a_one_by_one_array_coefficient_is_a_scalar_to_matlab_too():
    """isscalar() is numel()==1, so a 1x1 double scales exactly as a bare one does."""

    spin_system = _dipolar_pair()
    spn_dim = _spn_dim(spin_system)

    H_bare, _ = _run(spin_system, '1H', max_rank=2, add_terms=[[3.0, np.eye(spn_dim)]])
    H_wrapped, _ = _run(spin_system, '1H', max_rank=2, add_terms=[[np.array([[3.0]]), np.eye(spn_dim)]])

    assert _max_abs(H_wrapped, H_bare) == 0.0


def test_a_matrix_coefficient_is_now_outside_the_contract():
    """A matrix coefficient is refused, asserted rather than assumed.

    The grumble clause is what keeps a matrix-coefficient (`@`) branch
    unreachable, and this is the assertion that would fail if the clause were
    dropped and such a branch restored.
    """

    spin_system = _dipolar_pair()
    spn_dim = _spn_dim(spin_system)
    coeff = np.diag(np.arange(1.0, spn_dim + 1.0))

    with pytest.raises(ValueError, match=r'first element .* must be a finite numeric scalar\.'):
        _run(spin_system, '1H', max_rank=2, add_terms=[[coeff, np.eye(spn_dim)]])


@pytest.mark.parametrize(
    ('add_terms', 'message'),
    [
        ('Lz', 'parameters.add_terms must be a cell array of two-element cell arrays.'),
        ([3.0], 'each element of parameters.add_terms must be a two-element cell array.'),
        ([[3.0]], 'each element of parameters.add_terms must be a two-element cell array.'),
        ([[3.0, 'I', 7]], 'each element of parameters.add_terms must be a two-element cell array.'),
        ([[np.inf, 'EYE']], 'the first element of each parameters.add_terms cell must be a finite numeric scalar.'),
        ([[np.nan, 'EYE']], 'the first element of each parameters.add_terms cell must be a finite numeric scalar.'),
        ([['3.0', 'EYE']], 'the first element of each parameters.add_terms cell must be a finite numeric scalar.'),
        (
            [[3.0, 'WRONG_SIZE']],
            'the second element of each parameters.add_terms cell must be '
            'a numeric matrix with the dimension of the spin state space.',
        ),
        (
            [[3.0, 'Lz']],
            'the second element of each parameters.add_terms cell must be '
            'a numeric matrix with the dimension of the spin state space.',
        ),
    ],
)
def test_grumble_rejects_malformed_add_terms(add_terms, message):
    """The add_terms clauses of gridfree.m's grumble, message strings byte for byte.

    Each input is refused with the .m's message before any arithmetic.
    """

    spin_system = _dipolar_pair()
    spn_dim = _spn_dim(spin_system)
    stand_ins = {'EYE': np.eye(spn_dim), 'WRONG_SIZE': np.eye(spn_dim + 1)}

    def substitute(term):
        """Fill in the operators, which need the state space dimension to build."""
        if not isinstance(term, list):
            return term
        return [stand_ins.get(item, item) if isinstance(item, str) else item for item in term]

    if isinstance(add_terms, list):
        add_terms = [substitute(term) for term in add_terms]

    with pytest.raises(ValueError, match=re.escape(message)):
        _run(spin_system, '1H', max_rank=2, add_terms=add_terms)


def test_a_sparse_operator_of_the_right_size_is_accepted():
    """The `.m`'s size test is on the operator, not on its storage class."""

    spin_system = _dipolar_pair()
    spn_dim = _spn_dim(spin_system)

    H_dense, _ = _run(spin_system, '1H', max_rank=2, add_terms=[[3.0, np.eye(spn_dim)]])
    H_sparse, _ = _run(spin_system, '1H', max_rank=2, add_terms=[[3.0, sps.eye(spn_dim, format='csc')]])

    assert _max_abs(H_sparse, H_dense) == 0.0


# ---------------------------------------------------------------------------
# A one-element tau_c is a scalar, and a dense stack of states keeps its columns
#
# MATLAB's `isscalar` is true of every 1x1 double, so a one-element tau_c is a scalar, which
# `np.isscalar` is not for a list or an ndarray. `kron(P,coil)` of an N-by-k coil is (spc_dim*N)-by-k.
# The reference values are MATLAB R2025b's, from `gridfree.m` on this input.
# ---------------------------------------------------------------------------

# fmt: off
MATLAB_COIL_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 7.500000000000001e-01+0.000000000000000e+00j,
    2.499933608050590e-01+1.839719289724256e-10j, 7.499867216101179e-01+3.679438579448513e-10j,
    2.499867211224741e-01+3.679708863324908e-10j, 7.499734422449482e-01+7.359417726649816e-10j,
    2.499800816162354e-01+5.519600697458378e-10j, 7.499601632324708e-01+1.103920139491676e-09j,
])
MATLAB_RHO_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 2.499933608050738e-01+1.839719289724365e-10j,
    2.499867211225036e-01+3.679708863325344e-10j, 2.499800816162797e-01+5.519600697459357e-10j,
    1.250000000000000e-01-2.500000000000001e-01j, 1.249966805865088e-01-2.499933607130878e-01j,
    1.249933609292227e-01-2.499867209385182e-01j, 1.249900413601000e-01-2.499800813402998e-01j,
])
# fmt: on


def _full_proton():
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


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def _stack_parameters(**extra):
    parameters = {
        'spins': ['1H'],
        'offset': [0.0],
        'verbose': 0,
        'max_rank': 2,
        'rate': 2000.0,
        'axis': [0, 0, 1],
        'tau_c': 1e-9,
    }
    parameters.update(extra)
    return parameters


def _received(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: hands back the states the context projected."""
    return {'rho0': _dense(parameters['rho0']), 'coil': _dense(parameters['coil'])}


def _keep_relaxation(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: hands back the relaxation superoperator."""
    return _dense(R)


def _multichannel(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: one trajectory per column of the coil."""
    L = H + 1j * R + 1j * K
    return evolution(spin_system, L, parameters['coil'], parameters['rho0'], 1e-5, 3, 'multichannel')


def _observable(spin_system, parameters, H, R, K):
    """Pulse sequence stand-in: one trajectory per column of rho0."""
    L = H + 1j * R + 1j * K
    return evolution(spin_system, L, parameters['coil'], parameters['rho0'], 1e-5, 3, 'observable')


def _first_rank_block(stack) -> np.ndarray:
    """kron(P,stack), with P the D[0,0,0] projector: the stack in the first block."""
    projector = np.zeros((35, 1))
    projector[0] = 1.0
    return np.kron(projector, stack)


@pytest.mark.parametrize(
    'tau_c',
    [[5e-9], np.array(5e-9), np.array([5e-9]), np.array([[5e-9]]), np.float64(5e-9)],
    ids=['list', 'zero_dimensional', 'one_dimensional', 'one_by_one', 'numpy_float'],
)
def test_a_one_element_tau_c_gives_what_the_float_gives(tau_c):
    spin_system = _full_proton()
    states = _states(spin_system)
    common = {'rho0': states['rho'], 'coil': states['coil']}
    expected = gridfree(spin_system, _keep_relaxation, _stack_parameters(tau_c=5e-9, **common), 'nmr')
    answer = gridfree(spin_system, _keep_relaxation, _stack_parameters(tau_c=tau_c, **common), 'nmr')
    assert np.abs(expected).max() > 0.0
    assert np.array_equal(answer, expected)


def test_tau_c_is_still_refused_where_the_grumble_refuses_it():
    spin_system = _full_proton()
    with pytest.raises(ValueError, match='parameters.tau_c must be positive'):
        gridfree(spin_system, _keep_relaxation, _stack_parameters(tau_c=[-5e-9]), 'nmr')
    with pytest.raises(ValueError, match='parameters.tau_c must be a scalar or a 3x3 matrix'):
        gridfree(spin_system, _keep_relaxation, _stack_parameters(tau_c=[1e-9, 2e-9]), 'nmr')
    with pytest.raises(ValueError, match='invalid correlation time specification'):
        gridfree(spin_system, _keep_relaxation, _stack_parameters(tau_c=np.ones(9) * 1e-9), 'nmr')


def test_a_coil_stack_keeps_its_columns():
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho'], coil=states['coil_stack'])
    coil = gridfree(spin_system, _received, parameters, 'nmr')['coil']
    assert coil.shape == (140, 2)
    assert np.array_equal(coil, _first_rank_block(states['coil_stack']))


def test_a_rho0_stack_keeps_its_columns():
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho_stack'], coil=states['coil'])
    rho0 = gridfree(spin_system, _received, parameters, 'nmr')['rho0']
    assert rho0.shape == (140, 2)
    assert np.array_equal(rho0, _first_rank_block(states['rho_stack']))


def test_a_coil_stack_gives_matlab_s_trajectories():
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho'], coil=states['coil_stack'])
    answer = gridfree(spin_system, _multichannel, parameters, 'nmr')
    assert np.allclose(np.asarray(answer).ravel(order='F'), MATLAB_COIL_STACK, rtol=0.0, atol=1e-11)


def test_a_rho0_stack_gives_matlab_s_trajectories():
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho_stack'], coil=states['coil'])
    answer = gridfree(spin_system, _observable, parameters, 'nmr')
    assert np.allclose(np.asarray(answer).ravel(order='F'), MATLAB_RHO_STACK, rtol=0.0, atol=1e-11)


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
def test_every_single_column_spelling_gives_the_same_column(spell):
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=spell(states['rho']), coil=spell(states['coil']))
    received = gridfree(spin_system, _received, parameters, 'nmr')
    assert np.array_equal(received['rho0'], _first_rank_block(states['rho']))
    assert np.array_equal(received['coil'], _first_rank_block(states['coil']))
