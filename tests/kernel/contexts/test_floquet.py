"""The rotor ladder ascends, and every non-empty spherical rank is assembled.

Target: src/spintropy/kernel/contexts/floquet.py

The rotor turning generator ladder ascends, so that `floquet` and `singlerot`
realise the same spinning direction at the same `parameters.rate`. A giant-spin
system is accepted, and `2*max_int+1` Fourier slots, with
`max_int=max([int_ranks 2])`, assemble every non-empty spherical rank at
harmonic offsets -r..r.

What is asserted here:

- **The ladder ascends.** For a system with no anisotropy at all the Floquet
  matrix is `kron(I, H) + M`, so the rotor generator is readable straight off the
  diagonal blocks: consecutive blocks must differ by `+2*pi*rate`. Under a
  descending ladder the same difference is `-2*pi*rate`, so this test
  distinguishes the two and nothing else does.
- **The `max([int_ranks 2])` floor keeps the rank-2 block structure.** A rank-2
  system must still produce exactly five Fourier slots and a five-wide band.
- **Higher ranks are assembled, and each is load-bearing.** A giant-spin fixture
  carrying ranks 1, 2 and 3 is run whole and with either end removed; the
  Floquet matrix must move both times. Deleting a rank from the fixture is what a
  skipped branch would look like.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, evolution, floquet, matload, report, state

GRID = 'icos_2ang_12pts'
RATE = 1000.0
AXIS = [1, 1, 1]

# Crystal-field coefficients of spherical ranks 1, 2 and 3 for one spin-3/2 centre
RANK1 = [1e6, 2e6, 3e6]
RANK2 = [1e7, 0.0, -4.65e8, 0.0, 2e7]
RANK3 = [1e7, 0.0, 0.0, 2e7, 0.0, 0.0, 1e7]


@pytest.fixture(autouse=True)
def _isolated_cache(isolated_cache: Path) -> None:
    """Nothing here writes a cache record, but keep any that appears out of /tmp."""


def _grab(spin_system, parameters, F, R, K):
    """Pulse sequence stand-in: hands the Floquet matrix straight back."""
    return F


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if sps.issparse(matrix) else np.asarray(matrix)


def _isotropic_proton(output='hush'):
    """One proton with a scalar shielding: every rank of Q is empty."""
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H'], 'output': output}
    inter = {'zeeman': {'scalar': [5.0]}}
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
        'rate': RATE,
        'axis': AXIS,
        'grid': GRID,
        'offset': [0.0],
        'spins': [spins],
        'rho0': state(spin_system, 'Lz', spins),
        'coil': state(spin_system, 'L+', spins),
        'verbose': 0,
        'serial': True,
        'sum_up': False,
    }
    parameters.update(extra)
    assumptions = 'nmr' if spins == '1H' else 'esr'
    return floquet(spin_system, _grab, parameters, assumptions)


def test_rotor_ladder_ascends():
    """Consecutive Floquet blocks differ by +2*pi*rate, not -2*pi*rate."""

    max_rank = 3
    spin_system = _isotropic_proton()
    F = _dense(_run(spin_system, '1H', max_rank=max_rank)[0])

    spc_dim = 2 * max_rank + 1
    spn_dim = F.shape[0] // spc_dim
    step = 2 * np.pi * RATE * np.eye(spn_dim)

    for block in range(spc_dim - 1):
        lower = F[block * spn_dim : (block + 1) * spn_dim, block * spn_dim : (block + 1) * spn_dim]
        upper = F[(block + 1) * spn_dim : (block + 2) * spn_dim, (block + 1) * spn_dim : (block + 2) * spn_dim]
        assert np.allclose(upper - lower, step, rtol=0.0, atol=1e-6)

    # And the ladder is centred: the middle block carries no rotor term
    middle = F[max_rank * spn_dim : (max_rank + 1) * spn_dim, max_rank * spn_dim : (max_rank + 1) * spn_dim]
    edge = F[:spn_dim, :spn_dim]
    assert np.allclose(edge - middle, -max_rank * step, rtol=0.0, atol=1e-6)


def test_rank_two_keeps_the_five_slot_block_structure():
    """max([int_ranks 2]) floors the Fourier span, so a rank-2 system bands five wide."""

    max_rank = 4
    sys_spec = {'magnet': 14.1, 'isotopes': ['1H', '1H'], 'output': 'hush'}
    inter = {
        'zeeman': {'scalar': [5.0, -2.0]},
        'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 3.9, 0.1])],
    }
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [+1]}
    spin_system = basis(create(sys_spec, inter), bas)

    F = _dense(_run(spin_system, '1H', max_rank=max_rank)[0])
    spc_dim = 2 * max_rank + 1
    spn_dim = F.shape[0] // spc_dim

    # Nothing outside the five central rotor harmonics may be populated
    for row in range(spc_dim):
        for col in range(spc_dim):
            block = F[row * spn_dim : (row + 1) * spn_dim, col * spn_dim : (col + 1) * spn_dim]
            if abs(row - col) > 2:
                assert np.abs(block).max() == 0.0
    assert np.abs(F[:spn_dim, 2 * spn_dim : 3 * spn_dim]).max() > 0.0


def test_giant_spin_no_longer_rejected_and_every_rank_contributes():
    """Ranks 1, 2 and 3 all assemble; removing either end moves the Floquet matrix."""

    whole = _dense(_run(_giant_spin([RANK1, RANK2, RANK3]), 'E4')[0])
    no_rank_3 = _dense(_run(_giant_spin([RANK1, RANK2]), 'E4')[0])
    no_rank_1 = _dense(_run(_giant_spin([[0.0, 0.0, 0.0], RANK2, RANK3]), 'E4')[0])

    # A giant-spin guard would refuse this fixture, so merely getting an answer
    # is part of the claim
    assert whole.shape[0] > 0

    # Mutation: delete a rank from the fixture and the answer must move
    assert np.abs(whole - no_rank_3).max() > 1e6
    assert np.abs(whole - no_rank_1).max() > 1e6


def test_rank_three_widens_the_fourier_span_to_seven_slots():
    """A rank-3 interaction must populate harmonics +/-3, which five Fourier slots could not reach."""

    max_rank = 3
    F = _dense(_run(_giant_spin([RANK1, RANK2, RANK3]), 'E4', max_rank=max_rank)[0])
    spc_dim = 2 * max_rank + 1
    spn_dim = F.shape[0] // spc_dim

    corner = F[:spn_dim, 3 * spn_dim : 4 * spn_dim]
    assert np.abs(corner).max() > 0.0


def test_detected_ranks_are_reported_and_truncation_warns(capsys: pytest.CaptureFixture[str]):
    """The two report() lines say which ranks were found and when they truncate."""

    spin_system = _giant_spin([RANK1, RANK2, RANK3], output='console')
    capsys.readouterr()
    _run(spin_system, 'E4', max_rank=2)
    printed = capsys.readouterr().out

    assert 'non-empty spherical ranks in Q: 1  2  3' in printed
    assert 'WARNING - max_rank is below an interaction rank, its harmonics are truncated.' in printed


# ---------------------------------------------------------------------------
# The truncation warning tests present ranks, not the floored span
#
# The test is `any(int_ranks>parameters.max_rank)`. `max_int` is `max([int_ranks 2])`,
# which never drops below 2: the floor sizes the Fourier block extent, and read as an
# interaction rank it would make a system with no anisotropy announce truncation.
# ---------------------------------------------------------------------------


def _csa_proton(output='hush'):
    """One proton with an anisotropic shielding tensor: rank-2 content in Q."""

    sys_spec = {'magnet': 14.1, 'isotopes': ['1H'], 'output': output}
    inter = {'zeeman': {'matrix': [np.diag([10.0, 20.0, -30.0])]}}
    bas = {'formalism': 'sphten-liouv', 'approximation': 'none', 'projections': [+1]}
    return basis(create(sys_spec, inter), bas)


TRUNCATION_WARNING = 'WARNING - max_rank is below an interaction rank, its harmonics are truncated.'


def test_an_isotropic_system_below_the_floor_no_longer_warns(capsys: pytest.CaptureFixture[str]):
    """Nothing is truncated, so nothing may be reported as truncated.

    On this fixture `max_int>max_rank` would be `2>1` and fire; `any([]>1)`
    does not.
    """

    spin_system = _isotropic_proton(output='console')
    capsys.readouterr()
    _run(spin_system, '1H', max_rank=1)
    printed = capsys.readouterr().out

    # The detection loop found nothing, which is why `max_int>max_rank` would be wrong
    assert 'non-empty spherical ranks in Q:' in printed
    assert TRUNCATION_WARNING not in printed


def test_a_genuinely_truncated_rank_still_warns(capsys: pytest.CaptureFixture[str]):
    """The predicate is narrowed, not removed: rank 2 above max_rank 1 still fires."""

    spin_system = _csa_proton(output='console')
    capsys.readouterr()
    _run(spin_system, '1H', max_rank=1)
    printed = capsys.readouterr().out

    assert 'non-empty spherical ranks in Q: 2' in printed
    assert TRUNCATION_WARNING in printed


def test_the_same_system_at_a_sufficient_max_rank_is_silent(capsys: pytest.CaptureFixture[str]):
    """And the boundary is where the .m puts it: rank 2 at max_rank 2 is fine."""

    spin_system = _csa_proton(output='console')
    capsys.readouterr()
    _run(spin_system, '1H', max_rank=2)
    printed = capsys.readouterr().out

    assert TRUNCATION_WARNING not in printed


def test_the_fourier_origin_is_an_index_and_the_ladder_tracks_max_rank():
    """`max_int` says where the Fourier terms are indexed FROM, and nothing else.

    The parfor body writes content at `n - r + max_int` and reads it back at
    diagonal offset `h - max_int`, so the floor shifts both together and cannot
    reach `F` at all; its only other consumer is `D_lab2rot = [None]*max_int`,
    whose length merely has to cover `max(int_ranks)`. Raising the floor from 2
    to 5 is inert, which is why a mutation of it proves nothing about this test.

    What actually sizes `F` is
    `max_rank`, via `spc_dim = 2*max_rank + 1`, and that is what is pinned here
    -- on a system whose Q is non-empty, so the off-diagonal blocks are real.
    """

    # spn_dim comes from the un-Floqueted state, NEVER from F -- else it is circular
    spn_dim = _dense(state(_csa_proton(), 'Lz', '1H')).size
    assert spn_dim == 2

    # The block ladder is (2*max_rank+1) wide and moves when max_rank moves
    for max_rank in (1, 2, 3):
        F = _dense(_run(_csa_proton(), '1H', max_rank=max_rank)[0])
        side = (2 * max_rank + 1) * spn_dim
        assert F.shape == (side, side)


# ---------------------------------------------------------------------------
# An integral float rank runs, and a dense stack of states keeps its columns
#
# `parameters.max_rank=2` is a double in MATLAB, and `kron(P,coil)` of an N-by-k coil is (spc_dim*N)-by-k,
# so `spc_dim` must become an integer and a dense stack must keep its columns through the `kron`. The
# reference values are MATLAB R2025b's, from `floquet.m` on this input.
# ---------------------------------------------------------------------------

# fmt: off
MATLAB_COIL_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 7.500000000000000e-01+0.000000000000000e+00j,
    2.181175065387272e-01+2.793250747699822e-03j, 6.862350130774544e-01+5.586501495399645e-03j,
    1.370239552114999e-01+1.936734629805657e-02j, 5.240479104229998e-01+3.873469259611315e-02j,
    4.198468160337101e-02+5.105325732534813e-02j, 3.339693632067420e-01+1.021065146506963e-01j,
])
MATLAB_RHO_STACK = np.array([
    2.500000000000001e-01+0.000000000000000e+00j, 2.181175065387272e-01+2.793250747699824e-03j,
    1.370239552114999e-01+1.936734629805658e-02j, 4.198468160337103e-02+5.105325732534813e-02j,
    1.250000000000000e-01-2.500000000000001e-01j, 1.118520040170635e-01-2.167208811648773e-01j,
    8.787932390380652e-02-1.273402820624716e-01j, 7.204559812703365e-02-1.645805294069697e-02j,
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


def _stack_parameters(**extra):
    parameters = {
        'spins': ['1H'],
        'offset': [0.0],
        'grid': GRID,
        'verbose': 0,
        'serial': True,
        'sum_up': True,
        'max_rank': 2,
        'rate': 2000.0,
        'axis': AXIS,
    }
    parameters.update(extra)
    return parameters


def _received(spin_system, parameters, F, R, K):
    """Pulse sequence stand-in: hands back the states the context projected."""
    return {'rho0': _dense(parameters['rho0']), 'coil': _dense(parameters['coil'])}


def _multichannel(spin_system, parameters, F, R, K):
    """Pulse sequence stand-in: one trajectory per column of the coil."""
    L = F + 1j * R + 1j * K
    return evolution(spin_system, L, parameters['coil'], parameters['rho0'], 1e-5, 3, 'multichannel')


def _observable(spin_system, parameters, F, R, K):
    """Pulse sequence stand-in: one trajectory per column of rho0."""
    L = F + 1j * R + 1j * K
    return evolution(spin_system, L, parameters['coil'], parameters['rho0'], 1e-5, 3, 'observable')


def _central(stack) -> np.ndarray:
    """kron(P,stack): the stack in the central rotor block, nothing elsewhere."""
    projector = np.zeros((5, 1))
    projector[2] = 1.0
    return np.kron(projector, stack)


@pytest.mark.parametrize('rank', [2.0, np.float64(2.0), np.int64(2)])
def test_an_integral_float_rank_gives_what_the_integer_gives(rank):
    spin_system = _full_proton()
    states = _states(spin_system)
    common = {'rho0': states['rho'], 'coil': states['coil']}
    expected = floquet(spin_system, _observable, _stack_parameters(**common), 'nmr')
    answer = floquet(spin_system, _observable, _stack_parameters(max_rank=rank, **common), 'nmr')
    assert np.array_equal(answer, expected)


def test_the_caller_keeps_the_rank_it_passed():
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(max_rank=2.0, rho0=states['rho'], coil=states['coil'])
    floquet(spin_system, _observable, parameters, 'nmr')
    assert isinstance(parameters['max_rank'], float)


def test_a_fractional_rank_is_still_refused():
    spin_system = _full_proton()
    with pytest.raises(ValueError, match='max_rank must be a positive real integer'):
        floquet(spin_system, _observable, _stack_parameters(max_rank=2.5), 'nmr')


def test_a_coil_stack_keeps_its_columns():
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho'], coil=states['coil_stack'], sum_up=False)
    coil = floquet(spin_system, _received, parameters, 'nmr')[0]['coil']
    assert coil.shape == (20, 2)
    assert np.array_equal(coil, _central(states['coil_stack']))


def test_a_rho0_stack_keeps_its_columns():
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho_stack'], coil=states['coil'], sum_up=False)
    rho0 = floquet(spin_system, _received, parameters, 'nmr')[0]['rho0']
    assert rho0.shape == (20, 2)
    assert np.array_equal(rho0, _central(states['rho_stack']))


def test_a_coil_stack_gives_matlab_s_trajectories():
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho'], coil=states['coil_stack'])
    answer = floquet(spin_system, _multichannel, parameters, 'nmr')
    assert np.allclose(np.asarray(answer).ravel(order='F'), MATLAB_COIL_STACK, rtol=0.0, atol=1e-12)


def test_a_rho0_stack_gives_matlab_s_trajectories():
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho_stack'], coil=states['coil'])
    answer = floquet(spin_system, _observable, parameters, 'nmr')
    assert np.allclose(np.asarray(answer).ravel(order='F'), MATLAB_RHO_STACK, rtol=0.0, atol=1e-12)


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
    parameters = _stack_parameters(rho0=spell(states['rho']), coil=spell(states['coil']), sum_up=False)
    received = floquet(spin_system, _received, parameters, 'nmr')[0]
    assert np.array_equal(received['rho0'], _central(states['rho']))
    assert np.array_equal(received['coil'], _central(states['coil']))


class _GridLoaded(Exception):
    """Raised by the recording stand-in for matload, once the grid has been read."""


def test_the_grid_is_loaded_through_matload_as_float64_columns(monkeypatch):
    """The grid columns are doubles, as MATLAB's load returns them, and keep the stored values."""
    import importlib

    import scipy.io

    from spintropy import matload

    module = importlib.import_module('spintropy.kernel.contexts.floquet')
    loaded = []

    def recording_matload(path):
        loaded.append((path, matload(path)))
        raise _GridLoaded

    monkeypatch.setattr(module, 'matload', recording_matload)
    with pytest.raises(_GridLoaded):
        _run(_isotropic_proton(), '1H', max_rank=1)
    path, grid = loaded[0]
    stored = scipy.io.loadmat(path)
    for name in ('alphas', 'betas', 'gammas', 'weights'):
        assert grid[name].dtype == np.float64
        assert np.array_equal(grid[name], stored[name].astype(np.float64))


def test_the_grid_of_the_second_output_reaches_the_caller():
    """[answer,sph_grid]=floquet(...) returns the grid; floquet leaves it in the caller's parameters."""
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho'], coil=states['coil'])
    floquet(spin_system, _observable, parameters, 'nmr')
    assert set(parameters['sph_grid']) >= {'alphas', 'betas', 'gammas', 'weights'}


def test_the_grid_left_with_the_caller_is_the_named_file_and_follows_the_next_call():
    """The .m's second output is the structure it loaded: a later call with another grid replaces the first."""
    spin_system = _full_proton()
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho'], coil=states['coil'])
    floquet(spin_system, _observable, parameters, 'nmr')
    grid_file = Path(spin_system['sys']['root_dir'], 'kernel', 'grids', parameters['grid'])
    expected = matload(str(grid_file))
    for name in ('alphas', 'betas', 'gammas', 'weights'):
        np.testing.assert_array_equal(parameters['sph_grid'][name], expected[name])
    parameters['grid'] = 'icos_2ang_42pts'
    floquet(spin_system, _observable, parameters, 'nmr')
    assert parameters['sph_grid']['weights'].size == 42


def _raising(spin_system, parameters, F, R, K):
    raise ValueError('the sequence refused')


def test_a_report_after_a_sequence_that_raises_still_reaches_the_output():
    """The .m silences its own copy of the system, so a raise in the loop leaves the caller's able to print."""
    spin_system = _full_proton()
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho'], coil=states['coil'])
    with pytest.raises(ValueError, match='the sequence refused'):
        floquet(spin_system, _raising, parameters, 'nmr')
    report(spin_system, 'after the refusal')
    assert 'after the refusal' in sink.getvalue()


def test_no_timing_line_is_reported_after_the_orientations():
    """The .m prints no 'orientations completed in' line; its other reports are still there."""
    spin_system = _full_proton()
    sink = io.StringIO()
    spin_system['sys']['output'] = sink
    states = _states(spin_system)
    parameters = _stack_parameters(rho0=states['rho'], coil=states['coil'], verbose=1)
    floquet(spin_system, _observable, parameters, 'nmr')
    assert 'powder simulation with 12 orientations.' in sink.getvalue()
    assert 'orientations completed' not in sink.getvalue()
