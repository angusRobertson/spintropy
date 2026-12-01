"""Tests for examples/nmr_stochastic/snmr_gb1.py.

snmr_gb1.m stacks six detection states side by side,

    coils=[state(spin_system,'Lx','1H')  state(spin_system,'Ly','1H')  ...
           state(spin_system,'Lx','13C') state(spin_system,'Ly','13C') ...
           state(spin_system,'Lx','15N') state(spin_system,'Ly','15N')];

an N x 6 sparse matrix, and its trajectory loop records six expectation values per
trajectory step with fids(:,n)=gather(coils'*rho).

``np.column_stack`` of the six ``scipy.sparse`` states would not build that
matrix: numpy wraps each sparse matrix as a 0-d object, so the result would be a
(1, 6) object array and ``coils.conj().T @ rho_dense`` would raise a matmul
core-dimension ValueError at the first trajectory step.

The example needs a terabyte of RAM (its own header says so), so it is run on a
four-spin stand-in instead:

- ``protein()`` returns a four-spin N-H-CA-HA fragment in place of GB1, in the same
  layout the real function returns; ``create()``, ``basis()``, ``assume()``,
  ``operator()`` and ``state()`` are the real functions, with the example's own
  basis and tolerance settings;
- ``hamiltonian()`` and ``relaxation()`` return zero matrices and
  ``equilibrium()`` a real Lz state (the real ones run parfor or are expensive);
- ``step()`` returns a fixed state with a known overlap on every coil, so every
  step after the first has a predictable row of observables;
- ``open()`` and ``pickle.dump()`` record the workspace instead of writing it,
  and the dump at the first checkpoint (step 1000) stops the run, so the
  million-step loop is not run to the end.

Coverage: SCOPE31-PARTIAL -- the coils and the observables the trajectory loop
records. The protein-scale simulation is not run anywhere.
"""

from __future__ import annotations

import contextlib
import types

import matplotlib

matplotlib.use('Agg')

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import state
from spintropy.examples.nmr_stochastic import snmr_gb1 as module

# The six coils, in the order snmr_gb1.m stacks them
_COILS = [('Lx', '1H'), ('Ly', '1H'), ('Lx', '13C'), ('Ly', '13C'), ('Lx', '15N'), ('Ly', '15N')]

# The state step() returns: a known weight on every coil
_WEIGHTS = [1.0, -2.0, 3.0, 0.5j, -1.5, 2.5 - 1.0j]

# The first checkpoint, at snmr_gb1.m's mod(n,1000)==0
_CHECKPOINT = 1000


class _StopTrajectory(Exception):
    """Raised by the stand-in pickle.dump at the first trajectory checkpoint."""


def _fragment_protein(pdb_file, bmrb_file, options):
    """An N-H-CA-HA fragment in the layout protein() returns: sys, inter, aux.

    Four spins, because the example's bas.inter_level=4 refuses fewer.
    """
    sys_spec = {'isotopes': ['15N', '1H', '13C', '1H'], 'labels': ['N', 'H', 'CA', 'HA'], 'output': 'hush'}
    inter_spec = {
        'zeeman': {'scalar': [120.0, 8.3, 55.0, 4.4]},
        'coupling': {
            'scalar': [
                [None, -92.0, -11.0, None],
                [-92.0, None, None, 7.0],
                [-11.0, None, None, 140.0],
                [None, 7.0, 140.0, None],
            ]
        },
        'coordinates': [
            np.array([0.00, 0.00, 0.00]),
            np.array([1.02, 0.00, 0.00]),
            np.array([-0.80, 1.20, 0.00]),
            np.array([-0.30, 2.10, 0.30]),
        ],
    }
    aux = {'pdb_aa_num': [1, 1, 1, 1], 'pdb_aa_typ': ['GLY', 'GLY', 'GLY', 'GLY']}
    return sys_spec, inter_spec, aux


def _zero_superoperator(spin_system):
    """A zero matrix of the basis dimension, standing in for an expensive superoperator."""
    dim = spin_system['bas']['basis'].shape[0]
    return sps.csc_matrix((dim, dim), dtype=complex)


def _stepped_state(spin_system):
    """The state the stand-in step() returns: sum of the six coil states with known weights."""
    return sum(w * state(spin_system, label, isotope) for w, (label, isotope) in zip(_WEIGHTS, _COILS))


@pytest.fixture(scope='module')
def example_run():
    """Run snmr_gb1() on a four-spin fragment up to its first checkpoint; return what it recorded."""
    record: dict = {'states': [], 'dumps': [], 'error': None, 'stepped': None, 'spin_system': None}

    def spy_state(*args):
        rho = state(*args)
        record['states'].append((args[1:], rho))
        return rho

    def fake_step(spin_system, G, rho, dt):
        if record['stepped'] is None:
            record['spin_system'] = spin_system
            record['stepped'] = _stepped_state(spin_system)
        return record['stepped']

    def fake_dump(obj, file):
        record['dumps'].append(obj)
        if 'fids' in obj and obj.get('n') == _CHECKPOINT:
            raise _StopTrajectory

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'protein', _fragment_protein)
    patch.setattr(module, 'state', spy_state)
    patch.setattr(module, 'hamiltonian', lambda spin_system: (_zero_superoperator(spin_system), None))
    patch.setattr(module, 'relaxation', _zero_superoperator)
    patch.setattr(module, 'equilibrium', lambda spin_system: 1e-5 * state(spin_system, 'Lz', 'all'))
    patch.setattr(module, 'step', fake_step)
    patch.setattr(module, 'open', lambda *args, **kwargs: contextlib.nullcontext(), raising=False)
    patch.setattr(module, 'pickle', types.SimpleNamespace(dump=fake_dump))
    try:
        module.snmr_gb1()
    except _StopTrajectory:
        pass
    except Exception as error:
        record['error'] = error
    finally:
        patch.undo()
    return record


def _workspace_with(record: dict, key: str) -> dict:
    """The one saved workspace that carries `key` (and, for fids, the first checkpoint)."""
    dumps = [d for d in record['dumps'] if key in d]
    assert len(dumps) == 1, [sorted(d) for d in record['dumps']]
    return dumps[0]


def test_the_coils_are_the_n_by_6_sparse_concatenation_of_the_six_states(example_run):
    """snmr_gb1.m builds coils=[state(...,'Lx','1H') ... state(...,'Ly','15N')] is N x 6 sparse."""
    coils = _workspace_with(example_run, 'coils')['coils']
    columns = [column for _, column in example_run['states']]
    dim = columns[0].shape[0]

    assert [args for args, _ in example_run['states']] == _COILS
    assert sps.issparse(coils), type(coils)
    assert coils.shape == (dim, 6)
    for k, column in enumerate(columns):
        assert (sps.csc_matrix(coils[:, [k]]) != column).nnz == 0


def test_the_trajectory_loop_records_six_expectation_values_per_step(example_run):
    """snmr_gb1.m records fids(:,n)=gather(coils'*rho), one row per coil, for every step.

    Step 1 sees the equilibrium state; steps 2 to 1000 see the state the
    stand-in step() returns. Each entry must be the overlap of that coil's
    state with the density matrix of that step.
    """
    assert example_run['error'] is None, repr(example_run['error'])
    checkpoint = _workspace_with(example_run, 'fids')
    fids = checkpoint['fids']
    columns = [column for _, column in example_run['states']]
    rho_eq = 1e-5 * state(example_run['spin_system'], 'Lz', 'all')
    rho_x = example_run['stepped']

    first = [(c.conj().T @ rho_eq).toarray().item() for c in columns]
    later = [(c.conj().T @ rho_x).toarray().item() for c in columns]
    assert checkpoint['n'] == _CHECKPOINT
    assert fids.shape == (6, 1000000)
    assert np.count_nonzero(later) == 6
    np.testing.assert_allclose(fids[:, 0], first, rtol=1e-12, atol=1e-20)
    np.testing.assert_allclose(fids[:, 1:_CHECKPOINT], np.tile(np.array(later)[:, None], _CHECKPOINT - 1), rtol=1e-12)
    assert not np.any(fids[:, _CHECKPOINT:])
