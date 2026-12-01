"""Tests for examples/giant_spin/nuclear_relaxation_1.py.

Two properties of every as-written run:

- The example switches on the spin-orbit correction to the dipolar couplings:

      % Spin-orbit corrections
      % to the DD couplings
      sys.enable={'sodd'};

  With the switch on, dipolar.m replaces each point dipole tensor D by
  ddscal{row}'*D*ddscal{col}; create.m sets ddscal to g/freeg for the Dy(III)
  ion, about 0.66*I, and to eye(3)+1e-6*zeros(3) for the proton. Without the
  switch, the Dy-1H coupling that adiabatic elimination turns into the printed
  rates is about 1.5 times MATLAB's.
- The example normalises the nuclear observables with norm(Nz,2). state()
  returns a sparse column, and a sparse column sliced with slow_idx is still
  sparse, which np.linalg.norm rejects with "Improper number of dimensions to
  norm." An example that passes it the sparse slice dies there, after the
  ~10-minute orientation average, before it prints a rate.

The example is in the minutes tier and its orientation average is a parfor,
so it is not run as written. It is run with the Hamiltonian, the relaxation
superoperator and the parfor replaced: the parfor stand-in records what the
example broadcasts to it and returns what the real fold would, the
reduction applied to the initial value and a sparse 4x4 relaxation
superoperator chosen here. Everything after the orientation average then
runs for real on the example's own spin system.

Coverage: SCOPE31-PARTIAL -- the spin system, the nuclear observables and
the reporting of the rates. The orientation average itself is covered by
tests/examples/giant_spin/test_orientation_adelim_rate.py and the corpus run.
"""

from __future__ import annotations

import contextlib
import copy
import io

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import create
from spintropy.examples.giant_spin import nuclear_relaxation_1 as module

# The relaxation superoperator the orientation average hands back: full,
# complex, and with distinct entries, so that a wrong basis state or a
# missing conjugate would change the printed numbers
R_AVERAGE = -np.array(
    [
        [0.5 + 0.0j, 0.1 + 0.2j, 0.3 - 0.1j, 0.2 + 0.0j],
        [0.4 - 0.3j, 1.25 + 0.75j, 0.6 + 0.2j, 0.1 - 0.5j],
        [0.2 + 0.1j, 0.7 - 0.4j, 2.5 + 0.0j, 0.3 + 0.3j],
        [0.1 + 0.0j, 0.2 + 0.6j, 0.4 - 0.2j, 3.0 + 1.0j],
    ]
)


@pytest.fixture(scope='module')
def example_run():
    """Run nuclear_relaxation_1() with the orientation average replaced; return what it built and printed."""
    recorded: dict = {}

    def recording_create(sys, inter):
        recorded['sys'] = copy.deepcopy(sys)
        recorded['inter'] = copy.deepcopy(inter)
        return create(sys, inter)

    def recording_parfor(body, items, broadcast, reduction, initial):
        recorded['broadcast'] = broadcast
        recorded['initial'] = initial
        return reduction(initial, sps.csr_matrix(R_AVERAGE))

    def recording_hamiltonian(spin_system, *args, **kwargs):
        recorded['hamiltonian_call'] = (args, kwargs)
        return None, None

    patch = pytest.MonkeyPatch()
    patch.setattr(module, 'create', recording_create)
    patch.setattr(module, 'hamiltonian', recording_hamiltonian)
    patch.setattr(module, 'relaxation', lambda spin_system: None)
    patch.setattr(module, 'parfor', recording_parfor)
    patch.setattr(module, 'spinach_capture', lambda **outputs: recorded.update(outputs))
    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout):
            module.nuclear_relaxation_1()
    except Exception as error:
        recorded['error'] = error
    finally:
        patch.undo()
    recorded['printed'] = [line for line in stdout.getvalue().splitlines() if line.startswith('1H ')]
    recorded['spin_system'] = recorded['broadcast'][6]
    return recorded


def _dense(vector):
    """A captured observable as a flat complex array."""
    return np.asarray(vector.toarray() if sps.issparse(vector) else vector, dtype=complex).ravel()


def _printed_value(example_run, label):
    """The number on the line that starts with `label`, e.g. '1H R1:'."""
    line = next(line for line in example_run['printed'] if line.startswith(label))
    return float(line[len(label) :].split()[0])


def _dipolar_tensor(spin_system, ddscal, coordinates, row, col):
    """dipolar.m's dipole tensor for one spin pair with no PBC images: ddscal{row}'*D*ddscal{col}, trace removed."""
    tols = spin_system['tols']
    gammas = spin_system['inter']['gammas']
    distvect = np.asarray(coordinates[col], dtype=float) - np.asarray(coordinates[row], dtype=float)
    distance = np.linalg.norm(distvect)
    ort = distvect / distance
    A = 0.5 * gammas[row] * gammas[col] * tols['hbar'] * tols['mu0'] / (4 * np.pi * (distance * 1e-10) ** 3)
    D = A * (np.eye(3) - 3 * np.outer(ort, ort))
    D = ddscal[row].T @ D @ ddscal[col]
    return D - np.eye(3) * np.trace(D) / 3


def test_the_example_switches_on_the_spin_orbit_dipolar_correction(example_run):
    """The example sets sys.enable={'sodd'}, as its .m does, and create() keeps it."""
    assert example_run['sys']['enable'] == ['sodd']
    assert 'sodd' in example_run['spin_system']['sys']['enable']


@pytest.mark.parametrize('row, col', [(0, 1), (1, 0)])
def test_the_dy_proton_dipolar_tensor_carries_the_g_over_ge_scaling(example_run, row, col):
    """create.m's ddscal=g/freeg (Dy) and ddscal=eye(3)+1e-6*shift (1H), then dipolar.m's ddscal scaling."""
    spin_system = example_run['spin_system']
    inter = example_run['inter']
    freeg = spin_system['tols']['freeg']
    g_dy, shift_h = (np.asarray(m) for m in inter['zeeman']['matrix'])
    ddscal = [g_dy / freeg, np.eye(3) + 1e-6 * shift_h]

    expected = _dipolar_tensor(spin_system, ddscal, inter['coordinates'], row, col)
    unscaled = _dipolar_tensor(spin_system, [np.eye(3), np.eye(3)], inter['coordinates'], row, col)
    actual = spin_system['inter']['coupling']['matrix'][row][col]

    assert np.linalg.norm(expected - unscaled) > 0.1 * np.linalg.norm(unscaled)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10 * np.linalg.norm(expected))


def _completed(example_run):
    """Fail with the example's own exception if it did not run to the end."""
    assert 'error' not in example_run, repr(example_run.get('error'))


def test_the_hamiltonian_takes_matlabs_default_operator_type(example_run):
    """The `.m` calls `[I,Q]=hamiltonian(assume(spin_system,'labframe'))`: no operator type, so
    `hamiltonian.m` defaults it to 'comm'. Passing 'left' builds a different superoperator."""
    args, kwargs = example_run['hamiltonian_call']
    assert args == ()
    assert kwargs.get('operator_type', 'comm') == 'comm'


def test_the_example_runs_past_the_normalisation(example_run):
    """The .m's Nz=Nz/norm(Nz,2); Np=Np/norm(Np,2); runs on the sparse slices state() returns."""
    _completed(example_run)


def test_the_example_reports_all_three_rates(example_run):
    """The .m's three disp() lines, which come after the normalisation."""
    _completed(example_run)
    assert [line.split(':')[0] for line in example_run['printed']] == ['1H R1', '1H R2', '1H DFS']
    assert all(line.endswith(' Hz') for line in example_run['printed'])


@pytest.mark.parametrize('name, lm', [('Nz', 2), ('Np', 1)])
def test_the_observables_are_unit_vectors_on_one_pure_proton_state(example_run, name, lm):
    """The .m's Nz=Nz/norm(Nz,2); Np=Np/norm(Np,2); over slow_idx=1:4, the pure-1H states.

    Lz on the proton is T(1,0), linear index 2; L+ is -sqrt(2)*T(1,+1), linear
    index 1 (lin2lm.m). The Dy(III) ion sits in its unit state, index 0.
    """
    _completed(example_run)
    vector = _dense(example_run[name])
    basis = example_run['spin_system']['bas']['basis']
    rows = basis.toarray() if sps.issparse(basis) else np.asarray(basis)

    assert vector.shape == (4,)
    np.testing.assert_allclose(np.linalg.norm(vector, 2), 1.0, rtol=1e-12)
    support = np.flatnonzero(np.abs(vector) > 1e-12)
    assert support.size == 1
    assert rows[support[0]].tolist() == [0, lm]


def test_the_printed_rates_are_the_diagonal_elements_of_minus_r(example_run):
    """The .m's real(-Nz'*R*Nz), real(-Np'*R*Np), imag(-Np'*R*Np) with Nz, Np unit vectors on single states."""
    _completed(example_run)
    basis = example_run['spin_system']['bas']['basis']
    rows = (basis.toarray() if sps.issparse(basis) else np.asarray(basis))[:4].tolist()
    z, p = rows.index([0, 2]), rows.index([0, 1])

    np.testing.assert_allclose(_printed_value(example_run, '1H R1:'), np.real(-R_AVERAGE[z, z]), rtol=1e-4)
    np.testing.assert_allclose(_printed_value(example_run, '1H R2:'), np.real(-R_AVERAGE[p, p]), rtol=1e-4)
    np.testing.assert_allclose(_printed_value(example_run, '1H DFS:'), np.imag(-R_AVERAGE[p, p]), rtol=1e-4)


def test_the_printed_rates_are_the_quadratic_forms_of_the_captured_observables(example_run):
    """The .m's three printed quadratic forms as written, evaluated on the vectors the example captured."""
    _completed(example_run)
    nz, np_ = _dense(example_run['Nz']), _dense(example_run['Np'])

    np.testing.assert_allclose(_printed_value(example_run, '1H R1:'), np.real(-nz.conj() @ R_AVERAGE @ nz), rtol=1e-4)
    np.testing.assert_allclose(_printed_value(example_run, '1H R2:'), np.real(-np_.conj() @ R_AVERAGE @ np_), rtol=1e-4)
    np.testing.assert_allclose(
        _printed_value(example_run, '1H DFS:'), np.imag(-np_.conj() @ R_AVERAGE @ np_), rtol=1e-4
    )


def test_the_example_reads_its_grid_through_matload_and_not_scipy():
    """The Lebedev grid comes back as float64 columns, as MATLAB's load returns it, and loadmat is not used."""
    import inspect
    import os

    import scipy.io

    from spintropy import matload

    assert module.matload is matload
    assert 'loadmat' not in inspect.getsource(module)
    root = os.path.join(os.path.dirname(inspect.getfile(matload)), '..', 'kernel', 'grids')
    path = os.path.join(root, 'leb_2ang_rank_11.mat')
    grid = matload(path)
    stored = scipy.io.loadmat(path)
    for name in ('alphas', 'betas', 'gammas', 'weights'):
        assert grid[name].dtype == np.float64
        assert np.array_equal(grid[name], stored[name].astype(np.float64))
