"""Tests for kernel/utilities/sim2liouv.py.

Target: src/spintropy/kernel/utilities/sim2liouv.py

Sixteen experiments call it as their first statement so that a `zeeman-hilb`
input becomes a `zeeman-liouv` one before their own `grumble` runs, and
`slowpass` calls it in place of an inline version of this block.

**The column-major convention is what this file is about, and it is verified
against a Hilbert-space identity rather than asserted.** `hilb2liouv` builds
`kron(1, H) - kron(H.T, 1)`, which is the column-stacking vec convention, so
the state-like parameters must be stretched with `order='F'`. The test below
computes `<coil|L|rho>` from the converted output and `tr(coil^dag [H, rho])`
directly in Hilbert space; they must agree, and a C-order flatten must not.

**The unit state is projected out of `R`, and the diagonal irrep pairs are
merged.** The two have to hold together:

- `R` is still converted with `hilb2liouv(R,'acomm')`, and then the unit state
  `U = vec(I)/norm(vec(I))` is projected out of both sides,
  `R-U*(U'*R)-(R*U)*U'+U*(U'*R*U)*U'`, which is `(1-UU')R(1-UU')`. The
  anticommutator of a Hilbert space damping matrix damps the unit state, and
  the Liouville space `damp` operator never does. For the scalar damping matrix
  `-(rate/2)*1` that `relaxation.m` builds in Hilbert space, the projected
  operator is exactly the Liouville space `-rate*(1-UU')`.
- The unit state spans every diagonal irrep pair, so the diagonal pairs are
  merged into the first subspace. Otherwise the projection would couple
  subspaces that `reduce()` evolves independently. `n_irreps^2` subspaces
  become `n_irreps^2-n_irreps+1`.

`unit_state` reads `spin_system['comp']['mults']`, so the fixture carries it.
The reference `u` below is built from `np.eye`, not from `unit_state`.

These tests are not MATLAB comparisons. The merged irrep table and the
projected R were compared with MATLAB R2026a once, on a stand-in struct, and
agreed to 0.0.

**`homodec_oper` and the cache identity.** `homodec_oper` joins the
operator-like parameters converted with `hilb2liouv(...,'comm')`, and an
existing `bas['basis_hash']` is refreshed from the rebuilt Liouville basis
table, so that `operator()` and `hamiltonian()` cannot address a Hilbert space
cache record from the converted system. A system without the key does not
gain one.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import hilb2liouv, md5_hash
from spintropy.kernel.utilities.sim2liouv import sim2liouv

HDIM = 4
ZBAS = np.array([[1, 1], [1, 2], [2, 1], [2, 2]])

# The normalised stretched unit matrix, built independently of unit_state
UNIT = np.eye(HDIM).reshape(-1, order='F') / np.sqrt(HDIM)

# The module whose report global the recorder replaces
SIM2LIOUV_MODULE = importlib.import_module('spintropy.kernel.utilities.sim2liouv')


def _hilb_system(formalism='zeeman-hilb', irreps=None, comp=True):
    """The smallest spin_system this function reads."""

    bas = {'formalism': formalism, 'basis': sps.csc_matrix(ZBAS)}
    if irreps is not None:
        bas['irrep'] = irreps
    spin_system = {'bas': bas, 'sys': {'output': 'hush'}}
    if comp:
        spin_system['comp'] = {'mults': np.array([2, 2])}
    return spin_system


def _record_reports(monkeypatch):
    """Replace the report global with a recorder of the message strings."""

    messages = []
    monkeypatch.setattr(SIM2LIOUV_MODULE, 'report', lambda _spin_system, message: messages.append(message))
    return messages


def _unit_exempt(A):
    """(1-uu')A(1-uu'), the projection written as a product, not as upstream's four terms."""

    complement = np.eye(HDIM**2) - np.outer(UNIT, UNIT.conj())
    return complement @ A @ complement


def _operators(seed=0):
    """A Hermitian H, a diagonal rho0, and a strictly off-diagonal coil."""

    rng = np.random.default_rng(seed)
    H = rng.standard_normal((HDIM, HDIM)) + 1j * rng.standard_normal((HDIM, HDIM))
    H = H + H.conj().T
    rho = np.diag([1.0, 0.0, 0.0, 0.0]).astype(complex)
    coil = np.zeros((HDIM, HDIM), dtype=complex)
    coil[0, 1] = 1.0
    return H, rho, coil


# --------------------------------------------------------------------------
# The projection, and the vectorisation convention
# --------------------------------------------------------------------------


def test_the_stretched_overlap_matches_the_hilbert_space_trace():
    """`<coil|L|rho>` must equal `tr(coil^dag [H, rho])`.

    This is the whole content of the file: it pins the vec convention against
    an identity that holds only for column stacking.
    """

    H, rho, coil = _operators()
    system, parameters, H_l, _, _ = sim2liouv(
        _hilb_system(), {'rho0': rho, 'coil': coil}, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM))
    )

    stretched = (parameters['coil'].conj().T @ (H_l @ parameters['rho0'])).item()
    hilbert = np.trace(coil.conj().T @ (H @ rho - rho @ H))
    assert np.allclose(stretched, hilbert)


def test_a_c_order_flatten_gives_a_different_answer():
    """The control: a C-order flatten gives a different answer.

    A bare `.ravel()` is C-order. For a diagonal `rho0` and an off-diagonal
    `coil` the two conventions disagree; a test that uses only `Lz` cannot
    tell them apart.
    """

    H, rho, coil = _operators()
    _, parameters, H_l, _, _ = sim2liouv(
        _hilb_system(), {'rho0': rho, 'coil': coil}, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM))
    )

    hilbert = np.trace(coil.conj().T @ (H @ rho - rho @ H))
    c_order = np.vdot(coil.reshape(-1), H_l @ rho.reshape(-1))
    assert not np.allclose(c_order, hilbert)


def test_the_generators_take_the_right_conversion_each():
    """H is a commutator, K an anticommutator, R an anticommutator with the unit state projected out."""

    H, _, _ = _operators()
    R = np.eye(HDIM) * 0.3
    K = np.eye(HDIM) * 0.7
    _, _, H_l, R_l, K_l = sim2liouv(_hilb_system(), {}, H, R, K)

    assert abs(H_l - hilb2liouv(H, 'comm')).nnz == 0
    assert abs(K_l - hilb2liouv(K, 'acomm')).nnz == 0
    np.testing.assert_allclose(R_l.toarray(), _unit_exempt(hilb2liouv(R, 'acomm').toarray()), rtol=0, atol=1e-14)


def test_a_stack_of_states_keeps_one_column_per_matrix():
    """`reshape(X,hdim^2,[])` turns a horizontal stack into a stack of vectors."""

    H, rho, coil = _operators()
    stack = np.hstack([rho, coil])
    _, parameters, _, _, _ = sim2liouv(
        _hilb_system(), {'rho0': stack}, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM))
    )

    assert parameters['rho0'].shape == (HDIM**2, 2)
    assert np.allclose(parameters['rho0'][:, 0], rho.reshape(-1, order='F'))
    assert np.allclose(parameters['rho0'][:, 1], coil.reshape(-1, order='F'))


def test_the_operator_like_parameters_become_commutators():
    """`pulse_op`, `mw_oper`, `ez_oper` and `homodec_oper` are operators, not states."""

    H, _, _ = _operators()
    ops = {'pulse_op': H, 'mw_oper': H, 'ez_oper': H, 'homodec_oper': H}
    _, parameters, _, _, _ = sim2liouv(_hilb_system(), dict(ops), H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM)))

    for name in ops:
        assert abs(parameters[name] - hilb2liouv(H, 'comm')).nnz == 0


# --------------------------------------------------------------------------
# The basis index table
# --------------------------------------------------------------------------


def test_the_basis_table_puts_the_ket_index_first_and_fastest():
    """`[repmat(zbas,[hdim 1]) kron(zbas,ones(hdim,1))]`.

    Flat index = ket + (bra-1)*hdim, which is the same column-major ordering
    the state stretching uses, and the two must agree or the table describes
    a different vector from the one it is indexing.
    """

    H, _, _ = _operators()
    system, _, _, _, _ = sim2liouv(_hilb_system(), {}, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM)))
    table = system['bas']['basis'].toarray()

    assert table.shape == (HDIM**2, 2 * ZBAS.shape[1])
    assert np.array_equal(table[:, :2], np.tile(ZBAS, (HDIM, 1)))
    assert np.array_equal(table[:, 2:], np.kron(ZBAS, np.ones((HDIM, 1), dtype=int)))

    # The ket half cycles every hdim rows, the bra half advances
    assert np.array_equal(table[0], [1, 1, 1, 1])
    assert np.array_equal(table[4], [1, 1, 1, 2])


# --------------------------------------------------------------------------
# The irrep migration
# --------------------------------------------------------------------------


def _pair(irreps, n, k):
    """kron(conj(P_n), P_k), the projector of the ordered pair (n, k)."""
    return sps.kron(irreps[n]['projector'].conj(), irreps[k]['projector'], format='csc')


def _assert_same(actual, expected):
    """Two sparse projectors with identical shape and entries."""
    assert actual.shape == expected.shape
    assert abs(actual - expected).nnz == 0


def test_the_irreps_migrate_into_merged_diagonal_and_ordered_off_diagonal_pairs():
    """Two irreps give three subspaces: [(0,0) (1,1)], then (0,1), then (1,0).

    p1 carries a 1j so that a dropped or misplaced conj changes the entries.
    """

    p0 = sps.csc_matrix(np.array([[1.0, 0], [0, 0], [0, 1.0], [0, 0]]))
    p1 = sps.csc_matrix(np.array([[0, 0], [1.0j, 0], [0, 0], [0, 1.0]]))
    irreps = [{'projector': p0, 'dimension': 2}, {'projector': p1, 'dimension': 2}]

    H, _, _ = _operators()
    system, _, _, _, _ = sim2liouv(_hilb_system(irreps=irreps), {}, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM)))
    out = system['bas']['irrep']

    assert len(out) == 3
    _assert_same(out[0]['projector'], sps.hstack([_pair(irreps, 0, 0), _pair(irreps, 1, 1)], format='csc'))
    assert out[0]['dimension'] == 8
    _assert_same(out[1]['projector'], _pair(irreps, 0, 1))
    _assert_same(out[2]['projector'], _pair(irreps, 1, 0))
    assert out[1]['dimension'] == out[2]['dimension'] == 4


def test_three_irreps_give_seven_subspaces_in_the_loop_order():
    """n outer, k inner, diagonal skipped: (0,1) (0,2) (1,0) (1,2) (2,0) (2,1).

    Dimensions 2, 1, 1 make the product d_n*d_k differ from the sum d_n+d_k
    on every off-diagonal pair.
    """

    e = np.eye(HDIM)
    p0 = sps.csc_matrix(e[:, [0, 2]])
    p1 = sps.csc_matrix(1.0j * e[:, [1]])
    p2 = sps.csc_matrix(e[:, [3]])
    irreps = [{'projector': p0, 'dimension': 2}, {'projector': p1, 'dimension': 1}, {'projector': p2, 'dimension': 1}]

    H, _, _ = _operators()
    system, _, _, _, _ = sim2liouv(_hilb_system(irreps=irreps), {}, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM)))
    out = system['bas']['irrep']

    assert len(out) == 7
    diagonal = sps.hstack([_pair(irreps, 0, 0), _pair(irreps, 1, 1), _pair(irreps, 2, 2)], format='csc')
    _assert_same(out[0]['projector'], diagonal)
    assert out[0]['dimension'] == 4 + 1 + 1
    for entry, (n, k) in enumerate([(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)], start=1):
        _assert_same(out[entry]['projector'], _pair(irreps, n, k))
        assert out[entry]['dimension'] == irreps[n]['dimension'] * irreps[k]['dimension']


def test_the_report_counts_the_merged_subspaces(monkeypatch):
    """numel(ls_irreps), which is 3 for two irreps, where n_irreps^2 said 4."""

    messages = _record_reports(monkeypatch)
    p0 = sps.csc_matrix(np.eye(HDIM)[:, [0, 2]])
    p1 = sps.csc_matrix(np.eye(HDIM)[:, [1, 3]])
    irreps = [{'projector': p0, 'dimension': 2}, {'projector': p1, 'dimension': 2}]
    H, _, _ = _operators()
    sim2liouv(_hilb_system(irreps=irreps), {}, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM)))

    assert 'Hilbert space irreps migrated into Liouville space, 3 irrep pair subspaces.' in messages


def test_the_projected_r_stays_block_diagonal_in_the_merged_table():
    """The reason upstream gives for the merge, checked on a symmetric R.

    Two irreps of a two-spin system, triplet and singlet, and a Hermitian R
    that commutes with them. The projection couples the two diagonal pairs,
    because the unit state lies in both, and the merge puts those two pairs
    in one subspace. No block across different merged subspaces is non-zero.
    """

    # Triplet and singlet in the Zeeman basis, the singlet with a phase
    root = 1.0 / np.sqrt(2.0)
    triplet = np.array([[1.0, 0, 0], [0, root, 0], [0, root, 0], [0, 0, 1.0]])
    singlet = 1.0j * np.array([[0.0], [root], [-root], [0.0]])
    irreps = [
        {'projector': sps.csc_matrix(triplet), 'dimension': 3},
        {'projector': sps.csc_matrix(singlet), 'dimension': 1},
    ]

    # A symmetry-respecting Hermitian relaxation matrix
    rng = np.random.default_rng(7)
    A = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    A = A + A.conj().T
    R = triplet @ A @ triplet.conj().T - 0.4 * singlet @ singlet.conj().T

    H, _, _ = _operators()
    system, _, _, R_l, _ = sim2liouv(_hilb_system(irreps=irreps), {}, H, R, np.zeros((HDIM, HDIM)))
    blocks = [entry['projector'].toarray() for entry in system['bas']['irrep']]
    R_l = R_l.toarray()

    # No coupling between different merged subspaces
    for i in range(len(blocks)):
        for j in range(len(blocks)):
            if i != j:
                assert np.max(np.abs(blocks[i].conj().T @ R_l @ blocks[j])) < 1e-14

    # The two diagonal pairs are coupled inside subspace 0, which is why they are merged
    triplet_pair, singlet_pair = blocks[0][:, :9], blocks[0][:, 9:]
    assert np.max(np.abs(triplet_pair.conj().T @ R_l @ singlet_pair)) > 1e-3


def test_a_system_without_irreps_gains_none():
    H, _, _ = _operators()
    system, _, _, _, _ = sim2liouv(_hilb_system(), {}, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM)))
    assert 'irrep' not in system['bas']


# --------------------------------------------------------------------------
# An existing cache identity is refreshed from the new basis table
# --------------------------------------------------------------------------


def _two_irreps():
    """Two Hilbert space irreps of the four-row stand-in basis, each of dimension two."""

    p0 = sps.csc_matrix(np.array([[1.0, 0], [0, 1.0], [0, 0], [0, 0]]))
    p1 = sps.csc_matrix(np.array([[0, 0], [0, 0], [1.0, 0], [0, 1.0]]))
    return [{'projector': p0, 'dimension': 2}, {'projector': p1, 'dimension': 2}]


@pytest.mark.parametrize('with_irreps', [False, True], ids=['no_irreps', 'two_irreps'])
@pytest.mark.parametrize('empty_r', [False, True], ids=['zero_r', 'empty_r'])
def test_an_existing_basis_hash_is_refreshed_from_the_liouville_table(with_irreps, empty_r):
    """`bas.basis_hash=md5_hash(bas.basis)` after the rebuild, when the key is present.

    basis() hashes its stored csc matrix, so the refreshed hash is of the
    stored csc matrix too. The Hilbert hash must not survive, and the caller's
    own `bas` must keep it.

    In the .m the refresh sits between the basis rebuild and the irrep
    migration, outside both `if isfield(spin_system.bas,'irrep')` and
    `if ~isempty(R)`. So it is checked with and without irreps, and with a
    zero R and an empty one.
    """

    H, _, _ = _operators()
    system_in = _hilb_system(irreps=_two_irreps() if with_irreps else None)
    system_in['bas']['basis_hash'] = md5_hash(system_in['bas']['basis'])
    hilbert_hash = system_in['bas']['basis_hash']
    R = np.array([]) if empty_r else np.zeros((HDIM, HDIM))

    system, _, _, _, _ = sim2liouv(system_in, {}, H, R, np.zeros((HDIM, HDIM)))

    # The irrep migration ran, when there were irreps to migrate
    assert ('irrep' in system['bas']) is with_irreps
    if with_irreps:
        assert len(system['bas']['irrep']) == 3

    assert system['bas']['basis_hash'] == md5_hash(system['bas']['basis'])
    assert system['bas']['basis_hash'] != hilbert_hash
    assert system_in['bas']['basis_hash'] == hilbert_hash


def test_a_missing_basis_hash_is_not_invented():
    """The refresh is guarded by `isfield(spin_system.bas,'basis_hash')`, not by `sys.enable`."""

    H, _, _ = _operators()
    system, _, _, _, _ = sim2liouv(_hilb_system(), {}, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM)))
    assert 'basis_hash' not in system['bas']


# --------------------------------------------------------------------------
# The pass-through and the formalism switch
# --------------------------------------------------------------------------


@pytest.mark.parametrize('formalism', ['sphten-liouv', 'zeeman-liouv', 'zeeman-wavef'])
def test_every_other_formalism_passes_straight_through(formalism):
    """`if strcmp(...,'zeeman-hilb')` guards the whole body."""

    H, rho, coil = _operators()
    parameters = {'rho0': rho, 'coil': coil, 'homodec_oper': H}
    system, out_pars, H_out, R_out, K_out = sim2liouv(
        _hilb_system(formalism), parameters, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM))
    )

    assert system['bas']['formalism'] == formalism
    assert H_out is H
    assert out_pars['rho0'] is rho
    assert out_pars['coil'] is coil
    assert out_pars['homodec_oper'] is H
    assert R_out.shape == (HDIM, HDIM)
    assert K_out.shape == (HDIM, HDIM)


def test_the_formalism_becomes_zeeman_liouv():
    H, _, _ = _operators()
    system, _, _, _, _ = sim2liouv(_hilb_system(), {}, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM)))
    assert system['bas']['formalism'] == 'zeeman-liouv'


def test_the_callers_structures_are_not_written_through():
    """MATLAB passes by value; `sim2liouv` must not mutate the caller's dicts."""

    H, rho, coil = _operators()
    system_in = _hilb_system()
    parameters_in = {'rho0': rho, 'coil': coil}
    sim2liouv(system_in, parameters_in, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM)))

    assert system_in['bas']['formalism'] == 'zeeman-hilb'
    assert system_in['bas']['basis'].shape == (HDIM, 2)
    assert parameters_in['rho0'] is rho
    assert parameters_in['coil'] is coil


def test_an_empty_generator_set_survives():
    """`relaxan.m` calls this with `struct()` and three empty matrices.

    The fixture has no 'comp', so reaching unit_state would raise: an empty R
    must skip the projection, as `~isempty(R)` does.
    """

    system, _, H_out, R_out, _ = sim2liouv(_hilb_system(comp=False), {}, np.array([]), np.array([]), np.array([]))

    assert system['bas']['formalism'] == 'zeeman-liouv'
    assert H_out.shape == (0, 0)
    assert R_out.shape == (0, 0)


# --------------------------------------------------------------------------
# The unit state is projected out of R (the .m's if ~isempty(R) block)
# --------------------------------------------------------------------------


def test_scalar_hilbert_damping_becomes_the_liouville_damp_operator():
    """relaxation.m's `R=R-(rate/2)*unit_oper(spin_system);` builds -(rate/2)*1 in Hilbert space;
    its `% Damp everything except unit state` block builds -rate*(1-UU') in Liouville space."""

    rate = 3.7
    H, _, _ = _operators()
    _, _, _, R_l, _ = sim2liouv(_hilb_system(), {}, H, -(rate / 2) * np.eye(HDIM), np.zeros((HDIM, HDIM)))

    damp = -rate * (np.eye(HDIM**2) - np.outer(UNIT, UNIT.conj()))
    np.testing.assert_allclose(R_l.toarray(), damp, rtol=0, atol=1e-14)


def test_a_general_hermitian_r_is_projected_on_both_sides():
    """The unit state is neither damped nor fed: R_l u = 0 and u' R_l = 0."""

    # A seeded random Hermitian relaxation matrix
    rng = np.random.default_rng(11)
    R = rng.standard_normal((HDIM, HDIM)) + 1j * rng.standard_normal((HDIM, HDIM))
    R = R + R.conj().T

    H, _, _ = _operators()
    _, _, _, R_l, _ = sim2liouv(_hilb_system(), {}, H, R, np.zeros((HDIM, HDIM)))
    R_l = R_l.toarray()

    assert np.linalg.norm(R_l @ UNIT) < 1e-12
    assert np.linalg.norm(UNIT.conj() @ R_l) < 1e-12
    np.testing.assert_allclose(R_l, R_l.conj().T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(R_l, _unit_exempt(hilb2liouv(R, 'acomm').toarray()), rtol=0, atol=1e-12)


def test_the_projected_r_stays_sparse():
    """hilb2liouv returns csc, U is a csc column, and every term keeps that."""

    H, _, _ = _operators()
    _, _, _, R_l, _ = sim2liouv(_hilb_system(), {}, H, -0.5 * np.eye(HDIM), np.zeros((HDIM, HDIM)))
    assert sps.issparse(R_l)


def test_the_exemption_is_reported_for_a_zero_but_non_empty_r(monkeypatch):
    """isempty is about the shape; a scipy sparse .size is its nnz, which is 0 here."""

    messages = _record_reports(monkeypatch)
    H, _, _ = _operators()
    sim2liouv(_hilb_system(), {}, H, np.zeros((HDIM, HDIM)), np.zeros((HDIM, HDIM)))
    assert 'unit state exempted from the projected relaxation superoperator.' in messages


def test_the_exemption_is_not_reported_for_an_empty_r(monkeypatch):
    """~isempty(R) is false, so neither the projection nor its report happens."""

    messages = _record_reports(monkeypatch)
    sim2liouv(_hilb_system(comp=False), {}, np.array([]), np.array([]), np.array([]))
    assert 'unit state exempted from the projected relaxation superoperator.' not in messages


# --------------------------------------------------------------------------
# grumble
# --------------------------------------------------------------------------


def test_an_unknown_formalism_is_refused():
    H, _, _ = _operators()
    system = _hilb_system('zeeman-nonsense')
    with pytest.raises(ValueError, match='unrecognised formalism'):
        sim2liouv(system, {}, H, H, H)


def test_a_non_dict_parameters_is_refused():
    H, _, _ = _operators()
    with pytest.raises(ValueError, match='parameters must be a structure'):
        sim2liouv(_hilb_system(), [1, 2, 3], H, H, H)


def test_a_non_numeric_generator_is_refused():
    H, _, _ = _operators()
    with pytest.raises(ValueError, match='H, R, and K must be numeric arrays'):
        sim2liouv(_hilb_system(), {}, H, 'not a matrix', H)
