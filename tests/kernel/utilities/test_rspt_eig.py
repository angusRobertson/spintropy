"""Tests for kernel/utilities/rspt_eig.py, pinning the thermal limb of its symmetry branch.

With `spin_system.bas.irrep` present, `rspt_eig.m` takes the recursive symmetry
branch, which builds `H=B*Hz+Hc; H=(H+H')/2;` at the top of its thermal limb,
so a caller asking for the fifth output without `parameters.rho0` gets the
populations `real(diag(V'*rho0*V))`, with `rho0` the thermal state of the whole
space.

Populations taken from the Boltzmann factors of the sorted energies agree with
the `.m` only for exact eigenvectors that span the whole space, so these tests
pin the two cases where they do not:

- an incomplete irrep set (`bas.sym_a1g_only`), where the `.m`'s populations
  keep the full-space partition function and sum to less than one, and
- a finite `rspt_order`, where `V` holds approximate eigenvectors and the
  projection is not the Boltzmann factor of the approximate energies.

The reference is an independent `scipy.linalg.expm(-beta*H)/trace` projected
onto the returned `V`, never the package's own `equilibrium()`. The temperature is
0.1 K so that `beta*norm(H)` is about 5 and `equilibrium()` scales and squares;
the reference computes no squaring, so the two paths differ and agree to its
chopping tolerance (measured at 5.5e-11). The incomplete-set case is also held
to an identity that uses no thermal state at all: the A1g-only populations are
the unreduced populations with the singlet level struck out.

The last tests pin the energy ordering. Without `bas.sym_fact` the energies are
sorted ascending over the whole space. With it they keep the order in which they
were computed, so each irrep block keeps its place in the direct sum and a
finite-order call keeps the basis order that `rspert` returns.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.linalg as sla

from spintropy import basis, create, operator, rspt_eig, spin

FIELD = 0.34
TEMPERATURE = 0.1
G_FREE = 2.0023
POPULATION_TOLERANCE = 1e-9


def _spin_system(g_second, bas_extra):
    """Two electrons in zeeman-hilb, with the symmetry keys in *bas_extra*."""
    sys_spec = {'magnet': FIELD, 'isotopes': ['E', 'E'], 'output': 'hush'}
    inter_spec = {'zeeman': {'scalar': [G_FREE, g_second]}, 'temperature': TEMPERATURE}
    bas_spec = {'formalism': 'zeeman-hilb', 'approximation': 'none', **bas_extra}
    return basis(create(sys_spec, inter_spec), bas_spec)


def _operators(spin_system, g_second):
    """Zeeman part at 1 T with a transverse term, Heisenberg exchange, and the observable."""
    _, gamma_e, _ = spin('E')
    Sx = [operator(spin_system, 'Lx', n) for n in range(2)]
    Sy = [operator(spin_system, 'Ly', n) for n in range(2)]
    Sz = [operator(spin_system, 'Lz', n) for n in range(2)]
    Hz = -gamma_e * (Sz[0] + (g_second / G_FREE) * Sz[1]) + 2 * np.pi * 2e8 * (Sx[0] + Sx[1])
    Hc = 2 * np.pi * 3e9 * (Sx[0] @ Sx[1] + Sy[0] @ Sy[1] + Sz[0] @ Sz[1])
    Hmw = operator(spin_system, 'Lx', 'E')
    return Hz, Hc, Hmw


def _beta(spin_system):
    """The inverse temperature in s/rad, from the spin system's own constants."""
    return spin_system['tols']['hbar'] / (spin_system['tols']['kbol'] * spin_system['rlx']['temperature'])


def _thermal_projection(spin_system, Hz, Hc, V):
    """`real(diag(V'*rho0*V))` with `rho0` the trace-normalised `expm(-beta*H)` of the full space."""
    H = (FIELD * Hz + Hc).toarray()
    H = (H + H.conj().T) / 2
    rho0 = sla.expm(-_beta(spin_system) * H)
    rho0 = rho0 / np.trace(rho0)
    return np.real(np.diag(V.conj().T @ rho0 @ V))


def _boltzmann_factors(spin_system, E):
    """Boltzmann populations of the energies: `exp(-beta*E)` normalised over `E`."""
    weights = np.exp(-_beta(spin_system) * (E - np.min(E)))
    return weights / np.sum(weights)


def test_the_fixture_irreps_are_what_the_tests_assume():
    """Guard the fixture: S2 gives a 3+1 decomposition, and A1g-only keeps the triplet alone."""
    complete = _spin_system(G_FREE, {'sym_group': ['S2'], 'sym_spins': [[0, 1]]})
    assert sorted(p['projector'].shape[1] for p in complete['bas']['irrep']) == [1, 3]
    a1g_only = _spin_system(G_FREE, {'sym_group': ['S2'], 'sym_spins': [[0, 1]], 'sym_a1g_only': 1})
    assert [p['projector'].shape for p in a1g_only['bas']['irrep']] == [(4, 3)]


def test_complete_irreps_without_rho0_project_the_full_space_thermal_state():
    """The F234 call: irreps present, five outputs, no `parameters['rho0']`."""
    spin_system = _spin_system(G_FREE, {'sym_group': ['S2'], 'sym_spins': [[0, 1]]})
    Hz, Hc, Hmw = _operators(spin_system, G_FREE)
    _, V, _, _, LP = rspt_eig(spin_system, {'rspt_order': np.inf}, Hz, Hc, Hmw, FIELD)
    assert LP.shape == (4,)
    assert np.sum(LP) == pytest.approx(1.0, abs=POPULATION_TOLERANCE)
    assert np.allclose(LP, _thermal_projection(spin_system, Hz, Hc, V), rtol=0.0, atol=POPULATION_TOLERANCE)


def test_complete_irreps_agree_with_the_unreduced_call():
    """Symmetry factorisation must not change energies or thermal populations."""
    with_irreps = _spin_system(G_FREE, {'sym_group': ['S2'], 'sym_spins': [[0, 1]]})
    without_irreps = _spin_system(G_FREE, {})
    Hz, Hc, Hmw = _operators(without_irreps, G_FREE)
    E_sym, _, _, _, LP_sym = rspt_eig(with_irreps, {'rspt_order': np.inf}, Hz, Hc, Hmw, FIELD)
    E_full, _, _, _, LP_full = rspt_eig(without_irreps, {'rspt_order': np.inf}, Hz, Hc, Hmw, FIELD)
    assert np.allclose(E_sym, E_full, rtol=1e-12, atol=0.0)
    assert np.allclose(LP_sym, LP_full, rtol=0.0, atol=POPULATION_TOLERANCE)


def test_incomplete_irrep_set_keeps_the_full_space_partition_function():
    """A1g-only populations are the full-space projection, and sum to less than one."""
    spin_system = _spin_system(G_FREE, {'sym_group': ['S2'], 'sym_spins': [[0, 1]], 'sym_a1g_only': 1})
    Hz, Hc, Hmw = _operators(spin_system, G_FREE)
    E, V, _, _, LP = rspt_eig(spin_system, {'rspt_order': np.inf}, Hz, Hc, Hmw, FIELD)
    assert LP.shape == (3,)
    assert np.allclose(LP, _thermal_projection(spin_system, Hz, Hc, V), rtol=0.0, atol=POPULATION_TOLERANCE)
    assert np.sum(LP) < 1.0 - 1e-3
    assert np.max(np.abs(LP - _boltzmann_factors(spin_system, E))) > 1e-3


def test_incomplete_irrep_set_strikes_the_singlet_from_the_unreduced_populations():
    """Identity with no thermal state: A1g-only LP == unreduced LP without the singlet level."""
    a1g_only = _spin_system(G_FREE, {'sym_group': ['S2'], 'sym_spins': [[0, 1]], 'sym_a1g_only': 1})
    without_irreps = _spin_system(G_FREE, {})
    Hz, Hc, Hmw = _operators(without_irreps, G_FREE)
    _, _, _, _, LP_a1g = rspt_eig(a1g_only, {'rspt_order': np.inf}, Hz, Hc, Hmw, FIELD)
    _, V_full, _, _, LP_full = rspt_eig(without_irreps, {'rspt_order': np.inf}, Hz, Hc, Hmw, FIELD)
    singlet = np.array([0.0, 1.0, -1.0, 0.0]) / np.sqrt(2)
    overlaps = np.abs(singlet @ V_full) ** 2
    singlet_level = int(np.argmax(overlaps))
    assert overlaps[singlet_level] == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(LP_a1g, np.delete(LP_full, singlet_level), rtol=0.0, atol=POPULATION_TOLERANCE)
    assert 1.0 - np.sum(LP_a1g) == pytest.approx(LP_full[singlet_level], abs=POPULATION_TOLERANCE)


@pytest.mark.parametrize('rspt_order', [1, 2])
def test_finite_order_populations_project_the_thermal_state_onto_approximate_vectors(rspt_order):
    """At a finite order `V'*rho0*V` is not the Boltzmann factor of the approximate energies."""
    g_second = 2.1
    spin_system = _spin_system(g_second, {})
    Hz, Hc, Hmw = _operators(spin_system, g_second)
    E, V, _, _, LP = rspt_eig(spin_system, {'rspt_order': rspt_order}, Hz, Hc, Hmw, FIELD)
    reference = _thermal_projection(spin_system, Hz, Hc, V)
    assert np.allclose(LP, reference, rtol=0.0, atol=POPULATION_TOLERANCE)
    assert np.max(np.abs(reference - _boltzmann_factors(spin_system, E))) > 1e3 * POPULATION_TOLERANCE


# Two invariant 2x2 blocks whose energy ranges overlap at 3 T: the basis order
# of the energies is (3, 1, 7, -1), and only the global sort interleaves them
BLOCK_HZ = np.diag([1.0, -1.0, 2.0, -2.0])
BLOCK_HC = np.diag([0.0, 4.0, 1.0, 5.0])
BLOCK_FIELD = 3


def _block_spin_system(with_irreps, with_sym_fact):
    """A matrix-only descriptor, with the irrep projectors and the factorisation marker as asked."""
    spin_system = {
        'bas': {'formalism': 'zeeman-hilb'},
        'tols': {'hbar': 1.054571817e-34, 'kbol': 1.380649e-23},
        'rlx': {'temperature': 298.0},
    }
    if with_irreps:
        identity = np.eye(4)
        spin_system['bas']['irrep'] = [{'projector': identity[:, 0:2]}, {'projector': identity[:, 2:4]}]
    if with_sym_fact:
        spin_system['bas']['sym_fact'] = {'irr_dimensions': np.array([2, 2])}
    return spin_system


def _block_call(spin_system, rspt_order):
    """rspt_eig on the two-block fixture, with a user rho0 so that no thermal state is built."""
    parameters = {'rspt_order': rspt_order, 'rho0': np.eye(4)}
    return rspt_eig(spin_system, parameters, BLOCK_HZ, BLOCK_HC, np.zeros((4, 4)), BLOCK_FIELD)


def test_with_sym_fact_each_irrep_block_keeps_its_place():
    """Energies ascend within each block, and the blocks stay in projector order."""
    E, V, dE, _, _ = _block_call(_block_spin_system(True, True), np.inf)
    np.testing.assert_allclose(E, [1.0, 3.0, -1.0, 7.0], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.abs(V), np.eye(4)[:, [1, 0, 3, 2]], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(dE, [-1.0, 1.0, -2.0, 2.0], rtol=0.0, atol=1e-14)


def test_without_sym_fact_the_irrep_blocks_are_sorted_together():
    """The same blocks without the marker: one ascending list over the whole space."""
    E, V, dE, _, _ = _block_call(_block_spin_system(True, False), np.inf)
    np.testing.assert_allclose(E, [-1.0, 1.0, 3.0, 7.0], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.abs(V), np.eye(4)[:, [3, 1, 0, 2]], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(dE, [-2.0, -1.0, 1.0, 2.0], rtol=0.0, atol=1e-14)


@pytest.mark.parametrize('rspt_order', [1, 2, 3, 4])
def test_with_sym_fact_a_finite_order_keeps_the_basis_order(rspt_order):
    """A diagonal Hamiltonian at a finite order: rspert's basis order, not sorted."""
    E, V, dE, _, _ = _block_call(_block_spin_system(False, True), rspt_order)
    np.testing.assert_array_equal(E, [3.0, 1.0, 7.0, -1.0])
    np.testing.assert_array_equal(np.abs(V), np.eye(4))
    np.testing.assert_array_equal(dE, [1.0, -1.0, 2.0, -2.0])


@pytest.mark.parametrize('rspt_order', [1, 2, 3, 4])
def test_without_sym_fact_a_finite_order_is_sorted(rspt_order):
    """The same call without the marker sorts the energies, and carries V and dE with them."""
    E, V, dE, _, _ = _block_call(_block_spin_system(False, False), rspt_order)
    np.testing.assert_array_equal(E, [-1.0, 1.0, 3.0, 7.0])
    np.testing.assert_array_equal(np.abs(V), np.eye(4)[:, [3, 1, 0, 2]])
    np.testing.assert_array_equal(dE, [-2.0, -1.0, 1.0, 2.0])


@pytest.mark.parametrize('rspt_order', [1, 2, 3, 4])
def test_with_sym_fact_the_irrep_recursion_does_not_sort_either(rspt_order):
    """The recursive call keeps the marker, so each block keeps rspert's basis order too."""
    E, V, dE, _, _ = _block_call(_block_spin_system(True, True), rspt_order)
    np.testing.assert_array_equal(E, [3.0, 1.0, 7.0, -1.0])
    np.testing.assert_array_equal(np.abs(V), np.eye(4))
    np.testing.assert_array_equal(dE, [1.0, -1.0, 2.0, -2.0])


def _counting_equilibrium(monkeypatch) -> list:
    """Replace the module's equilibrium() by a spy that records the shape of each Hamiltonian."""

    # The module binds the name at import, so the spy goes on the module
    module = importlib.import_module('spintropy.kernel.utilities.rspt_eig')
    real_equilibrium = module.equilibrium
    calls = []

    def counting_equilibrium(spin_system, H):
        # Record the call, then compute as usual
        calls.append(H.shape)
        return real_equilibrium(spin_system, H)

    monkeypatch.setattr(module, 'equilibrium', counting_equilibrium)
    return calls


def test_the_symmetry_recursion_runs_no_equilibrium_of_its_own(monkeypatch):
    """The .m's recursion asks for [E{n},V{n}]: one thermal state, of the whole space, on the top-level call."""
    spin_system = _spin_system(G_FREE, {'sym_group': ['S2'], 'sym_spins': [[0, 1]]})
    Hz, Hc, Hmw = _operators(spin_system, G_FREE)
    calls = _counting_equilibrium(monkeypatch)
    rspt_eig(spin_system, {'rspt_order': np.inf}, Hz, Hc, Hmw, FIELD)
    assert calls == [(4, 4)]


def test_the_symmetry_recursion_calls_a_rho0_function_once(monkeypatch):
    """A user's rho0 function is asked for the one state the top-level populations need."""
    calls = []

    def rho0_function(field, alp, bet, gam):
        # Record the call, then answer with a full-space state
        calls.append((field, alp, bet, gam))
        return np.diag([0.4, 0.3, 0.2, 0.1])

    parameters = {'rspt_order': np.inf, 'rho0': rho0_function, 'orientation': [1.0, 2.0, 3.0]}
    spin_system = _block_spin_system(True, False)
    _, _, _, _, LP = rspt_eig(spin_system, parameters, BLOCK_HZ, BLOCK_HC, np.zeros((4, 4)), BLOCK_FIELD)
    assert calls == [(BLOCK_FIELD, 1.0, 2.0, 3.0)]
    np.testing.assert_allclose(LP, [0.1, 0.3, 0.4, 0.2], rtol=0.0, atol=1e-14)


def test_a_full_space_rho0_with_irreps_gives_matlabs_populations():
    """R2025b's answer on this input: E=[-2 2], LP=[0.1 0.9]."""
    identity = np.eye(2)
    spin_system = {
        'bas': {'formalism': 'zeeman-hilb', 'irrep': [{'projector': identity[:, 0:1]}, {'projector': identity[:, 1:2]}]}
    }
    parameters = {'rspt_order': np.inf, 'rho0': np.diag([0.9, 0.1])}
    zero = np.zeros((2, 2))
    E, _, _, _, LP = rspt_eig(spin_system, parameters, np.diag([1.0, -1.0]), zero, zero, 2)
    np.testing.assert_array_equal(E, [-2.0, 2.0])
    np.testing.assert_allclose(LP, [0.1, 0.9], rtol=0.0, atol=1e-15)


def test_a_mis_sized_rho0_is_refused_as_matlab_refuses_it():
    """R2025b's five-output call raises a dimension error on a 3x3 rho0 of a 2x2 system."""
    spin_system = {'bas': {'formalism': 'zeeman-hilb'}}
    parameters = {'rspt_order': np.inf, 'rho0': np.eye(3)}
    off_diagonal = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match='matmul'):
        rspt_eig(spin_system, parameters, np.diag([1.0, -1.0]), off_diagonal, off_diagonal, 2)


def test_the_energy_derived_population_helper_is_gone():
    """Its one caller is retired with the recursion's discarded populations."""
    module = importlib.import_module('spintropy.kernel.utilities.rspt_eig')
    assert not hasattr(module, '_boltzmann_populations')


def _two_block_system_with_constants():
    """Two irreps of a 4x4 system, with what an energy-derived population would read."""
    identity = np.eye(4)
    return {
        'bas': {
            'formalism': 'zeeman-hilb',
            'irrep': [{'projector': identity[:, [0, 1]]}, {'projector': identity[:, [2, 3]]}],
        },
        'tols': {'hbar': 1.054571817e-34, 'kbol': 1.380649e-23},
        'rlx': {'temperature': 1.0},
    }


def test_a_mis_sized_rho0_is_refused_with_irreps_too():
    """V'*rho0*V has no product for a 3x3 rho0 and four-row V, whichever path gave V."""
    parameters = {'rspt_order': np.inf, 'rho0': np.eye(3)}
    zero = np.zeros((4, 4))
    with pytest.raises(ValueError, match='matmul'):
        rspt_eig(_two_block_system_with_constants(), parameters, BLOCK_HZ, BLOCK_HC, zero, BLOCK_FIELD)


def test_populations_with_irreps_are_the_diagonal_of_rho0_in_the_returned_eigenbasis():
    """An identity on the outputs: LP = diag(V'*rho0*V), summing to the trace, as V spans the space."""

    # A Hermitian rho0 with elements across the two irrep blocks
    rho0 = np.array(
        [
            [0.4, 0.1 + 0.2j, 0.0, 0.3],
            [0.1 - 0.2j, 0.3, 0.2j, 0.0],
            [0.0, -0.2j, 0.2, 0.1],
            [0.3, 0.0, 0.1, 0.1],
        ]
    )

    # A Hamiltonian that mixes within each block only
    coupling = np.zeros((4, 4))
    coupling[0, 1] = coupling[1, 0] = 0.7
    coupling[2, 3] = coupling[3, 2] = -1.1
    parameters = {'rspt_order': np.inf, 'rho0': rho0}
    zero = np.zeros((4, 4))
    E, V, _, _, LP = rspt_eig(_two_block_system_with_constants(), parameters, BLOCK_HZ, coupling, zero, BLOCK_FIELD)

    # The energies and the unitary eigenbasis of the whole Hamiltonian
    H = BLOCK_FIELD * BLOCK_HZ + coupling
    np.testing.assert_allclose(E, np.linalg.eigvalsh(H), rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(V.conj().T @ V, np.eye(4), rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(V.conj().T @ H @ V, np.diag(E), rtol=0.0, atol=1e-13)

    # The populations from those outputs alone
    np.testing.assert_allclose(LP, np.real(np.diag(V.conj().T @ rho0 @ V)), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.sum(LP), np.real(np.trace(rho0)), rtol=0.0, atol=1e-14)


def test_tied_energies_keep_their_incoming_order_and_the_vectors_follow():
    """sort(E,'ascend') is stable, so equal energies keep the order they arrived in."""

    # Forty alternating ties on the diagonal, which numpy's default sort reorders
    levels = np.tile([0.0, 1.0], 20)
    expected = np.argsort(levels, kind='stable')
    assert not np.array_equal(np.argsort(levels), expected)

    # Twenty irrep blocks of two levels each arrive at the closing sort as those alternating ties
    identity = np.eye(40)
    spin_system = _block_spin_system(False, False)
    spin_system['bas']['irrep'] = [{'projector': identity[:, 2 * n : 2 * n + 2]} for n in range(20)]
    parameters = {'rspt_order': np.inf, 'rho0': identity}
    zero = np.zeros((40, 40))
    E, V, _, _, _ = rspt_eig(spin_system, parameters, zero, np.diag(levels), zero, 1)

    # The energies ascend, and each column is the level it came from
    np.testing.assert_array_equal(E, levels[expected])
    np.testing.assert_allclose(np.abs(V), identity[:, expected], rtol=0.0, atol=1e-14)
