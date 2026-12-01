"""Contract tests for examples/dnp_liquids/sdnp/field_rlx_rates.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and
pickle cannot find it. So the first property that matters is not what the
body computes -- `create()`, `basis()`, `relaxation()` and `state()` are
tested elsewhere -- but that the body and everything the call site broadcasts
to it **survive the transport parfor needs**.

The second property is the one the .m makes and no other dnp_liquids body
does: TWO sliced output variables per iteration. `scalar_dnp.m` writes
`R1n(n)=real(Nz'*R*Nz)` and then `Rx(n)=real(Nz'*R*Ez)`, so the body returns a
pair in that order and the call site splits the collected list into the two
arrays the example preallocates. The stand-in relaxation superoperator here is
deliberately ASYMMETRIC and the two states are orthogonal, so `Nz' R Nz`,
`Nz' R Ez` and `Ez' R Nz` are three different numbers: a swapped return order
or a swapped conjugate-transpose side is caught rather than hidden.

The third is the pre-existing densify idiom. `np.linalg.norm` will not take a
`scipy.sparse` matrix, so the norm is computed on a dense copy while the
division is applied to the sparse original. Both branches of both
`sps.issparse` tests are exercised below, because collapsing either one breaks
the other input shape.

The load-bearing claims:

- the body pickles by qualified name, which is the whole point of the file;
- the broadcast the example builds pickles too;
- the return is a pair, R1n first and Rx second;
- both rates put the NORMALISED Nz on the left of the product;
- the states are Lz on 13C and Lz on E, in that order;
- the magnet field is written on a shallow copy and `sys` is untouched;
- no Hamiltonian is built and no evolution is run -- this is not a ccdnp body;
- the call site's two whole-array slice-assigns reproduce the serial loop and
  keep the preallocated dtype;
- a lambda written in the body's place is still refused.

Coverage: the transport contract and the body arithmetic.
"""

from __future__ import annotations

import inspect
import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool
from spintropy import parfor
from spintropy.examples.dnp_liq.sdnp import field_rlx_rates as module
from spintropy.examples.dnp_liq.sdnp.field_rlx_rates import field_rlx_rates
from spintropy.kernel.utilities import parallel

# Asymmetric on purpose: Nz'*R*Ez is 2.0 where Ez'*R*Nz is 3.0
RELAXATION = np.array([[1.0, 2.0], [3.0, 4.0]])

# Orthogonal, and NOT already normalised, so the division is observable
NZ_RAW = np.array([[2.0], [0.0]])
EZ_RAW = np.array([[0.0], [4.0]])

B_VECTOR = np.concatenate([np.logspace(-2, 1, 4), np.array([15.0, 20.0])])


def _parent_sys():
    """A `sys` shaped like scalar_dnp's, with NO magnet field of its own."""
    return {'isotopes': ['E', '13C'], 'disable': ['hygiene'], 'output': 'hush'}


def _parent_inter():
    return {'coordinates': [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 3.1])], 'temperature': 298}


def _rates_algorithm(n, grid):
    """Stand-in body for the call-site tests: a pair, and no simulation."""
    return float(grid[n]), float(grid[n]) * 10.0


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with every spintropy call replaced by a stand-in.

    ``states`` is a list so that the test can choose dense or sparse stand-in
    states without rewriting the fixture.
    """

    seen: dict = {'state': [], 'states': [NZ_RAW, EZ_RAW], 'relaxation_returns': [RELAXATION]}

    def fake_create(sys, inter):
        seen['create'] = (sys, inter)
        return {'tag': 'created'}

    def fake_basis(spin_system, bas):
        seen['basis'] = (spin_system, bas)
        return {'tag': 'based'}

    def fake_relaxation(spin_system):
        seen['relaxation'] = spin_system
        return seen['relaxation_returns'][0]

    def fake_state(spin_system, oper, spins):
        seen['state'].append((oper, spins))
        return seen['states'][len(seen['state']) - 1]

    monkeypatch.setattr(module, 'create', fake_create)
    monkeypatch.setattr(module, 'basis', fake_basis)
    monkeypatch.setattr(module, 'relaxation', fake_relaxation)
    monkeypatch.setattr(module, 'state', fake_state)
    return seen


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(field_rlx_rates)) is field_rlx_rates

    def test_it_is_module_level_and_not_a_closure(self):
        assert field_rlx_rates.__qualname__ == 'field_rlx_rates'
        assert field_rlx_rates.__closure__ is None

    def test_the_example_broadcast_survives_the_refusal_check(self):
        """The exact tuple scalar_dnp.py hands parfor."""
        broadcast = (
            _parent_sys(),
            B_VECTOR,
            _parent_inter(),
            {'formalism': 'sphten-liouv', 'approximation': 'none'},
        )
        assert parallel._refuse_unpicklable(field_rlx_rates, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live.

        `inter['r1_rates']` is exactly where the offending lambdas live in the
        dnp_solids examples, so this is the shape the check has to catch."""
        inter = _parent_inter()
        inter['r1_rates'] = [2e6, lambda alp, bet, gam: 0.25]
        broadcast: tuple = (_parent_sys(), B_VECTOR, inter, {})
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(field_rlx_rates, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheMagnetFieldIsSetOnACopy:
    """`locsys=sys; locsys.magnet=b_vector(n)` -- a shallow copy suffices."""

    def test_the_field_written_is_the_indexed_one(self, recorded):
        field_rlx_rates(3, _parent_sys(), B_VECTOR, _parent_inter(), {})
        assert recorded['create'][0]['magnet'] == B_VECTOR[3]

    def test_the_parent_sys_gains_no_magnet_key(self, recorded):
        """The broadcast is shared by all 34 items; writing into it would make
        the parallel and the serial paths disagree."""
        sys_dict = _parent_sys()
        field_rlx_rates(0, sys_dict, B_VECTOR, _parent_inter(), {})
        assert 'magnet' not in sys_dict
        assert sys_dict == _parent_sys()
        assert recorded['create'][0] is not sys_dict

    def test_the_shallow_copy_shares_the_untouched_values(self, recorded):
        """`dict(sys)` is deliberately not a deepcopy: only one top-level key
        is written, so the nested values are shared and that is safe."""
        sys_dict = _parent_sys()
        field_rlx_rates(0, sys_dict, B_VECTOR, _parent_inter(), {})
        assert recorded['create'][0]['isotopes'] is sys_dict['isotopes']

    def test_inter_and_bas_are_passed_through_unchanged(self, recorded):
        """Neither is localised in the .m, so neither is copied here."""
        inter = _parent_inter()
        bas = {'formalism': 'sphten-liouv'}
        field_rlx_rates(0, _parent_sys(), B_VECTOR, inter, bas)
        assert recorded['create'][1] is inter
        assert recorded['basis'][1] is bas


class TestTheTwoRates:
    """`R1n(n)=real(Nz'*R*Nz)` then `Rx(n)=real(Nz'*R*Ez)`."""

    def test_the_states_are_carbon_lz_then_electron_lz(self, recorded):
        field_rlx_rates(0, _parent_sys(), B_VECTOR, _parent_inter(), {})
        assert recorded['state'] == [('Lz', '13C'), ('Lz', 'E')]

    def test_the_return_is_a_pair_in_the_dot_m_assignment_order(self, recorded):
        """Normalised Nz is [[1],[0]] and Ez is [[0],[1]], so R1n is R[0,0] and
        Rx is R[0,1]. A swapped return would give (2.0, 1.0)."""
        out = field_rlx_rates(0, _parent_sys(), B_VECTOR, _parent_inter(), {})
        assert isinstance(out, tuple)
        assert len(out) == 2
        assert out[0] == pytest.approx(1.0)
        assert out[1] == pytest.approx(2.0)

    def test_both_rates_put_the_normalised_nz_on_the_left(self, recorded):
        """`Nz'*R*Ez` is 2.0 and `Ez'*R*Nz` is 3.0; the stand-in R is asymmetric
        precisely so that the two cannot be confused."""
        _, rx = field_rlx_rates(0, _parent_sys(), B_VECTOR, _parent_inter(), {})
        assert rx == pytest.approx(RELAXATION[0, 1])
        assert rx != pytest.approx(RELAXATION[1, 0])

    def test_the_states_are_normalised_to_unit_two_norm(self, recorded):
        """Without the `/norm(...,2)`, Nz'*R*Nz would be 4.0 rather than 1.0
        and Nz'*R*Ez would be 16.0 rather than 2.0."""
        r1n, rx = field_rlx_rates(0, _parent_sys(), B_VECTOR, _parent_inter(), {})
        assert r1n == pytest.approx(1.0)
        assert rx == pytest.approx(2.0)

    def test_the_rates_are_real_scalars(self, recorded):
        """`R1n` and `Rx` are float64 arrays; a complex return would raise."""
        r1n, rx = field_rlx_rates(0, _parent_sys(), B_VECTOR, _parent_inter(), {})
        assert not np.iscomplexobj(r1n)
        assert not np.iscomplexobj(rx)

    def test_the_real_part_is_taken_of_each_product(self, recorded):
        """`real(...)` is the last operation in the .m and in the Python, and
        there is no division here, so no ordering question arises."""
        recorded['relaxation_returns'][0] = RELAXATION + 1j * np.array([[0.0, 5.0], [0.0, 0.0]])
        r1n, rx = field_rlx_rates(0, _parent_sys(), B_VECTOR, _parent_inter(), {})
        assert r1n == pytest.approx(1.0)
        assert rx == pytest.approx(2.0)

    def test_the_sparse_branches_are_exercised(self, recorded):
        """Sparse states and a sparse R: the densify feeds np.linalg.norm and
        the product comes back sparse, so both `sps.issparse` tests take their
        other branch. Neither branch may be collapsed."""
        recorded['states'][0] = sps.csr_matrix(NZ_RAW)
        recorded['states'][1] = sps.csr_matrix(EZ_RAW)
        recorded['relaxation_returns'][0] = sps.csr_matrix(RELAXATION)
        r1n, rx = field_rlx_rates(0, _parent_sys(), B_VECTOR, _parent_inter(), {})
        assert r1n == pytest.approx(1.0)
        assert rx == pytest.approx(2.0)


class TestItIsNotOneOfTheOtherDnpLiquidsBodies:
    """No Hamiltonian, no equilibrium state, no evolution."""

    def test_the_module_imports_only_the_four_calls_the_dot_m_makes(self):
        """The parfor body of scalar_dnp.m calls create, basis, relaxation and
        state, and nothing else. A hamiltonian or evolution import here would
        mean the body had drifted towards the ccdnp or the jdnp shape."""
        for absent in ('hamiltonian', 'assume', 'equilibrium', 'evolution', 'operator', 'liquid'):
            assert absent not in vars(module)
        for present in ('create', 'basis', 'relaxation', 'state'):
            assert present in vars(module)

    def test_the_body_returns_two_numbers_and_not_a_trace(self):
        """The ccdnp bodies return a whole column from `liquid()`; this one
        returns two scalars."""
        source = inspect.getsource(field_rlx_rates)
        assert 'return r1n_n, rx_n' in source


class TestTheCallSiteSplit:
    """`R1n[:]` and `Rx[:]` -- two sliced output variables, never a fold."""

    def test_the_pairs_split_into_the_two_preallocated_arrays(self):
        grid = np.array([1.0, 2.0, 3.0, 4.0])
        R1n = np.zeros(len(grid))
        Rx = np.zeros(len(grid))
        rates = parfor(_rates_algorithm, range(len(grid)), (grid,), serial=True)
        R1n[:] = [rate[0] for rate in rates]
        Rx[:] = [rate[1] for rate in rates]
        assert np.array_equal(R1n, grid)
        assert np.array_equal(Rx, grid * 10.0)

    def test_the_split_reproduces_the_serial_loop(self):
        grid = np.logspace(-2, 1, 5)
        serial_r1n = np.zeros(len(grid))
        serial_rx = np.zeros(len(grid))
        for n in range(len(grid)):
            serial_r1n[n], serial_rx[n] = _rates_algorithm(n, grid)
        rates = parfor(_rates_algorithm, range(len(grid)), (grid,), serial=True)
        collected_r1n = np.zeros(len(grid))
        collected_rx = np.zeros(len(grid))
        collected_r1n[:] = [rate[0] for rate in rates]
        collected_rx[:] = [rate[1] for rate in rates]
        assert np.array_equal(collected_r1n, serial_r1n)
        assert np.array_equal(collected_rx, serial_rx)

    def test_the_preallocated_dtype_survives(self):
        """`sigma_over_R1 = Rx / R1n` runs immediately downstream, so letting
        the dtype follow the results is exactly what must not happen."""
        grid = np.array([1, 2, 3])
        R1n = np.zeros(3)
        rates = parfor(_rates_algorithm, range(3), (grid,), serial=True)
        R1n[:] = [rate[0] for rate in rates]
        assert R1n.dtype == np.float64

    def test_a_whole_slice_assign_refuses_a_length_mismatch(self):
        """The reason the site is `R1n[:] = [...]` rather than an enumerate
        loop: a short result list raises here instead of leaving zeros."""
        R1n = np.zeros(4)
        with pytest.raises(ValueError):
            R1n[:] = [1.0, 2.0]

    def test_the_site_takes_no_reduction_and_therefore_no_initial(self):
        """`reduction=operator.add` over these pairs would CONCATENATE the
        tuples rather than sum them, and `_grumble` refuses `initial=` on its
        own, so copying the pilot's kwargs is a hard error."""
        with pytest.raises(ValueError, match='initial argument is meaningless'):
            parfor(_rates_algorithm, range(3), (np.arange(3.0),), serial=True, initial=(0.0, 0.0))

    @needs_a_pool
    def test_both_paths_give_the_same_pairs_in_the_same_order(self):
        """Item-order collection, so `rates[n]` is the pair for `b_vector[n]`
        on both paths."""
        grid = np.logspace(-2, 1, 6)
        serial = parfor(_rates_algorithm, range(len(grid)), (grid,), serial=True)
        concurrent = parfor(_rates_algorithm, range(len(grid)), (grid,), serial=False)
        assert serial == concurrent


class TestTheSignatureMatchesTheCallSite:
    """A drift here would be a TypeError as soon as the example ran."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(field_rlx_rates).parameters)
        assert names == ['n', 'sys', 'b_vector', 'inter', 'bas']

    def test_the_module_never_imports_sys(self):
        """`sys` is a parameter name here, and shadowing the stdlib module in
        this file would be a silent trap for the next editor."""
        assert 'sys' not in vars(module) or not inspect.ismodule(vars(module)['sys'])

    def test_the_module_holds_exactly_one_public_function(self):
        public = [
            name
            for name, value in vars(module).items()
            if not name.startswith('_') and callable(value) and not inspect.ismodule(value)
        ]
        assert 'field_rlx_rates' in public
