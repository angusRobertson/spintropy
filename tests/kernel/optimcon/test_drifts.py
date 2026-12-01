"""`drifts`, and why its generator-capture function is not a closure.

Target: src/spintropy/kernel/optimcon/drifts.py

`drifts.m` captures a context's evolution generators with an anonymous
function:

```matlab
gen_cap=@(varargin)varargin(3:end);
systems=context(spin_system,gen_cap,parameters,assumptions);
```

MATLAB broadcasts that value into a `parfor` without complaint. Python cannot
pickle a closure by name: a **nested** function defined inside `drifts()` would
go into `parfor`'s broadcast tuple of every context that parallelises, and
`_refuse_unpicklable` would reject the run:

    _pickle.PicklingError: Can't pickle local object
    <function drifts.<locals>.gen_cap at 0x...>

So the capture is the module-level `_gen_cap`. The tests below pin the property
that matters -- `_gen_cap` is picklable and picks the right slice -- rather
than re-running an example.

The second half pins the `.m`'s

```matlab
% Disable ensemble summation
parameters.sum_up=0;
```

MATLAB passes `parameters` by value, so that field exists only inside
`drifts.m` and the context it calls, and `drifts` writes it into a copy, never
into the CALLER's dict. `powder.py` supplies the grid-integral default only when
`'sum_up' not in parameters`, so a write into the caller's dict would make
every later `powder()` call on the same dict return one curve per orientation
instead of the powder average. The expected values are a MATLAB R2026a
measurement, taken with a hand-built struct and a context that encodes the
`sum_up` it receives into `H` (its inputs are the fixtures below):

    DRI a_caller_has_sum_up 0
    DRI a_H 1 0 0 1
    DRI a_spc_dim 1
    DRI b_caller_sum_up 1
    DRI b_H 1 0 0 1

That probe returns `R = K = 0`, so it sees `H` pass through and nothing more.
The last class pins the assembly `drifts{n}={H+1i*R+1i*K}` and the
hydrodynamics branch of `drifts.m` with upstream's own oracle fixture,
`local_context()` in `tests/kernel/test_dynamic_optimcon_remaining.m`,
and its expected values, the checks `'drifts ensemble count'` (`2`),
`'drifts first member'` (`H+3i*H`), `'drifts hydro member'` (`2*H+6i*H`) and
`'drifts spatial dimension'` (`spc_dim==2`). That suite is recorded as MATLAB
`PASS` in the test parity table.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import drifts
from spintropy.kernel.optimcon.drifts import _gen_cap


class TestTheCaptureFunctionIsPicklable:
    """The whole reason it is not a closure."""

    def test_it_round_trips_through_pickle(self):
        """A nested function raises `PicklingError` here; a module-level one does not."""

        assert pickle.loads(pickle.dumps(_gen_cap)) is _gen_cap

    def test_it_survives_the_highest_protocol_parfor_uses(self):
        """`parfor` dumps with `pickle.HIGHEST_PROTOCOL`."""

        blob = pickle.dumps(_gen_cap, protocol=pickle.HIGHEST_PROTOCOL)
        assert pickle.loads(blob) is _gen_cap

    def test_it_is_reachable_by_qualified_name(self):
        """What pickle actually stores, and what a closure cannot offer."""

        assert _gen_cap.__qualname__ == '_gen_cap'
        assert _gen_cap.__module__ == 'spintropy.kernel.optimcon.drifts'

    def test_it_is_picklable_inside_a_broadcast_TUPLE(self):
        """`parfor` pickles `(body, broadcast)`, not the function alone."""

        broadcast: tuple[object, ...] = ({'sys': {}}, _gen_cap, np.eye(2), [1.0, 2.0])
        assert pickle.loads(pickle.dumps((_gen_cap, broadcast), protocol=pickle.HIGHEST_PROTOCOL))


class TestTheCaptureFunctionTakesTheRightSlice:
    """`varargin(3:end)` is 1-based and inclusive; `args[2:]` is its Python form."""

    def test_it_drops_the_first_two_arguments(self):
        assert _gen_cap('spin_system', 'parameters', 'H', 'R', 'K') == ['H', 'R', 'K']

    def test_it_returns_a_list_not_a_tuple(self):
        """The caller indexes `systems[n][0]`, `[1]`, `[2]`, so order is the contract."""

        out = _gen_cap(None, None, 1, 2, 3)
        assert isinstance(out, list)
        assert out == [1, 2, 3]

    @pytest.mark.parametrize('extra', [0, 1, 3, 5])
    def test_it_keeps_every_generator_it_is_handed(self, extra):
        args = (None, None) + tuple(range(extra))
        assert _gen_cap(*args) == list(range(extra))

    def test_exactly_two_arguments_yields_an_empty_list(self):
        """A context that passes no generators is not an error here."""

        assert _gen_cap('spin_system', 'parameters') == []


def _recording_context(seen: list):
    """A context that records the dict it is handed and encodes its `sum_up` into `H`.

    `H = (1 + sum_up) * I`, so the returned drift reads back what the context
    saw: the identity for `sum_up == 0`, twice the identity otherwise.
    """

    def context(spin_system, gen_cap, parameters, assumptions):
        seen.append(parameters)
        H = (1 + parameters['sum_up']) * sps.eye(2, format='csc')
        zero = sps.csc_matrix((2, 2))
        return [gen_cap(spin_system, parameters, H, zero, zero)]

    return context


class TestTheCallersParametersAreLeftAlone:
    """`drifts.m` writes `sum_up=0` into its own by-value copy only, and so does `drifts`."""

    spin_system = {'bas': {'basis': np.zeros((2, 1))}}

    def test_the_callers_dict_gains_no_sum_up(self):
        """MATLAB: `isfield(par_a,'sum_up')` is 0 after the call."""

        parameters = {'marker': 1}
        drifts(self.spin_system, _recording_context([]), parameters, 'nmr')
        assert 'sum_up' not in parameters
        assert parameters == {'marker': 1}

    def test_a_callers_own_sum_up_survives_the_call(self):
        """MATLAB: `par_b.sum_up` is still 1 after the call."""

        parameters = {'sum_up': 1}
        drifts(self.spin_system, _recording_context([]), parameters, 'nmr')
        assert parameters['sum_up'] == 1

    def test_the_context_still_sees_summation_disabled(self):
        """MATLAB: the drift is `1 0 0 1` in both cases, so the context saw `sum_up == 0`."""

        for parameters in ({'marker': 1}, {'sum_up': 1}):
            seen: list = []
            drift_list, spc_dim = drifts(self.spin_system, _recording_context(seen), parameters, 'nmr')
            assert seen[0]['sum_up'] == 0
            np.testing.assert_array_equal(drift_list[0][0].toarray(), np.eye(2))
            assert spc_dim == 1

    def test_the_context_receives_the_callers_other_fields(self):
        """The copy is a copy of the caller's dict, not an empty one."""

        seen: list = []
        drifts(self.spin_system, _recording_context(seen), {'marker': 1, 'grid': 'rep_2ang_200pts_sph'}, 'nmr')
        assert seen[0]['marker'] == 1
        assert seen[0]['grid'] == 'rep_2ang_200pts_sph'

    def test_the_context_is_not_handed_the_callers_object(self):
        """Whatever a context writes into its dict -- `powder()` writes `sph_grid` -- stays inside `drifts()`."""

        seen: list = []
        parameters = {'marker': 1}
        drifts(self.spin_system, _recording_context(seen), parameters, 'nmr')
        assert seen[0] is not parameters
        seen[0]['sph_grid'] = 'written by the context'
        assert 'sph_grid' not in parameters


def _upstream_local_context(spin_system, gen_cap, parameters, assumptions):
    """Upstream's `local_context()`: `{H,R,K}` and `{2*H,R,K,[],V}` for `R=H`, `K=2*H`, `V=3*H`."""

    H = sps.csc_matrix(np.diag(np.arange(1.0, 5.0)))
    R = sps.csc_matrix(H)
    K = 2 * sps.csc_matrix(H)
    V = 3 * sps.csc_matrix(H)
    return [[H, R, K], [2 * H, R, K, None, V]]


class TestTheDriftIsAssembledFromItsGenerators:
    """The `.m`'s assembly and hydrodynamics blocks on upstream's oracle fixture, with upstream's expected values."""

    spin_system = {'bas': {'basis': sps.eye(2, format='csc')}}
    H = np.diag(np.arange(1.0, 5.0))

    def test_one_drift_per_ensemble_member(self):
        """Upstream check `'drifts ensemble count'`: `numel(drift_cells)==2`."""

        drift_list, _ = drifts(self.spin_system, _upstream_local_context, {'marker': True}, 'nmr')
        assert len(drift_list) == 2
        assert all(len(member) == 1 for member in drift_list)

    def test_the_drift_is_h_plus_i_r_plus_i_k(self):
        """Upstream check `'drifts first member'`: `H+3i*H`, at `1e-14`."""

        drift_list, _ = drifts(self.spin_system, _upstream_local_context, {'marker': True}, 'nmr')
        np.testing.assert_allclose(drift_list[0][0].toarray(), self.H + 3j * self.H, rtol=1e-14, atol=1e-14)

    def test_a_fifth_generator_is_added_as_hydrodynamics(self):
        """Upstream check `'drifts hydro member'`: `2*H+6i*H`, at `1e-14`."""

        drift_list, _ = drifts(self.spin_system, _upstream_local_context, {'marker': True}, 'nmr')
        np.testing.assert_allclose(drift_list[1][0].toarray(), 2 * self.H + 6j * self.H, rtol=1e-14, atol=1e-14)

    def test_the_classical_subspace_dimension(self):
        """Upstream check `'drifts spatial dimension'`: `spc_dim==2` for a 4x4 `H` over a 2-state basis."""

        _, spc_dim = drifts(self.spin_system, _upstream_local_context, {'marker': True}, 'nmr')
        assert spc_dim == 2
