"""Contract tests for examples/nmr_spen/gradient_amp_intensity.py.

This module exists for one reason: a `parfor` body cannot live inside an
example, because a runner may exec an example into a bare dict that never
enters sys.modules, so a def in it has no importable qualified name and
pickle cannot find it. So the first property that matters is not what the
body computes -- `imaging()` is tested elsewhere, and conv_test is a
150-entry sweep -- but that the body and everything the call sites broadcast
to it **survive the transport parfor needs**.

One body serves two examples: conv_test.m and idosyzs_test_1.m do the same
three operations in the same order and differ only in the sequence handle,
which is already an explicit argument of `imaging()` in both texts. There is
no transform, no scaling, no normalisation and no accumulation in either body,
so there is nothing that a merge could mirror or transpose. Both
normalisations sit outside the parfor and stay at the call sites, and that is
asserted here from the source.

Two site-specific facts carry the rest of the file:

- **conv_test enters this parfor 150 times**, inside a serial grid-size loop
  and a serial stencil-size loop that rewrite `parameters` in place before
  each entry. The body must read the dict it is handed each time, and the
  parfor must stay inside both loops -- the .m puts it on the innermost.
- **idosyzs_test_1 slice-assigns into a float64 preallocation**, and that
  store refuses a per-item result that is not a scalar, as MATLAB's
  `inten(n)=...` refuses one of more than one element. So each result must
  reach the store as a scalar, and `idosyzs()` returns a 0-d array
  (`KEEP: 98e6398cc1bc092ef8f84a`), which
  tests/experiments/spen/test_idosyzs.py pins. `np.array(parfor(...))` would
  raise nothing at all and would silently change what the normalisation
  divides. Both halves are asserted.

Coverage: the transport contract, the shared-handle merge and the two
call-site forms.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import pickle

import numpy as np
import pytest
import scipy.sparse as sps

from conftest import needs_a_pool
from spintropy import idosyzs, parfor, st_ideal
from spintropy.examples.nmr_spen import gradient_amp_intensity as module
from spintropy.examples.nmr_spen.gradient_amp_intensity import gradient_amp_intensity
from spintropy.kernel.utilities import parallel

EXAMPLES = pathlib.Path(module.__file__).parent

# The two .m files whose parfor bodies this one function serves, with the
# handle each of them passes to imaging() and the array each writes into.
CALL_SITES = {
    'conv_test.py': ('st_ideal', 'intensities'),
    'idosyzs_test_1.py': ('idosyzs', 'inten'),
}

GRAD_AMPS = np.array([0.0, 0.1, 0.2, 0.3])
PARAMETERS = {'npts': 1000, 'deriv': ['period', 3], 'diff': 18e-10}
SPIN_SYSTEM = {'sys': {'output': 'hush'}}

# Per-item results that are not scalars, each of one element, which MATLAB would store as a 1x1
# and the float64 preallocation refuses: a 1-D array, and the dense and sparse forms of a 1x1 product.
NON_SCALARS = {
    'ndarray 1': np.array([2.0]),
    'ndarray 1x1': np.array([[2.0]]),
    'sparse 1x1': sps.csr_matrix(np.array([[2.0]])),
}


class _Recorder(list):
    """The calls the imaging stub saw, plus what it is told to hand back."""

    returns = 0.5


def _amplitude_algorithm(n, grad_amps):
    """Stand-in for the real body: one item, one number, no simulation."""
    return float(grad_amps[n])


@pytest.fixture
def recorded(monkeypatch):
    """Run the body with `imaging` replaced by a recorder."""

    seen = _Recorder()

    def fake_imaging(spin_system, sequence, localpar):
        seen.append((spin_system, sequence, dict(localpar)))
        return seen.returns

    monkeypatch.setattr(module, 'imaging', fake_imaging)
    return seen


def _run(n, sequence=st_ideal, parameters=None):
    """One call of the real body."""
    return gradient_amp_intensity(n, PARAMETERS if parameters is None else parameters, GRAD_AMPS, SPIN_SYSTEM, sequence)


def _parfor_call(filename):
    """The single parfor(...) Call node in one example."""
    tree = ast.parse((EXAMPLES / filename).read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'parfor'
    ]
    assert len(calls) == 1, f'{filename} should have exactly one parfor call'
    return calls[0]


def _for_depth_of_the_parfor(filename):
    """How many `for` statements enclose the parfor call in one example."""
    tree = ast.parse((EXAMPLES / filename).read_text())

    def search(node, depth):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name) and child.func.id == 'parfor':
                return depth
            found = search(child, depth + 1 if isinstance(child, ast.For) else depth)
            if found is not None:
                return found
        return None

    return search(tree, 0)


class TestTheBodyCrossesToAWorker:
    """The reason the file exists at all."""

    def test_the_body_pickles_by_name(self):
        assert pickle.loads(pickle.dumps(gradient_amp_intensity)) is gradient_amp_intensity

    def test_it_is_module_level_and_not_a_closure(self):
        """A closure would pickle nowhere; parfor refuses them by contract."""
        assert gradient_amp_intensity.__qualname__ == 'gradient_amp_intensity'
        assert gradient_amp_intensity.__closure__ is None

    @pytest.mark.parametrize('sequence', [st_ideal, idosyzs])
    def test_both_pulse_sequence_handles_pickle(self, sequence):
        """The one broadcast element that looks like it should not.

        conv_test.m and idosyzs_test_1.m already write the handle as an
        argument of imaging(), so lifting it into the broadcast is faithful --
        but only because a spintropy function pickles by qualified name.
        """
        assert pickle.loads(pickle.dumps(sequence)) is sequence

    @pytest.mark.parametrize('sequence', [st_ideal, idosyzs])
    def test_the_example_broadcast_survives_the_refusal_check(self, sequence):
        """The exact tuple each example hands parfor, minus the heavy parts."""
        broadcast = (PARAMETERS, GRAD_AMPS, SPIN_SYSTEM, sequence)
        assert parallel._refuse_unpicklable(gradient_amp_intensity, broadcast)

    def test_a_lambda_in_that_slot_is_still_refused(self):
        """Guard on the premise: the ban this module exists to satisfy is live."""
        broadcast = (PARAMETERS, GRAD_AMPS, SPIN_SYSTEM, lambda spin_system, parameters: None)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(gradient_amp_intensity, broadcast)
        assert 'functools.partial' in str(caught.value)


class TestTheBodyRoutesTheThreeStatementsAsTheDotMDoes:
    """The whole body, against a stub. Nothing physical runs."""

    def test_imaging_gets_the_spin_system_the_handle_and_the_local_copy(self, recorded):
        """.m is imaging(spin_system,@st_ideal,localpar) -- that argument order."""
        _run(2)
        spin_system, sequence, localpar = recorded[0]
        assert spin_system is SPIN_SYSTEM
        assert sequence is st_ideal
        assert localpar['g_amp'] == GRAD_AMPS[2]

    def test_the_indexed_amplitude_is_used_and_not_the_whole_array(self, recorded):
        """`localpar.g_amp=grad_amps(n)` -- item n, a scalar."""
        _run(3)
        assert recorded[0][2]['g_amp'] == GRAD_AMPS[3]
        assert np.ndim(recorded[0][2]['g_amp']) == 0

    def test_exactly_one_key_is_rebound_and_the_broadcast_is_untouched(self, recorded):
        """MATLAB's `localpar=parameters` is copy-on-write. A body that mutated
        the broadcast would corrupt conv_test's next 149 entries."""
        parameters = {'npts': 1000, 'deriv': ['period', 3]}
        before = dict(parameters)
        _run(1, parameters=parameters)
        assert parameters == before
        assert 'g_amp' not in parameters
        localpar = recorded[0][2]
        assert set(localpar) - set(parameters) == {'g_amp'}

    def test_the_copy_is_shallow(self, recorded):
        """`dict(parameters)`, not a deep copy: the nested objects are shared,
        which is what MATLAB's copy-on-write gives and what keeps the
        broadcast cheap to build."""
        parameters = {'deriv': ['period', 3]}
        _run(0, parameters=parameters)
        assert recorded[0][2]['deriv'] is parameters['deriv']

    def test_the_return_value_is_imagings_own_untouched(self, recorded):
        """No transform, no scaling, no abs, no np.real, no float(). The
        normalisations live at the call sites.

        The marker is COMPLEX on purpose. numpy hands back `self` from `.real`
        when the dtype is already real, so with a real marker an `np.real(...)`
        wrapper in the body would still satisfy `is` and this assertion would
        catch `float()` alone. The marker is complex only so that `np.real` is
        observable: `idosyzs()` returns `abs(...)`, a real value, as idosyzs.m
        does.
        """
        marker = np.array([[3.25 + 1.0j]])
        recorded.returns = marker

        # Guard on the premise: a real marker makes the assertion vacuous.
        assert np.real(marker) is not marker

        returned = _run(0)
        assert returned is marker
        assert np.iscomplexobj(returned)

    def test_only_the_sequence_handle_differs_between_the_two_sites(self, recorded):
        """The merge's whole premise, exercised rather than assumed."""
        _run(2, sequence=st_ideal)
        _run(2, sequence=idosyzs)
        first, second = recorded[0], recorded[1]
        assert (first[1], second[1]) == (st_ideal, idosyzs)
        assert first[0] is second[0]
        assert first[2] == second[2]


class TestConvTestReEntersWithAMutatedBroadcast:
    """conv_test.m rewrites `parameters` in place before each entry."""

    def test_the_body_reads_the_dict_it_is_handed_each_time(self, recorded):
        parameters = {'npts': 1000, 'deriv': ['period', 3]}
        _run(0, parameters=parameters)
        parameters['npts'] = 10000
        parameters['deriv'] = ['period', 7]
        _run(0, parameters=parameters)
        assert [call[2]['npts'] for call in recorded] == [1000, 10000]
        assert [call[2]['deriv'] for call in recorded] == [['period', 3], ['period', 7]]

    def test_two_serial_entries_see_the_mutation_between_them(self, recorded):
        """The parfor form of the same claim: the broadcast is read per call."""
        parameters = {'npts': 1000}
        parfor(gradient_amp_intensity, range(2), (parameters, GRAD_AMPS, SPIN_SYSTEM, st_ideal), serial=True)
        parameters['npts'] = 10000
        parfor(gradient_amp_intensity, range(2), (parameters, GRAD_AMPS, SPIN_SYSTEM, st_ideal), serial=True)
        assert [call[2]['npts'] for call in recorded] == [1000, 1000, 10000, 10000]

    def test_the_parfor_stays_inside_both_serial_loops(self):
        """conv_test.m puts the parfor on the innermost of three loops.
        Hoisting it would change which state each entry ships and would lose
        the per-stencil tic/toc the example prints."""
        assert _for_depth_of_the_parfor('conv_test.py') == 2
        assert _for_depth_of_the_parfor('idosyzs_test_1.py') == 0


class TestTheFloat64PreallocationRefusesANonScalar:
    """The store at idosyzs_test_1 refuses a per-item result that is not a scalar.

    `inten[:] = parfor(...)` writes into `np.zeros(len(grad_amps))`. Every
    claim here is about numpy's own assignment semantics, measured directly,
    because that is what decides whether the call site raises or silently
    produces different numbers. None of them depends on the numpy release: the
    slice store refused a `(1, 1)` and a `(1,)` array on each of the seven
    releases measured from 1.24.4 to 2.4.3 (2.1 and 2.2 were not measured), and
    a sparse 1x1 on the two measured with scipy, 2.3.2 and 2.4.2
    (`KEEP: 824715d1734a6df365d1ba`). The per-element store is not tested,
    because it does depend on the release -- silent, then a deprecation
    warning, then an error -- and the example does not store per element.
    """

    @pytest.mark.parametrize('label', sorted(NON_SCALARS))
    def test_the_slice_store_refuses_every_non_scalar(self, label):
        """The call site's `inten[:] = parfor(...)`, handed a non-scalar per item."""
        whole = np.zeros(4)
        with pytest.raises(ValueError):
            whole[:] = [NON_SCALARS[label]] * 4

    @pytest.mark.parametrize('label', sorted(NON_SCALARS))
    def test_np_array_of_the_same_results_raises_nothing(self, label):
        """Why no call site may write `arr = np.array(parfor(...))`: it takes
        the same non-scalar results without complaint and hands back an array
        of another shape or dtype, silently."""
        array = np.array([NON_SCALARS[label]] * 4)
        assert (array.dtype, array.shape) != (np.dtype(np.float64), (4,))

    @pytest.mark.filterwarnings('error::DeprecationWarning')
    def test_a_zero_dimensional_result_stores_like_a_float(self):
        """Positive control: the type `idosyzs()` returns, stored both ways.

        `idosyzs()` reduces its `(1, 1)` product with `.squeeze()`, which hands
        back a 0-d float64 array (`KEEP: 98e6398cc1bc092ef8f84a`). Four of those
        store by slice exactly as by element, raise no deprecation, and leave
        the dtype float64. This is a fact about numpy and never calls
        `idosyzs()`: the reduction itself is pinned by
        tests/experiments/spen/test_idosyzs.py, not by this test.
        """
        values = [np.array([[value]]).squeeze() for value in (1.5, 2.5, 3.5, 4.5)]

        # Premise: 0-d ndarrays, not numpy scalars and not Python floats
        assert all(type(value) is np.ndarray and value.ndim == 0 for value in values)
        assert all(value.dtype == np.float64 for value in values)

        element = np.zeros(4)
        for n, value in enumerate(values):
            element[n] = value
        whole = np.zeros(4)
        whole[:] = values
        assert np.array_equal(element, whole)
        assert np.array_equal(whole, np.array([1.5, 2.5, 3.5, 4.5]))
        assert whole.dtype == np.float64

    def test_a_scalar_result_assigns_identically_both_ways(self):
        """Positive control: at conv_test, where st_ideal returns a real
        scalar, the two forms are the same write."""
        values = [1.5, 2.5, 3.5, 4.5]
        element = np.zeros(4)
        for n, value in enumerate(values):
            element[n] = value
        whole = np.zeros(4)
        whole[:] = values
        assert np.array_equal(element, whole)
        assert whole.dtype == np.float64

    @needs_a_pool
    def test_both_paths_return_the_same_list_in_item_order(self):
        """Item-order collection, so the slice assignment means the same thing
        whichever path ran."""
        serial = parfor(_amplitude_algorithm, range(len(GRAD_AMPS)), (GRAD_AMPS,), serial=True)
        concurrent = parfor(_amplitude_algorithm, range(len(GRAD_AMPS)), (GRAD_AMPS,), serial=False)
        assert serial == concurrent

        inten = np.zeros(len(GRAD_AMPS))
        inten[:] = concurrent
        assert np.array_equal(inten, GRAD_AMPS)
        assert inten.dtype == np.float64


class TestBothCallSitesDelegateHere:
    """A site that quietly reverted to an inline loop would still pass parity
    and would silently lose the parallelism this file exists for."""

    @pytest.mark.parametrize('filename, expected', sorted(CALL_SITES.items()))
    def test_the_site_calls_parfor_with_this_body_and_its_own_handle(self, filename, expected):
        sequence, _ = expected
        call = _parfor_call(filename)
        assert isinstance(call.args[0], ast.Name) and call.args[0].id == 'gradient_amp_intensity'

        # The broadcast tuple, positionally: parameters, grad_amps,
        # spin_system, <sequence>.
        broadcast = call.args[2]
        assert isinstance(broadcast, ast.Tuple)
        assert [element.id for element in broadcast.elts] == ['parameters', 'grad_amps', 'spin_system', sequence]

    @pytest.mark.parametrize('filename', sorted(CALL_SITES))
    def test_the_site_iterates_the_whole_amplitude_list(self, filename):
        """`parfor n=1:numel(grad_amps)` in conv_test.m and
        idosyzs_test_1.m -- neither is a hard literal."""
        call = _parfor_call(filename)
        assert ast.unparse(call.args[1]) == 'range(len(grad_amps))'

    @pytest.mark.parametrize('filename', sorted(CALL_SITES))
    def test_the_site_takes_no_reduction_and_no_initial(self, filename):
        """A pure index-assign takes neither, and _grumble refuses `initial`
        without `reduction`."""
        assert not _parfor_call(filename).keywords

    @pytest.mark.parametrize('filename, expected', sorted(CALL_SITES.items()))
    def test_the_site_slice_assigns_into_its_own_preallocation(self, filename, expected):
        """Never `arr = np.array(parfor(...))`: the dtype must follow the
        preallocation, not the results."""
        _, array = expected
        source = (EXAMPLES / filename).read_text()
        assert f'{array} = np.zeros(len(grad_amps))' in source
        assert f'{array}[:] = parfor(' in source
        assert f'{array} = np.array(' not in source
        assert f'{array} = parfor(' not in source

    @pytest.mark.parametrize('filename', sorted(CALL_SITES))
    def test_the_site_no_longer_calls_imaging_itself(self, filename):
        """The body owns the simulation now; a leftover call would mean the
        loop came back."""
        source = (EXAMPLES / filename).read_text()
        assert 'imaging' not in source
        assert 'for n in range' not in source

    def test_conv_test_keeps_its_own_normalisation(self):
        """conv_test.m's normalisation is outside the parfor and must stay at the site."""
        source = (EXAMPLES / 'conv_test.py').read_text()
        assert 'sig_ints[k][s] = intensities / intensities[0]' in source

    def test_idosyzs_keeps_its_own_normalisation(self):
        """idosyzs_test_1.m's normalisation is outside the parfor and must stay at the site."""
        source = (EXAMPLES / 'idosyzs_test_1.py').read_text()
        assert 'inten = np.real(inten / inten[0])' in source


class TestTheSignatureMatchesTheCallSites:
    """A drift here would be a TypeError deep inside a 150-entry sweep."""

    def test_the_body_takes_the_item_first_then_the_broadcast(self):
        names = list(inspect.signature(gradient_amp_intensity).parameters)
        assert names == ['n', 'parameters', 'grad_amps', 'spin_system', 'sequence']

    def test_the_module_defines_exactly_one_function(self):
        """One function per distinct .m loop-body text."""
        defined = [
            name
            for name, obj in vars(module).items()
            if callable(obj) and getattr(obj, '__module__', None) == module.__name__
        ]
        assert defined == ['gradient_amp_intensity']
