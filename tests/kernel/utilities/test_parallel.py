"""Contract tests for kernel/utilities/parallel.py.

``parfor`` is the house form of a MATLAB ``parfor``: one module-level
loop body, run either in this process or across a pool, with the choice made
by the helper rather than restated at every call site. Everything the rest of
the package is allowed to assume about it is pinned here.

The load-bearing claims, and why each needs a test:

- **The two paths run the same body object.** That is the whole point of the
  motif; if a path could diverge, the duplication it replaces would be back.
- **The broadcast is pickled to the workers**, as items and results are, so
  it must be picklable and the two paths accept exactly the same inputs.
- **The body must be module-level.** A lambda or a closure happens to work
  under ``fork`` and fails under every other start method, so the check is
  unconditional.
- **Results arrive in item order**, whatever order they complete in, and the
  reduction folds them in that order — MATLAB's parfor reduction semantics.
- **No nested pools**, mirroring MATLAB, and no branding of the client
  process as a worker.

The parallel-path tests spawn at most four short-lived processes each, so
they are safe on a shared machine. They skip rather than pass silently when
the machine cannot run them: a green tick from a serial fallback would be a
lie about the thing under test.

Coverage: FULL for the public surface — ``parfor``,
``is_serial`` and ``mark_as_worker``.
"""

from __future__ import annotations

import ast
import gc
import importlib
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
import tomllib
import types
import warnings
import weakref
from pathlib import Path

import numpy as np
import pytest
import threadpoolctl

# The parallel path needs a real pool, and a serial fallback would pass these tests without exercising
# anything; the guard lives in tests/conftest.py so there is one definition in the tree
from conftest import needs_a_pool
from spintropy import parfor, poolsize
from spintropy.kernel.backend._numpy_backend import NumpyBackend
from spintropy.kernel.utilities import parallel

# The module of poolsize(), which holds the worker count create() asked for and reads the CPUs
POOLSIZE_MODULE = importlib.import_module('spintropy.kernel.utilities.poolsize')


# --- Loop bodies, module-level as the contract requires ---


def _double_algorithm(n):
    """Smallest possible body: no broadcast variables."""
    return 2 * n


def _index_algorithm(n, values, offset):
    """Index the broadcast variables by the loop item, as the .m source does."""
    return values[n] + offset


def _filter_keys():
    """This process's warning filters, in a form two processes can compare.

    The replay goes through `filterwarnings`, which compiles the two patterns.
    """
    return [
        (
            action,
            getattr(message, 'pattern', message) or None,
            category,
            getattr(module, 'pattern', module) or None,
            lineno,
        )
        for action, message, category, module, lineno in warnings.filters
    ]


def _warning_probe(n):
    """Does the client's warning switch actually hold in this worker?

    Deliberately raises rather than recording: `catch_warnings(record=True)`
    installs `simplefilter('always')` of its own, which would mask whichever
    filter this is asking about.
    """
    import warnings

    try:
        warnings.warn('probe', UserWarning)
    except UserWarning:
        return (_filter_keys(), 'raised')
    return (_filter_keys(), 'passed')


def _report_worker_filters(n):
    """Report this worker's pid, its filter count and the action and category of its first filter."""
    time.sleep(0.01)
    first_filter = warnings.filters[0]
    return (os.getpid(), len(warnings.filters), (first_filter[0], first_filter[2]))


def _warn_and_list_registry(n, text):
    """Warn once from this line, and list the messages this module's warning registry still holds."""
    time.sleep(0.01)
    warnings.warn(text, UserWarning)
    registry = globals().get('__warningregistry__', {})
    return sorted(key[0] for key in registry if isinstance(key, tuple))


def _warn_and_return(n):
    """Warn from inside the loop, and return the item if the warning did not raise."""
    warnings.warn('from the loop', UserWarning)
    return n


def _count_warnings_shown(n):
    """Warn once, and count what the warnings machinery showed, through the hook it shows them with."""
    shown = []
    original_hook = warnings.showwarning
    warnings.showwarning = lambda *arguments, **keywords: shown.append(arguments[0])
    try:
        warnings.warn('shown or not', UserWarning)
    finally:
        warnings.showwarning = original_hook
    return len(shown)


def _pid_algorithm(n):
    """Report which process ran this item."""
    return os.getpid()


def _call_algorithm(n, function):
    """Call a broadcast callable -- the lambdas-in-parameters case."""
    return function(n)


def _square(n):
    """A broadcastable callable: module-level, so it pickles by name.

    The shape every example lambda has to be rewritten into.
    """
    return n * n


# Stand-ins for the three library shapes the refusal has to give advice on, here rather than imported so the
# expected text stays readable; their parameter NAMES are load-bearing, since the advice reads them off the
# callee's signature to compose the keyword bind and the adapter
def _clamp(reference, lo, hi):
    """Free parameters arrive last: `partial(_clamp, reference)` is exact."""
    return (reference, lo, hi)


def _distort(waveform, strength, n_outputs=1):
    """The spf/szf/amp_tanh shape: one leading free parameter, fixed after."""
    return (waveform, strength, n_outputs)


def _rate(field, temperature, angle):
    """The r1n_dnp shape: the caller supplies three angles, this takes one."""
    return (field, temperature, angle)


# Local twins, with their real signatures, of the five library functions the examples call; twins rather than
# the real imports, so that the expected advice strings stay literal and a signature change upstream fails
# here rather than silently changing a suggestion
def _r1n_dnp(B0, T, g, T1e, T1n_bulk, r, bet):
    """etc/textbook/r1n_dnp.py"""
    return (B0, T, g, T1e, T1n_bulk, r, bet)


def _spf(w, p, n_outputs=1):
    """kernel/optimcon/distortions/spf.py"""
    return (w, p, n_outputs)


def _szf(w, z, n_outputs=1):
    """kernel/optimcon/distortions/szf.py"""
    return (w, z, n_outputs)


def _amp_root(w, sat_lvls, s, n_outputs=1):
    """kernel/optimcon/distortions/amp_root.py"""
    return (w, sat_lvls, s, n_outputs)


def _amp_tanh(w, sat_lvls, n_outputs=1):
    """kernel/optimcon/distortions/amp_tanh.py"""
    return (w, sat_lvls, n_outputs)


def _correlation(spin_system, rho, orders, spins='all'):
    """kernel/correlation.py"""
    return (spin_system, rho, orders, spins)


def _slow_head_algorithm(n):
    """Make item zero finish last, so completion order differs from item order."""
    if n == 0:
        time.sleep(0.3)
    return n


def _mutate_algorithm(n, box):
    """Append to a broadcast list, so the parent can be checked for damage."""
    box.append(n)
    return len(box)


def _worker_flag_algorithm(n):
    """Report whether this process considers itself a parallel worker."""
    return os.environ.get('SPINTROPY_WORKER', '0')


def _nested_algorithm(n):
    """A body that itself calls parfor -- MATLAB runs the inner one serially."""
    return parfor(_pid_algorithm, range(4))


def _poolsize_algorithm(n):
    """How wide a pool a worker thinks it could build."""
    from spintropy import poolsize

    return poolsize()


def _raise_algorithm(n):
    """A body that fails, leaving the pool holding the rest of the items."""
    raise ValueError('body failure')


def _slow_algorithm(n):
    """Slow enough that a worker can be killed with items still in flight."""
    time.sleep(0.5)
    return n


def _tag_algorithm(n, tag):
    """Report which broadcast the worker was holding when this item ran."""
    return (n, tag)


def _first_element_algorithm(n, values):
    """Read one broadcast element, so a client-side mutation of it is visible."""
    return float(values[0])


class BadCtorError(Exception):
    """An exception whose constructor cannot be re-run from its pickled args.

    ``BaseException.__reduce__`` returns ``(cls, self.args)``, and ``args``
    here is the single string ``super().__init__`` was given -- so rebuilding
    it in the client raises ``TypeError`` inside the pool's result-handler
    thread and kills it. Not exotic: any exception that takes more than one
    argument and does not store them in ``args`` has this shape.
    """

    def __init__(self, first, second):
        super().__init__(f'{first} {second}')
        self.first, self.second = first, second


def _bad_ctor_algorithm(n):
    """Kill the result-handler thread, the way a real exception class can."""
    raise BadCtorError('first', 'second')


_REPO_ROOT = Path(__file__).resolve().parents[3]

#: Every backend in this stack that reads a thread count from the environment.
_THREAD_VARS = (
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
)


def _run_script(tmp_path, source, *, args=(), env=None, unset=(), timeout=120):
    """Run a script in a fresh interpreter and return (returncode, output).

    BLAS is pinned by default, because most callers here are testing something
    else and a wide BLAS under a pool is slow and noisy. ``unset`` is for the
    one caller that is testing precisely what happens without it.
    """
    script = tmp_path / 'case.py'
    script.write_text(source)
    environment = dict(os.environ)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        environment[name] = '1'
    environment.update(env or {})
    for name in unset:
        environment.pop(name, None)
    finished = subprocess.run(
        [sys.executable, *args, str(script)],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=environment,
        cwd=_REPO_ROOT,
    )
    return finished.returncode, finished.stdout + finished.stderr


class TestTheTwoPathsAgree:
    """The same body object, run either way, gives the same answer."""

    def test_serial_path_returns_body_outputs_in_order(self):
        assert parfor(_double_algorithm, range(5), serial=True) == [0, 2, 4, 6, 8]

    @needs_a_pool
    def test_parallel_path_agrees_with_the_serial_path(self):
        values = [10, 20, 30, 40]
        serial = parfor(_index_algorithm, range(4), (values, 7), serial=True)
        concurrent = parfor(_index_algorithm, range(4), (values, 7), serial=False)
        assert serial == concurrent == [17, 27, 37, 47]

    @needs_a_pool
    def test_the_parallel_path_really_forks(self):
        """Guard against the whole suite passing on a silent serial fallback.

        Asserts only that the body ran somewhere other than here. How many
        distinct workers picked up four trivial items is the executor's
        scheduling decision, not a contract of parfor(): on a two-core mask
        one worker routinely drains the queue before the other starts, so
        `len(set(pids)) > 1` would fail two runs in three.
        """
        pids = parfor(_pid_algorithm, range(4), serial=False)
        assert os.getpid() not in pids
        assert len(set(pids)) <= min(poolsize(), 4)

    def test_gate_false_forces_this_process(self):
        pids = parfor(_pid_algorithm, range(4), serial=True)
        assert set(pids) == {os.getpid()}

    @needs_a_pool
    def test_serial_when_the_environment_says_so(self, monkeypatch):
        """Only a machine that *could* fork can prove the switch suppresses it.

        The guard is evaluated at collection, before the monkeypatch: it
        asserts a pool is reachable here, and the body then shows the
        environment variable overrides it. Where no pool exists anyway the
        assertion holds for the wrong reason, so a skip is the honest verdict.
        """
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        pids = parfor(_pid_algorithm, range(4), serial=False)
        assert set(pids) == {os.getpid()}

    def test_a_single_item_is_not_worth_a_pool(self):
        assert parfor(_pid_algorithm, [0], serial=False) == [os.getpid()]

    def test_no_items_is_not_an_error(self):
        assert parfor(_double_algorithm, [], serial=False) == []


class TestOrdering:
    """Item order, not completion order — and the fold follows it."""

    @needs_a_pool
    def test_results_come_back_in_item_order(self):
        """Item zero finishes last; it must still be first in the list."""
        assert parfor(_slow_head_algorithm, range(4), serial=False) == [0, 1, 2, 3]

    @needs_a_pool
    def test_the_fold_is_in_item_order_not_completion_order(self):
        """A non-commutative reduction detects any reordering."""
        got = parfor(_slow_head_algorithm, range(4), serial=False, reduction=lambda a, b: str(a) + str(b))
        assert got == '0123'


class TestUnpicklableBroadcastIsRefused:
    """The broadcast is pickled to the workers, so it must be picklable.

    The pool is per session and cannot re-run its initializer, so the payload
    travels by pickle and the two paths accept exactly the same inputs.
    """

    @needs_a_pool
    def test_an_unpicklable_broadcast_is_refused_by_name(self):
        """The examples' lambdas-in-inter['r1_rates'] case, in miniature."""
        with pytest.raises(ValueError, match='must be picklable'):
            parfor(_call_algorithm, range(4), (lambda n: n * n,), serial=False)

    @needs_a_pool
    def test_the_refusal_names_the_offending_path(self):
        """A bare 'it failed' is useless when the tuple is a whole spin_system."""
        payload = ({'rlx': {'r1_rates': [1e3, lambda a, b, c: a]}},)
        with pytest.raises(ValueError) as caught:
            parfor(_call_algorithm, range(4), payload, serial=False)
        assert "broadcast[0]['rlx']['r1_rates'][1]" in str(caught.value)

    def test_a_picklable_callable_is_accepted(self):
        """The form the refusal asks for: a module-level function pickles by name."""
        assert parfor(_call_algorithm, range(4), (_square,), serial=True) == [0, 1, 4, 9]

    @needs_a_pool
    def test_a_body_mutating_broadcast_does_not_reach_the_parent(self):
        """Each worker unpickles its own copy; the docstring forbids relying on this."""
        box: list = []
        parfor(_mutate_algorithm, range(4), (box,), serial=False)
        assert box == []


class TestTheRefusalTeachesTheFix:
    """A refusal that only says 'no' costs the reader the same hour twice.

    The error should identify the lambda and compose the ``functools.partial``
    that replaces it. Every case below is a shape that actually occurred in the
    examples, so these are tests on real inputs rather than on invented ones.

    They call ``_refuse_unpicklable`` directly instead of going through
    ``parfor(serial=False)``, so they run on every machine: a pool-gated test
    would be silently skipped exactly where the advice matters most.
    """

    def test_the_offender_is_named_by_path_and_shown_as_written(self):
        payload = ({'rlx': {'r1_rates': [1e3, lambda alp, bet, gam: max(alp, bet, gam)]}},)
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(_call_algorithm, payload)
        message = str(caught.value)

        assert "broadcast[0]['rlx']['r1_rates'][1]" in message
        assert 'lambda alp, bet, gam: max(alp, bet, gam)' in message

    def test_a_trailing_run_of_parameters_becomes_a_straight_bind(self):
        """`lambda lo, hi: f(fixed, lo, hi)` -> `partial(f, fixed)`."""
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(_call_algorithm, (lambda lo, hi: _clamp('fixed', lo, hi),))

        assert "partial(_clamp, 'fixed')" in str(caught.value)

    def test_a_leading_parameter_becomes_a_keyword_bind(self):
        """The `control['distortion']` shape: `partial(spf, p=0.2)`."""
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(_call_algorithm, (lambda w, **kw: _distort(w, 0.2, **kw),))

        assert 'partial(_distort, strength=0.2)' in str(caught.value)

    def test_a_reordering_lambda_gets_an_adapter_skeleton(self):
        """The r1n_dnp shape: the free angles are not a trailing run."""
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(_call_algorithm, (lambda alp, bet, gam: _rate(0.34, 80, bet),))
        message = str(caught.value)

        assert 'def _rate_adapter(field, temperature, alp, bet, gam):' in message
        assert 'return _rate(field, temperature, bet)' in message
        assert 'partial(_rate_adapter, 0.34, 80)' in message

    def test_a_nested_def_is_told_what_it_captures(self):
        """A closure cannot be rewritten mechanically, so name the captives."""
        captured = 7

        def inner(z):
            return z + captured

        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(_call_algorithm, (inner,))
        message = str(caught.value)

        assert "It captures 'captured'" in message
        assert 'importable module' in message

    def test_the_error_is_still_a_ValueError(self):
        """Callers that predate the named type must keep working."""
        assert issubclass(parallel.ParforLambdaError, ValueError)
        with pytest.raises(ValueError):
            parallel._refuse_unpicklable(_call_algorithm, (lambda n: n,))

    def test_advice_is_omitted_rather_than_guessed(self):
        """No source, no advice -- a wrong rewrite is worse than none.

        A lambda compiled from a string has no readable defining file, which
        is also the state of anything typed at a REPL. The refusal must still
        fire and still name the path.
        """
        made_up = eval(compile('lambda q: q', '<nowhere>', 'eval'))  # noqa: S307
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(_call_algorithm, (made_up,))
        message = str(caught.value)

        assert 'broadcast[0]' in message
        assert 'partial(' not in message


class TestTheAdviceMatchesTheMigrationWeActuallyDid:
    """The real before/after pairs from the example migration.

    The class above tests the generator on shapes chosen to exercise it. This
    one tests it on lambdas that were really in the tree and asserts it
    proposes the rewrite that was really committed -- which is the only
    evidence that the tool saves the work rather than merely producing
    something plausible.

    Each lambda is reproduced **verbatim** from the file named in its comment,
    at the revision before the migration. The expected string is copied from
    the file as it stands now. If a future edit changes either side, this
    should fail: that is the point.
    """

    def _advice(self, offender):
        with pytest.raises(parallel.ParforLambdaError) as caught:
            parallel._refuse_unpicklable(_call_algorithm, (offender,))
        return str(caught.value)

    def test_the_r1n_dnp_rate_adapter_is_the_one_that_was_written(self):
        """54 files in dnp_solids/steady_state/, e.g. novel_x_rep_time_single.py.

        The emitted adapter is compared against the real
        examples/dnp_solids/steady_state/r1n_dnp_rate.py, which differs only in
        the name -- the tool proposes `<callee>_adapter` and tells the reader to
        name it for what it computes.
        """
        sys, inter, r_en = {'magnet': 0.34}, {'temperature': 80}, 3.5
        advice = self._advice(
            lambda alp, bet, gam: _r1n_dnp(sys['magnet'], inter['temperature'], 2.00230, 1e-3, 26, r_en, bet)
        )

        assert 'def _r1n_dnp_adapter(B0, T, g, T1e, T1n_bulk, r, alp, bet, gam):' in advice
        assert 'return _r1n_dnp(B0, T, g, T1e, T1n_bulk, r, bet)' in advice
        assert "partial(_r1n_dnp_adapter, sys['magnet'], inter['temperature'], 2.0023, 0.001, 26, r_en)" in advice

    def test_the_spf_distortion_bind_is_the_one_that_was_written(self):
        """distortions_figure_3.py -> `control['distortion'] = [partial(spf, p=p1), ...]`."""
        p1 = 0.9
        assert 'partial(_spf, p=p1)' in self._advice(lambda w, **kw: _spf(w, p1, **kw))

    def test_the_szf_and_amp_root_binds_are_the_ones_that_were_written(self):
        """dirdiff_7_rect.py, the three-stage distortion chain."""
        assert 'partial(_szf, z=0.2)' in self._advice(lambda w, **kw: _szf(w, 0.2, **kw))
        assert 'partial(_amp_root, sat_lvls=2 * np.pi * 20000.0, s=4)' in self._advice(
            lambda w, **kw: _amp_root(w, 2 * np.pi * 20e3, 4, **kw)
        )

    def test_the_amp_tanh_default_capture_is_seen_through(self):
        """distortions_figure_4_bot.py -> `partial(amp_tanh, sat_lvls=sat_factor[n])`.

        The hard part here is the default-argument capture. `s=sf` is not a
        parameter in intent, it is a captured value, and `n_outputs=1` merely
        restates amp_tanh's own default -- so neither may appear in the bind.
        """
        sf = 3.0
        advice = self._advice(lambda w, s=sf, n_outputs=1: _amp_tanh(w, s, n_outputs=n_outputs))

        assert 'partial(_amp_tanh, sat_lvls=sf)' in advice
        assert 'n_outputs' not in advice.split('partial(_amp_tanh')[1].split(')')[0]

    def test_the_keyhole_bind_is_the_one_that_was_written(self):
        """features_keyhole.py -> `partial(correlation, spin_system, orders=[2], spins='all')`.

        The free parameter is in the middle, so this needs a positional prefix
        AND a keyword suffix -- the shape neither of the other two branches
        covers.
        """
        spin_system = {'magnet': 14.1}
        advice = self._advice(lambda rho: _correlation(spin_system, rho, [2], 'all'))

        assert "partial(_correlation, spin_system, orders=[2], spins='all')" in advice

    def test_the_rho0_closures_get_closure_advice_not_a_partial(self):
        """hpa_triplet.py's was a nested def, and no tool can rewrite that.

        The honest outcome is to name what it captures. Asserted because the
        temptation is to make the generator guess, and a wrong rewrite of an
        initial condition would be a physics defect rather than a crash.
        """
        spin_system, Z, magnet = {'a': 1}, [[1.0]], 0.34

        def rho0_func(alp, bet, gam):
            return (spin_system, Z, magnet, alp, bet, gam)

        advice = self._advice(rho0_func)

        assert 'It captures ' in advice
        assert "'spin_system'" in advice and "'Z'" in advice and "'magnet'" in advice
        assert 'partial(' not in advice.split('It captures')[0]


class TestReduction:
    """The mirror of a MATLAB parfor reduction variable."""

    def test_a_reduction_folds_the_results(self):
        assert parfor(_double_algorithm, range(5), serial=True, reduction=lambda a, b: a + b) == 20

    def test_initial_seeds_the_fold(self):
        """The accumulator a .m file preallocates before its parfor."""
        got = parfor(_double_algorithm, range(5), serial=True, reduction=lambda a, b: a + b, initial=100)
        assert got == 120

    def test_initial_is_the_answer_for_an_empty_range(self):
        got = parfor(_double_algorithm, [], serial=True, reduction=lambda a, b: a + b, initial=100)
        assert got == 100

    def test_initial_is_folded_even_for_one_item(self):
        """Not short-circuited away: the seed's type and sign must survive."""
        got = parfor(_double_algorithm, [0], serial=True, reduction=lambda a, b: a + b, initial=-0.0)
        assert str(got) == '0.0'

    def test_a_legitimate_none_seed_is_not_mistaken_for_absence(self):
        got = parfor(_double_algorithm, [1], serial=True, reduction=lambda a, b: (a, b), initial=None)
        assert got == (None, 2)

    def test_an_empty_fold_without_a_seed_is_an_error(self):
        with pytest.raises(ValueError, match='needs an initial value'):
            parfor(_double_algorithm, [], serial=True, reduction=lambda a, b: a + b)

    @needs_a_pool
    def test_the_two_paths_fold_alike(self):
        serial = parfor(_double_algorithm, range(4), serial=True, reduction=lambda a, b: a + b, initial=0)
        concurrent = parfor(_double_algorithm, range(4), serial=False, reduction=lambda a, b: a + b, initial=0)
        assert serial == concurrent == 12


class TestProgress:
    """One tick per collected result, in the client process, on both paths."""

    def test_progress_fires_once_per_item_serially(self):
        ticks = []
        parfor(_double_algorithm, range(5), serial=True, progress=lambda: ticks.append(1))
        assert len(ticks) == 5

    @needs_a_pool
    def test_progress_fires_once_per_item_in_parallel(self):
        ticks = []
        parfor(_double_algorithm, range(4), serial=False, progress=lambda: ticks.append(1))
        assert len(ticks) == 4

    def test_progress_fires_alongside_a_reduction(self):
        ticks = []
        parfor(
            _double_algorithm,
            range(5),
            serial=True,
            reduction=lambda a, b: a + b,
            initial=0,
            progress=lambda: ticks.append(1),
        )
        assert len(ticks) == 5


class TestNoNestedPools:
    """Like MATLAB, a parfor met inside a worker runs serially."""

    @needs_a_pool
    def test_workers_are_branded(self):
        assert parfor(_worker_flag_algorithm, range(4), serial=False) == ['1'] * 4

    @needs_a_pool
    def test_an_inner_loop_runs_in_its_worker(self):
        """Four outer workers, no inner ones -- otherwise this forks 4x4."""
        outer = parfor(_nested_algorithm, range(4), serial=False)
        for inner_pids in outer:
            assert len(set(inner_pids)) == 1

    @needs_a_pool
    def test_the_client_is_not_branded_a_worker(self):
        """mark_as_worker() is never unset, so leaking it would be permanent."""
        before = os.environ.get('SPINTROPY_WORKER')
        parfor(_double_algorithm, range(4), serial=False)
        assert os.environ.get('SPINTROPY_WORKER') == before
        assert not parallel.is_serial()

    @needs_a_pool
    def test_the_client_retains_no_body_or_broadcast(self):
        """_parfor_state is a worker-side slot and stays empty in the client.

        That does not mean the client retains nothing: the install cache keeps
        the serialized payload of the last call in ``_INSTALLED`` until the
        pool is discarded. That retention is bounded to one blob by
        ``TestTheInstallCache::test_only_the_newest_payload_is_retained``.
        What this test holds is that the *unpickled* payload -- the live
        objects -- exists only in the workers.
        """
        parfor(_index_algorithm, range(4), ([1, 2, 3, 4], 0), serial=False)
        assert parallel._parfor_state == {}

    @needs_a_pool
    def test_a_worker_sees_no_pool_to_build(self):
        """Why parfor() is the ONLY entry point: poolsize() reads 0 in a worker.

        Any second entry point that defaulted its width to poolsize() and
        skipped is_serial() would raise 'Number of processes must be at
        least 1' the first time it was called from inside a loop body.
        """
        assert parfor(_poolsize_algorithm, range(2), serial=False) == [0, 0]


def _blas_threads(_ignored=None):
    """This process's BLAS thread counts. Doubles as a parfor loop body."""
    return tuple(sorted(entry['num_threads'] for entry in threadpoolctl.threadpool_info()))


def _blas_pid_algorithm(n):
    """Which worker ran this item, and what its BLAS was pinned to.

    The pid is what makes the assertion mean anything: ``imap`` hands an item
    to whichever worker is free, so a trivial body lets one worker drain the
    queue and a claim about "every worker" would never learn it had sampled
    one. The sleep is a scheduling device, not a measurement -- it holds each
    worker long enough that its peers take an item too.
    """
    time.sleep(0.05)
    return (os.getpid(), _blas_threads())


def _widen_blas_algorithm(n, width):
    """Leave this worker's thread pools wider than the pin, and report them.

    A body is free to set its own width, and a limiter dropped on the floor
    restores nothing, so the width outlives the item. The pid and the sleep
    serve as they do in ``_blas_pid_algorithm``.
    """
    threadpoolctl.threadpool_limits(width)
    time.sleep(0.05)
    return (os.getpid(), _blas_threads())


_BLAS_PROBE = """
import numpy                      # the BLAS is what loads it, and spintropy is lazy
import threadpoolctl
from spintropy import parfor, poolsize


def body(n):
    return tuple(sorted(e['num_threads'] for e in threadpoolctl.threadpool_info()))


if __name__ == '__main__':
    seen = parfor(body, range(poolsize()), serial=False)
    print('CLIENT', sorted(set(body(0))))
    print('WORKERS', sorted({count for counts in seen for count in counts}))
"""

_PIN_PERSISTS_PROBE = """
import os
import time

import numpy
import threadpoolctl
from spintropy import parfor, poolsize


def counts():
    return sorted({entry['num_threads'] for entry in threadpoolctl.threadpool_info()})


def body(n, tag):
    # A BLAS call first, because an OpenBLAS threaded by OpenMP takes up OpenMP's count at each call
    numpy.ones((64, 64)) @ numpy.ones((64, 64))
    time.sleep(0.05)
    return (os.getpid(), counts())


if __name__ == '__main__':
    print('CLIENT', counts())
    for tag in ('first', 'second', 'third', 'third'):
        seen = parfor(body, range(4 * poolsize()), (tag,), serial=False)
        workers = len({pid for pid, _ in seen})
        print('CALL', tag, workers, poolsize(), sorted({count for _, pools in seen for count in pools}))
"""

_SET_CALLS_PROBE = """
import os
import time

import numpy
import threadpoolctl
from spintropy import parfor, poolsize

# Every set_num_threads call this process makes. Armed here, at module level,
# because every pool worker runs this file again before it takes a task, so each
# worker counts its own calls from its first install on.
SET_CALLS = []


def count_set_calls(controller_class):
    original = controller_class.set_num_threads

    def counting(self, num_threads):
        SET_CALLS.append((self.internal_api, num_threads))
        return original(self, num_threads)

    controller_class.set_num_threads = counting


# Every controller class threadpoolctl knows, whether or not its library is loaded
COUNTED = list(threadpoolctl._ALL_CONTROLLERS)
for controller_class in COUNTED:
    count_set_calls(controller_class)


def report(n, tag):
    # The calls this worker made since its last report, and what each library reads now
    numpy.ones((64, 64)) @ numpy.ones((64, 64))
    time.sleep(0.05)
    calls = list(SET_CALLS)
    del SET_CALLS[:]
    libraries = threadpoolctl.ThreadpoolController().lib_controllers
    uncounted = sorted({type(library).__name__ for library in libraries if type(library) not in COUNTED})
    readings = sorted((library.internal_api, library.num_threads) for library in libraries)
    return (os.getpid(), calls, readings, uncounted)


if __name__ == '__main__':
    for tag in ('first', 'second'):
        seen = parfor(report, range(4 * poolsize()), (tag,), serial=False)
        workers = {}
        for pid, calls, readings, uncounted in seen:
            worker = workers.setdefault(pid, {'calls': [], 'readings': [], 'uncounted': []})
            worker['calls'] += calls
            worker['readings'] = sorted(set(worker['readings']) | set(readings))
            worker['uncounted'] = sorted(set(worker['uncounted']) | set(uncounted))
        print('INSTALL', repr({'tag': tag, 'width': poolsize(), 'workers': workers}))
"""

_BLAS_LINES_PROBE = """
import os
import sys
import time

import numpy
import threadpoolctl
from spintropy import parfor, poolsize


def counts():
    return sorted({entry['num_threads'] for entry in threadpoolctl.threadpool_info()})


def report(n, tag):
    numpy.ones((64, 64)) @ numpy.ones((64, 64))
    time.sleep(0.05)
    return (os.getpid(), counts())


def widen(n, width):
    # Every library but FlexiBLAS, whose own setter writes the line; it reads its backend's count
    for library in threadpoolctl.ThreadpoolController().lib_controllers:
        if library.internal_api != 'flexiblas':
            library.set_num_threads(width)
    numpy.ones((64, 64)) @ numpy.ones((64, 64))
    time.sleep(0.05)
    return (os.getpid(), counts())


def control(n):
    # FlexiBLAS's own setter, called directly: where it writes the line, this writes one per item
    for library in threadpoolctl.ThreadpoolController().lib_controllers:
        if library.internal_api == 'flexiblas':
            library.set_num_threads(1)
    time.sleep(0.05)
    return (os.getpid(), counts())


def mark(phase, seen):
    # The lines a call's workers wrote come before the mark the client writes after it returns
    workers = len({pid for pid, _ in seen})
    pools = sorted({count for _, worker_pools in seen for count in worker_pools})
    sys.stdout.write(f'MARK {phase} {workers} {poolsize()} {pools}' + chr(10))
    sys.stdout.flush()


if __name__ == '__main__':
    mark('CLIENT', [(os.getpid(), counts())])
    for tag in ('first', 'second', 'third'):
        mark(tag, parfor(report, range(4 * poolsize()), (tag,), serial=False))
    mark('WIDENED', parfor(widen, range(4 * poolsize()), (3,), serial=False))
    mark('fourth', parfor(report, range(4 * poolsize()), ('fourth',), serial=False))
    mark('CONTROL', parfor(control, range(4 * poolsize()), serial=False))
"""

_SETTER_SYMBOLS_PROBE = """
import ctypes
import os
import time

import numpy
import threadpoolctl
from spintropy import parfor, poolsize

# Every call this process makes through ctypes to a thread-count setter, by C
# symbol, with what the same library's own getter read just before the call.
# Below threadpoolctl's classes, so it counts whichever of them makes the call.
# Armed at module level, because every pool worker runs this file again before
# it takes a task, so each worker counts its own calls from its first install.
SETTER_CALLS = []
ORIGINAL_GETATTR = ctypes.CDLL.__getattr__
GETTER_NAMES = {'omp_set_num_threads': 'omp_get_max_threads', 'mkl_set_num_threads': 'MKL_Get_Max_Threads'}


def counting_getattr(dynlib, name):
    function = ORIGINAL_GETATTR(dynlib, name)
    if 'set_num_threads' not in name.lower():
        return function
    getter_name = GETTER_NAMES.get(name.lower(), name.replace('set_num_threads', 'get_num_threads'))

    def counted(*args):
        getter = getattr(dynlib, getter_name, None)
        before = None if getter is None else getter()
        # FlexiBLAS and BLIS read -1 when single-threaded, which threadpoolctl reads as one
        SETTER_CALLS.append((name, 1 if before == -1 else before))
        return function(*args)

    setattr(dynlib, name, counted)
    return counted


ctypes.CDLL.__getattr__ = counting_getattr


def take_calls():
    # The calls since the last take: an install's, in the first item a worker runs after it
    calls = list(SETTER_CALLS)
    del SETTER_CALLS[:]
    return calls


def readings():
    libraries = threadpoolctl.ThreadpoolController().lib_controllers
    return sorted((library.internal_api, library.num_threads) for library in libraries)


def report(n, tag):
    # A BLAS call before the readings, because an OpenBLAS threaded by OpenMP can take up OpenMP's count at a call
    calls = take_calls()
    numpy.ones((64, 64)) @ numpy.ones((64, 64))
    time.sleep(0.05)
    return (os.getpid(), calls, readings(), None)


def widen(n, width):
    # Every library but FlexiBLAS, so that whether FlexiBLAS follows its backend shows;
    # the body's own calls are dropped, so that none of them is charged to the next install
    calls = take_calls()
    for library in threadpoolctl.ThreadpoolController().lib_controllers:
        if library.internal_api != 'flexiblas':
            library.set_num_threads(width)
    numpy.ones((64, 64)) @ numpy.ones((64, 64))
    widened = readings()
    take_calls()
    time.sleep(0.05)
    return (os.getpid(), calls, widened, None)


def against_the_old_pin(n, tag):
    # The same numbers before and after threadpool_limits(1), the pin the install used to be
    calls = take_calls()
    pinned = readings()
    generator = numpy.random.default_rng(20261028)
    vector = generator.standard_normal(400_000)
    left, right = generator.standard_normal((2, 160, 160))
    before = (float(vector @ vector), (left @ right).tobytes())
    threadpoolctl.threadpool_limits(1)
    after = (float(vector @ vector), (left @ right).tobytes())
    repinned = readings()
    take_calls()
    time.sleep(0.05)
    return (os.getpid(), calls, pinned, (repinned == pinned, before == after))


if __name__ == '__main__':
    records = {'client': readings(), 'width': poolsize(), 'calls': []}
    plan = (
        ('first', report, ('first',)),
        ('second', report, ('second',)),
        ('cached', report, ('second',)),
        ('widened', widen, (3,)),
        ('fourth', report, ('fourth',)),
        ('values', against_the_old_pin, ('values',)),
    )
    for phase, body, broadcast in plan:
        workers = {}
        for pid, calls, pools, extra in parfor(body, range(4 * poolsize()), broadcast, serial=False):
            worker = workers.setdefault(pid, {'calls': [], 'readings': [], 'extras': []})
            worker['calls'] += calls
            worker['readings'] = sorted(set(worker['readings']) | set(pools))
            worker['extras'] = sorted(set(worker['extras']) | {extra}, key=repr)
        records['calls'].append({'phase': phase, 'workers': workers})
    with open(os.environ['SETTER_SYMBOLS_RECORD'], 'w') as record:
        record.write(repr(records))
"""


class TestTheWorkerBlasPin:
    """Worker processes and BLAS threads are alternatives, never companions.

    W unpinned workers each open a thread pool across the whole affinity mask,
    so a pool of W on W cores asks for W^2 threads. Measured at 16 cores with a
    dense-matmul body and the environment unpinned, in items/s: 7.19 -> 15.11
    at four items and 10.44 -> 79.53 at thirty-two, a 2.1x to 7.6x recovery
    that lands on the numbers an environment pinned before numpy loaded gets.

    The environment route cannot do this from inside parfor -- a BLAS library
    reads its thread count when it loads -- but threadpoolctl drives the loaded
    library's own API, which works afterwards. The pin therefore goes where the
    payload does, in _parfor_install, and reaches only the workers.
    """

    def test_threadpoolctl_can_see_this_builds_blas(self):
        """Against a library it cannot find, the pin is a silent no-op.

        numpy 2.x wheels ship OpenBLAS as libscipy_openblas*.so, a filename
        prefix only recognised from threadpoolctl 3.5. Measured on a wheel
        build: 3.4.0 reports no controller at all and threadpool_limits(1)
        leaves it at 32 threads. That is why the declared floor is 3.5 and
        why this is a test rather than a comment.
        """
        # Force the BLAS library to load
        assert np.zeros((2, 2)) @ np.zeros((2, 2)) is not None
        assert threadpoolctl.threadpool_info(), (
            'threadpoolctl finds no thread-pool controller in this process, so '
            'the worker pin in _parfor_install does nothing at all'
        )

    def test_the_dependency_is_declared_with_its_floor(self):
        """A hard dependency nothing declares is an environment that works here."""
        manifest = tomllib.loads((_REPO_ROOT / 'pyproject.toml').read_text())
        declared = [d for d in manifest['project']['dependencies'] if d.startswith('threadpoolctl')]
        assert declared == ['threadpoolctl>=3.5']

    @needs_a_pool
    def test_every_worker_runs_one_blas_thread(self):
        """Every controller, not just the first: a worker can report several --
        numpy and scipy wheels each ship their own OpenBLAS, and a numpy built on
        FlexiBLAS brings FlexiBLAS, its OpenBLAS and that OpenBLAS's OpenMP
        runtime -- and all of them have to be pinned.

        Every *worker*, too, which is why the body reports its pid: with a
        trivial body one worker can drain the queue, and the claim would then
        be made about a sample of one without ever saying so.
        """
        seen = parfor(_blas_pid_algorithm, range(4 * poolsize()), serial=False)
        sampled = {pid for pid, _ in seen}
        assert sampled == {worker.pid for worker in parallel._POOL._pool}, (
            f'only {len(sampled)} of {parallel._POOL_WIDTH} workers took an item, so this run '
            f'says nothing about the rest: {seen}'
        )
        assert {count for _, counts in seen for count in counts} == {1}

    @needs_a_pool
    def test_the_pin_survives_into_a_later_call(self):
        """A second call finds every worker still at one thread.

        This test does NOT pin the limiter's no-restore-on-drop behaviour: the
        two calls carry different bodies, so the payload differs, the install
        cache misses and the second call re-pins before the body runs. What it
        pins is the weaker and still useful claim that a call following an
        unrelated one is pinned.
        ``test_the_pin_survives_a_cache_hit`` is the one that needs persistence.
        """
        parfor(_double_algorithm, range(4), serial=False)
        seen = parfor(_blas_threads, range(poolsize()), serial=False)
        assert {count for counts in seen for count in counts} == {1}

    @needs_a_pool
    def test_the_pin_survives_a_cache_hit(self, monkeypatch):
        """The same call twice installs once, and the second call is still pinned.

        The pin fires inside ``_parfor_install``, which a cache hit skips, so
        from here on the workers are pinned by an install that happened in an
        *earlier* call. ``test_the_pin_persists_across_installs`` asserts the
        same with workers that come up wide, which this process cannot give.
        """
        parallel._shutdown_pool()
        blobs: list = []
        _count_installs(monkeypatch, blobs)

        parfor(_blas_threads, range(poolsize()), serial=False)
        seen = parfor(_blas_threads, range(poolsize()), serial=False)

        assert len(blobs) == 1, 'the second call reinstalled, so it proves nothing about persistence'
        assert {count for counts in seen for count in counts} == {1}

    @needs_a_pool
    def test_a_body_that_widens_its_pools_is_pinned_again_by_the_next_install(self):
        """Every install pins every pool, whatever an earlier body left behind.

        The pin belongs to the install, not to the worker. A worker pinned at
        its first install and never again would run every later call at
        whatever width the last body set, and would still pass every other
        test in this class, since none of them widens a pool between two
        installs. So the first call widens every pool of every worker, the
        second carries a different payload and so installs again, and every
        pool of every worker must read one thread when the second body runs.

        The widening is asserted before the pin is: where a pool cannot be
        widened, a worker that is never pinned again would pass unseen. The
        pool is discarded at the end, so that no widened worker outlives the
        test when an assertion fails between the two calls.
        """
        try:
            # Widen every thread pool of every worker past the pin
            widened = parfor(_widen_blas_algorithm, range(4 * poolsize()), (3,), serial=False)
            workers = {worker.pid for worker in parallel._POOL._pool}
            assert {pid for pid, _ in widened} == workers, (
                f'only some workers widened their pools, so this run says nothing about the rest: {widened}'
            )
            assert all(count > 1 for _, counts in widened for count in counts), (
                f'a thread pool here did not widen, so this run proves nothing about pinning it again: {widened}'
            )

            # A different payload installs again, and the install must pin every pool back to one
            seen = parfor(_blas_pid_algorithm, range(4 * poolsize()), serial=False)
            assert {pid for pid, _ in seen} == workers, (
                f'only some workers took an item, so this run says nothing about the rest: {seen}'
            )
            assert {count for _, counts in seen for count in counts} == {1}, seen
        finally:
            parallel._shutdown_pool()

    @needs_a_pool
    def test_the_pin_persists_across_installs(self, tmp_path):
        """Why a pin set at an earlier install is still in force at a later one.

        The install sets a library only when it does not already read one
        thread, so once the first install has pinned a worker the later ones set
        nothing, and a cache hit runs no install at all. Every later call runs
        on the count the first install left in the library itself. So this makes
        four calls, the last a repeat of the third and so a cache hit, and every
        worker must read one thread in each.

        Run in a fresh interpreter with the thread variables removed, so that
        the workers come up wide and the first install has something to pin:
        in-process, under a suite that exports one thread, they come up at one
        and nothing would ever be set. The probe prints each distinct thread
        count once, so the claim reads the same whether numpy brings one thread
        pool (a bundled OpenBLAS) or three (FlexiBLAS, the OpenBLAS behind it
        and the OpenMP runtime that OpenBLAS threads with).
        """
        code, output = _run_script(tmp_path, _PIN_PERSISTS_PROBE, unset=_THREAD_VARS)
        assert code == 0, output
        client = next(line for line in output.splitlines() if line.startswith('CLIENT'))
        calls = [line.split(maxsplit=4) for line in output.splitlines() if line.startswith('CALL')]
        assert client != 'CLIENT [1]', f'this interpreter came up at one thread, so the run proves nothing: {output}'
        assert [tag for _, tag, *_ in calls] == ['first', 'second', 'third', 'third'], output
        assert all(workers == width for _, _, workers, width, _ in calls), (
            f'only some workers took an item, so this run says nothing about the rest: {output}'
        )
        assert all(pools == '[1]' for *_, pools in calls), output

    @needs_a_pool
    def test_an_install_into_pinned_workers_sets_no_thread_count(self, tmp_path):
        """A worker already at one thread is not set again.

        Setting a library that already reads one thread changes nothing, and
        on FlexiBLAS 3.4.5 it is not free: that release's setter writes a bare
        ``BLAS`` line to stdout on every call. So the install sets a library
        only when it does not read one thread.

        Counted in a fresh interpreter whose script wraps ``set_num_threads``
        on every controller class threadpoolctl knows, at module level, so that
        every pool worker, which runs the script again, counts its own calls.
        The thread variables are removed, so the workers come up wide: the
        first install must set something in every worker, which shows that the
        counter counts, and the second, a different payload into the same
        workers, must set nothing while every library still reads one thread.
        A library whose class the wrapper missed would make the count
        incomplete, so the probe reports one and the test refuses it.
        """
        code, output = _run_script(tmp_path, _SET_CALLS_PROBE, unset=_THREAD_VARS)
        assert code == 0, output
        installs = [
            ast.literal_eval(line.removeprefix('INSTALL '))
            for line in output.splitlines()
            if line.startswith('INSTALL ')
        ]
        assert [install['tag'] for install in installs] == ['first', 'second'], output
        for install in installs:
            assert len(install['workers']) == install['width'], (
                f'only some workers took an item, so this run says nothing about the rest: {output}'
            )
            assert all(worker['uncounted'] == [] for worker in install['workers'].values()), (
                f'a library was loaded whose class nothing counts, so the count is incomplete: {output}'
            )
        first, second = installs
        assert all(worker['calls'] for worker in first['workers'].values()), (
            f'the first install set nothing in some worker, so the second one setting nothing proves nothing: {output}'
        )
        assert all(worker['calls'] == [] for worker in second['workers'].values()), output
        assert {count for worker in second['workers'].values() for _, count in worker['readings']} == {1}, output

    @needs_a_pool
    def test_no_install_writes_to_the_workers_stdout(self, tmp_path):
        """No install writes FlexiBLAS 3.4.5's bare ``BLAS`` line.

        That release's ``flexiblas_set_num_threads`` writes ``BLAS`` to stdout
        on every call, whatever its verbosity, and a later release removed the
        line. FlexiBLAS reads its thread count from the backend it dispatches
        to, so the install pins the other libraries first, and FlexiBLAS then
        reads one and is not set at all. Pinning it at every install wrote one
        line per worker per new payload, which filled a corpus log.

        The workers' stdout is the subprocess's, captured whole. It is
        unbuffered, because a worker leaves by ``os._exit``, which would
        discard a line still held in a C stdio buffer. The thread variables are
        removed, so the first install pins every worker, and a body that widens
        every library but FlexiBLAS, which writes nothing, makes the last
        install pin them all again. The client marks the end of each call, so
        each line is counted against the call whose workers wrote it. A last
        call sets FlexiBLAS directly, in a loop body: where that writes nothing,
        because this FlexiBLAS has no such line or because the capture lost it,
        nothing here could be seen to fail, and the test is skipped. So is a
        stack whose numpy does not run through FlexiBLAS at all.
        """
        # A product loads the BLAS here, so that threadpoolctl can see what numpy runs through
        assert np.zeros((2, 2)) @ np.zeros((2, 2)) is not None
        if 'flexiblas' not in {entry['internal_api'] for entry in threadpoolctl.threadpool_info()}:
            pytest.skip('numpy here does not run through FlexiBLAS, whose setter is the one that writes the line')
        code, output = _run_script(tmp_path, _BLAS_LINES_PROBE, env={'PYTHONUNBUFFERED': '1'}, unset=_THREAD_VARS)
        assert code == 0, output

        # Each call's bare lines, and its workers, width and thread counts, from the mark that ends it
        phases, tokens = {}, 0
        for line in output.splitlines():
            if line.startswith('MARK '):
                _, phase, *fields = line.split(maxsplit=4)
                phases[phase] = (tokens, *fields)
                tokens = 0
            elif line.strip() and line.strip().replace('BLAS', '') == '':
                tokens += line.count('BLAS')
        assert list(phases) == ['CLIENT', 'first', 'second', 'third', 'WIDENED', 'fourth', 'CONTROL'], output
        if phases['CONTROL'][0] == 0:
            pytest.skip('FlexiBLAS here wrote no line when its own setter was called, so no install could be seen to')

        assert phases['CLIENT'][3] != '[1]', (
            f'this interpreter came up at one thread, so the run proves nothing: {output}'
        )
        assert all(workers == width for phase, (_, workers, width, _) in phases.items() if phase != 'CLIENT'), (
            f'only some workers took an item, so this run says nothing about the rest: {output}'
        )
        assert '1' not in phases['WIDENED'][3].strip('[]').split(', '), (
            f'a thread pool here did not widen, so the last install had nothing to pin: {output}'
        )
        assert all(phases[phase][3] == '[1]' for phase in ('first', 'second', 'third', 'fourth')), output
        written = {phase: count for phase, (count, *_) in phases.items() if phase != 'CONTROL' and count}
        assert written == {}, f'these calls wrote bare BLAS tokens: {written}\n{output}'

    @needs_a_pool
    def test_an_install_sets_only_what_does_not_read_one_thread(self, tmp_path):
        """No install sets a library already at one thread, nor FlexiBLAS.

        Counted below threadpoolctl, at the C symbols its controllers reach
        through ctypes, so the count holds whichever of its classes makes a
        call, and each call records what the same library's own getter read
        just before it. Run in a fresh interpreter with the thread variables
        removed, so that the workers come up wide, through six calls: three
        installs, a cache hit, a body that widens every library but FlexiBLAS,
        and an install that has to pin them back.

        - The first install, and the one after the widening, must call a setter
          in every worker, or a count of none below could not be seen to fail.
        - No call may find its library already at one thread: that is the rule.
          So an install into workers at one thread, and a cache hit, call none.
        - Every library of every worker reads one thread after every install,
          and ``threadpool_limits(1)``, an unconditional pin, applied on top
          changes no reading and no bit of a dot product or a matrix product:
          the conditional pin leaves the state an unconditional one leaves.
        - Where FlexiBLAS reads its backend's count, which shows when the body
          widens the others, no install calls FlexiBLAS's setter, which on
          FlexiBLAS 3.4.5 writes a bare ``BLAS`` line: the libraries it
          dispatches to are pinned first, and it then reads one. Where it does
          not follow its backend, no order can spare it, and the test skips.
        """
        record_path = tmp_path / 'setter_symbols.txt'
        code, output = _run_script(
            tmp_path, _SETTER_SYMBOLS_PROBE, env={'SETTER_SYMBOLS_RECORD': str(record_path)}, unset=_THREAD_VARS
        )
        assert code == 0, output
        records = ast.literal_eval(record_path.read_text())
        phases = {call['phase']: call['workers'] for call in records['calls']}
        assert list(phases) == ['first', 'second', 'cached', 'widened', 'fourth', 'values'], records

        # Every worker took part in every call, and the workers came up wide
        assert all(len(workers) == records['width'] for workers in phases.values()), (
            f'only some workers took an item, so this run says nothing about the rest: {records}'
        )
        assert any(count != 1 for _, count in records['client']), (
            f'this interpreter came up at one thread, so the run proves nothing: {records}'
        )

        # The counter counts: wide workers are set, at the first install and after the widening
        for phase in ('first', 'fourth'):
            assert all(worker['calls'] for worker in phases[phase].values()), (
                f'the {phase} install set nothing in some worker, so a count of none proves nothing: {records}'
            )
        widened = {pool for worker in phases['widened'].values() for pool in worker['readings']}
        assert all(count > 1 for internal_api, count in widened if internal_api != 'flexiblas'), (
            f'a library here did not widen, so the last install had nothing to pin: {records}'
        )

        # The rule: no call finds its library at one thread, so workers already pinned are not set at all
        calls = {
            phase: [made for worker in workers.values() for made in worker['calls']]
            for phase, workers in phases.items()
        }
        wasted = {phase: [made for made in phase_calls if made[1] == 1] for phase, phase_calls in calls.items()}
        assert not any(wasted.values()), f'these calls set a library already at one thread: {wasted}'
        assert not any(calls[phase] for phase in ('second', 'cached', 'widened', 'values')), calls

        # Every library of every worker reads one thread after every install
        for phase in ('first', 'second', 'cached', 'fourth', 'values'):
            counts = {count for worker in phases[phase].values() for _, count in worker['readings']}
            assert counts == {1}, f'after the {phase} install some worker read {counts}: {records}'

        # An unconditional threadpool_limits(1) on top finds nothing to change: not a reading, not a bit of a result
        extras = {extra for worker in phases['values'].values() for extra in worker['extras']}
        assert extras == {(True, True)}, f'threadpool_limits(1) changed a reading or a value: {records}'

        # FlexiBLAS's own setter is never called, wherever FlexiBLAS reads its backend's count
        followed = {count for internal_api, count in widened if internal_api == 'flexiblas'}
        if followed and followed != {3}:
            pytest.skip(f'FlexiBLAS here reads {followed} once the rest read 3, so no order can spare its setter')
        flexiblas_calls = {
            phase: [made for made in phase_calls if made[0].startswith('flexiblas')]
            for phase, phase_calls in calls.items()
        }
        assert not any(flexiblas_calls.values()), f"these installs called FlexiBLAS's setter: {flexiblas_calls}"

    @needs_a_pool
    def test_the_client_is_left_alone(self):
        """Pinning this process would be a 2.4x loss on its own arithmetic, and
        it is the caller's setting to make in any case."""
        before = _blas_threads()
        parfor(_double_algorithm, range(4), serial=False)
        assert _blas_threads() == before

    def test_the_serial_path_is_left_alone(self):
        """serial=True runs the body here, so it must see this process's width."""
        assert set(parfor(_blas_threads, range(2), serial=True)) == {_blas_threads()}

    @needs_a_pool
    def test_an_unpinned_environment_gets_one_thread_workers_anyway(self, tmp_path):
        """The whole point: no environment variable, and the workers are still 1.

        In-process this cannot be told from a suite that happens to run under
        OMP_NUM_THREADS=1, so it runs in a fresh interpreter with all five
        variables removed.
        """
        code, output = _run_script(tmp_path, _BLAS_PROBE, unset=_THREAD_VARS)
        assert code == 0, output
        client = next(line for line in output.splitlines() if line.startswith('CLIENT'))
        workers = next(line for line in output.splitlines() if line.startswith('WORKERS'))
        assert workers == 'WORKERS [1]', output
        assert client != 'CLIENT [1]', (
            f'the client came up at one thread with the environment unpinned, so this '
            f'run proves nothing about the pin: {output}'
        )


def _await_death(pool, timeout=5.0):
    """Block until every worker of a pool has an exit code, or give up."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and any(w.exitcode is None for w in pool._pool):
        time.sleep(0.05)
    return [w.exitcode for w in pool._pool]


def _count_installs(monkeypatch, blobs):
    """Record the payload of every install that really happens, and pass it on.

    ``_install_unless_held`` looks ``_install_guarded`` up as a module global
    at call time, so patching the attribute is enough; the shim returns what
    the real one returns, which is the roster the install actually ran in.
    The arguments after the blob and the width are passed on as they came.
    """
    real = parallel._install_guarded

    def counting(pool, procs, blob, width, *rest):
        blobs.append(blob)
        return real(pool, procs, blob, width, *rest)

    monkeypatch.setattr(parallel, '_install_guarded', counting)


class TestAFailedCallLeavesAFreshPool:
    """The abandoned call's items keep running, so the pool must not be kept.

    In a kept pool, the next parfor() -- an unrelated one -- waits behind the
    abandoned items. Past _BARRIER_TIMEOUT the install barrier breaks
    permanently and every later call in the session fails instantly with an
    empty-message BrokenBarrierError.
    """

    @needs_a_pool
    def test_a_body_exception_discards_the_pool(self):
        parfor(_double_algorithm, range(4), serial=False)
        assert parallel._POOL is not None
        with pytest.raises(ValueError, match='body failure'):
            parfor(_raise_algorithm, range(8), serial=False)
        assert parallel._POOL is None
        assert parallel._INSTALLED is None

    @needs_a_pool
    def test_the_next_call_rebuilds_and_is_correct(self):
        with pytest.raises(ValueError, match='body failure'):
            parfor(_raise_algorithm, range(8), serial=False)
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        assert parallel._POOL is not None

    @needs_a_pool
    def test_a_successful_call_keeps_its_pool(self):
        """The teardown is a failure path only: a healthy loop must not pay
        ~205 ms of pool rebuild on the call after it.

        The results are asserted as well as the handle: these two calls are
        byte-identical, so the second is the one place in the suite that took
        the install cache's hit path before the cache had tests of its own.
        """
        parfor(_double_algorithm, range(4), serial=False)
        before = parallel._POOL
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        assert parallel._POOL is before


class TestTheInstallCache:
    """The per-call install is skipped when the workers hold these exact bytes.

    The install ships the whole ``(body, broadcast)`` payload to every worker
    and synchronises them on a barrier, and it is by far the largest thing
    that crosses -- so a call whose payload has not changed since the last one
    can skip it. What makes that safe is the key: the raw bytes, and the
    roster of workers the install really ran in.

    Bytes rather than identity because a client is free to change a broadcast
    element in place between calls, which an identity key -- or an
    ``(id(x), len(x))`` key -- would not see. Roster because a worker the pool
    silently replaced holds neither the payload nor the BLAS pin.
    """

    @needs_a_pool
    def test_an_unchanged_call_does_not_reinstall(self, monkeypatch):
        """The core claim, and the only test that shows the cache exists."""
        parallel._shutdown_pool()
        blobs: list = []
        _count_installs(monkeypatch, blobs)

        first = parfor(_index_algorithm, range(4), ([10, 20, 30, 40], 7), serial=False)
        second = parfor(_index_algorithm, range(4), ([10, 20, 30, 40], 7), serial=False)

        assert first == second == [17, 27, 37, 47]
        assert len(blobs) == 1

    @needs_a_pool
    def test_a_changed_broadcast_reinstalls(self, monkeypatch):
        """The skip is keyed on content, not on the call being a repeat."""
        parallel._shutdown_pool()
        blobs: list = []
        _count_installs(monkeypatch, blobs)

        parfor(_index_algorithm, range(4), ([10, 20, 30, 40], 7), serial=False)
        second = parfor(_index_algorithm, range(4), ([10, 20, 30, 40], 100), serial=False)

        assert second == [110, 120, 130, 140]
        assert len(blobs) == 2
        assert parallel._INSTALLED[0] == blobs[1]

    @needs_a_pool
    def test_an_in_place_mutation_between_calls_crosses(self, monkeypatch):
        """The load-bearing one: the client mutates a broadcast element in place.

        The array is the same object on both calls, so an identity key would
        hit and the workers would go on using the pre-change payload. The bytes
        differ, so it misses. This also fails against an ``(id(x), len(x))``
        key, which an in-place write to a float leaves unchanged.
        """
        parallel._shutdown_pool()
        blobs: list = []
        _count_installs(monkeypatch, blobs)
        values = np.zeros(4)

        assert parfor(_first_element_algorithm, range(4), (values,), serial=False) == [0.0] * 4
        values[0] = 42.0
        got = parfor(_first_element_algorithm, range(4), (values,), serial=False)

        assert got == [42.0] * 4
        assert len(blobs) == 2
        assert parallel._INSTALLED[0] == blobs[1]

    @needs_a_pool
    def test_only_the_newest_payload_is_retained(self, monkeypatch):
        """The client keeps one payload-sized blob, and never two.

        This is what the cache costs the client, so it is bounded by a test
        rather than by an argument: the previous entry is dropped before the
        next install runs, so the retention is one blob and not a history.
        """
        parallel._shutdown_pool()
        blobs: list = []
        _count_installs(monkeypatch, blobs)

        parfor(_index_algorithm, range(4), ([10, 20, 30, 40], 7), serial=False)
        parfor(_index_algorithm, range(4), ([10, 20, 30, 40], 100), serial=False)
        parfor(_index_algorithm, range(4), ([10, 20, 30, 40], 1000), serial=False)

        assert parallel._INSTALLED[0] is blobs[-1]

    @needs_a_pool
    def test_a_fresh_pool_holds_nothing(self, monkeypatch):
        """Every site that makes a new pool current clears the cache with it."""
        parallel._shutdown_pool()
        assert parallel._INSTALLED is None

        parfor(_double_algorithm, range(4), serial=False)
        assert parallel._INSTALLED[1] == tuple(sorted(worker.pid for worker in parallel._POOL._pool))

        # A width change rebuilds the pool, so the workers hold nothing again
        monkeypatch.setattr(parallel, 'poolsize', lambda: max(2, parallel._POOL_WIDTH - 1))
        parfor(_double_algorithm, range(4), serial=False)
        assert parallel._INSTALLED[1] == tuple(sorted(worker.pid for worker in parallel._POOL._pool))

        # _clear_pool_after_fork drops the handle without terminating, so the
        # pool has to be taken first or its workers outlive the test
        pool = parallel._POOL
        parallel._clear_pool_after_fork()
        assert parallel._INSTALLED is None
        pool.terminate()
        pool.join()

    def test_the_roster_is_part_of_the_key(self, monkeypatch):
        """A pure unit, because the dead-but-still-listed case cannot be
        provoked reliably any other way.

        The comparison is over sorted pid tuples, so a pool whose members have
        been permuted is a hit -- the install ran in those processes whatever
        order ``pool._pool`` lists them in. What must miss is a roster whose
        *membership* differs, and a member that is already dead.
        """

        class _Worker:
            def __init__(self, pid, exitcode=None):
                self.pid, self.exitcode = pid, exitcode

        procs = [_Worker(11), _Worker(12), _Worker(13)]
        monkeypatch.setattr(parallel, '_INSTALLED', (b'payload', (11, 12, 13)))

        assert parallel._workers_already_hold(procs, b'payload')
        assert parallel._workers_already_hold([procs[2], procs[0], procs[1]], b'payload')
        assert not parallel._workers_already_hold(procs, b'other')
        assert not parallel._workers_already_hold([_Worker(11), _Worker(12), _Worker(99)], b'payload')
        assert not parallel._workers_already_hold([_Worker(11), _Worker(12)], b'payload')
        assert not parallel._workers_already_hold([_Worker(11), _Worker(12), _Worker(13, -9)], b'payload')

        monkeypatch.setattr(parallel, '_INSTALLED', None)
        assert not parallel._workers_already_hold(procs, b'payload')

    def test_a_worker_with_no_payload_says_so(self):
        """The residual window names itself instead of raising a bare KeyError.

        A worker started to replace one that died after this call's roster was
        read holds the barrier and nothing else. Its first item must not raise
        ``KeyError: 'body'`` out of a worker process, which names neither the
        death nor the consequence.
        """
        assert parallel._parfor_state == {}, 'the client is holding a payload, so this test is not what it says'
        with pytest.raises(RuntimeError, match='holds no loop body'):
            parallel._parfor_call(0)


class TestShutdownIsUnconditional:
    """A pool too sick to terminate must still leave the session clean.

    Against a pool whose result-handler thread has died, terminate() raises
    ``AssertionError: Cannot have cache with result_handler not alive``. A
    _shutdown_pool that cleared _POOL only after terminate() and join()
    returned would never clear the globals, and every later parfor would get
    the corpse back and fail with 'Pool not running' -- for the rest of the
    session, atexit included.
    """

    @needs_a_pool
    def test_the_state_is_cleared_even_when_terminate_raises(self):
        parfor(_double_algorithm, range(4), serial=False)
        pool = parallel._POOL
        pool.terminate = lambda: (_ for _ in ()).throw(AssertionError('cannot terminate'))

        parallel._shutdown_pool()

        assert parallel._POOL is None
        assert parallel._POOL_WIDTH == 0
        assert parallel._POOL_BARRIER is None
        assert parallel._INSTALLED is None

    @needs_a_pool
    def test_the_workers_die_even_when_terminate_raises(self):
        """Clearing the handle without killing the workers would leak four
        processes per failure on a shared machine."""
        parfor(_double_algorithm, range(4), serial=False)
        pool = parallel._POOL
        pool.terminate = lambda: (_ for _ in ()).throw(AssertionError('cannot terminate'))

        parallel._shutdown_pool()

        assert all(code is not None for code in _await_death(pool))

    @needs_a_pool
    def test_the_discarded_pool_cannot_come_back_to_finalize_itself(self):
        """A terminate that fails must not leave the pool's finalizer armed.

        ``Pool.terminate`` is a thin wrapper over a ``util.Finalize``, and
        ``Finalize.__call__`` deregisters itself BEFORE running the callback
        (multiprocessing/util.py) -- so a terminate that raises from inside
        the callback is disarmed on the way past. A terminate that fails
        without reaching the callback is not, and the finalizer then fires at
        an arbitrary later garbage collection, or at interpreter exit.

        It does not merely fire, it BLOCKS: ``_terminate_pool`` begins with
        ``inqueue._rlock.acquire()`` (multiprocessing/pool.py), and that lock
        is a shared semaphore a worker may have been holding when the fallback
        SIGKILLed it, so the main thread can block inside
        ``_help_stuff_finish`` in the middle of an unrelated test.
        """
        parfor(_double_algorithm, range(4), serial=False)
        pool = parallel._POOL
        pool.terminate = lambda: (_ for _ in ()).throw(AssertionError('cannot terminate'))

        parallel._shutdown_pool()

        assert not pool._terminate.still_active()

    @needs_a_pool
    def test_the_session_survives_it(self):
        parfor(_double_algorithm, range(4), serial=False)
        parallel._POOL.terminate = lambda: (_ for _ in ()).throw(AssertionError('cannot terminate'))
        parallel._shutdown_pool()
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]


class TestADeadPoolRaisesInsteadOfHanging:
    """Three ways a call could block forever with nothing printed.

    A worker SIGKILLed mid-item -- which is exactly what the OOM killer sends
    -- is silently replaced by the pool, but its item's result never arrives
    and imap waits for it for the rest of the session. _BARRIER_TIMEOUT does
    not cover any of this: it guards only the install barrier, and a worker
    that dies during the install makes even that map hang, because the peers'
    BrokenBarrierError lands in a map result that never completes.
    """

    def test_a_healthy_pool_reports_no_fault(self):
        """The guard must be silent on the path every loop takes."""

        class _LivePool:
            _result_handler = type('_Thread', (), {'is_alive': lambda self: True})()

        procs = [type('_Worker', (), {'pid': 1, 'exitcode': None})()]
        assert parallel._pool_fault(_LivePool(), procs) is None

    def test_a_dead_worker_is_named_with_its_exit_code(self):
        class _LivePool:
            _result_handler = type('_Thread', (), {'is_alive': lambda self: True})()

        procs = [type('_Worker', (), {'pid': 4242, 'exitcode': -9})()]
        fault = parallel._pool_fault(_LivePool(), procs)
        assert '4242' in fault and '-9' in fault and 'OOM killer' in fault

    def test_a_dead_result_handler_is_named(self):
        class _SickPool:
            _result_handler = type('_Thread', (), {'is_alive': lambda self: False})()

        procs = [type('_Worker', (), {'pid': 1, 'exitcode': None})()]
        assert 'result-handler' in parallel._pool_fault(_SickPool(), procs)

    @needs_a_pool
    def test_a_sigkilled_worker_raises_instead_of_hanging(self, monkeypatch):
        """SIGKILL stands in for the OOM killer: it is the same signal, and
        provoking a real OOM on a shared box is not an option."""
        monkeypatch.setattr(parallel, '_POLL_SECONDS', 0.2)
        parfor(_double_algorithm, range(4), serial=False)
        victim = parallel._POOL._pool[0].pid
        threading.Timer(0.3, os.kill, (victim, signal.SIGKILL)).start()

        with pytest.raises(RuntimeError, match='died mid-call'):
            parfor(_slow_algorithm, range(8), serial=False)

        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]

    # The dying thread's own traceback reaches pytest as an unhandled thread
    # exception. It is the mechanism under test, not a defect: CPython raises
    # it inside multiprocessing/pool.py's result handler with nothing to catch it.
    @pytest.mark.filterwarnings('ignore::pytest.PytestUnhandledThreadExceptionWarning')
    @needs_a_pool
    def test_an_unreconstructable_exception_raises_instead_of_hanging(self, monkeypatch):
        """The body's exception cannot be rebuilt in the client, so the pool's
        result-handler thread dies unpickling it -- still unguarded in CPython
        3.14.6. Every later result then waits on a thread that is gone."""
        monkeypatch.setattr(parallel, '_POLL_SECONDS', 0.2)
        parfor(_double_algorithm, range(4), serial=False)

        with pytest.raises(RuntimeError, match='result-handler'):
            parfor(_bad_ctor_algorithm, range(8), serial=False)

        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]


class TestTheCacheAndWorkerDeath:
    """A worker the pool silently replaced must not read as installed.

    ``Pool`` replaces a worker that dies by running the pool initializer and
    nothing else -- ``_repopulate_pool_static`` starts it with the pool's
    ``initializer`` and ``initargs``, which here is ``_worker_init``. So a
    replacement holds the barrier and neither the payload nor the BLAS pin,
    and a cache keyed on the payload alone would send it items regardless.

    Neither test kills a worker, and that is deliberate rather than timid.
    SIGKILLing an IDLE pool worker wedges the pool outright about one time in
    ``width``: ``SimpleQueue.get`` holds the inqueue read lock across
    ``recv_bytes``, so one idle worker is always inside it, and SIGKILL does
    not release a POSIX semaphore -- the replacement then blocks on the same
    lock for ever. A test in that shape hangs the suite intermittently, which
    is the failure class the dead-pool check exists to remove. So the
    client-side decision is tested where it is made, and the end-to-end run
    across a real respawn stays a probe. The SIGKILL test above is unaffected:
    it kills a worker that is BUSY running an item, which holds no lock.
    """

    @needs_a_pool
    def test_a_changed_roster_forces_a_reinstall(self, monkeypatch):
        """A pool whose membership has changed cannot read as installed.

        The roster is tampered with rather than really changed, because this
        is the whole of what the cache decides: it compares the pids the
        install ran in against the pids that are there now, and a difference
        of any kind has to be a miss.
        """
        parallel._shutdown_pool()
        blobs: list = []
        _count_installs(monkeypatch, blobs)

        parfor(_index_algorithm, range(4), ([10, 20, 30, 40], 7), serial=False)
        pool = parallel._POOL
        assert parallel._INSTALLED is not None
        blob, roster = parallel._INSTALLED
        monkeypatch.setattr(parallel, '_INSTALLED', (blob, roster[:-1] + (roster[-1] + 1,)))

        got = parfor(_index_algorithm, range(4), ([10, 20, 30, 40], 7), serial=False)

        assert got == [17, 27, 37, 47]
        assert len(blobs) == 2
        assert parallel._POOL is pool
        assert parallel._INSTALLED[1] == tuple(sorted(worker.pid for worker in pool._pool))

    @needs_a_pool
    def test_no_worker_runs_a_body_without_having_run_the_install(self, monkeypatch):
        """The invariant the BLAS pin rests on, asserted on the hit path.

        The pin fires inside ``_parfor_install``, which a hit skips, so what
        keeps a worker pinned is that it cannot run a body at all unless it
        ran the install in its own lifetime. Both calls carry the same
        payload, so the second is a hit; every pid that comes back from it
        must be one the install map really ran in, which is exactly what
        ``_INSTALLED[1]`` records -- the map's own return value, not a
        client-side guess at who was there.
        """
        parallel._shutdown_pool()
        blobs: list = []
        _count_installs(monkeypatch, blobs)

        parfor(_blas_pid_algorithm, range(4 * poolsize()), serial=False)
        seen = parfor(_blas_pid_algorithm, range(4 * poolsize()), serial=False)

        assert len(blobs) == 1, 'the second call reinstalled, so it is not the hit path'
        sampled = {pid for pid, _ in seen}
        assert sampled == set(parallel._INSTALLED[1]), (
            f'a body ran in a worker the install never reached: {sampled} vs {parallel._INSTALLED[1]}'
        )
        assert {count for _, counts in seen for count in counts} == {1}


class TestParforIsThreadSafe:
    """The workers hold one broadcast between them, so two client threads
    installing concurrently swap each other's payloads.

    Without a lock, that gives wrong results with no exception and no hang,
    just other people's numbers: measured without it, 400 rounds x 2 threads
    gave 176 and 216 wrong results respectively. Without it, two threads
    entering a fresh session also build two pools, of which one leaks until
    garbage collection.
    """

    @needs_a_pool
    def test_two_client_threads_never_swap_broadcasts(self):
        problems = []

        def hammer(tag):
            try:
                for _ in range(20):
                    got = parfor(_tag_algorithm, range(4), (tag,), serial=False)
                    if got != [(n, tag) for n in range(4)]:
                        problems.append((tag, got))
            except BaseException as error:  # noqa: BLE001 -- reported, not swallowed
                problems.append((tag, repr(error)))

        threads = [threading.Thread(target=hammer, args=(tag,)) for tag in ('A', 'B')]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=180)

        assert not any(thread.is_alive() for thread in threads), 'a thread is still running: the lock deadlocked'
        assert problems == []

    @needs_a_pool
    def test_two_client_threads_sharing_a_broadcast_are_correct(self, monkeypatch):
        """The hammer above tags its threads 'A' and 'B', so every call misses.

        Two threads carrying the SAME broadcast is the interleaving where the
        cache hits across threads, and it is the one where two threads swapping
        broadcasts would be fatal without the client lock. It is safe for the
        same reason the key is the bytes: the payload thread B skips installing
        is byte-identical to the one thread A installed, so B is entitled to it.
        """
        parallel._shutdown_pool()
        blobs: list = []
        _count_installs(monkeypatch, blobs)
        problems = []

        def hammer():
            try:
                for _ in range(20):
                    got = parfor(_tag_algorithm, range(4), ('shared',), serial=False)
                    if got != [(n, 'shared') for n in range(4)]:
                        problems.append(got)
            except BaseException as error:  # noqa: BLE001 -- reported, not swallowed
                problems.append(repr(error))

        threads = [threading.Thread(target=hammer) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=180)

        assert not any(thread.is_alive() for thread in threads), 'a thread is still running: the lock deadlocked'
        assert problems == []
        assert len(blobs) == 1, 'forty calls carrying one payload installed it more than once'

    @needs_a_pool
    def test_a_fresh_session_builds_exactly_one_pool(self, monkeypatch):
        parallel._shutdown_pool()
        built = []
        real_pool = parallel._MP_CONTEXT.Pool

        def counting_pool(*args, **kwargs):
            built.append(1)
            return real_pool(*args, **kwargs)

        monkeypatch.setattr(parallel._MP_CONTEXT, 'Pool', counting_pool)
        threads = [threading.Thread(target=parfor, args=(_double_algorithm, range(4)), kwargs={'serial': False})]
        threads.append(threading.Thread(target=parfor, args=(_double_algorithm, range(4)), kwargs={'serial': False}))
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)

        assert built == [1]

    @needs_a_pool
    def test_a_parfor_reached_from_a_callback_runs_serially(self):
        """Re-entering the parallel path from a progress callback would
        install a second broadcast over the one the outer call is still
        using. The lock is re-entrant, so it would not even deadlock -- it
        would return wrong numbers. The thread-local flag is what stops it."""
        seen = []

        def tick():
            seen.append(parfor(_pid_algorithm, range(4), serial=False))

        parfor(_double_algorithm, range(4), serial=False, progress=tick)

        assert seen == [[os.getpid()] * 4] * 4


_GUARDED = """
from spintropy import parfor

def body(n):
    return 2 * n

{guard}
    print('RESULT', parfor(body, range(4), serial=False))
"""

_UNGUARDED = """
from spintropy import parfor

def body(n):
    return 2 * n

print('RESULT', parfor(body, range(4), serial=False))
"""


class TestTheGuardMatcherIsFailOpen:
    """The matcher asks whether the author is guard-AWARE, not which guard.

    Recognising guards positively cannot be made reliable: a positive matcher
    that was tried refused seven of seventeen spellings that run correctly --
    ``and``-combined tests, ``match`` statements, an inverted test with an
    ``else``, and the flag-variable form, which is not reachable by
    shape-matching at all. Every one of those would be a working user script
    broken by this library.
    """

    @pytest.mark.parametrize(
        'guard',
        [
            "if __name__ == '__main__':",
            'if __name__ == "__main__":',
            "if '__main__' == __name__:",
            "if __name__ in ('__main__',):",
            "if __name__ in ['__main__']:",
            "if __name__ == '__main__' and True:",
            "if __name__ == '__main__' or False:",
            "if not __name__ != '__main__':",
            "if __name__ != '__main__':\n    pass\nelse:",
            "_IS_MAIN = __name__ == '__main__'\nif _IS_MAIN:",
            "match __name__:\n  case '__main__':",
            "_ = 1 if __name__ == '__main__' else 2\nif True:",
        ],
    )
    def test_a_guard_aware_file_is_left_alone(self, guard):
        tree = ast.parse(f'{guard}\n    pass\n')
        assert parallel._tests_dunder_name(tree)

    @pytest.mark.parametrize(
        'source',
        [
            'x = 1\nprint(x)\n',
            "def f():\n    return '__main__'\nf()\n",
            "if len('__main__') > 2:\n    pass\n",
        ],
    )
    def test_a_file_that_never_tests_the_name_is_caught(self, source):
        """A string '__main__' somewhere is not a test of __name__."""
        assert not parallel._tests_dunder_name(ast.parse(source))


class TestTheUnguardedMainRefusal:
    """A script the workers re-run must be refused before any process exists.

    Under 'spawn' -- Windows' only start method -- an unguarded script is
    re-run by every worker, and the pool replaces workers as fast as they
    die. Under 'forkserver' the pool's server process runs it once. Either
    way the module-level parfor() call executes again and asks for a pool of
    its own.
    """

    @pytest.mark.parametrize(
        'guard',
        ["if __name__ == '__main__':", "if __name__ == '__main__' and True:", "match __name__:\n  case '__main__':"],
    )
    @needs_a_pool
    def test_a_guarded_script_runs(self, tmp_path, guard):
        code, output = _run_script(tmp_path, _GUARDED.format(guard=guard))
        assert 'RESULT [0, 2, 4, 6]' in output, output
        assert code == 0

    @needs_a_pool
    def test_an_unguarded_script_is_refused(self, tmp_path):
        code, output = _run_script(tmp_path, _UNGUARDED)
        assert code != 0
        assert 'ParforGuardError' in output, output

    @needs_a_pool
    def test_the_refusal_names_the_line_and_composes_the_fix(self, tmp_path):
        _, output = _run_script(tmp_path, _UNGUARDED)
        assert 'case.py:7' in output, output
        assert "if __name__ == '__main__':" in output
        assert 'result = parfor(body, ...)' in output

    @needs_a_pool
    def test_the_message_describes_the_start_method_in_force(self, tmp_path):
        """The mechanism differs between the two, and a message that
        misstates it is worse than none: under forkserver the file is re-run
        ONCE, in the server, not once per worker."""
        _, output = _run_script(tmp_path, _UNGUARDED)
        assert f'start method {parallel._START_METHOD!r}' in output, output

    @needs_a_pool
    def test_a_call_reached_from_a_function_is_still_caught(self, tmp_path):
        """The statement that re-runs is the call to the function, not the
        parfor inside it, so the frame walk has to look past its own caller."""
        source = _UNGUARDED.replace(
            "print('RESULT', parfor(body, range(4), serial=False))",
            "def go():\n    print('RESULT', parfor(body, range(4), serial=False))\n\ngo()",
        )
        code, output = _run_script(tmp_path, source)
        assert code != 0
        assert 'ParforGuardError' in output, output


class TestTheRefusalHasNarrowBlastRadius:
    """Every early return in the check is a decision to stay quiet.

    A false negative leaves a script exactly as badly off as it is today.
    A false positive breaks a program that works. These pin the cases where
    the check must say nothing.
    """

    def test_an_unguarded_script_still_runs_serially(self, tmp_path):
        """SPINTROPY_SERIAL=1 is the escape, and a serial run is safe: no
        worker exists to re-run anything. Both batch runners set it."""
        code, output = _run_script(tmp_path, _UNGUARDED, env={'SPINTROPY_SERIAL': '1'})
        assert 'RESULT [0, 2, 4, 6]' in output, output
        assert code == 0

    def test_an_unguarded_serial_call_site_is_not_refused(self, tmp_path):
        source = _UNGUARDED.replace('serial=False', 'serial=True')
        code, output = _run_script(tmp_path, source)
        assert 'RESULT [0, 2, 4, 6]' in output, output
        assert code == 0

    @needs_a_pool
    def test_a_debugger_does_not_turn_a_guarded_script_into_a_refusal(self, tmp_path):
        """pdb clears and reuses __main__'s dict, so its own module frame
        passes the globals test. Anchoring the frame on the filename as well
        is what stops the check asking whether a line deep inside pdb.py is
        guarded in a seven-line user script."""
        script = tmp_path / 'case.py'
        script.write_text(_GUARDED.format(guard="if __name__ == '__main__':"))
        finished = subprocess.run(
            [sys.executable, '-m', 'pdb', str(script)],
            input='continue\nquit\n',
            capture_output=True,
            text=True,
            timeout=300,
            cwd=_REPO_ROOT,
        )
        assert 'RESULT [0, 2, 4, 6]' in finished.stdout + finished.stderr

    @needs_a_pool
    def test_a_script_edited_while_it_runs_is_not_refused(self, tmp_path):
        """f_lineno belongs to the code compiled at launch; the text comes
        from the disk now. An editor save mid-run shifts every line, and a
        line number read against the wrong file is a guess -- so the check
        proves the source still compiles to the running code first."""
        source = _GUARDED.format(guard="if __name__ == '__main__':").replace(
            'from spintropy import parfor',
            'from spintropy import parfor\nimport pathlib\n'
            "pathlib.Path(__file__).write_text('# shifted\\n' * 60 + pathlib.Path(__file__).read_text())",
        )
        code, output = _run_script(tmp_path, source)
        assert 'RESULT [0, 2, 4, 6]' in output, output
        assert code == 0


class TestABodyNoWorkerCanImportIsRefused:
    """The body crosses to a worker by qualified name, so it must be
    importable there. Both shapes here surface today as ``AttributeError:
    module '__mp_main__' has no attribute ...`` from inside a worker."""

    @needs_a_pool
    def test_a_body_defined_under_the_guard_is_refused(self, tmp_path):
        source = (
            'from spintropy import parfor\n\n'
            "if __name__ == '__main__':\n"
            '    def body(n):\n        return 2 * n\n\n'
            "    print('RESULT', parfor(body, range(4), serial=False))\n"
        )
        code, output = _run_script(tmp_path, source)
        assert code != 0
        assert 'ParforGuardError' in output, output
        assert 'INSIDE the' in output
        assert 'out here, so a worker can import it' in output

    @needs_a_pool
    def test_a_body_at_module_level_is_fine(self, tmp_path):
        code, output = _run_script(tmp_path, _GUARDED.format(guard="if __name__ == '__main__':"))
        assert 'RESULT [0, 2, 4, 6]' in output, output


class TestTheBodyContract:
    """Enforced with no fixture in play, which is the only way it protects anyone."""

    def test_a_lambda_body_is_refused(self):
        with pytest.raises(ValueError, match='module-level function'):
            parfor(lambda n: n, range(4), serial=True)

    def test_a_closure_body_is_refused(self):
        def _enclosing():
            captured = 3

            def _inner_algorithm(n):
                return n + captured

            return _inner_algorithm

        with pytest.raises(ValueError, match='module-level function'):
            parfor(_enclosing(), range(4), serial=True)

    def test_a_non_callable_body_is_refused(self):
        with pytest.raises(ValueError, match='must be a function'):
            parfor(42, range(4), serial=True)

    def test_the_check_holds_in_the_default_configuration(self):
        """The module-level check is unconditional, as every check is."""
        with pytest.raises(ValueError, match='module-level function'):
            parfor(lambda n: n, range(4), serial=True)


class TestGrumble:
    """The argument checks, which are unconditional."""

    def test_a_non_callable_reduction_is_refused(self):
        with pytest.raises(ValueError, match='reduction argument'):
            parfor(_double_algorithm, range(4), serial=True, reduction=0)

    def test_initial_without_a_reduction_is_refused(self):
        with pytest.raises(ValueError, match='meaningless without a reduction'):
            parfor(_double_algorithm, range(4), serial=True, initial=0)

    def test_a_non_callable_progress_is_refused(self):
        with pytest.raises(ValueError, match='progress argument'):
            parfor(_double_algorithm, range(4), serial=True, progress=0)

    @pytest.mark.parametrize('bad', [0, -1, 1.5, True, 'many'])
    def test_chunksize_must_be_a_positive_integer(self, bad):
        with pytest.raises(ValueError, match='chunksize argument'):
            parfor(_double_algorithm, range(4), serial=True, chunksize=bad)


class TestChunksizeOnTheParallelPath:
    """Every chunksize above 1 works on the parallel path.

    `Pool.imap` returns an `IMapIterator` at `chunksize=1` and a plain
    generator expression above it (CPython `multiprocessing/pool.py`), and
    `_drain_guarded` needs the iterator's `next(timeout=...)` to notice a pool
    that has stopped producing. Handed to `imap` as its own chunksize, every
    `k > 1` would raise `AttributeError: 'generator' object has no attribute
    'next'`, on the parallel path only -- the serial path never touches `imap`.

    The other chunksize test in this file passes `serial=True` and asserts the
    rejection of BAD values. These tests exercise the good ones, on the
    parallel path.
    """

    @needs_a_pool
    @pytest.mark.parametrize('chunksize', [1, 2, 5, 8, 64])
    def test_the_parallel_path_runs_at_every_chunksize(self, chunksize):
        assert parfor(_double_algorithm, range(8), serial=False, chunksize=chunksize) == [0, 2, 4, 6, 8, 10, 12, 14]

    @needs_a_pool
    @pytest.mark.parametrize('chunksize', [2, 5, 8, 37, 100])
    def test_item_order_survives_batching(self, chunksize):
        """Batching must not reorder: the fold and every index-assign call site
        in the examples corpus depend on collection in item order. 37 items so
        that the batch boundary lands mid-list for most of these."""
        serial = parfor(_index_algorithm, range(37), ([n * 3 for n in range(37)], 1), serial=True)
        batched = parfor(
            _index_algorithm, range(37), ([n * 3 for n in range(37)], 1), serial=False, chunksize=chunksize
        )
        assert batched == serial

    @needs_a_pool
    @pytest.mark.parametrize('chunksize', [2, 8, 100])
    def test_a_non_commutative_reduction_folds_identically(self, chunksize):
        """Subtraction, so a reordered fold gives a different number rather than
        the same one by luck. This is the property aht_benchmark's propagator
        product depends on."""
        import operator

        expected = 1000
        for value in parfor(_double_algorithm, range(37), serial=True):
            expected = operator.sub(expected, value)
        folded = parfor(
            _double_algorithm, range(37), serial=False, chunksize=chunksize, reduction=operator.sub, initial=1000
        )
        assert folded == expected

    @needs_a_pool
    def test_a_chunksize_larger_than_the_item_count_is_one_batch(self):
        """100 into 8 items is a single short batch, not an IndexError and not
        eight batches of one."""
        assert parfor(_double_algorithm, range(8), serial=False, chunksize=100) == [0, 2, 4, 6, 8, 10, 12, 14]

    @needs_a_pool
    def test_an_exception_still_propagates_from_a_batch(self):
        """A batch already queued cannot be cancelled, which is the documented
        cost of raising the chunksize -- but the traceback must still arrive."""
        with pytest.raises(ValueError, match='body failure'):
            parfor(_raise_algorithm, range(16), serial=False, chunksize=4)

    @needs_a_pool
    def test_progress_fires_once_per_item_not_once_per_batch(self):
        """`progress` is the DataQueue mirror and counts ITEMS. Batching must not
        turn 16 ticks into 4."""
        ticks = []
        parfor(_double_algorithm, range(16), serial=False, chunksize=4, progress=lambda: ticks.append(1))
        assert len(ticks) == 16

    def test_the_serial_path_ignores_chunksize_entirely(self):
        """It never reaches imap, so a chunksize test on this path says nothing about the parallel path."""
        for chunksize in (1, 3, 1000):
            assert parfor(_double_algorithm, range(4), serial=True, chunksize=chunksize) == [0, 2, 4, 6]

    def test_the_batch_runner_is_module_level_and_picklable(self):
        """`_parfor_chunk` crosses the task queue exactly as `_parfor_call` does,
        so it has to pickle by qualified name under every start method."""
        import pickle

        assert pickle.loads(pickle.dumps(parallel._parfor_chunk)) is parallel._parfor_chunk
        assert parallel._parfor_chunk.__qualname__ == '_parfor_chunk'


class TestIsSerial:
    """The machine conditions parfor owns."""

    def test_the_serial_switch(self, monkeypatch):
        monkeypatch.setenv('SPINTROPY_SERIAL', '1')
        assert parallel.is_serial()

    def test_the_worker_brand(self, monkeypatch):
        monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
        monkeypatch.setenv('SPINTROPY_WORKER', '1')
        assert parallel.is_serial()

    def test_mark_as_worker_sets_the_brand(self, monkeypatch):
        monkeypatch.setenv('SPINTROPY_WORKER', '0')
        parallel.mark_as_worker()
        assert os.environ['SPINTROPY_WORKER'] == '1'

    def test_a_single_core_machine_is_serial(self, monkeypatch):
        """Patch the name parallel.py imported, not the module it came from."""
        monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
        monkeypatch.delenv('SPINTROPY_WORKER', raising=False)
        monkeypatch.setattr(parallel, '_cpu_count', lambda: 1)
        assert parallel.is_serial()


class TestAMainModuleWithNoSpec:
    """pdb on CPython 3.11 empties `__main__` and puts no `__spec__` back, and starting a worker reads it."""

    @needs_a_pool
    def test_the_pool_still_starts(self, monkeypatch):
        main_module = sys.modules['__main__']
        monkeypatch.delattr(main_module, '__spec__')
        parallel._shutdown_pool()
        try:
            results = parfor(_pid_algorithm, range(2))
        finally:
            parallel._shutdown_pool()

        assert len(results) == 2
        assert main_module.__spec__ is None


class TestTheWarningStateTravelsToTheWorkers:
    """The client's warning state is replayed onto every worker, as `create.m` does.

    Upstream replays it so that a manual `warning('off',...)` -- the
    `autoexec.m` GPU deprecation switch is the case upstream names -- also
    holds inside `parfor`. Warning filters are per-process state, so a worker
    that is not forked from the client starts with the default set and loses
    the client's switch, and `parallel.py` pins `forkserver` with a `spawn`
    fallback, both of which start a worker that way.

    The switch asserted below is `error`, not `ignore`, because the suite's own
    configuration already suppresses a good deal and an `ignore` test passed
    with the replay removed. Turning a warning into an exception is something
    no ambient configuration here does, so the worker's answer is unambiguous.
    Verified by mutation: with `_replay_warning_filters` disabled, the first
    two tests fail.
    """

    @needs_a_pool
    def test_a_client_switch_holds_inside_the_workers(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            expected = _filter_keys()
            parallel._shutdown_pool()
            try:
                results = parfor(_warning_probe, range(4))
            finally:
                parallel._shutdown_pool()

        assert [verdict for _, verdict in results] == ['raised'] * 4
        # A worker may hold more, because a library it imports after the replay adds filters of its own
        assert [[key for key in expected if key not in held] for held, _ in results] == [[]] * 4

    @needs_a_pool
    def test_the_workers_do_not_keep_a_switch_the_client_has_dropped(self):
        """The control: the replay installs the client's state, not a union."""

        # The client drops the interpreter's default filters, which a worker starts with and must not keep
        interpreter_default = ('ignore', None, DeprecationWarning, None, 0)
        with warnings.catch_warnings():
            warnings.resetwarnings()
            warnings.simplefilter('ignore', UserWarning)
            expected = _filter_keys()
            parallel._shutdown_pool()
            try:
                results = parfor(_warning_probe, range(4))
            finally:
                parallel._shutdown_pool()

        assert [verdict for _, verdict in results] == ['passed'] * 4
        assert [[key for key in expected if key not in held] for held, _ in results] == [[]] * 4
        assert [interpreter_default in held for held, _ in results] == [False] * 4

    @needs_a_pool
    def test_a_switch_made_after_the_pool_was_built_reaches_the_reused_pool(self):
        """create.m replays onto an adopted pool too, so the workers follow the client, in both directions."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            parallel._shutdown_pool()
            try:
                before = parfor(_warning_probe, range(4))
                first_pool = parallel._POOL
                with warnings.catch_warnings():
                    warnings.simplefilter('error', UserWarning)
                    during = parfor(_warning_probe, range(4))
                after = parfor(_warning_probe, range(4))
                last_pool = parallel._POOL
            finally:
                parallel._shutdown_pool()

        assert first_pool is last_pool
        assert [verdict for _, verdict in before] == ['passed'] * 4
        assert [verdict for _, verdict in during] == ['raised'] * 4
        assert [verdict for _, verdict in after] == ['passed'] * 4

    @needs_a_pool
    def test_every_worker_of_a_reused_pool_takes_the_switch(self):
        """The replay rides the barrier-held install, so no worker is left with the old filters."""
        width = poolsize()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            parallel._shutdown_pool()
            try:
                parfor(_warning_probe, range(4))
                warnings.simplefilter('error', UserWarning)
                expected = len(warnings.filters)
                states = parfor(_report_worker_filters, range(4 * width), chunksize=1)
            finally:
                parallel._shutdown_pool()

        assert {count for _, count, _ in states} == {expected}
        assert all(first_filter == ('error', UserWarning) for _, _, first_filter in states)

    @needs_a_pool
    def test_unchanged_filters_force_no_second_install(self, monkeypatch):
        """The same payload under the same filters stays a cache hit, whatever else the session does."""
        blobs: list[bytes] = []
        _count_installs(monkeypatch, blobs)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            parallel._shutdown_pool()
            try:
                parfor(_warning_probe, range(4))
                parfor(_warning_probe, range(4))
                installs_with_the_same_filters = len(blobs)
                warnings.simplefilter('ignore', RuntimeWarning)
                parfor(_warning_probe, range(4))
                parfor(_warning_probe, range(4))
            finally:
                parallel._shutdown_pool()

        assert installs_with_the_same_filters == 1
        assert len(blobs) == 2

    @needs_a_pool
    def test_a_new_payload_under_the_same_filters_keeps_the_workers_warning_registries(self):
        """Only a change is replayed: a replay empties the registry that shows a 'default' warning once per location."""
        with warnings.catch_warnings():
            warnings.simplefilter('default', UserWarning)
            parallel._shutdown_pool()
            try:
                parfor(_warn_and_list_registry, range(16), ('first',))
                second = parfor(_warn_and_list_registry, range(16), ('second',))
            finally:
                parallel._shutdown_pool()

        assert any('first' in listing for listing in second)

    @needs_a_pool
    def test_a_filter_that_cannot_be_pickled_raises_on_a_new_and_on_a_reused_pool(self):
        """A category no worker could resolve is refused the same way whatever the pool's history."""

        class LocalWarning(UserWarning):
            pass

        with warnings.catch_warnings():
            parallel._shutdown_pool()
            try:
                parfor(_double_algorithm, range(4))
                warnings.simplefilter('ignore', LocalWarning)
                with pytest.raises(Exception, match='LocalWarning'):
                    parfor(_double_algorithm, range(4))
                parallel._shutdown_pool()
                with pytest.raises(Exception, match='LocalWarning'):
                    parfor(_double_algorithm, range(4))
            finally:
                parallel._shutdown_pool()

    @needs_a_pool
    def test_a_client_ignore_silences_a_reused_pool_that_was_showing_the_warning(self):
        """The workers show the warning, the client ignores it, and the same pool and payload stop showing it."""
        with warnings.catch_warnings():
            warnings.simplefilter('always', UserWarning)
            parallel._shutdown_pool()
            try:
                shown_before = parfor(_count_warnings_shown, range(4))
                first_pool = parallel._POOL
                warnings.simplefilter('ignore', UserWarning)
                shown_after = parfor(_count_warnings_shown, range(4))
                last_pool = parallel._POOL
            finally:
                parallel._shutdown_pool()

        assert first_pool is last_pool
        assert shown_before == [1] * 4
        assert shown_after == [0] * 4

    @needs_a_pool
    def test_a_pool_built_inside_a_transient_error_block_does_not_keep_the_error(self):
        """Once the block has ended, a body that warns returns its items instead of raising from the worker."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            parallel._shutdown_pool()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('error', UserWarning)
                    inside_block = parfor(_warning_probe, range(4))
                first_pool = parallel._POOL
                after_block = parfor(_warn_and_return, range(4))
                last_pool = parallel._POOL
            finally:
                parallel._shutdown_pool()

        assert first_pool is last_pool
        assert [verdict for _, verdict in inside_block] == ['raised'] * 4
        assert after_block == [0, 1, 2, 3]

    @needs_a_pool
    def test_a_filter_switch_leaves_the_answers_of_a_reused_pool_alone(self):
        """The same loop gives the same answers, in order, before a filter switch and after it."""
        with warnings.catch_warnings():
            parallel._shutdown_pool()
            try:
                before_switch = parfor(_double_algorithm, range(16))
                warnings.simplefilter('ignore', RuntimeWarning)
                after_switch = parfor(_double_algorithm, range(16))
            finally:
                parallel._shutdown_pool()

        assert before_switch == [2 * n for n in range(16)]
        assert after_switch == before_switch

    def test_the_replay_round_trips_a_compiled_filter(self):
        """`filterwarnings` compiles the patterns, so the replay must undo that."""

        with warnings.catch_warnings():
            warnings.resetwarnings()
            warnings.filterwarnings('ignore', message='^probe', category=UserWarning, module='some.mod', lineno=7)
            captured = warnings.filters[:]

        with warnings.catch_warnings():
            warnings.resetwarnings()
            parallel._replay_warning_filters(captured)
            replayed = warnings.filters[:]

        assert len(replayed) == len(captured)
        for was, now in zip(captured, replayed):
            assert was[0] == now[0]
            assert (was[1] is None) == (now[1] is None)
            assert was[1] is None or was[1].pattern == now[1].pattern
            assert was[2] is now[2]
            assert (was[3] is None) == (now[3] is None)
            assert was[3] is None or was[3].pattern == now[3].pattern
            assert was[4] == now[4]

    def test_the_replay_survives_a_plain_string_module(self):
        """The interpreter's own default filters carry strings, not patterns.

        Found by the pool tests above failing with
        `AttributeError: 'str' object has no attribute 'pattern'` the first
        time they ran, which is the only place this spelling shows up.
        """

        with warnings.catch_warnings():
            warnings.resetwarnings()
            parallel._replay_warning_filters([('ignore', None, UserWarning, 'plain.module', 0)])
            installed = warnings.filters[0]

        assert installed[0] == 'ignore'
        assert installed[3].pattern == 'plain.module'


def _add_the_broadcast(item, addend):
    """A body the serial path can call and pickle can name."""

    return item + addend


def test_the_serial_path_serialises_the_broadcast_as_well(monkeypatch):
    """The cost of a broadcast is paid with no pool at all: `_grumble` pickles it to check it."""

    original = parallel._refuse_unpicklable
    payloads = []

    def recording(body, broadcast):
        payloads.append(broadcast)
        return original(body, broadcast)

    monkeypatch.setattr(parallel, '_refuse_unpicklable', recording)
    results = parfor(_add_the_broadcast, range(3), broadcast=(10,), serial=True)
    assert list(results) == [10, 11, 12]
    assert payloads == [(10,)]


class _GpuNamedBackend(NumpyBackend):
    """A backend that answers to the GPU backend's name and computes on the host, for the decisions that read the
    name: the pool's width, the backend an install carries, and the cache key."""

    name = 'gpu'


class _FakeCupy:
    """Stands in for the cupy module as `_take_device` reads it: a device count, and devices that can be made
    current."""

    def __init__(self, device_count):
        self.used: list[int] = []
        self.cuda = types.SimpleNamespace(
            runtime=types.SimpleNamespace(getDeviceCount=lambda: device_count),
            Device=lambda device: types.SimpleNamespace(use=lambda: self.used.append(device)),
        )


class _Witness:
    """Records, as it is unpickled, the install events that came before it, so an install's order can be read back."""

    def __reduce__(self):
        return (_record_unpickling, ())


# What the install did, in order, and what had been done when the witness was unpickled
_INSTALL_EVENTS: list = []
_WITNESS_EVENTS: list = []


def _record_unpickling():
    _WITNESS_EVENTS.append(('unpickled', tuple(_INSTALL_EVENTS)))
    return None


class TestTheWorkersComputeWithTheClientsBackend:
    """MATLAB's pool workers compute on the GPU, sharing the devices, and a gpuArray reaches a worker on that
    worker's device. The install carries the client's backend name, a slot of the worker's own, and whether the call
    uses the GPU; the worker takes the backend, then, in a call that uses the GPU, makes its device current, and only
    then unpickles the payload, whose device arrays are made on the current device. The device count is a stand-in of
    two, so that the test runs on a host with one GPU or none."""

    @pytest.fixture
    def install_in_process(self, monkeypatch):
        """`_parfor_install` run in this process, with the backend switch and the device choice recorded, the barrier
        and the BLAS pin stood in for, and this process's worker state restored afterwards."""
        events = _INSTALL_EVENTS
        events.clear()
        backend = {'name': 'cpu'}

        def recording_set_backend(name):
            events.append(('set_backend', name))
            backend['name'] = name

        monkeypatch.setattr(parallel, 'get_backend', lambda: types.SimpleNamespace(name=backend['name']))
        monkeypatch.setattr(parallel, 'set_backend', recording_set_backend)
        monkeypatch.setattr(parallel, '_take_device', lambda slot: events.append(('take_device', slot)))
        monkeypatch.setattr(
            parallel.threadpoolctl, 'ThreadpoolController', lambda: types.SimpleNamespace(lib_controllers=[])
        )
        monkeypatch.setattr(
            parallel,
            '_parfor_state',
            {'warn_state': warnings.filters[:], 'barrier': types.SimpleNamespace(wait=lambda timeout=None: None)},
        )
        _WITNESS_EVENTS.clear()
        return events

    def test_the_backend_and_the_device_come_before_the_unpickling(self, install_in_process):
        blob = pickle.dumps((_double_algorithm, (_Witness(),)))
        parallel._parfor_install((blob, warnings.filters[:], 'gpu', 1, True))
        assert _WITNESS_EVENTS == [('unpickled', (('set_backend', 'gpu'), ('take_device', 1)))]

    def test_a_gpu_install_for_a_call_on_the_host_takes_the_backend_and_no_device(self, install_in_process):
        blob = pickle.dumps((_double_algorithm, (_Witness(),)))
        parallel._parfor_install((blob, warnings.filters[:], 'gpu', 1, False))
        assert _WITNESS_EVENTS == [('unpickled', (('set_backend', 'gpu'),))]

    def test_a_cpu_install_neither_switches_nor_takes_a_device(self, install_in_process):
        blob = pickle.dumps((_double_algorithm, (_Witness(),)))
        parallel._parfor_install((blob, warnings.filters[:], 'cpu', 0, False))
        assert _WITNESS_EVENTS == [('unpickled', ())]

    @pytest.mark.parametrize('uses_gpu', [True, False])
    def test_every_worker_is_sent_the_clients_backend_and_a_slot_of_its_own(self, monkeypatch, uses_gpu):
        sent = []

        class _ReadyPool:
            def map_async(self, function, payloads, chunksize):
                sent.extend(payloads)
                return types.SimpleNamespace(ready=lambda: True, get=lambda: list(range(100, 100 + len(payloads))))

        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _GpuNamedBackend())
        monkeypatch.setattr(parallel, '_WARN_STATE_SENT', None)
        monkeypatch.setattr(parallel, '_BACKEND_SENT', None)
        monkeypatch.setattr(parallel, '_USES_GPU_SENT', None)
        parallel._install_guarded(_ReadyPool(), [], b'payload', 2, uses_gpu)
        assert [payload[2:] for payload in sent] == [('gpu', 0, uses_gpu), ('gpu', 1, uses_gpu)]
        assert (parallel._BACKEND_SENT, parallel._USES_GPU_SENT) == ('gpu', uses_gpu)

    def test_two_slots_take_two_devices_and_keep_them(self, monkeypatch):
        fake_cupy = _FakeCupy(device_count=2)
        monkeypatch.setitem(sys.modules, 'cupy', fake_cupy)
        chosen = []
        for slot in (0, 1):
            monkeypatch.setattr(parallel, '_parfor_state', {})
            parallel._take_device(slot)
            parallel._take_device(slot)
            chosen.append(parallel._parfor_state['device'])
        assert chosen == [0, 1]
        assert fake_cupy.used == [0, 0, 1, 1]

    def test_a_slot_beyond_the_devices_wraps(self, monkeypatch):
        monkeypatch.setitem(sys.modules, 'cupy', _FakeCupy(device_count=2))
        monkeypatch.setattr(parallel, '_parfor_state', {})
        parallel._take_device(3)
        assert parallel._parfor_state['device'] == 1

    @pytest.mark.parametrize('sent, reinstalls', [('gpu', True), ('cpu', False)])
    def test_the_install_cache_keys_on_the_backend(self, monkeypatch, sent, reinstalls):
        """Bytes and roster unchanged: only a change of backend since the last install makes it reinstall."""
        installs: list[bytes] = []

        def counting_install(pool, procs, blob, width, uses_gpu):
            installs.append(blob)
            return ()

        monkeypatch.setattr(parallel, '_install_guarded', counting_install)
        monkeypatch.setattr(parallel, '_workers_already_hold', lambda procs, blob: True)
        monkeypatch.setattr(parallel, '_WARN_STATE_SENT', warnings.filters[:])
        monkeypatch.setattr(parallel, '_BACKEND_SENT', sent)
        monkeypatch.setattr(parallel, '_USES_GPU_SENT', False)
        monkeypatch.setattr(parallel, '_INSTALLED', (b'payload', ()))
        parallel._install_unless_held(None, [], b'payload', 2, False)
        assert installs == ([b'payload'] if reinstalls else [])

    @pytest.mark.parametrize('sent, reinstalls', [(True, True), (False, False)])
    def test_the_install_cache_keys_on_whether_the_call_uses_the_gpu(self, monkeypatch, sent, reinstalls):
        """Bytes, roster and backend unchanged: a call on the host after one on the GPU reinstalls, and only then."""
        installs: list[bytes] = []

        def counting_install(pool, procs, blob, width, uses_gpu):
            installs.append(blob)
            return ()

        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _GpuNamedBackend())
        monkeypatch.setattr(parallel, '_install_guarded', counting_install)
        monkeypatch.setattr(parallel, '_workers_already_hold', lambda procs, blob: True)
        monkeypatch.setattr(parallel, '_WARN_STATE_SENT', warnings.filters[:])
        monkeypatch.setattr(parallel, '_BACKEND_SENT', 'gpu')
        monkeypatch.setattr(parallel, '_USES_GPU_SENT', sent)
        monkeypatch.setattr(parallel, '_INSTALLED', (b'payload', ()))
        parallel._install_unless_held(None, [], b'payload', 2, False)
        assert installs == ([b'payload'] if reinstalls else [])

    def test_the_cpu_width_never_asks_for_devices(self, monkeypatch):
        def refuse():
            raise AssertionError('the CPU backend asked for the device count')

        monkeypatch.setattr(parallel, 'poolsize', lambda: 8)
        monkeypatch.setattr(parallel, '_gpu_device_count', refuse)
        assert parallel._pool_width() == 8


_TWO_DEVICE_CUPY = {
    'cupy/__init__.py': 'class ndarray:\n    pass\n\n\nfrom cupy import cuda  # noqa: E402\n',
    'cupy/cuda/__init__.py': (
        'from cupy.cuda import runtime  # noqa: F401\n\n_current = [0]\n\n\n'
        'class Device:\n'
        '    def __init__(self, device=None):\n'
        '        self.id = _current[0] if device is None else device\n\n'
        '    def use(self):\n'
        '        _current[0] = self.id\n'
    ),
    'cupy/cuda/runtime.py': 'def getDeviceCount():\n    return 2\n',
    'cupyx/__init__.py': '',
    'cupyx/scipy/__init__.py': '',
    'cupyx/scipy/sparse.py': '',
    'cupyx/scipy/linalg.py': '',
    'cupy_backends/__init__.py': '',
    'cupy_backends/cuda/__init__.py': '',
    'cupy_backends/cuda/libs/__init__.py': '',
    'cupy_backends/cuda/libs/cusparse.py': 'class CuSparseError(RuntimeError):\n    pass\n',
}

_BACKEND_TRAVELS_PROBE = """
import os
import time

# poolsize() reads the affinity mask: two CPUs, as many as the stand-in devices, so both backends give a width of two
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

import cupy
from spintropy import parfor
from spintropy.kernel.backend import get_backend, set_backend
from spintropy.kernel.utilities import parallel

SEEN = {}


class Witness:
    def __reduce__(self):
        return (witness, ())


def witness():
    SEEN['backend'] = get_backend().name
    SEEN['device'] = cupy.cuda.Device().id
    return Witness()


def body(n, ignored, spin_system):
    time.sleep(0.2)
    return (os.getpid(), get_backend().name, cupy.cuda.Device().id, SEEN['backend'], SEEN['device'])


if __name__ == '__main__':
    gpu_system = {'sys': {'enable': ['gpu']}}
    set_backend('gpu')
    for row in sorted(set(parfor(body, range(8), (Witness(), gpu_system), serial=False))):
        print('GPU', *row)
    set_backend('cpu')
    for row in sorted(set(parfor(body, range(8), (Witness(), gpu_system), serial=False))):
        print('CPU', *row)
    parallel._shutdown_pool()
"""


class TestTwoStandInDevicesEndToEnd:
    """The whole worker path in a fresh interpreter, whose workers import a stand-in cupy that reports two devices.
    Under the GPU backend, in a call whose broadcast holds a spin system that asks for the GPU, each of two workers
    computes on the GPU backend, on a device of its own, and that backend and that device were current when the
    payload was unpickled. The same bytes sent next under the CPU backend reach the same two workers, since the width
    is two either way, and are installed again, so that the workers compute on the CPU: an install cache that ignored
    the backend would hit, and leave them on the GPU backend."""

    @needs_a_pool
    def test_two_workers_two_devices_and_a_cache_that_keys_on_the_backend(self, tmp_path):
        if len(os.sched_getaffinity(0)) < 2:
            pytest.skip('two CPUs are needed for two workers')
        fake = tmp_path / 'fake_cupy'
        for relative, text in _TWO_DEVICE_CUPY.items():
            (fake / relative).parent.mkdir(parents=True, exist_ok=True)
            (fake / relative).write_text(text)
        path = os.pathsep.join([str(fake), os.environ.get('PYTHONPATH', '')]).rstrip(os.pathsep)
        code, output = _run_script(
            tmp_path, _BACKEND_TRAVELS_PROBE, env={'PYTHONPATH': path}, unset=('SPINTROPY_SERIAL',)
        )
        assert code == 0, output
        rows = [line.split() for line in output.splitlines() if line.startswith(('GPU ', 'CPU '))]
        gpu_rows = [row[1:] for row in rows if row[0] == 'GPU']
        cpu_rows = [row[1:] for row in rows if row[0] == 'CPU']
        assert len({pid for pid, *_ in gpu_rows}) == 2, output
        assert all(
            backend == 'gpu' and seen == 'gpu' and device == seen_device
            for _, backend, device, seen, seen_device in gpu_rows
        ), output
        assert sorted(device for _, _, device, _, _ in gpu_rows) == ['0', '1'], output
        assert {pid for pid, *_ in cpu_rows} == {pid for pid, *_ in gpu_rows}, output
        assert all(backend == 'cpu' and seen == 'cpu' for _, backend, _, seen, _ in cpu_rows), output


class _StandInDeviceArray:
    """Stands in for a device array in a call's broadcast or among its items: the backend below holds it as one."""


class _StandInGpuBackend(NumpyBackend):
    """The GPU backend as a client reads it, with no GPU: its name, and device arrays that are _StandInDeviceArray."""

    name = 'gpu'
    xp = types.SimpleNamespace(ndarray=_StandInDeviceArray)

    def is_gpu(self, x):
        return isinstance(x, _StandInDeviceArray)


def _standin_cupy(device_count):
    """A stand-in cupy, cupyx and cupy_backends, as files: its cupy reports `device_count` devices and records in
    cupy.cuda.USED every device the process makes current, through Device.use() or runtime.setDevice(). Making a
    device current is the step that opens a CUDA context on it."""
    return {
        'cupy/__init__.py': 'class ndarray:\n    pass\n\n\nfrom cupy import cuda  # noqa: E402\n',
        'cupy/cuda/__init__.py': (
            'from cupy.cuda import runtime  # noqa: F401\n\n'
            'USED = []\n'
            '_current = [0]\n\n\n'
            'class Device:\n'
            '    def __init__(self, device=None):\n'
            '        self.id = _current[0] if device is None else device\n\n'
            '    def use(self):\n'
            '        runtime.setDevice(self.id)\n'
        ),
        'cupy/cuda/runtime.py': (
            f'def getDeviceCount():\n    return {device_count}\n\n\n'
            'def getDevice():\n    from cupy import cuda\n\n    return cuda._current[0]\n\n\n'
            'def setDevice(device):\n'
            '    from cupy import cuda\n\n'
            '    cuda.USED.append(device)\n'
            '    cuda._current[0] = device\n'
        ),
        'cupyx/__init__.py': '',
        'cupyx/scipy/__init__.py': '',
        'cupyx/scipy/sparse.py': '',
        'cupyx/scipy/linalg.py': '',
        'cupy_backends/__init__.py': '',
        'cupy_backends/cuda/__init__.py': '',
        'cupy_backends/cuda/libs/__init__.py': '',
        'cupy_backends/cuda/libs/cusparse.py': 'class CuSparseError(RuntimeError):\n    pass\n',
    }


def _devices_taken(n, spin_system, extra):
    """This worker's pid, and every device it has made current so far, as the stand-in cupy recorded them."""
    import cupy

    time.sleep(0.15)
    return os.getpid(), tuple(cupy.cuda.USED)


class TestTheWorkersShareTheDevices:
    """create.m sizes its pool from the cores alone, whatever the number of GPUs, and the workers that compute on the
    GPU share the visible devices. So under the GPU backend the pool is poolsize() wide, its workers take the devices
    round robin, and a worker makes a device current, which opens a CUDA context on it, only in a call that computes
    on the GPU: one whose broadcast holds a spin system with 'gpu' in sys['enable'], or that carries a device array in
    the broadcast or among the items. What each worker made current is read in the worker, from a stand-in cupy that
    records it, so that these tests run on a host with one GPU or none."""

    @pytest.fixture
    def standin_gpu_session(self, tmp_path, monkeypatch):
        """A GPU session with no GPU. Returns a function that writes a stand-in cupy reporting a given number of
        devices where the next pool's workers import it, makes the client's backend a GPU one, and makes the pool
        three wide. The session pool is shut down before and after, so that no other test meets these workers, and
        the cupy modules this process imported meanwhile are dropped."""

        def start(device_count):
            # The workers start with this process's path, so the stand-in goes first on it
            fake = tmp_path / 'standin_cupy'
            for relative, text in _standin_cupy(device_count).items():
                (fake / relative).parent.mkdir(parents=True, exist_ok=True)
                (fake / relative).write_text(text)
            monkeypatch.syspath_prepend(str(fake))
            monkeypatch.setattr('spintropy.kernel.backend._active_backend', _StandInGpuBackend())
            monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
            monkeypatch.setattr(parallel, 'poolsize', lambda: 3)

        def cupy_modules():
            return {name for name in sys.modules if name.split('.')[0] in ('cupy', 'cupyx', 'cupy_backends')}

        before = {name: sys.modules[name] for name in cupy_modules()}
        parallel._shutdown_pool()
        yield start
        parallel._shutdown_pool()
        for name in cupy_modules() - set(before):
            del sys.modules[name]
        sys.modules.update(before)

    def test_the_gpu_width_is_poolsize_whatever_the_device_count(self, monkeypatch):
        """One device, two, or more devices than cores: the width is poolsize() each time."""
        monkeypatch.setattr('spintropy.kernel.backend._active_backend', _GpuNamedBackend())
        monkeypatch.setattr(parallel, 'poolsize', lambda: 8)
        widths = []
        for device_count in (1, 2, 16):
            monkeypatch.setattr(parallel, '_gpu_device_count', lambda count=device_count: count)
            widths.append(parallel._pool_width())
        assert widths == [8, 8, 8]

    @needs_a_pool
    def test_one_device_is_shared_by_a_pool_as_wide_as_poolsize(self, standin_gpu_session):
        """One device and a width of three: three workers compute the GPU call, none of them the client, each on
        device 0, where a pool one device wide would have run the loop serially in the client."""
        standin_gpu_session(1)
        rows = parfor(_devices_taken, range(12), ({'sys': {'enable': ['gpu']}}, None), serial=False)
        pids = {pid for pid, _ in rows}
        assert len(pids) == 3 and os.getpid() not in pids, rows
        assert all(used and set(used) == {0} for _, used in rows), rows

    @needs_a_pool
    @pytest.mark.parametrize('way', ['spin system', 'device array in the broadcast', 'device array among the items'])
    def test_a_worker_takes_a_device_only_in_a_call_on_the_gpu_and_the_devices_go_round_robin(
        self, standin_gpu_session, way
    ):
        """Two devices and three workers. A call on the host takes no device in any worker, though the session is a
        GPU one; the next call, which uses the GPU one way or another, has each of the same three workers take one
        device, so that the two devices are shared as 0, 1, 0. Among the items, the call that uses the GPU sends
        the very bytes the call on the host installed."""
        standin_gpu_session(2)
        host_system: dict = {'sys': {'enable': []}}
        gpu_system: dict = {'sys': {'enable': ['gpu']}}

        # A call on the host: a spin system without 'gpu', and host data
        host_rows = parfor(_devices_taken, range(12), (host_system, None), serial=False)

        # Then a call that uses the GPU, in the same pool
        items, broadcast = range(12), (host_system, None)
        if way == 'spin system':
            broadcast = (gpu_system, None)
        elif way == 'device array in the broadcast':
            broadcast = (host_system, _StandInDeviceArray())
        else:
            items = [_StandInDeviceArray() for _ in range(12)]
        gpu_rows = parfor(_devices_taken, items, broadcast, serial=False)

        # Three workers, none of them the client, and no device taken on the host
        host_pids = {pid for pid, _ in host_rows}
        assert len(host_pids) == 3 and os.getpid() not in host_pids, host_rows
        assert all(used == () for _, used in host_rows), host_rows

        # The same three workers on the GPU, each on one device, the two devices round robin
        devices_by_worker: dict[int, set] = {}
        for pid, used in gpu_rows:
            devices_by_worker.setdefault(pid, set()).update(used)
        assert set(devices_by_worker) == host_pids, gpu_rows
        assert all(len(devices) == 1 for devices in devices_by_worker.values()), gpu_rows
        assert sorted(device for devices in devices_by_worker.values() for device in devices) == [0, 0, 1], gpu_rows


def _pid_after_a_nap(n):
    """Report which process ran this item, after long enough for every worker of a small pool to be handed some."""
    time.sleep(0.05)
    return os.getpid()


def _model_cpus(monkeypatch, n_cpus):
    """poolsize() and is_serial() see n_cpus CPUs."""
    monkeypatch.setattr(POOLSIZE_MODULE, '_cpu_count', lambda: n_cpus)
    monkeypatch.setattr(parallel, '_cpu_count', lambda: n_cpus)


class TestTheWidthIsTheWorkerCountCappedByTheCpus:
    """create() passes the worker count sys['parallel'] gives to _request_pool_width while no pool runs, and the
    first parallel parfor() builds the pool min(count, CPUs) wide, the width poolsize() reports, where create.m
    caps the count by the cluster's NumWorkers before it starts its pool. With no count the width is the CPUs, as
    before. A count survives a discarded pool, so a failed call's next pool has the width the session asked for,
    and a width of one runs the loop serially in this process, where MATLAB runs a one-worker pool."""

    @pytest.fixture
    def no_session_pool(self):
        """No session pool before the test, and none left after it at a width the next test would not expect."""
        parallel._shutdown_pool()
        yield
        parallel._shutdown_pool()

    def test_with_no_count_the_width_is_the_cpus(self, monkeypatch):
        _model_cpus(monkeypatch, 5)
        POOLSIZE_MODULE._request_pool_width(None)
        assert parallel._pool_width() == 5

    @pytest.mark.parametrize('asked, width', [(1, 1), (3, 3), (5, 5), (240, 5)])
    def test_a_count_is_capped_by_the_cpus(self, monkeypatch, asked, width):
        _model_cpus(monkeypatch, 5)
        POOLSIZE_MODULE._request_pool_width(asked)
        assert parallel._pool_width() == width

    def test_the_cap_is_read_when_the_width_is(self, monkeypatch):
        """A count, not a width frozen at create(): a CPU set narrowed later narrows the pool, and widened, restores
        the count."""
        POOLSIZE_MODULE._request_pool_width(4)
        widths = []
        for cpus in (8, 2, 8):
            _model_cpus(monkeypatch, cpus)
            widths.append(parallel._pool_width())
        assert widths == [4, 2, 4]

    @needs_a_pool
    def test_the_pool_is_built_as_wide_as_the_count(self, monkeypatch, no_session_pool):
        _model_cpus(monkeypatch, 4)
        POOLSIZE_MODULE._request_pool_width(2)
        pids = set(parfor(_pid_after_a_nap, range(16), serial=False))
        assert len(pids) == 2 and os.getpid() not in pids
        assert parallel._running_pool_width() == 2
        assert len(parallel._POOL._pool) == 2

    @needs_a_pool
    def test_the_running_width_is_the_pools_and_none_without_one(self, monkeypatch, no_session_pool):
        _model_cpus(monkeypatch, 3)
        assert parallel._running_pool_width() is None
        parfor(_double_algorithm, range(4), serial=False)
        assert parallel._running_pool_width() == 3
        parallel._shutdown_pool()
        assert parallel._running_pool_width() is None

    @needs_a_pool
    def test_a_failed_call_is_followed_by_a_pool_as_wide_as_the_count(self, monkeypatch, no_session_pool):
        _model_cpus(monkeypatch, 4)
        POOLSIZE_MODULE._request_pool_width(2)
        with pytest.raises(ValueError, match='body failure'):
            parfor(_raise_algorithm, range(8), serial=False)
        assert parallel._POOL is None
        pids = set(parfor(_pid_after_a_nap, range(16), serial=False))
        assert len(pids) == 2 and os.getpid() not in pids

    @needs_a_pool
    def test_a_width_of_one_runs_in_this_process_and_builds_no_pool(self, monkeypatch, no_session_pool):
        _model_cpus(monkeypatch, 4)
        POOLSIZE_MODULE._request_pool_width(1)
        assert parfor(_pid_algorithm, range(4), serial=False) == [os.getpid()] * 4
        assert parallel._POOL is None
        assert parallel._running_pool_width() is None

    @needs_a_pool
    def test_a_count_does_not_resize_a_running_pool_until_it_is_rebuilt(self, monkeypatch, no_session_pool):
        """Only create() sets the count, and only while no pool runs; set behind its back, the next call rebuilds."""
        _model_cpus(monkeypatch, 4)
        POOLSIZE_MODULE._request_pool_width(3)
        parfor(_double_algorithm, range(4), serial=False)
        first = parallel._POOL
        parfor(_double_algorithm, range(4), serial=False)
        assert parallel._POOL is first and parallel._running_pool_width() == 3
        POOLSIZE_MODULE._request_pool_width(2)
        assert parallel._running_pool_width() == 3
        parfor(_double_algorithm, range(4), serial=False)
        assert parallel._POOL is not first and parallel._running_pool_width() == 2


def _model_affinity(monkeypatch, n_cpus):
    """This process may run on n_cpus CPUs, as os.sched_getaffinity reports them, outside a worker and allowed to
    run in parallel: the machine as both poolsize() and is_serial() read it, wherever the CPU count is computed."""
    monkeypatch.delenv('SPINTROPY_SERIAL', raising=False)
    monkeypatch.delenv('SPINTROPY_WORKER', raising=False)
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(n_cpus)))


def _create_asking_for_workers(count):
    """create() two coupled protons with sys['parallel'] = ['processes', count], as a script asks for a pool."""
    from spintropy import create

    sys_spec = {'magnet': 5.9, 'isotopes': ['1H', '1H'], 'output': 'hush', 'parallel': ['processes', count]}
    return create(sys_spec, {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[None, 10.0], [None, None]]}})


class TestThePoolIsAsWideAsPoolsizeSays:
    """poolsize.m reports the running pool's NumWorkers, and everything that sizes work by the pool reads it, so the
    pool parfor() builds must be exactly as wide as poolsize() says, under a worker count from create() as without."""

    @pytest.fixture
    def no_session_pool(self):
        """No session pool before the test or after it, so that create() sets the worker count."""
        parallel._shutdown_pool()
        yield
        parallel._shutdown_pool()

    def test_the_width_parfor_takes_is_poolsize_under_a_worker_count(self, monkeypatch, no_session_pool):
        _model_affinity(monkeypatch, 6)
        _create_asking_for_workers(3)
        assert poolsize() == 3
        assert parallel._pool_width() == poolsize()

    @needs_a_pool
    def test_the_pool_parfor_builds_has_as_many_workers_as_poolsize_says(self, monkeypatch, no_session_pool):
        _create_asking_for_workers(2)
        pids = set(parfor(_pid_after_a_nap, range(16), serial=False))
        assert os.getpid() not in pids
        assert len(pids) == poolsize() == parallel._running_pool_width() == 2


class TestOneWorkerAskedForLeavesTheClientParallel:
    """create.m keeps the head process at maxNumCompThreads(feature('numcores')) whatever sys.parallel asks for, so
    a worker count of one narrows the pool, which parfor() runs in this process, and not is_serial(), which gates the
    threads this process runs for itself."""

    def test_is_serial_stays_false_on_six_cpus_with_one_worker_asked_for(self, monkeypatch):
        parallel._shutdown_pool()
        _model_affinity(monkeypatch, 6)
        _create_asking_for_workers(1)
        assert poolsize() == 1
        assert parallel.is_serial() is False

    def test_one_cpu_is_still_serial_whatever_the_worker_count(self, monkeypatch):
        parallel._shutdown_pool()
        _model_affinity(monkeypatch, 1)
        _create_asking_for_workers(4)
        assert poolsize() == 1
        assert parallel.is_serial() is True


def _interrupt_disposition_algorithm(n):
    """Report which process ran this item, and whether that process ignores an interrupt."""
    time.sleep(0.05)
    return os.getpid(), signal.getsignal(signal.SIGINT) is signal.SIG_IGN


def _process_is_alive(pid):
    """Whether a process is still running; one that has exited and only waits to be reaped is not."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    except (OSError, IndexError):
        return True
    return fields[0] != 'Z'


def _spy_on_shutdown(monkeypatch):
    """Record, for each call of _shutdown_pool(), whether it asked for an orderly shutdown; the call still runs."""
    shutdown = parallel._shutdown_pool
    orderly_asked = []

    def recording(*args, **kwargs):
        orderly_asked.append(kwargs['orderly'] if 'orderly' in kwargs else (args[0] if args else True))
        return shutdown(*args, **kwargs)

    monkeypatch.setattr(parallel, '_shutdown_pool', recording)
    return orderly_asked


# A loop whose every item returns 32 MB, so that results are always in flight on the pool's pipes
# when the interrupt lands; the first result prints the workers' pids
_INTERRUPTED_LOOP = """
import signal
import sys
import time

import numpy
from spintropy import parfor
from spintropy.kernel.utilities import parallel


def body(item, size):
    time.sleep(0.05)
    return numpy.full(size, float(item))


def fold(total, block):
    return total + float(block[0])


SEEN = []


def announce():
    if not SEEN:
        SEEN.append(True)
        print('running', *[worker.pid for worker in parallel._POOL._pool], flush=True)


if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        total = parfor(body, list(range(2000)), (4_000_000,), reduction=fold, initial=0.0, progress=announce)
        print('finished', total, flush=True)
    except KeyboardInterrupt:
        print('interrupted', flush=True)
        raise
"""


class TestAnInterruptAbandonsThePool:
    """An interrupt sent to a run's whole process group must end the run.

    Pool.terminate() can wait for good on the result queue's write lock: a worker that died holding
    it never releases it, and a live worker blocked writing a large result nobody reads never
    reaches the sentinel. So the workers ignore the interrupt, which leaves it to the client, and
    the client abandons the pool, killing its workers without asking the pool to terminate. Every
    failure of a loop abandons the pool the same way, a body's exception included.
    """

    @pytest.fixture
    def no_session_pool(self):
        """No session pool before the test or after it."""
        parallel._shutdown_pool()
        yield
        parallel._shutdown_pool()

    @needs_a_pool
    def test_an_interrupted_loop_with_large_results_exits_and_leaves_no_worker(self, tmp_path):
        """The script runs in a process group of its own, and the interrupt goes to the group, as a
        terminal's Ctrl-C and ``timeout --signal=INT`` send it."""
        script = tmp_path / 'case.py'
        script.write_text(_INTERRUPTED_LOOP)
        environment = dict(os.environ)
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            environment[name] = '1'
        child = subprocess.Popen(
            [sys.executable, str(script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=environment,
            cwd=_REPO_ROOT,
            start_new_session=True,
        )
        lines = []
        running = threading.Event()

        def read_output():
            for line in child.stdout:
                lines.append(line)
                if line.startswith('running'):
                    running.set()
            running.set()

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        try:
            # The loop is running once its first result has been folded
            assert running.wait(timeout=120), 'the loop never started:\n' + ''.join(lines)
            announced = [line for line in lines if line.startswith('running')]
            assert announced, 'the loop ended before its first result:\n' + ''.join(lines)
            worker_pids = [int(word) for word in announced[0].split()[1:]]
            assert len(worker_pids) >= 2
            assert all(_process_is_alive(pid) for pid in worker_pids)

            # Let results pile up on the pipes, then interrupt the whole group
            time.sleep(1.0)
            sent = time.monotonic()
            os.killpg(child.pid, signal.SIGINT)
            try:
                returncode = child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pytest.fail('the interrupted loop was still running 20 s after the interrupt:\n' + ''.join(lines))
            elapsed = time.monotonic() - sent
            reader.join(timeout=10)
            output = ''.join(lines)

            # It ended by the interrupt, which reached the script as KeyboardInterrupt
            assert 'interrupted' in output and 'finished' not in output, output
            assert returncode == -signal.SIGINT, (returncode, elapsed, output)

            # No worker outlives it
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and any(_process_is_alive(pid) for pid in worker_pids):
                time.sleep(0.05)
            assert [pid for pid in worker_pids if _process_is_alive(pid)] == []
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            reader.join(timeout=10)

    @needs_a_pool
    def test_every_worker_ignores_the_interrupt_and_the_client_does_not(self, no_session_pool):
        handler = signal.getsignal(signal.SIGINT)
        assert handler is not signal.SIG_IGN
        seen = parfor(_interrupt_disposition_algorithm, range(16), serial=False)
        worker_pids = {worker.pid for worker in parallel._POOL._pool}
        assert len(seen) == 16
        assert {pid for pid, _ in seen} <= worker_pids
        assert os.getpid() not in worker_pids
        assert all(ignored for _, ignored in seen)
        assert signal.getsignal(signal.SIGINT) is handler

    @needs_a_pool
    def test_a_body_exception_abandons_the_pool(self, monkeypatch, no_session_pool):
        orderly_asked = _spy_on_shutdown(monkeypatch)
        with pytest.raises(ValueError, match='body failure'):
            parfor(_raise_algorithm, range(4), serial=False)
        assert orderly_asked == [False]
        assert parallel._POOL is None

    @needs_a_pool
    @pytest.mark.parametrize('leaving', [KeyboardInterrupt, SystemExit])
    def test_an_interrupt_or_an_exit_during_the_drain_abandons_the_pool(self, monkeypatch, no_session_pool, leaving):
        """The client is interrupted between two results, with the rest of the items still running."""
        orderly_asked = _spy_on_shutdown(monkeypatch)
        drain = parallel._drain_guarded

        def interrupted_drain(pool, procs, stream):
            for value in drain(pool, procs, stream):
                yield value
                raise leaving

        monkeypatch.setattr(parallel, '_drain_guarded', interrupted_drain)
        with pytest.raises(leaving):
            parfor(_pid_after_a_nap, range(16), serial=False)
        assert orderly_asked == [False]
        assert parallel._POOL is None

    @needs_a_pool
    def test_an_orderly_shutdown_asks_the_pool_to_terminate(self, monkeypatch, no_session_pool):
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        pool = parallel._POOL
        terminate = pool.terminate
        asked = []

        def recording():
            asked.append('terminate')
            return terminate()

        monkeypatch.setattr(pool, 'terminate', recording)
        parallel._shutdown_pool()
        assert asked == ['terminate']
        assert parallel._POOL is None

    @needs_a_pool
    def test_abandoning_never_asks_the_pool_to_terminate_and_leaves_no_worker(self, monkeypatch, no_session_pool):
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        pool = parallel._POOL
        workers = list(pool._pool)
        assert len(workers) >= 2 and all(worker.exitcode is None for worker in workers)
        terminate = pool.terminate
        asked = []

        def recording():
            asked.append('terminate')
            return terminate()

        monkeypatch.setattr(pool, 'terminate', recording)
        parallel._shutdown_pool(orderly=False)

        # The pool was never asked, the session holds none, and every worker is dead
        assert asked == []
        assert parallel._POOL is None and parallel._POOL_WIDTH == 0 and parallel._running_pool_width() is None
        assert [worker.pid for worker in workers if worker.exitcode is None] == []
        assert [worker.pid for worker in workers if _process_is_alive(worker.pid)] == []

        # Its maintenance thread replaces none of them
        time.sleep(0.5)
        built_with = [worker.pid for worker in workers]
        assert [worker.pid for worker in list(pool._pool) if worker.exitcode is None] == [], built_with
        assert asked == []

        # The next loop builds a pool of its own, and gives the right answer
        values = [10, 20, 30, 40]
        assert parfor(_index_algorithm, range(4), (values, 7), serial=False) == [17, 27, 37, 47]
        assert parallel._POOL is not None and parallel._POOL is not pool
        assert {worker.pid for worker in parallel._POOL._pool}.isdisjoint({worker.pid for worker in workers})


def _large_result_algorithm(n, size):
    """Return 8 * size bytes per item, so that results are in flight on the pool's pipes all through the loop."""
    time.sleep(0.05)
    return np.full(size, float(n))


def _fail_first_then_nap_algorithm(n):
    """Fail on the first item while the others are still running."""
    if n == 0:
        raise ValueError('body failure')
    time.sleep(0.05)
    return n


def _kill_and_see_the_exit_code(worker):
    """SIGKILL one pool worker, as the OOM killer would, and wait until its exit code can be read."""
    os.kill(worker.pid, signal.SIGKILL)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and worker.exitcode is None:
        time.sleep(0.02)
    assert worker.exitcode is not None


def _refuse_terminate(monkeypatch, pool):
    """Record each call of a pool's terminate(), and refuse it, so that a call that should never come cannot wait."""
    asked = []

    def recording():
        asked.append('terminate')
        raise RuntimeError('this pool must not be asked to terminate')

    monkeypatch.setattr(pool, 'terminate', recording)
    return asked


def _call_within(seconds, function):
    """Run a call in a thread of its own and fail if it has not returned in time, abandoning the pool it waits on."""
    outcome = {}

    def run():
        try:
            outcome['value'] = function()
        except BaseException as error:
            outcome['error'] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        parallel._shutdown_pool(orderly=False)
        thread.join(60)
        pytest.fail(f'the call had not returned {seconds} s after it began')
    if 'error' in outcome:
        raise outcome['error']
    return outcome['value']


def _live_workers(pool):
    """The pids of the workers a pool lists, replacements included, that are still running."""
    return [worker.pid for worker in list(pool._pool) if worker.exitcode is None and _process_is_alive(worker.pid)]


# A loop that succeeds, after which idle workers are SIGKILLed and the script simply ends
_IDLE_WORKERS_KILLED_THEN_EXIT = """
import os
import signal
import sys
import time

from spintropy import parfor
from spintropy.kernel.utilities import parallel


def body(item):
    time.sleep(0.02)
    return 2 * item


if __name__ == '__main__':
    assert parfor(body, list(range(16))) == [2 * item for item in range(16)]
    workers = list(parallel._POOL._pool)
    victims = workers if sys.argv[1] == 'all' else workers[:1]
    for worker in victims:
        os.kill(worker.pid, signal.SIGKILL)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and any(worker.exitcode is None for worker in victims):
        time.sleep(0.02)
    print('ending', *[worker.pid for worker in workers], flush=True)
"""


# A healthy loop, after which the script simply ends; whatever asks the pool to terminate, its own
# finalizer included, goes through the one method recorded here, which is replaced before the pool is built.
# The script imports nothing of multiprocessing before the package, so that the order of the exit hooks is the package's
_HEALTHY_LOOP_THEN_EXIT = """
import time

from spintropy import parfor
from spintropy.kernel.utilities import parallel


def body(item):
    time.sleep(0.02)
    return 2 * item


if __name__ == '__main__':
    import multiprocessing.pool

    terminate_pool = multiprocessing.pool.Pool.__dict__['_terminate_pool'].__func__

    def recording(cls, *args, **kwargs):
        print('asked to terminate', flush=True)
        return terminate_pool(cls, *args, **kwargs)

    multiprocessing.pool.Pool._terminate_pool = classmethod(recording)
    assert parfor(body, list(range(16))) == [2 * item for item in range(16)]
    print('ending', *[worker.pid for worker in parallel._POOL._pool], flush=True)
"""


class _ExitCodeCannotBeRead:
    """A stand-in for a pool worker whose exit code cannot be read."""

    pid = 0

    @property
    def exitcode(self):
        raise RuntimeError('the exit code cannot be read')


class TestAKilledWorkerNeverMakesTheClientWait:
    """A worker killed by SIGKILL, which is what the OOM killer sends, can die holding a lock of one of the
    pool's queues, and Pool.terminate() then waits on that lock for good. So a pool that has lost one of the
    workers it was built with is never asked to terminate and never used again: it is abandoned, by a failing
    loop, by the next loop, and at exit."""

    @pytest.fixture
    def no_session_pool(self):
        """No session pool before the test or after it."""
        parallel._shutdown_pool()
        yield
        parallel._shutdown_pool()

    @needs_a_pool
    def test_a_worker_killed_with_large_results_in_flight_raises_and_leaves_no_worker(
        self, monkeypatch, no_session_pool
    ):
        monkeypatch.setattr(parallel, '_POLL_SECONDS', 0.2)
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        pool = parallel._POOL
        workers = list(pool._pool)
        asked = _refuse_terminate(monkeypatch, pool)
        folded = []

        def kill_one_after_three_results():
            folded.append(True)
            if len(folded) == 3:
                os.kill(workers[0].pid, signal.SIGKILL)

        def interrupted_loop():
            return parfor(
                _large_result_algorithm, range(400), (4_000_000,), serial=False, progress=kill_one_after_three_results
            )

        began = time.monotonic()
        with pytest.raises(RuntimeError, match='died mid-call'):
            _call_within(60, interrupted_loop)
        assert time.monotonic() - began < 30
        assert parallel._POOL is None

        # The pool was never asked to terminate, and no worker of it is left, a replacement included
        assert asked == []
        assert [worker.pid for worker in workers if _process_is_alive(worker.pid)] == []
        time.sleep(0.5)
        assert _live_workers(pool) == []

        # The next loop works, on a pool of its own
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        assert parallel._POOL is not pool

    @needs_a_pool
    def test_an_idle_worker_killed_between_two_loops_costs_a_new_pool_and_no_wait(self, monkeypatch, no_session_pool):
        monkeypatch.setattr(parallel, '_POLL_SECONDS', 0.2)
        values = [10, 20, 30, 40]
        assert parfor(_index_algorithm, range(4), (values, 7), serial=False) == [17, 27, 37, 47]
        pool = parallel._POOL
        workers = list(pool._pool)
        asked = _refuse_terminate(monkeypatch, pool)
        _kill_and_see_the_exit_code(workers[0])

        # Let the pool replace the dead worker, as its maintenance thread does within a tenth of a second
        time.sleep(0.5)
        old_pids = {worker.pid for worker in workers} | {worker.pid for worker in list(pool._pool)}

        began = time.monotonic()
        answer = _call_within(30, lambda: parfor(_index_algorithm, range(4), (values, 7), serial=False))
        assert time.monotonic() - began < 20
        assert answer == [17, 27, 37, 47]

        # The old pool was discarded unasked, and every worker of the new one is new
        assert parallel._POOL is not None and parallel._POOL is not pool
        assert {worker.pid for worker in parallel._POOL._pool}.isdisjoint(old_pids)
        assert asked == []
        assert [worker.pid for worker in workers if _process_is_alive(worker.pid)] == []
        assert _live_workers(pool) == []

    @needs_a_pool
    def test_an_orderly_shutdown_of_a_pool_that_lost_a_worker_never_asks_it_to_terminate(
        self, monkeypatch, no_session_pool
    ):
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        pool = parallel._POOL
        workers = list(pool._pool)
        asked = _refuse_terminate(monkeypatch, pool)
        assert parallel._pool_is_intact() is True
        _kill_and_see_the_exit_code(workers[0])
        assert parallel._pool_is_intact() is False

        parallel._shutdown_pool()
        assert asked == []
        assert parallel._POOL is None and parallel._running_pool_width() is None
        assert [worker.pid for worker in workers if _process_is_alive(worker.pid)] == []
        time.sleep(0.5)
        assert _live_workers(pool) == []

        # With no session pool there is nothing that could have lost a worker
        assert parallel._pool_is_intact() is True

    @needs_a_pool
    def test_an_orderly_shutdown_of_an_intact_pool_asks_it_to_terminate(self, monkeypatch, no_session_pool):
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        pool = parallel._POOL
        assert parallel._pool_is_intact() is True
        asked = _refuse_terminate(monkeypatch, pool)
        parallel._shutdown_pool()
        assert asked == ['terminate']
        assert parallel._POOL is None
        assert _live_workers(pool) == []

    @needs_a_pool
    def test_the_handler_threads_of_an_abandoned_pool_end(self, monkeypatch, no_session_pool):
        """The ordinary failure: a body's exception, small results, and the rest of the items still running."""
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        pool = parallel._POOL
        asked = _refuse_terminate(monkeypatch, pool)
        handlers = {
            'worker handler': pool._worker_handler,
            'task handler': pool._task_handler,
            'result handler': pool._result_handler,
        }
        assert all(thread.is_alive() for thread in handlers.values())

        with pytest.raises(ValueError, match='body failure'):
            parfor(_fail_first_then_nap_algorithm, range(64), serial=False)
        assert asked == []
        assert parallel._POOL is None

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and any(thread.is_alive() for thread in handlers.values()):
            time.sleep(0.05)
        assert [name for name, thread in handlers.items() if thread.is_alive()] == []
        assert _live_workers(pool) == []

    @needs_a_pool
    @pytest.mark.parametrize('victims', ['one', 'all'])
    def test_a_script_whose_idle_workers_were_killed_still_exits(self, tmp_path, victims):
        """Nothing fails in the script: its loop succeeded, and the pool is shut down as the interpreter exits."""
        script = tmp_path / 'case.py'
        script.write_text(_IDLE_WORKERS_KILLED_THEN_EXIT)
        environment = dict(os.environ)
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            environment[name] = '1'
        child = subprocess.Popen(
            [sys.executable, str(script), victims],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=environment,
            cwd=_REPO_ROOT,
            start_new_session=True,
        )
        lines = []
        ending = threading.Event()

        def read_output():
            for line in child.stdout:
                lines.append(line)
                if line.startswith('ending'):
                    ending.set()
            ending.set()

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        try:
            assert ending.wait(timeout=120), 'the script never reached its end:\n' + ''.join(lines)
            announced = [line for line in lines if line.startswith('ending')]
            assert announced, 'the script failed before its end:\n' + ''.join(lines)
            worker_pids = [int(word) for word in announced[0].split()[1:]]
            assert len(worker_pids) >= 2
            try:
                returncode = child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pytest.fail('the script was still running 20 s after its last line:\n' + ''.join(lines))
            reader.join(timeout=10)
            assert returncode == 0, (returncode, ''.join(lines))

            # No worker outlives it, and neither does any replacement the pool started: its group empties
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and any(_process_is_alive(pid) for pid in worker_pids):
                time.sleep(0.05)
            assert [pid for pid in worker_pids if _process_is_alive(pid)] == []
            group_is_empty = False
            while time.monotonic() < deadline and not group_is_empty:
                try:
                    os.killpg(child.pid, 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    group_is_empty = True
            assert group_is_empty, 'a process of the script was still there 10 s after it exited'
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            reader.join(timeout=10)

    @needs_a_pool
    def test_a_healthy_script_exits_without_asking_its_pool_to_terminate(self, tmp_path):
        """At exit the pool is abandoned, never asked: the kill of a worker may not have been reported yet."""
        script = tmp_path / 'case.py'
        script.write_text(_HEALTHY_LOOP_THEN_EXIT)
        environment = dict(os.environ)
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            environment[name] = '1'
        child = subprocess.Popen(
            [sys.executable, str(script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=environment,
            cwd=_REPO_ROOT,
            start_new_session=True,
        )
        try:
            try:
                printed, complained = child.communicate(timeout=120)
            except subprocess.TimeoutExpired:
                pytest.fail('the healthy script was still running after 120 s')
            assert child.returncode == 0, (child.returncode, printed, complained)
            assert complained == ''
            assert 'ending' in printed and 'asked to terminate' not in printed, printed
            worker_pids = [int(word) for word in printed.split('ending', 1)[1].split()]
            assert len(worker_pids) >= 2

            # No process of it is left: its group empties
            deadline = time.monotonic() + 10
            group_is_empty = False
            while time.monotonic() < deadline and not group_is_empty:
                try:
                    os.killpg(child.pid, 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    group_is_empty = True
            assert group_is_empty, 'a process of the script was still there 10 s after it exited'
            assert [pid for pid in worker_pids if _process_is_alive(pid)] == []
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()

    @needs_a_pool
    def test_a_worker_the_pool_starts_while_it_is_abandoned_is_killed_too(self, monkeypatch, no_session_pool):
        """The pool's maintenance thread is held in the middle of a pass while the pool is abandoned, so it
        replaces the killed workers only after they were killed. Those replacements must not be left."""
        import multiprocessing.pool

        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        pool = parallel._POOL
        workers = list(pool._pool)
        join_exited_workers = multiprocessing.pool.Pool._join_exited_workers
        in_a_pass = threading.Event()

        def held_pass(pool_workers):
            in_a_pass.set()
            time.sleep(0.3)
            return join_exited_workers(pool_workers)

        monkeypatch.setattr(multiprocessing.pool.Pool, '_join_exited_workers', staticmethod(held_pass))
        try:
            # The thread sleeps until a worker exits or the pool notifies it, so it is notified
            pool._change_notifier.put(None)
            assert in_a_pass.wait(timeout=10)
            parallel._shutdown_pool(orderly=False)
            assert parallel._POOL is None
            assert [worker.pid for worker in workers if _process_is_alive(worker.pid)] == []

            # Well after the held pass has ended, no worker of the pool is alive, whenever it was started
            time.sleep(1.0)
            assert _live_workers(pool) == [], [worker.pid for worker in workers]
            assert not pool._worker_handler.is_alive()
        finally:
            for worker in list(pool._pool):
                if worker.exitcode is None:
                    worker.kill()

    @needs_a_pool
    def test_abandoning_reads_nothing_before_the_session_lets_go_of_the_pool(self, no_session_pool):
        """A roster that cannot be read must not keep a sick pool as the session's: abandoning never reads it."""
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        pool = parallel._POOL
        workers = list(pool._pool)
        built_with = parallel._POOL_WORKERS
        parallel._POOL_WORKERS = [_ExitCodeCannotBeRead()]
        try:
            parallel._shutdown_pool(orderly=False)
            assert parallel._POOL is None and parallel._POOL_WORKERS == []
            assert [worker.pid for worker in workers if _process_is_alive(worker.pid)] == []
            time.sleep(0.5)
            assert _live_workers(pool) == []
        finally:
            if parallel._POOL is not None:
                parallel._POOL_WORKERS = built_with


def _lose_stdout_algorithm(n, how, client_pid):
    """Return a value from a worker whose standard output is gone, closed or set to None; never in the client."""
    if os.getpid() == client_pid:
        return None
    if how == 'closed':
        sys.stdout.close()
    else:
        sys.stdout = None
    return 2 * n


# A loop whose body prints one line per item on each stream, and fails on the item named on the command line
_PRINTING_LOOP = """
import sys
import time

from spintropy import parfor


def body(item, failing):
    print(f'out {item}')
    print(f'err {item}', file=sys.stderr)
    if item == failing:
        raise ValueError('body failure')
    time.sleep(0.02)
    return item


if __name__ == '__main__':
    failing = int(sys.argv[1])
    try:
        assert parfor(body, list(range(40)), (failing,)) == list(range(40))
    except ValueError:
        print('the body failed')
"""


class TestWorkersWriteOutWhatTheyPrint:
    """A worker of an abandoned pool is killed, and what it had printed and not yet written would die with
    it. So every iteration ends by flushing the worker's standard streams, whatever state the body left them in."""

    @pytest.fixture
    def no_session_pool(self):
        """No session pool before the test or after it."""
        parallel._shutdown_pool()
        yield
        parallel._shutdown_pool()

    def _run_printing_loop(self, tmp_path, failing):
        """Run the script with both streams in files, where a process buffers what it prints, and return
        (exit code, the lines on stdout, the lines on stderr)."""
        script = tmp_path / 'case.py'
        script.write_text(_PRINTING_LOOP)
        environment = dict(os.environ)
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            environment[name] = '1'
        environment.pop('PYTHONUNBUFFERED', None)
        with open(tmp_path / 'stdout.txt', 'w') as printed, open(tmp_path / 'stderr.txt', 'w') as complained:
            finished = subprocess.run(
                [sys.executable, str(script), str(failing)],
                stdout=printed,
                stderr=complained,
                env=environment,
                cwd=_REPO_ROOT,
                timeout=120,
                start_new_session=True,
            )
        return (
            finished.returncode,
            (tmp_path / 'stdout.txt').read_text().splitlines(),
            (tmp_path / 'stderr.txt').read_text().splitlines(),
        )

    @needs_a_pool
    def test_every_line_a_healthy_loop_printed_is_there_when_the_script_ends(self, tmp_path):
        code, printed, complained = self._run_printing_loop(tmp_path, failing=-1)
        assert code == 0, (code, printed, complained)
        assert sorted(line for line in printed if line.startswith('out ')) == sorted(f'out {k}' for k in range(40))
        assert sorted(line for line in complained if line.startswith('err ')) == sorted(f'err {k}' for k in range(40))
        assert 'the body failed' not in printed

    @needs_a_pool
    def test_the_line_a_failing_iteration_printed_is_there(self, tmp_path):
        """Only the failing item's own lines are certain: the pool is abandoned as soon as its failure arrives."""
        code, printed, complained = self._run_printing_loop(tmp_path, failing=5)
        assert code == 0, (code, printed, complained)
        assert 'the body failed' in printed
        assert printed.count('out 5') == 1
        assert complained.count('err 5') == 1

    @needs_a_pool
    @pytest.mark.parametrize('how', ['closed', 'none'])
    def test_a_body_that_loses_its_standard_output_still_returns_its_value(self, no_session_pool, how):
        assert parfor(_lose_stdout_algorithm, range(8), (how, os.getpid()), serial=False) == [2 * n for n in range(8)]
        pool = parallel._POOL

        # The same workers serve the next loop
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        assert parallel._POOL is pool


# --- What the client holds after a failed call, and a worker at a payload hand-over ---


def _fail_first_while_the_others_hold_a_block_algorithm(item):
    """Fail on the first item after a moment, while every other item, which carries an array of its own, is asleep."""
    number, block = item
    if number == 0:
        time.sleep(0.2)
        raise ValueError('body failure')
    time.sleep(5)
    return float(block[0])


def _light_blocks_then_two_heavy(width):
    """One array of eight numbers for each worker of the pool, then two of 32 MiB, which no pipe holds."""
    light = [np.full(8, float(number)) for number in range(width)]
    return light + [np.full(2**22, float(width + extra)) for extra in range(2)]


# A failed loop over heavy items in a script of its own, which then collects, loops again and ends
_HEAVY_ITEMS_FAIL_THEN_EXIT = """
import gc
import time
import weakref

import numpy
from spintropy import parfor, poolsize


def body(item):
    number, block = item
    if number == 0:
        time.sleep(0.2)
        raise ValueError('body failure')
    time.sleep(5)
    return float(block[0])


def double(number):
    return 2 * number


if __name__ == '__main__':
    width = poolsize()
    blocks = [numpy.full(8, float(number)) for number in range(width)]
    blocks += [numpy.full(2**22, float(width + extra)) for extra in range(2)]
    count = len(blocks)
    held = [weakref.ref(block) for block in blocks]
    try:
        parfor(body, list(zip(range(count), blocks, strict=True)))
    except ValueError:
        print('the body failed', flush=True)
    del blocks
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and any(reference() is not None for reference in held):
        gc.collect()
        time.sleep(0.05)
    print('still held', sum(reference() is not None for reference in held), flush=True)
    print('next loop', parfor(double, range(4)), flush=True)
"""

# The same failed loop in a script that leaves SIGPIPE at its default action, which is to end the process, and
# that goes on after the failure. It ignores the signal again before it ends: its exit is not what it is about
_HEAVY_ITEMS_FAIL_WITH_SIGPIPE_AT_ITS_DEFAULT = """
import gc
import signal
import time

import numpy
from spintropy import parfor, poolsize


def body(item):
    number, block = item
    if number == 0:
        time.sleep(0.2)
        raise ValueError('body failure')
    time.sleep(5)
    return float(block[0])


if __name__ == '__main__':
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    width = poolsize()
    blocks = [numpy.full(8, float(number)) for number in range(width)]
    blocks += [numpy.full(2**22, float(width + extra)) for extra in range(2)]
    try:
        parfor(body, list(zip(range(len(blocks)), blocks, strict=True)))
    except ValueError:
        print('the body failed', flush=True)
    gc.collect()
    time.sleep(0.5)
    print('the script went on', flush=True)
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
"""

# A platform without SIGPIPE has no such signal to leave unraised
needs_sigpipe = pytest.mark.skipif(not hasattr(signal, 'SIGPIPE'), reason='this platform has no SIGPIPE')


class TestAnAbandonedPoolLetsGoOfTheCall:
    """An item too large for a pipe's buffer leaves the pool's task-handler thread blocked writing it until a
    worker asks for it, and that thread holds every item of the call. When a call fails its workers are killed, so
    nothing would ever read the pipe: the thread would stay blocked for the life of the process, and every item
    with it. An abandoned pool therefore drops its record of the call and then closes this process's read end of
    the task pipe, which fails the write, and the thread lets go of the items. A write to a pipe with no reader
    also raises SIGPIPE, so the pool does neither in a process that is not recorded as ignoring that signal:
    there the call stays held, and the process is sent nothing."""

    @pytest.fixture
    def no_session_pool(self):
        """No session pool before the test or after it."""
        parallel._shutdown_pool()
        yield
        parallel._shutdown_pool()

    def _abandoned_over_heavy_items(self):
        """The pool that served a healthy call and then a call that failed while a heavy item was being written."""
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        pool = parallel._POOL
        blocks = _light_blocks_then_two_heavy(poolsize())
        with pytest.raises(ValueError, match='body failure'):
            parfor(
                _fail_first_while_the_others_hold_a_block_algorithm,
                list(zip(range(len(blocks)), blocks, strict=True)),
                serial=False,
            )
        assert parallel._POOL is None
        return pool

    def _let_go_by_hand(self, pool):
        """What the abandon left undone for a pool it found in a process not ignoring SIGPIPE, done once this
        process ignores the signal again, so that the test leaves no thread blocked behind it."""
        if pool is not None and signal.getsignal(signal.SIGPIPE) == signal.SIG_IGN:
            pool._cache.clear()
            pool._inqueue._reader.close()

            # A thread whose write has failed ends at once, and one waiting on a lock a killed worker held never does
            pool._task_handler.join(timeout=1.0)

    @needs_a_pool
    def test_the_items_of_a_failed_call_are_released_and_the_next_call_answers(self, no_session_pool):
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        pool = parallel._POOL

        # A light item for each worker, then two of 32 MiB: no worker has asked for the first of those when the
        # first item fails, so the task-handler thread is in the middle of writing it
        blocks = _light_blocks_then_two_heavy(poolsize())
        count = len(blocks)
        held = [weakref.ref(block) for block in blocks]
        with pytest.raises(ValueError, match='body failure'):
            parfor(
                _fail_first_while_the_others_hold_a_block_algorithm,
                list(zip(range(count), blocks, strict=True)),
                serial=False,
            )
        assert parallel._POOL is None
        del blocks

        # The frames of the failed call are freed by a collection, and the thread lets go once its write has failed
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            gc.collect()
            if not any(reference() is not None for reference in held):
                break
            time.sleep(0.05)
        assert sum(reference() is not None for reference in held) == 0
        assert len(pool._cache) == 0
        assert pool._inqueue._reader.closed
        assert _live_workers(pool) == []

        # The next call builds a pool of its own and answers
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        assert parallel._POOL is not None and parallel._POOL is not pool

    @needs_a_pool
    def test_a_healthy_call_leaves_the_task_pipe_open_and_keeps_its_pool(self, no_session_pool):
        blocks = [np.full(2**17, float(number)) for number in range(8)]
        assert parfor(_first_element_of_the_item_algorithm, blocks, serial=False) == [float(n) for n in range(8)]
        pool = parallel._POOL
        assert not pool._inqueue._reader.closed
        assert parfor(_first_element_of_the_item_algorithm, blocks, serial=False) == [float(n) for n in range(8)]
        assert parallel._POOL is pool

    @needs_a_pool
    def test_a_script_that_failed_over_heavy_items_releases_them_and_ends_with_nothing_on_stderr(self, tmp_path):
        script = tmp_path / 'case.py'
        script.write_text(_HEAVY_ITEMS_FAIL_THEN_EXIT)
        environment = dict(os.environ)
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            environment[name] = '1'
        finished = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=120,
            env=environment,
            cwd=_REPO_ROOT,
            start_new_session=True,
        )
        assert finished.returncode == 0, (finished.stdout, finished.stderr)
        assert finished.stdout.splitlines() == ['the body failed', 'still held 0', 'next loop [0, 2, 4, 6]']
        assert finished.stderr == ''

    @needs_a_pool
    def test_the_record_of_the_call_is_dropped_before_the_task_pipe_is_closed(self, no_session_pool, monkeypatch):
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        pool = parallel._POOL

        # The close of the read end reports how many calls the pool still had on record as it ran
        reader = pool._inqueue._reader
        close_the_reader = reader.close
        on_record_at_the_close = []

        def close_and_report():
            on_record_at_the_close.append(len(pool._cache))
            close_the_reader()

        monkeypatch.setattr(reader, 'close', close_and_report)
        blocks = _light_blocks_then_two_heavy(poolsize())
        with pytest.raises(ValueError, match='body failure'):
            parfor(
                _fail_first_while_the_others_hold_a_block_algorithm,
                list(zip(range(len(blocks)), blocks, strict=True)),
                serial=False,
            )
        assert on_record_at_the_close == [0]
        assert reader.closed

    @needs_a_pool
    @needs_sigpipe
    def test_a_process_that_handles_sigpipe_is_sent_none_and_its_pool_is_left_as_it_was(self, no_session_pool):
        received = []
        ignored = signal.signal(signal.SIGPIPE, lambda number, frame: received.append(number))
        pool = None
        try:
            pool = self._abandoned_over_heavy_items()

            # A signal that a write in another thread raised would be handled in this one within the wait
            time.sleep(0.5)
            assert received == []
            assert not pool._inqueue._reader.closed
            assert len(pool._cache) == 1
        finally:
            signal.signal(signal.SIGPIPE, ignored)
            self._let_go_by_hand(pool)

        # The next call builds a pool of its own and answers
        assert parfor(_double_algorithm, range(4), serial=False) == [0, 2, 4, 6]
        assert parallel._POOL is not None and parallel._POOL is not pool

    @needs_a_pool
    @needs_sigpipe
    @pytest.mark.parametrize(
        'recorded', [signal.SIG_DFL, None], ids=['the default action', 'a handler not set from Python']
    )
    def test_a_process_not_recorded_as_ignoring_sigpipe_keeps_the_task_pipe_open(
        self, no_session_pool, monkeypatch, recorded
    ):
        # Only the record is changed: this process goes on ignoring the signal, so a close would end nothing here
        handler_on_record = signal.getsignal
        monkeypatch.setattr(
            signal,
            'getsignal',
            lambda number: recorded if number == signal.SIGPIPE else handler_on_record(number),
        )
        pool = None
        try:
            pool = self._abandoned_over_heavy_items()
            assert not pool._inqueue._reader.closed
            assert len(pool._cache) == 1
        finally:
            monkeypatch.undo()
            self._let_go_by_hand(pool)

    @needs_a_pool
    @needs_sigpipe
    def test_a_script_with_sigpipe_at_its_default_action_goes_on_after_a_failed_call(self, tmp_path):
        script = tmp_path / 'case.py'
        script.write_text(_HEAVY_ITEMS_FAIL_WITH_SIGPIPE_AT_ITS_DEFAULT)
        environment = dict(os.environ)
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            environment[name] = '1'
        finished = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=120,
            env=environment,
            cwd=_REPO_ROOT,
            start_new_session=True,
        )
        assert finished.returncode == 0, (finished.stdout, finished.stderr)
        assert finished.stdout.splitlines() == ['the body failed', 'the script went on']
        assert finished.stderr == ''


def _first_element_of_the_item_algorithm(block):
    """Read one element of an array that travelled as the item."""
    return float(block[0])


# The first broadcast element a stand-in worker held, by weak reference, for the witness below to look for
_HAND_OVER: dict = {}


class _HandOverWitness:
    """Unpickles to what the process unpickling it still held of the payload before: the halves of it by name, and
    whether the element _HAND_OVER refers to was still alive."""

    def __reduce__(self):
        return (_payload_held_at_unpickling, ())


def _payload_held_at_unpickling():
    previous = _HAND_OVER.get('previous')
    halves = sorted(half for half in ('body', 'broadcast') if half in parallel._parfor_state)
    return (halves, previous is not None and previous() is not None)


class _RefusesToUnpickle:
    """Pickles, and raises as it is unpickled."""

    def __reduce__(self):
        return (_raise_at_unpickling, ())


def _raise_at_unpickling():
    raise ImportError('this payload cannot be unpickled here')


def _report_the_witness_algorithm(n, seen):
    """Report which process ran this item and what the witness in its broadcast saw there."""
    time.sleep(0.02)
    return os.getpid(), seen


class TestAWorkerDropsThePayloadBeforeItUnpicklesTheNext:
    """A worker that unpickled a call's payload while it still held the payload of the call before held two at
    once, and freed the old one from under the new, which leaves a heap of twice the size. So an install drops the
    payload it finds before it unpickles the one it was sent, the body first, so that holding a body still means
    having finished an install."""

    @pytest.fixture
    def install_in_process(self, monkeypatch):
        """`_parfor_install` run in this process as a worker would run it, with the barrier and the BLAS pin stood
        in for, and this process's worker state restored afterwards."""
        monkeypatch.setattr(
            parallel.threadpoolctl, 'ThreadpoolController', lambda: types.SimpleNamespace(lib_controllers=[])
        )
        monkeypatch.setattr(
            parallel,
            '_parfor_state',
            {'warn_state': warnings.filters[:], 'barrier': types.SimpleNamespace(wait=lambda timeout=None: None)},
        )
        _HAND_OVER.clear()
        yield
        _HAND_OVER.clear()

    def _install(self, body, broadcast):
        """Install one payload in this process, as a CPU call's install task would."""
        return parallel._parfor_install((pickle.dumps((body, broadcast)), warnings.filters[:], 'cpu', 0, False))

    def test_the_payload_before_is_gone_when_the_next_is_unpickled(self, install_in_process):
        self._install(_first_element_algorithm, (np.arange(4.0),))
        assert parallel._parfor_state['body'] is _first_element_algorithm
        _HAND_OVER['previous'] = weakref.ref(parallel._parfor_state['broadcast'][0])

        self._install(_report_the_witness_algorithm, (_HandOverWitness(),))
        assert parallel._parfor_state['broadcast'] == (([], False),)
        assert parallel._parfor_state['body'] is _report_the_witness_algorithm
        assert _HAND_OVER['previous']() is None

    def test_a_first_install_finds_nothing_to_drop(self, install_in_process):
        assert self._install(_report_the_witness_algorithm, (_HandOverWitness(),)) == os.getpid()
        assert parallel._parfor_state['broadcast'] == (([], False),)
        assert parallel._parfor_call(3) == (os.getpid(), ([], False))

    def test_an_install_that_fails_leaves_a_worker_that_says_it_holds_no_body(self, install_in_process):
        self._install(_double_algorithm, ())
        assert parallel._parfor_call(3) == 6
        with pytest.raises(ImportError, match='cannot be unpickled here'):
            self._install(_double_algorithm, (_RefusesToUnpickle(),))
        assert 'body' not in parallel._parfor_state and 'broadcast' not in parallel._parfor_state
        with pytest.raises(RuntimeError, match='this worker holds no loop body'):
            parallel._parfor_call(3)

    @needs_a_pool
    def test_no_worker_of_a_pool_holds_the_payload_before_as_it_unpickles_the_next(self):
        parallel._shutdown_pool()
        try:
            assert parfor(_first_element_algorithm, range(16), (np.arange(4.0),), serial=False) == [0.0] * 16
            rows = parfor(_report_the_witness_algorithm, range(16), (_HandOverWitness(),), serial=False)
            assert os.getpid() not in {pid for pid, _ in rows}
            assert [seen for _, seen in rows] == [([], False)] * 16

            # The call after runs on the same pool, with the payload this one installed
            pool = parallel._POOL
            again = parfor(_report_the_witness_algorithm, range(16), (_HandOverWitness(),), serial=False)
            assert [seen for _, seen in again] == [([], False)] * 16
            assert parallel._POOL is pool
        finally:
            parallel._shutdown_pool()
