"""Tests for examples/optimal_control/case_studies/Smelko_ChemRxiv_2026/mqmas_efficiency.py.

The example runs the z-filtered 27Al MQMAS sequence over a 12800-member
powder and rotor phase ensemble, once with hard pulses and once with the
optimal control waveforms, and prints the two efficiencies and their ratio.
That takes minutes on many cores, which is the example corpus's job. Here the
drift ensemble is replaced by a stand-in of four members (and, for one check,
of eight), parfor() by a stand-in that returns fixed signals for each of the
two passes, and spinach_capture() by a recorder. The spin system, the hard
pulse slicing and the waveform files are real, and what the run prints is kept.

What each check fails on:

- **One capture, of the two declared outputs.** An example without the call
  records nothing, and one whose keys differ from the declared ones leaves the
  two languages captured under different names.
- **efficiency is abs(mean(signals)) of each pass, hard pulses first**, as
  efficiency(s) is after the .m's loop over sequences={hard_pulses,oc_pulses}:
  two real numbers, each the modulus of the mean of the signals parfor()
  returned in its pass, and the first pass is the one whose first pulse is the
  100 kHz hard pulse.
- **Each member's drift list is its loop item**, as drifts{n} is in the .m's
  parfor: the items are the ensemble's members themselves, in order, and the
  broadcast, which every worker is sent, holds the pulses, the initial state,
  the two control operators, the spin system and two numbers. An ensemble in
  the broadcast, or an item that is a member's number, fails it, and so does a
  broadcast whose pickled size moves with the size of the ensemble.
- **What the call hands parfor() survives the transport a pool needs**: the
  body with the broadcast, pickled together as parfor() pickles them, and each
  item, pickled alone, come back holding the values that were sent. A lambda
  put into the broadcast fails it.
- **The report is the .m's three lines**, the hard pulse efficiency, the
  optimal control efficiency and their ratio, in that order and each beside its
  own label. Swapping the two efficiencies between the labels fails it, and so
  does inverting the ratio.
- **mq_order is the coherence order the .m sets**, 5.
- **Every output is a numeric array**, which is what the hook can archive.
"""

from __future__ import annotations

import contextlib
import io
import pickle

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.io import loadmat

from spintropy import num2str
from spintropy.demodata import demodata_path
from spintropy.examples.optimal_control.case_studies.Smelko_ChemRxiv_2026 import mqmas_efficiency as module
from spintropy.examples.optimal_control.case_studies.Smelko_ChemRxiv_2026.mqmas_ct_signal import mqmas_ct_signal

# The outputs the example declares for the parity comparison
DECLARED_KEYS = {'efficiency', 'mq_order'}

# How many members the stand-in drift ensemble has
ENSEMBLE_SIZE = 4

# The signals the stand-in parfor() returns, hard pulse pass first, then optimal control
SIGNALS = (
    np.array([0.011 + 0.002j, 0.009 - 0.001j, 0.012 + 0.0j, 0.010 + 0.003j]),
    np.array([0.25 - 0.02j, 0.27 + 0.01j, 0.26 + 0.0j, 0.24 - 0.03j]),
)

# The hard excitation pulse's amplitude, 100 kHz in angular units
HARD_EXCITATION = 2 * np.pi * 100e3


# How many tick Hamiltonians each stand-in member lists, and how many distinct ones its orientation has
MEMBER_SLICES, MEMBER_TICKS = 12, 4


def _stand_in_ensemble(ensemble_size):
    """Members laid out as mas_drifts lays them out: each a list of references into its orientation's tick stack, two
    members to an orientation."""

    # One stack of distinct 6 x 6 complex matrices per orientation, read from a different first tick by each member
    drifts = []
    for orientation in range(ensemble_size // 2):
        stack = [np.full((6, 6), orientation + tick / 10, dtype=complex) for tick in range(MEMBER_TICKS)]
        for phase in range(2):
            drifts.append([stack[(tick + 2 * phase) % MEMBER_TICKS] for tick in range(MEMBER_SLICES)])
    return drifts


def _recorded_run(ensemble_size):
    """One run with stand-in drifts and parfor(), recording every parfor() and spinach_capture() call and everything
    the run prints."""
    record: dict = {'parfor': [], 'captures': [], 'drifts': _stand_in_ensemble(ensemble_size)}
    printed = io.StringIO()

    def fake_mas_drifts(spin_system, parameters):
        return record['drifts']

    def fake_parfor(body, items, broadcast=(), **options):
        record['parfor'].append({'body': body, 'items': list(items), 'broadcast': broadcast, 'options': options})
        return list(SIGNALS[len(record['parfor']) - 1])

    def recorder(**outputs):
        record['captures'].append(dict(outputs))

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'mas_drifts', fake_mas_drifts)
        patcher.setattr(module, 'parfor', fake_parfor)
        patcher.setattr(module, 'spinach_capture', recorder, raising=False)
        with contextlib.redirect_stdout(printed):
            module.mqmas_efficiency()
    record['printed'] = printed.getvalue().splitlines()
    return record


@pytest.fixture(scope='module')
def run():
    """The run every check reads, over an ensemble of four members."""
    return _recorded_run(ENSEMBLE_SIZE)


@pytest.fixture(scope='module')
def wider_run():
    """The same run over an ensemble of eight members."""
    return _recorded_run(2 * ENSEMBLE_SIZE)


def test_the_example_captures_once(run):
    """One call, after the report."""
    assert len(run['captures']) == 1


def test_the_capture_holds_the_declared_outputs(run):
    """The two names the parity comparison joins the two languages by."""
    assert set(run['captures'][0]) == DECLARED_KEYS


def test_every_output_is_a_numeric_array(run):
    """No container the hook would refuse."""
    for name, value in run['captures'][0].items():
        assert np.asarray(value).dtype.kind in 'biufc', name


def test_the_two_passes_are_hard_pulses_then_optimal_control(run):
    """Each pass is one parfor() of the companion body over the ensemble, the hard pulses first."""
    passes = run['parfor']
    assert len(passes) == 2
    for record in passes:
        assert record['body'] is mqmas_ct_signal
        assert len(record['items']) == ENSEMBLE_SIZE

    # The pulses are the first element of the broadcast, each an (amplitudes, durations) pair
    hard_amplitudes = np.asarray(passes[0]['broadcast'][0][0][0])
    np.testing.assert_array_equal(hard_amplitudes[0], np.full(hard_amplitudes.shape[1], HARD_EXCITATION))
    np.testing.assert_array_equal(hard_amplitudes[1], np.zeros(hard_amplitudes.shape[1]))
    excitation = loadmat(demodata_path('mat', 'Smelko_ChemRxiv_2026', 'mq_exc_5q.mat'))['pulse']
    np.testing.assert_array_equal(passes[1]['broadcast'][0][0][0], excitation)


def _holds(container, wanted):
    """Whether an object is, or holds at any depth of its tuples, lists and dictionaries, one of the wanted objects."""
    if any(container is one for one in wanted):
        return True
    if isinstance(container, dict):
        return any(_holds(value, wanted) for value in container.values())
    if isinstance(container, (tuple, list)):
        return any(_holds(element, wanted) for element in container)
    return False


def test_each_members_drift_list_is_its_item_and_the_broadcast_holds_no_drift(run):
    """Every worker is sent the broadcast, so it holds what every member reads whole; a member's drift list goes, as
    the item, to the one worker that runs that member."""
    drifts = run['drifts']
    tick_matrices = [matrix for member in drifts for matrix in member]
    for record in run['parfor']:
        # The items: the members themselves, in the ensemble's order, with no number beside them
        assert len(record['items']) == len(drifts)
        assert all(item is member for item, member in zip(record['items'], drifts, strict=True))

        # The broadcast: pulses, initial state, the two control operators, the spin system, tick length, order
        pulses, rho_init, Lx, Ly, spin_system, tick_dt, mq_order = record['broadcast']
        assert len(pulses) == 3
        assert rho_init.shape == Lx.shape == Ly.shape == (6, 6)
        assert spin_system['bas']['formalism'] == 'zeeman-hilb'
        assert (tick_dt, mq_order) == (0.5e-6, 5)

        # Neither the ensemble, nor a member, nor a tick matrix rides in it
        assert not _holds(record['broadcast'], [drifts, *drifts, *tick_matrices])


def test_the_loop_runs_one_member_to_a_task(run):
    """The call names no option, so parfor() dispatches the members one to a task and returns a plain list."""
    assert [record['options'] for record in run['parfor']] == [{}, {}]


def _apart_from_the_spin_system(broadcast):
    """The elements of a broadcast other than the spin system, the one dictionary in it that holds a basis."""
    rest = [element for element in broadcast if not (isinstance(element, dict) and 'bas' in element)]
    assert len(rest) == len(broadcast) - 1
    return rest


def test_what_every_worker_is_sent_does_not_grow_with_the_ensemble(run, wider_run):
    """Pickled apart from the spin system, the broadcast of each pass is the same bytes whether the ensemble has four
    members or eight; the items are what grows."""
    assert len(wider_run['drifts']) == 2 * len(run['drifts'])
    for narrow, wide in zip(run['parfor'], wider_run['parfor'], strict=True):
        narrow_rest = _apart_from_the_spin_system(narrow['broadcast'])
        wide_rest = _apart_from_the_spin_system(wide['broadcast'])
        assert pickle.dumps(narrow_rest) == pickle.dumps(wide_rest)
        assert len(wide['items']) == 2 * len(narrow['items'])


def _same_values(revived, sent):
    """Whether an unpickled object holds what was sent: arrays and sparse matrices by their elements, tuples and
    lists element by element, and anything else by equality."""
    if isinstance(sent, (tuple, list)):
        same_length = type(revived) is type(sent) and len(revived) == len(sent)
        return same_length and all(_same_values(one, other) for one, other in zip(revived, sent, strict=True))
    if sps.issparse(sent):
        return sps.issparse(revived) and revived.shape == sent.shape and (revived != sent).nnz == 0
    if isinstance(sent, np.ndarray):
        return isinstance(revived, np.ndarray) and revived.dtype == sent.dtype and np.array_equal(revived, sent)
    return bool(revived == sent)


def test_everything_the_call_site_sends_is_picklable(run):
    """parfor() pickles the body with the broadcast once and installs them in every worker, and a pool pickles each
    item to the worker that runs it; a lambda in either would work in one process and die in a pool. What is pickled
    here is what the call handed parfor() in each pass."""
    for record in run['parfor']:
        # The body and the broadcast, together and at the protocol parfor() uses
        blob = pickle.dumps((record['body'], record['broadcast']), protocol=pickle.HIGHEST_PROTOCOL)
        revived_body, revived_broadcast = pickle.loads(blob)
        assert revived_body is mqmas_ct_signal
        assert len(revived_broadcast) == len(record['broadcast']) == 7

        # Everything in the broadcast but the spin system comes back with the values sent
        for revived, sent in zip(revived_broadcast, record['broadcast'], strict=True):
            if isinstance(sent, dict) and 'bas' in sent:
                assert revived['bas']['formalism'] == sent['bas']['formalism']
                assert set(revived) == set(sent)
            else:
                assert _same_values(revived, sent)

        # Each item, alone
        assert len(record['items']) == ENSEMBLE_SIZE
        for item in record['items']:
            assert _same_values(pickle.loads(pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL)), item)


def test_the_report_is_the_two_efficiencies_and_their_ratio_each_beside_its_own_label(run):
    """disp(['Hard pulse ' num2str(mq_order) 'QMAS efficiency:       ' num2str(efficiency(1))]), then the optimal
    control line with efficiency(2), then the enhancement factor efficiency(2)/efficiency(1): the last three lines
    the run prints."""
    hard, optimal = abs(np.mean(SIGNALS[0])), abs(np.mean(SIGNALS[1]))
    report = run['printed'][-3:]

    # The lines, with the numbers as num2str() prints the moduli of the two mean signals and their ratio
    assert report == [
        'Hard pulse 5QMAS efficiency:       ' + num2str(hard),
        'Optimal control 5QMAS efficiency: ' + num2str(optimal),
        'Signal enhancement factor:            ' + num2str(optimal / hard),
    ]

    # The same three numbers written out: the mean signals are 0.0105+0.001j and 0.255-0.01j, whose moduli are
    # 0.0105475... and 0.2551960..., and the ratio is 24.19490...
    assert [line.rsplit(' ', 1)[1] for line in report] == ['0.010548', '0.2552', '24.1949']

    # Each number is the captured efficiency it is labelled as, and no other line of the run carries a label
    efficiency = np.asarray(run['captures'][0]['efficiency'])
    np.testing.assert_allclose(float(report[0].rsplit(' ', 1)[1]), efficiency[0], rtol=5e-5)
    np.testing.assert_allclose(float(report[1].rsplit(' ', 1)[1]), efficiency[1], rtol=5e-5)
    np.testing.assert_allclose(float(report[2].rsplit(' ', 1)[1]), efficiency[1] / efficiency[0], rtol=5e-5)
    assert sum('QMAS efficiency:' in line for line in run['printed']) == 2
    assert sum('Signal enhancement factor:' in line for line in run['printed']) == 1


def test_the_real_loop_gives_each_member_the_signal_of_its_own_drift_list(capsys):
    """Through the real parfor(), in this process: the signals come back in the ensemble's order, each the body's
    answer for that member's drift list alone, and the report prints the efficiencies of those signals."""
    record: dict = {'signals': [], 'captures': []}

    # A small ensemble with a different drift in every orientation, long enough for the 530 microsecond sequence
    generator = np.random.default_rng(20261208)
    stacks = []
    for _ in range(2):
        matrices = generator.standard_normal((4, 6, 6)) + 1j * generator.standard_normal((4, 6, 6))
        stacks.append([2 * np.pi * 20e3 * (matrix + matrix.conj().T) / 2 for matrix in matrices])
    drifts = [[stack[(tick + phase) % 4] for tick in range(1060)] for stack in stacks for phase in range(2)]
    real_parfor = module.parfor

    def in_process(body, items, broadcast=(), **options):
        signals = real_parfor(body, items, broadcast, **{**options, 'serial': True})
        record['signals'].append((signals, broadcast))
        return signals

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(module, 'mas_drifts', lambda spin_system, parameters: drifts)
        patcher.setattr(module, 'parfor', in_process)
        patcher.setattr(module, 'spinach_capture', lambda **outputs: record['captures'].append(outputs), raising=False)
        module.mqmas_efficiency()

    # Each pass: one signal per member, the body's own answer for that member, and their mean's modulus captured
    assert len(record['signals']) == 2
    for sequence, (signals, broadcast) in enumerate(record['signals']):
        assert len(signals) == len(drifts)
        for member, signal in zip(drifts, signals, strict=True):
            assert signal == mqmas_ct_signal(member, *broadcast)
        assert len({complex(signal) for signal in signals}) == len(drifts)
        assert record['captures'][0]['efficiency'][sequence] == abs(np.mean(signals))

    # The report: each pass's efficiency beside its own label, and the two differ, so a swap would show
    hard, optimal = (abs(np.mean(signals)) for signals, _ in record['signals'])
    assert num2str(hard) != num2str(optimal)
    assert capsys.readouterr().out.splitlines()[-3:] == [
        'Hard pulse 5QMAS efficiency:       ' + num2str(hard),
        'Optimal control 5QMAS efficiency: ' + num2str(optimal),
        'Signal enhancement factor:            ' + num2str(optimal / hard),
    ]


def test_efficiency_is_the_modulus_of_each_pass_mean_signal(run):
    """efficiency(s)=abs(mean(signals)), for s=1 the hard pulses and s=2 optimal control."""
    efficiency = np.asarray(run['captures'][0]['efficiency'])
    expected = np.array([abs(np.mean(SIGNALS[0])), abs(np.mean(SIGNALS[1]))])
    assert efficiency.shape == (2,)
    assert efficiency.dtype.kind == 'f'
    np.testing.assert_allclose(efficiency, expected, rtol=1e-15, atol=0)


def test_mq_order_is_the_five_quantum_order_the_m_sets(run):
    """mq_order=5, the literal at the top of the .m."""
    assert run['captures'][0]['mq_order'] == 5
