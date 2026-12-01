"""Contract tests for examples/esr_sol_pulsed/endor_mims_echo_bdpa.py.

SCOPE31-PARTIAL: pins the hazard described below and the setup the example
hands to `powder()`. No echo trace is asserted.

The example is a `rep_2ang_400pts_sph` powder average, and `powder()` fans its
orientations out through `parfor`, so nothing here runs it. What is tested is
everything the example decides BEFORE `powder()` is called, by replacing
`powder` with a recorder and letting the rest of the module -- `create`,
`basis`, the plotting -- run for real.

The hazard this file exists for: the `.m` sets

    sys.isotopes={'E','1H','1H'};
    parameters.electrons=1;

and `parameters.electrons` is a ONE-BASED spin number there, so it names the
electron. `endor_mims_echo` hands `parameters['electrons']` to
`operator(spin_system,'Lx'/'Ly',electrons)` and
`state(spin_system,'Lz'/'L+',electrons)`, and spintropy's `operator()` and
`state()` take ZERO-BASED spin numbers. A literal transcription of `=1` would
put every ideal pulse, the initial `Lz` and the `L+` coil on the first 1H, and
nothing would raise: a proton is a legal spin-1/2 for all four.

The index is checked where it is used, not where it is set. The real pulse
sequence the example hands to `powder()` is run on the spin system and the
parameters the example hands to `powder()`, with `operator` and `state`
replaced in the sequence's own module by recorders that call through to the
real functions. Every `spins` argument that reaches those four call sites
must be a list of integers naming the electron, and every object built there
must equal the same object built on the electron by name.
"""

from __future__ import annotations

import copy
import sys

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.examples.esr_sol_pulsed.endor_mims_echo_bdpa as module
from spintropy import assume, endor_mims_echo, operator, state

# The four builders `endor_mims_echo.m` calls with parameters.electrons, in its order
_CALL_SITES = [('operator', 'Lx'), ('operator', 'Ly'), ('state', 'Lz'), ('state', 'L+')]
_BUILDERS = {'operator': operator, 'state': state}


def densify(matrix):
    """Whatever Spinach handed back, as a dense array."""
    return np.asarray(matrix.toarray() if hasattr(matrix, 'toarray') else matrix)


@pytest.fixture(scope='module', autouse=True)
def headless_backend():
    """Draw into a buffer, and put the backend back afterwards."""
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use('Agg', force=True)
    yield
    matplotlib.use(previous, force=True)


@pytest.fixture(scope='module')
def recorded():
    """Run the example with `powder()` and `spinach_capture()` replaced by recorders.

    The trace handed back is `arange`, a stand-in of the right length so that
    the plotting and the capture downstream of `powder()` run unchanged.
    """
    import matplotlib.pyplot as plt

    seen: dict = {}

    def fake_powder(spin_system, pulse_sequence, parameters, assumptions):
        seen['spin_system'] = spin_system
        seen['pulse_sequence'] = pulse_sequence
        seen['parameters'] = dict(parameters)
        seen['assumptions'] = assumptions
        return np.arange(parameters['nsteps'] + 1, dtype=complex)

    def fake_capture(**outputs):
        seen['capture'] = outputs

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'powder', fake_powder)
        patch.setattr(module, 'spinach_capture', fake_capture)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        try:
            module.endor_mims_echo_bdpa()
        finally:
            plt.close('all')

    return seen


@pytest.fixture(scope='module')
def sequence_calls(recorded):
    """Run the recorded pulse sequence with `operator` and `state` recorded.

    `powder()` applies the assumptions to the spin system before any
    orientation reaches the sequence, so that is done here too. The fields it
    adds to the parameters per orientation are not read by `endor_mims_echo`.
    H, R and K are zero sparse matrices of the basis dimension: the Liouvillian
    plays no part in where the pulses, the initial state and the coil are
    built, and a zero one makes the run cheap. The recorders are installed in
    the sequence's own module namespace, where its calls look the names up,
    and each one calls through to the real builder so that the sequence runs
    to the end.
    """
    pulse_sequence = recorded['pulse_sequence']
    home = sys.modules[pulse_sequence.__module__]
    spin_system = assume(copy.deepcopy(recorded['spin_system']), recorded['assumptions'])
    parameters = copy.deepcopy(recorded['parameters'])
    dim = spin_system['bas']['basis'].shape[0]
    zero = sps.csc_matrix((dim, dim), dtype=complex)

    calls: list[dict] = []

    def recorder(name, real):
        def recording(spin_system, label, spins, *args, **kwargs):
            call = {'function': name, 'label': label, 'spins': spins}
            calls.append(call)
            call['built'] = real(spin_system, label, spins, *args, **kwargs)
            return call['built']

        return recording

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(home, 'operator', recorder('operator', home.operator))
        patch.setattr(home, 'state', recorder('state', home.state))
        trace = pulse_sequence(spin_system, parameters, zero, zero, zero)

    return {'calls': calls, 'trace': trace, 'spin_system': spin_system, 'parameters': parameters}


class TestWhatPowderIsAskedToDo:
    """`answer=powder(spin_system,@endor_mims_echo,parameters,'esr');`"""

    def test_the_pulse_sequence_is_endor_mims_echo(self, recorded):
        assert recorded['pulse_sequence'] is endor_mims_echo

    def test_the_assumptions_are_esr(self, recorded):
        assert recorded['assumptions'] == 'esr'


class TestTheElectronIsSpinZero:
    """`parameters.electrons=1` in MATLAB is spin 0 here."""

    def test_the_sequence_reaches_all_four_call_sites(self, sequence_calls):
        """`Ex=operator(...,'Lx',...)`, `Ey=operator(...,'Ly',...)`,
        `rho0=state(...,'Lz',...)` and `coil=state(...,'L+',...)`, in that order,
        and nothing else built through either function."""
        reached = [(call['function'], call['label']) for call in sequence_calls['calls']]
        assert reached == _CALL_SITES

    def test_the_sequence_runs_to_the_end(self, sequence_calls):
        """The detection period has `nsteps` steps, so `nsteps+1` points."""
        assert np.shape(sequence_calls['trace']) == (sequence_calls['parameters']['nsteps'] + 1,)

    @pytest.mark.parametrize('site', _CALL_SITES, ids=['-'.join(site) for site in _CALL_SITES])
    def test_the_spins_argument_names_only_the_electron(self, sequence_calls, site):
        """`operator()` and `state()` are declared `spins: str | list[int]`; a
        numeric spin selection reaches them as a list of zero-based integers."""
        (spins,) = [call['spins'] for call in sequence_calls['calls'] if (call['function'], call['label']) == site]
        isotopes = sequence_calls['spin_system']['comp']['isotopes']
        assert isinstance(spins, list), f'spins reached {site} as {type(spins).__name__}'
        assert all(isinstance(n, (int, np.integer)) and not isinstance(n, bool) for n in spins)
        assert [isotopes[n] for n in spins] == ['E']

    @pytest.mark.parametrize('site', _CALL_SITES, ids=['-'.join(site) for site in _CALL_SITES])
    def test_the_object_built_is_the_one_on_the_electron(self, sequence_calls, site):
        """What the sequence built, against the same object built on 'E' by name."""
        function, label = site
        (built,) = [call['built'] for call in sequence_calls['calls'] if (call['function'], call['label']) == site]
        wanted = _BUILDERS[function](sequence_calls['spin_system'], label, 'E')
        np.testing.assert_allclose(densify(built), densify(wanted), rtol=0, atol=1e-12)

    @pytest.mark.parametrize('label', ['Lz', 'L+'])
    def test_the_first_proton_is_not_the_electron(self, recorded, label):
        """The tests above would pass vacuously if spins 0 and 1 gave the
        same state. They do not: a literal transcription would be a different
        experiment, not a relabelling."""
        spin_system = recorded['spin_system']
        on_proton = densify(state(spin_system, label, [1]))
        on_electron = densify(state(spin_system, label, 'E'))
        assert np.max(np.abs(on_proton - on_electron)) > 0.1


class TestTheCapture:
    """The parity capture list declares `time_axis,answer` for this example."""

    def test_the_capture_declares_the_corpus_keys(self, recorded):
        assert sorted(recorded['capture']) == ['answer', 'time_axis']

    def test_the_time_axis_spans_the_detection_window(self, recorded):
        """`time_axis=linspace(0,2*parameters.tau,parameters.nsteps+1);`"""
        time_axis = np.asarray(recorded['capture']['time_axis'])
        tau = recorded['parameters']['tau']
        assert time_axis.shape == (recorded['parameters']['nsteps'] + 1,)
        assert time_axis[0] == 0.0
        np.testing.assert_allclose(time_axis[-1], 2 * tau, rtol=1e-15, atol=0)
