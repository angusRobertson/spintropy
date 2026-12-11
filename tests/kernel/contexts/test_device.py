"""Tests for kernel/contexts/device.py.

`device` is a context, so almost everything it does is delegation: the parts
that belong to it and to nothing else are the seven defaults and their order,
the 23 grumble refusals, the mode-detuning loop's two index bases, the three
unconditional `decouple` calls, the `spc_dim`/`spn_dim` stamp and the shape of
the handoff to the pulse sequence. Those are what this file covers.

It does NOT re-test `hamiltonian`, `relaxation`, `assume` or `traject` against
their own `.m` sources; each has its own mirror. What it does do is drive a real
spin+cavity system end to end and check the numbers against MATLAB, because a
context that assembles the right pieces in the wrong order fails no unit test.

Every MATLAB figure below is marked at its constant and comes from one of four
oracle probes: two device probes, then a swap probe and an ordinal probe.

The last two are an adversarial pass: `transmon_cavity_swap`, `spin_phonon_swap`
and `spin_phonon_dephasing` run verbatim from their `.m`, plus the two-mode
ordinal-versus-particle discriminator. Each has a Python counterpart.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from spintropy import assume, basis, create, device, hamiltonian, hdot, orientation, spin, state, traject
from spintropy.kernel.contexts import device as device_module

# ---------------------------------------------------------------------------
# MATLAB R2025b oracle figures, the first device probe
#
# Printed `%.12g`, so each carries up to 5e-12 of relative rounding of its own. `device` deviates
# from them by a measured 2.4e-13 to 3.0e-12 on top, which at `rel=1e-11` would leave three of the
# six aggregates under 1.5x headroom. So they assert at `rel=1e-9`, three orders of magnitude clear
# of the printing. The element-wise agreement is 5.55e-17 relative. Constants from the swap and
# ordinal probes were printed `%.15g`, at `rel=1e-11`.
# ---------------------------------------------------------------------------

# spin_cavity_vacuum_rabi.m, zeeman-hilb {'E','C3'}, all parameters defaulted
ML_RABI_SPN_DIM = 6
ML_RABI_H_ABS_SUM = 242703218.936
ML_RABI_H_NORM_1 = 71086127.0105
ML_RABI_POP_S = [
    1.0, 0.997475508491, 0.989927526192, 0.977432272373, 0.960115923683, 0.938153340022,
    0.911766298814, 0.881221255506, 0.846826652906, 0.808929806545, 0.767913397489,
]  # fmt: skip
ML_RABI_POP_C = [
    0.0, 0.00252449150935, 0.0100724738079, 0.0225677276267, 0.0398840763171, 0.0618466599781,
    0.0882337011858, 0.118778744494, 0.153173347094, 0.191070193455, 0.232086602511,
]  # fmt: skip

# jaynes_cummings_b.m, sphten-liouv {'E','C5'}, spins={'E'}, offset=5e6
ML_JC_SPN_DIM = 100
ML_JC_H_ABS_SUM = 7561635325.68
ML_JC_H_NORM_1 = 119794942.103
ML_JC_TRAJ_S = [
    0.25, 0.222729270805, 0.150596732009, 0.0587719177216, -0.0220256166697, -0.067289147086,
    -0.0674003371762, -0.0298213901945, 0.0256474884845, 0.0760037080029, 0.104341971349,
]  # fmt: skip
ML_JC_TRAJ_C = [
    0.0, 7.23995018702e-06, 0.000218650534953, 0.00150669624096, 0.0055341848957, 0.0141200404894,
    0.0281246932522, 0.0464922196858, 0.0661068688718, 0.0827617769429, 0.0929623477405,
]  # fmt: skip

# The second device probe, the same system with mode_offset = 1.25e6
ML_JC_H_ABS_SUM_DETUNED = 8189953856.4
# ... and with needs={'rho_eq'}
ML_JC_RHO_EQ_ABS_SUM = 1.00285683789

# The ordinal probe, CASE I -- {'E','C3','V3'} with a 7 MHz detuning
# on either mode. The two Hamiltonians have the same aggregates and differ by
# 8.79646e+07 element-wise, which is what makes them a real discriminator.
ML_TWO_MODES_DETUNED_H_ABS_SUM = 338500325238.993

# ---------------------------------------------------------------------------
# MATLAB R2025b oracle figures, the swap probe
# ---------------------------------------------------------------------------

# transmon_cavity_swap.m, zeeman-hilb {'T3','C3'}, everything defaulted
ML_TRANSMON_SPN_DIM = 9
ML_TRANSMON_H_ABS_SUM = 6177232487.35158
ML_TRANSMON_H_NORM_1 = 1822123739.08208

# ... and CASE C1/C6, mode_offset = 3.5 MHz on the second mode, supplied as a
# row and as a column, which MATLAB linear-indexes identically
ML_TRANSMON_DETUNED_H_ABS_SUM = 6375152824.52774

# The seven reports of device.m's defaults, verbatim and in the .m's order
DEFAULT_LINES = [
    'parameters.spins field not set, assuming no spin channels.',
    'parameters.offset field not set, assuming zero offsets.',
    'parameters.mode_offset field not set, assuming zero mode offsets.',
    'parameters.orientation field not set, using the input orientation.',
    'parameters.rframes field not set, assuming no additional rotating frame transformations.',
    'parameters.needs field not set, assuming empty.',
    'parameters.decouple field not set, assuming no decoupling.',
]


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------


def vacuum_rabi():
    """The system of spin_cavity_vacuum_rabi.m -- an electron in a three-level cavity."""

    spin_system = create(
        {'magnet': 0.0, 'isotopes': ['E', 'C3'], 'output': 'hush'},
        {'modes': {'frqs': [None, 0.0], 'exchange': [[None, 8e6], [None, None]]}},
    )

    return basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})


def jaynes_cummings():
    """The system of jaynes_cummings_b.m -- an electron resonant with a five-level cavity."""

    magnet = 0.33

    # spin() returns (multiplicity, gamma, data)
    e_frq = -magnet * spin('E')[1] / (2 * np.pi)
    spin_system = create(
        {'magnet': magnet, 'isotopes': ['E', 'C5'], 'output': 'hush'},
        {'modes': {'frqs': [None, e_frq], 'exchange': [[None, 2.828e6], [None, None]]}},
    )

    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def two_modes():
    """A spin followed by two modes, so an ordinal and a particle index differ."""

    spin_system = create(
        {'magnet': 0.0, 'isotopes': ['E', 'C3', 'V3'], 'output': 'hush'},
        {'modes': {'frqs': [None, 1e9, 2e9]}},
    )

    return basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})


def transmon_cavity():
    """The system of transmon_cavity_swap.m -- two bosonic modes and no spin at all."""

    spin_system = create(
        {'magnet': 0.0, 'isotopes': ['T3', 'C3'], 'output': 'hush'},
        {
            'modes': {
                'frqs': [0.0, 0.0],
                'anharms': [-250e6, None],
                'exchange': [[None, 20e6], [None, None]],
            }
        },
    )

    return basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})


def pure_spin():
    """No bosonic mode anywhere -- the grumble of device.m must refuse it."""

    spin_system = create(
        {'magnet': 14.1, 'isotopes': ['1H', '13C'], 'output': 'hush'},
        {'zeeman': {'scalar': [1, 2]}, 'coupling': {'scalar': [[None, 140], [None, None]]}},
    )

    return basis(spin_system, {'formalism': 'sphten-liouv', 'approximation': 'none'})


def dissipative_hilbert():
    """A damped cavity in Hilbert space -- the grumble of device.m must refuse it."""

    spin_system = create(
        {'magnet': 0.0, 'isotopes': ['E', 'C3'], 'output': 'hush'},
        {'modes': {'frqs': [None, 1e9], 'qfactors': [None, 100]}, 'temperature': 4},
    )

    return basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class Recorder:
    """A pulse sequence that records what the context handed it."""

    def __init__(self, answer='SENTINEL'):
        self.answer = answer
        self.calls = 0
        self.parameters = None
        self.H = None
        self.R = None
        self.K = None
        self.spin_system = None

    def __call__(self, spin_system, parameters, H, R, K):
        self.calls += 1
        self.spin_system, self.parameters, self.H, self.R, self.K = spin_system, parameters, H, R, K
        return self.answer


def dense(x):
    """Densify a sparse or matrix-like operand."""

    return np.asarray(x.todense()) if hasattr(x, 'todense') else np.asarray(x)


def detunings(said):
    """Just the detuning lines. hamiltonian() reports on modes by index too, so
    a bare substring search over the whole console picks up its lines as well."""

    return [line.split(']', 1)[-1].strip() for line in said.splitlines() if 'detuning offset for bosonic mode' in line]


def run(spin_system, parameters, assumptions='cavity', answer='SENTINEL'):
    """Drive device() with a recording sequence, capturing everything it said."""

    sink = io.StringIO()
    spin_system = dict(spin_system)
    spin_system['sys'] = dict(spin_system['sys'])
    spin_system['sys']['output'] = sink
    seq = Recorder(answer)
    returned = device(spin_system, seq, parameters, assumptions)

    return seq, returned, sink.getvalue()


# ---------------------------------------------------------------------------
# The contract: what the pulse sequence is promised
# ---------------------------------------------------------------------------


def test_the_pulse_sequence_receives_the_key_set_matlab_hands_it():
    """device.m hands over seven defaulted fields plus two dimensions.

    The list on the right is MATLAB's own, printed by the oracle probe's
    pulse sequence as `sort(fieldnames(parameters))`. A context that forgets to
    default a field fails here and nowhere else, because every consumer of the
    missing key is downstream in the pulse sequence.
    """

    seq, _, _ = run(vacuum_rabi(), {'rho0': 'anything', 'sweep': 1e9, 'npoints': 11})

    assert sorted(seq.parameters) == [
        'decouple',
        'mode_offset',
        'needs',
        'npoints',
        'offset',
        'orientation',
        'rframes',
        'rho0',
        'spc_dim',
        'spins',
        'spn_dim',
        'sweep',
    ]


def test_spc_dim_is_one_and_spn_dim_is_the_hamiltonian_size():
    """device.m's `parameters.spc_dim=1; parameters.spn_dim=size(H,1);`, as liquid.m has it.

    `spc_dim = 1` is the context's declaration that it has already collapsed the
    spatial degrees of freedom. powder.m and crystal.m say the same; the
    contexts that set it above 1 are meshflow, floquet, gridfree, doublerot,
    singlerot and imaging, none of which is in this family.
    """

    seq, _, _ = run(vacuum_rabi(), {})

    assert seq.parameters['spc_dim'] == 1
    assert seq.parameters['spn_dim'] == ML_RABI_SPN_DIM
    assert seq.parameters['spn_dim'] == seq.H.shape[0]


def test_the_return_value_is_whatever_the_sequence_returned():
    """device.m returns the sequence's answer uninspected.

    A sentinel object rather than an array, so nothing about the value could
    survive an accidental numpy round trip.
    """

    marker = object()
    _, returned, _ = run(vacuum_rabi(), {}, answer=marker)

    assert returned is marker


def test_an_n_by_one_result_is_not_squeezed():
    """KEEP: 63e2d241fd630b319dec68 -- liquid() has a tail this does not.

    That tail flattens an (n, 1) answer to 1-D. It has no `.m` counterpart, and
    here it would be actively wrong: a single-point trajectory is exactly (n, 1),
    and every one of the six upstream callers immediately forms `S' * traj`.
    """

    column = np.zeros((7, 1))
    _, returned, _ = run(vacuum_rabi(), {}, answer=column)

    assert isinstance(returned, np.ndarray)
    assert returned.shape == (7, 1)


def test_the_callers_dictionary_is_not_mutated():
    """DIV: d90476f247acc48ed3f452 -- the shallow copy restores pass-by-value.

    MATLAB copies `parameters` on the call, so device.m's nine writes are visible
    to the pulse sequence and to nobody else. Python does not, so without the
    copy the caller's dict grows nine keys.
    """

    parameters = {'sweep': 1e9, 'npoints': 11}
    before = dict(parameters)

    seq, _, _ = run(vacuum_rabi(), parameters)

    assert parameters == before
    assert 'spc_dim' in seq.parameters


def test_a_second_call_on_the_same_dictionary_still_reports_every_default():
    """The consequence of the copy that a shape check would miss.

    Without it the first call writes the seven defaults into the caller's dict,
    and the second finds them present and prints nothing -- a silent console-text
    divergence that only shows up on the second run.
    """

    parameters = {'sweep': 1e9, 'npoints': 11}
    spin_system = vacuum_rabi()

    _, _, first = run(spin_system, parameters)
    _, _, second = run(spin_system, parameters)

    for line in DEFAULT_LINES:
        assert line in first
        assert line in second


# ---------------------------------------------------------------------------
# defaults, the defaults subfunction of device.m
# ---------------------------------------------------------------------------


def test_the_seven_defaults_are_reported_in_the_dot_m_order():
    """KEEP: 0528bb55ebfb3024f6855b -- the order is observable and load-bearing.

    Load-bearing twice: `offset` sizes itself from `spins`, so it must run second;
    and each line lands in the console text the corpus parity comparison diffs.
    liquid.m's order is different -- decouple, rframes, offset, needs -- so this
    block is not a re-ordering of liquid's and must not be copied from it.
    """

    _, _, said = run(vacuum_rabi(), {})

    positions = [said.index(line) for line in DEFAULT_LINES]

    assert positions == sorted(positions)


def test_the_orientation_message_is_the_misleading_one_upstream_wrote():
    """device.m says 'using the input orientation' and then sets [0 0 0].

    There is no input orientation. The message is wrong and is transcribed
    unchanged, because console text is compared against MATLAB.
    """

    seq, _, said = run(vacuum_rabi(), {})

    assert 'parameters.orientation field not set, using the input orientation.' in said
    assert list(seq.parameters['orientation']) == [0, 0, 0]


def test_the_needs_message_says_assuming_not_assumpting():
    """device.m's needs message is spelled correctly where liquid.m's is not.

    liquid's _defaults silently repairs upstream's `assumpting`, which is a live
    console divergence for that context. This file is right for its own reason,
    not by inheritance -- a reader diffing the two _defaults blocks needs to know
    which is which.
    """

    _, _, said = run(vacuum_rabi(), {})
    messages = [line.split(']', 1)[-1].strip() for line in said.splitlines()]

    assert 'parameters.needs field not set, assuming empty.' in messages
    assert not any('assumpting' in m for m in messages)


def test_offset_defaults_to_one_zero_per_declared_spin_channel():
    """device.m's `zeros(size(parameters.spins))`, which is why order matters."""

    seq, _, _ = run(jaynes_cummings(), {'spins': ['E']})

    assert np.asarray(seq.parameters['offset']).size == 1
    assert np.all(np.asarray(seq.parameters['offset']) == 0)


def test_offset_defaults_to_empty_when_there_are_no_spin_channels():
    """`zeros(size({}))` is 0x0 in MATLAB: numel 0, isempty true.

    That is what lets grumble's numel check pass and the `isempty` guard on
    frqoffset fail for the four upstream callers that declare no spin channel.
    """

    seq, _, _ = run(vacuum_rabi(), {})

    assert np.asarray(seq.parameters['offset']).size == 0
    assert seq.parameters['spins'] == []


def test_mode_offset_defaults_to_one_zero_per_bosonic_mode():
    """device.m's `zeros(1,nnz(ismember(types,{'C','V','T'})))`.

    Sized by the number of MODES, not the number of particles -- the two-mode
    system below has three particles.
    """

    seq, _, _ = run(two_modes(), {})

    assert np.asarray(seq.parameters['mode_offset']).size == 2
    assert np.all(np.asarray(seq.parameters['mode_offset']) == 0)


def test_a_supplied_field_is_left_alone_and_unreported():
    """The `~isfield` guard: every default is conditional."""

    seq, _, said = run(vacuum_rabi(), {'decouple': [], 'needs': []})

    assert 'parameters.decouple field not set' not in said
    assert 'parameters.needs field not set' not in said
    assert seq.parameters['decouple'] == []


# ---------------------------------------------------------------------------
# grumble -- the 23 refusals, in the .m's order
# ---------------------------------------------------------------------------


def test_a_non_callable_pulse_sequence_is_refused():
    """MATLAB tests isa(...,'function_handle'); Python tests callable()."""

    with pytest.raises(ValueError, match='pulse_sequence argument must be a callable'):
        device(vacuum_rabi(), 'traject', {}, 'cavity')


def test_a_non_string_assumption_set_is_refused():
    """`~ischar(assumptions)`, measured verbatim against MATLAB with assumptions = 42."""

    with pytest.raises(ValueError, match='assumptions argument must be a character string'):
        device(vacuum_rabi(), traject, {}, 42)


def test_an_assumption_set_outside_the_three_is_refused():
    """`ismember(assumptions,...)`: 'nmr' is a perfectly good assume() string and is still wrong here."""

    with pytest.raises(ValueError, match='assumptions must be labframe, cavity, or spin-phonon'):
        device(vacuum_rabi(), traject, {}, 'nmr')


@pytest.mark.parametrize('assumptions', ['labframe', 'cavity', 'spin-phonon'])
def test_all_three_permitted_assumption_sets_reach_assume(assumptions):
    """device.m permits exactly three, and all three exist in assume.py.

    Verified by CALLING assume through the context rather than by reading its
    source, so a set assume refuses on a bosonic system would fail here.
    """

    seq, _, _ = run(vacuum_rabi(), {}, assumptions=assumptions)

    assert seq.calls == 1
    assert seq.H.shape[0] == ML_RABI_SPN_DIM


def test_a_system_with_no_bosonic_mode_is_sent_to_another_context():
    """The EXISTENCE form of ismember -- ismember({'C','V','T'}, types).

    Note the argument order: the per-particle mask of the detuning loop has it
    the other way round and both are correct.
    """

    with pytest.raises(ValueError, match='no bosonic modes in the system, use liquid, crystal, or powder'):
        device(pure_spin(), traject, {}, 'cavity')


def test_a_dissipative_mode_in_hilbert_space_is_refused():
    """KEEP: c75ab4ac1c36ef4199a33f -- the dissipation check, the one read of inter.modes.

    It uses two of the eleven `inter.modes` fields, `damp` and `dephase`,
    horizontally concatenated the way MATLAB's `[damp dephase]` concatenates them.
    """

    with pytest.raises(ValueError, match='dissipative bosonic modes require a Liouville space formalism'):
        device(dissipative_hilbert(), traject, {}, 'cavity')


def test_an_undissipated_mode_in_hilbert_space_is_allowed():
    """The other side of the same check: it is the damping that is refused, not
    the formalism. Both vacuum_rabi() and the corpus rely on this."""

    seq, _, _ = run(vacuum_rabi(), {})

    assert seq.calls == 1


def test_a_bosonic_system_with_no_inter_modes_short_circuits_the_check():
    """The `isfield` gate, and the reason it cannot become a `.get` with a default.

    create() deliberately does NOT create `inter['modes']` for a bosonic deck
    that supplied none -- it warns and assumes zeros. Reaching for `damp`
    there would raise KeyError on a system MATLAB accepts.
    """

    spin_system = create({'magnet': 0.0, 'isotopes': ['E', 'C3'], 'output': 'hush'}, {})
    spin_system = basis(spin_system, {'formalism': 'zeeman-hilb', 'approximation': 'none'})

    assert 'modes' not in spin_system['inter']

    seq, _, _ = run(spin_system, {})

    assert seq.calls == 1


def test_a_non_list_spins_field_is_refused():
    """`~iscell(parameters.spins)`."""

    with pytest.raises(ValueError, match=r"parameters\['spins'\] must be a list of character strings"):
        device(vacuum_rabi(), traject, {'spins': 'E', 'offset': 0}, 'cavity')


def test_a_non_string_element_of_spins_is_refused():
    """`~ischar(parameters.spins{n})`."""

    with pytest.raises(ValueError, match=r"all elements of parameters\['spins'\] must be character strings"):
        device(vacuum_rabi(), traject, {'spins': [7], 'offset': [0]}, 'cavity')


def test_spins_naming_an_absent_particle_is_refused():
    """`~ismember(parameters.spins{n},spin_system.comp.isotopes)`."""

    with pytest.raises(ValueError, match=r"parameters\['spins'\] refers to a particle that is not present"):
        device(vacuum_rabi(), traject, {'spins': ['1H'], 'offset': [0]}, 'cavity')


def test_spins_naming_a_bosonic_mode_is_refused():
    """Present in the system, and still not a spin.

    This is the check that keeps a user from putting a transmitter channel on a
    cavity. `types(particles)` must be all 'S'.
    """

    with pytest.raises(ValueError, match=r"parameters\['spins'\] may only contain spin species"):
        device(vacuum_rabi(), traject, {'spins': ['C3'], 'offset': [0]}, 'cavity')


def test_a_non_numeric_offset_is_refused():
    """`~isnumeric(parameters.offset)`."""

    with pytest.raises(ValueError, match=r"parameters\['offset'\] must be an array of real numbers"):
        device(jaynes_cummings(), traject, {'spins': ['E'], 'offset': ['x']}, 'cavity')


def test_an_offset_of_the_wrong_length_is_refused():
    """numel(offset) != numel(spins)."""

    with pytest.raises(ValueError, match=r"parameters\['offset'\] must have the same number of elements"):
        device(jaynes_cummings(), traject, {'spins': ['E'], 'offset': [1.0, 2.0]}, 'cavity')


@pytest.mark.parametrize('bad', [['x'], [1 + 2j], [np.inf], [np.nan]])
def test_a_non_finite_or_complex_mode_offset_is_refused(bad):
    """device.m chains isnumeric, isreal and isfinite into one message.

    The three are chained with `or` here so the isfinite call is never
    reached on a non-numeric dtype, where numpy would raise TypeError instead of
    the ValueError the caller is owed.
    """

    with pytest.raises(ValueError, match=r"parameters\['mode_offset'\] must be an array of finite real numbers"):
        device(vacuum_rabi(), traject, {'mode_offset': bad}, 'cavity')


def test_a_mode_offset_of_the_wrong_length_is_refused():
    """One element per MODE, and vacuum_rabi has one mode."""

    with pytest.raises(ValueError, match=r"parameters\['mode_offset'\] must have one element per bosonic mode"):
        device(vacuum_rabi(), traject, {'mode_offset': [1.0, 2.0]}, 'cavity')


def test_the_mode_offset_length_counts_modes_not_particles():
    """The same check on a three-particle two-mode system.

    Code that counted particles would demand three offsets here and accept
    two on a one-mode two-particle system, which is every corpus caller -- so the
    error would never surface where anyone would see it.
    """

    with pytest.raises(ValueError, match='one element per bosonic mode'):
        device(two_modes(), traject, {'mode_offset': [1.0, 2.0, 3.0]}, 'cavity')

    seq, _, _ = run(two_modes(), {'mode_offset': [0.0, 0.0]})

    assert seq.calls == 1


@pytest.mark.parametrize('bad', [[0, 0], [0, 0, 0, 0], ['a', 'b', 'c'], [1 + 1j, 0, 0]])
def test_a_malformed_orientation_is_refused(bad):
    """isnumeric and isreal and numel == 3."""

    with pytest.raises(ValueError, match=r"parameters\['orientation'\] must be a real three-element vector"):
        device(vacuum_rabi(), traject, {'orientation': bad}, 'cavity')


def test_a_non_list_rframes_field_is_refused():
    """`~iscell(parameters.rframes)`."""

    with pytest.raises(ValueError, match=r"parameters\['rframes'\] must be a list"):
        device(vacuum_rabi(), traject, {'rframes': 'E'}, 'cavity')


def test_a_non_list_rframes_element_is_refused():
    """`~iscell(parameters.rframes{n})`."""

    with pytest.raises(ValueError, match=r"elements of parameters\['rframes'\] must be lists"):
        device(vacuum_rabi(), traject, {'rframes': ['E']}, 'cavity')


def test_an_rframes_element_of_the_wrong_length_is_refused():
    """`numel(parameters.rframes{n})~=2`."""

    with pytest.raises(ValueError, match='must have exactly two sub-elements each'):
        device(vacuum_rabi(), traject, {'rframes': [['E']]}, 'cavity')


def test_a_non_string_rframes_isotope_is_refused():
    """`~ischar(parameters.rframes{n}{1})`."""

    with pytest.raises(ValueError, match='the first part of each element'):
        device(vacuum_rabi(), traject, {'rframes': [[7, 2]]}, 'cavity')


def test_an_rframes_isotope_absent_from_the_system_is_refused():
    """`~ismember(parameters.rframes{n}{1},spin_system.comp.isotopes)`."""

    with pytest.raises(ValueError, match=r"parameters\['rframes'\] refers to a particle that is not present"):
        device(vacuum_rabi(), traject, {'rframes': [['1H', 2]]}, 'cavity')


def test_an_rframes_isotope_naming_a_mode_is_refused():
    """The rframes twin of the spins check above."""

    with pytest.raises(ValueError, match=r"parameters\['rframes'\] may only refer to spin species"):
        device(vacuum_rabi(), traject, {'rframes': [['C3', 2]]}, 'cavity')


def test_a_non_numeric_rframes_order_is_refused():
    """`~isnumeric(parameters.rframes{n}{2})`."""

    with pytest.raises(ValueError, match='the second part of each element'):
        device(vacuum_rabi(), traject, {'rframes': [['E', 'second']]}, 'cavity')


@pytest.mark.parametrize('bad', ['rho_eq', [7]])
def test_a_malformed_needs_field_is_refused(bad):
    """`~iscell || any(~cellfun(@ischar,...))`."""

    with pytest.raises(ValueError, match=r"parameters\['needs'\] must be a list of character strings"):
        device(vacuum_rabi(), traject, {'needs': bad}, 'cavity')


def test_a_needs_entry_other_than_rho_eq_is_refused():
    """Only 'rho_eq': 'rdc' is legal in liquid and not here."""

    with pytest.raises(ValueError, match=r"parameters\['needs'\] may only contain 'rho_eq' in this context"):
        device(vacuum_rabi(), traject, {'needs': ['rdc']}, 'cavity')


# ---------------------------------------------------------------------------
# The mode detuning loop
# ---------------------------------------------------------------------------


def test_the_detuning_line_names_the_one_based_particle_index():
    """DIV: 5130e248757f6fbbc3e5d2, and the exact string MATLAB prints.

    `mode_list` is 0-based in device and 1-based in the `.m`, so the message
    spells `num2str(mode_list[n] + 1)`. Measured on both sides.
    """

    _, _, said = run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6, 'mode_offset': 1.25e6})

    assert 'detuning offset for bosonic mode 2: 1250000 Hz' in said


def test_the_detuning_offset_is_indexed_by_ordinal_and_applied_by_particle():
    """The half of DIV: 5130e248757f6fbbc3e5d2 that a one-mode system cannot see.

    On {'E','C3','V3'} the second MODE is particle 3. Offsetting mode ordinal 1
    must name particle 3, not particle 2 and not particle 1 -- and offsetting
    ordinal 0 must name particle 2. Conflating the two indices is silent on every
    corpus caller, all of which have exactly one mode.
    """

    _, _, first = run(two_modes(), {'mode_offset': [7.0, 0.0]})
    _, _, second = run(two_modes(), {'mode_offset': [0.0, 7.0]})

    assert detunings(first) == ['detuning offset for bosonic mode 2: 7 Hz']
    assert detunings(second) == ['detuning offset for bosonic mode 3: 7 Hz']


def test_a_scalar_mode_offset_is_accepted_for_a_single_mode_system():
    """DIV: 5130e248757f6fbbc3e5d2 -- np.atleast_1d, which has no `.m` counterpart.

    MATLAB does not distinguish a scalar from a 1x1 array, so `mode_offset =
    1.25e6` indexes fine in the .m's loop. In Python a bare float is not
    subscriptable and np.asarray of it is 0-d, so the natural spelling for a
    one-mode system would raise IndexError. _grumble cannot catch it: `.size` is
    already 1, so the input is legitimately valid.
    """

    seq, _, said = run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6, 'mode_offset': 1.25e6})

    assert 'detuning offset for bosonic mode 2: 1250000 Hz' in said
    assert np.abs(dense(seq.H)).sum() == pytest.approx(ML_JC_H_ABS_SUM_DETUNED, rel=1e-9)


@pytest.mark.parametrize(
    'spelling',
    [
        [0.0, 3.5e6],
        np.array([0.0, 3.5e6]),
        np.array([[0.0, 3.5e6]]),
        np.array([[0.0], [3.5e6]]),
        [[0.0, 3.5e6]],
    ],
)
def test_every_shape_matlab_linear_indexes_gives_the_same_hamiltonian(spelling):
    """DIV: 5130e248757f6fbbc3e5d2 -- `mode_offset(n)` is MATLAB LINEAR indexing.

    A scalar `n` subscript flattens any shape column-major, so a `1 x nmodes`
    row, an `nmodes x 1` column and a flat list are the same input to the
    .m's loop, and _grumble has already accepted all of them on `numel`.
    numpy's `[n]` indexes the first axis, so without `.ravel(order='F')` the two
    2-D spellings would raise -- one an ambiguous-truth-value ValueError, the
    other a `matmul` dimension mismatch from inside scipy, because
    `ndarray * spmatrix` is matrix multiplication. Neither message names
    `mode_offset`.

    MATLAB oracle: the swap probe, CASE C1 (row) and CASE C6 (column), both
    `sum|H| = 6375152824.52774` on this very system.
    """

    seq, _, said = run(transmon_cavity(), {'mode_offset': spelling})

    assert detunings(said) == ['detuning offset for bosonic mode 2: 3500000 Hz']
    assert np.abs(dense(seq.H)).sum() == pytest.approx(ML_TRANSMON_DETUNED_H_ABS_SUM, rel=1e-11)


def test_the_transmon_cavity_generators_match_matlab():
    """transmon_cavity_swap.m, the smallest caller with TWO bosonic modes.

    Neither device probe used it, so this is an independent oracle rather than a
    re-run: the swap probe's CASE B, where device reproduces
    MATLAB's H to 5.55e-17 relative element for element, and its 301-point
    trajectory to 7.11e-15.
    """

    seq, _, _ = run(transmon_cavity(), {})

    assert seq.parameters['spc_dim'] == 1
    assert seq.parameters['spn_dim'] == ML_TRANSMON_SPN_DIM
    assert np.abs(dense(seq.H)).sum() == pytest.approx(ML_TRANSMON_H_ABS_SUM, rel=1e-11)
    assert np.linalg.norm(dense(seq.H), 1) == pytest.approx(ML_TRANSMON_H_NORM_1, rel=1e-11)


def test_the_two_mode_detuning_lands_on_the_particle_matlab_puts_it_on():
    """The numerical half of DIV: 5130e248757f6fbbc3e5d2.

    `test_the_detuning_offset_is_indexed_by_ordinal_and_applied_by_particle`
    checks the console line; this checks the Hamiltonian, which is where a
    conflated ordinal and particle index would actually do damage. On
    {'E','C3','V3'} the two detuned Hamiltonians have identical `sum|H|` and
    `norm(H,1)` -- the aggregates cannot tell them apart -- and differ by
    8.79646e+07 element-wise.

    MATLAB oracle: the ordinal probe, CASE I, against which device
    is bit-identical (worst |PY - ML| = 0 over all 324 elements, both cases).
    """

    first, _, _ = run(two_modes(), {'mode_offset': [7e6, 0.0]})
    second, _, _ = run(two_modes(), {'mode_offset': [0.0, 7e6]})

    H1, H2 = dense(first.H), dense(second.H)

    assert np.abs(H1).sum() == pytest.approx(ML_TWO_MODES_DETUNED_H_ABS_SUM, rel=1e-11)
    assert np.abs(H2).sum() == pytest.approx(ML_TWO_MODES_DETUNED_H_ABS_SUM, rel=1e-11)
    assert np.abs(H1 - H2).max() == pytest.approx(8.79646e7, rel=1e-5)


def test_a_zero_mode_offset_is_silent_and_leaves_the_hamiltonian_alone():
    """device.m tests `abs(parameters.mode_offset(n))>0`, so zero is skipped.

    Silently: no report line, no term. Measured on both sides -- sum|H| is the
    undetuned figure to twelve significant figures.
    """

    seq, _, said = run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6, 'mode_offset': 0.0})

    assert 'detuning offset' not in said
    assert np.abs(dense(seq.H)).sum() == pytest.approx(ML_JC_H_ABS_SUM, rel=1e-9)


def test_the_detuning_term_carries_the_transmitter_sign_convention():
    """device.m subtracts, so a positive offset lowers the mode frequency.

    Equal and opposite offsets must move sum|H| in opposite directions from the
    undetuned value; a sign error would make them identical.
    """

    seq_p, _, _ = run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6, 'mode_offset': 1.25e6})
    seq_m, _, _ = run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6, 'mode_offset': -1.25e6})

    plus, minus = dense(seq_p.H), dense(seq_m.H)

    assert not np.allclose(plus, minus)
    assert np.abs(plus + minus).sum() == pytest.approx(2 * ML_JC_H_ABS_SUM, rel=1e-9)


# ---------------------------------------------------------------------------
# Hermitisation
# ---------------------------------------------------------------------------


def test_the_assembled_hamiltonian_is_not_hermitian_before_the_symmetrisation():
    """KEEP: 6cd4a0f81b3927ea55dcb7 -- the residue the symmetrisation removes is real.

    This rebuilds `H=I+orientation(Q,parameters.orientation)` exactly as the context does and shows the result
    failing an EXACT Hermiticity test, which is what `ishermitian` in rotframe.m's
    grumbler applies. Without this the test below would pass on a system that was
    already Hermitian and would prove nothing about the symmetrisation.
    """

    spin_system = assume(jaynes_cummings(), 'cavity')
    I, Q = hamiltonian(spin_system, compute_aniso=True)
    H = dense(I + orientation(Q, [0, 0, 0]))

    assert not np.array_equal(H, H.conj().T)

    # Measured: 1.819687e-07 absolute, 4.34e-16 of ||H||_F
    residue = np.linalg.norm(H - H.conj().T, 'fro')
    assert residue > 1e-8
    assert residue / np.linalg.norm(H, 'fro') < 1e-14


@pytest.mark.parametrize(
    ('system', 'parameters'),
    [
        (jaynes_cummings, {'spins': ['E'], 'offset': 5e6}),
        (jaynes_cummings, {'spins': ['E'], 'offset': 5e6, 'orientation': [1.0, 2.0, 3.0]}),
        (vacuum_rabi, {}),
        (transmon_cavity, {}),
    ],
)
def test_the_pulse_sequence_receives_an_exactly_hermitian_hamiltonian(system, parameters):
    """device.m's `H=(H+H')/2`, the same tidy-up crystal.m has."""

    seq, _, _ = run(system(), dict(parameters))
    H = dense(seq.H)

    assert np.array_equal(H, H.conj().T)


def test_the_symmetrisation_does_not_move_the_matlab_oracle_figures():
    """It is a projection onto the Hermitian part, so it may only remove eps.

    The largest element moves by 1.490116e-08, which is 3.56e-17 of ||H||_F, and
    both aggregates below agree with MATLAB to the nine significant figures the
    constants carry.
    """

    seq, _, _ = run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6})
    H = dense(seq.H)

    assert np.abs(H).sum() == pytest.approx(ML_JC_H_ABS_SUM, rel=1e-9)
    assert np.linalg.norm(H, 1) == pytest.approx(ML_JC_H_NORM_1, rel=1e-9)


# ---------------------------------------------------------------------------
# frqoffset, carriers and rotating frames
# ---------------------------------------------------------------------------


def test_frqoffset_is_skipped_when_no_spin_channel_is_declared(monkeypatch):
    """device.m guards the call with `~isempty(parameters.spins)`, where liquid.m does not.

    Four of the six upstream callers declare no spin channel at all, so the guard
    is the common path. liquid's own grumble refuses an empty `spins` outright.
    """

    calls = []

    def spy(spin_system, H, parameters):
        calls.append(1)
        return H

    monkeypatch.setattr(device_module, 'frqoffset', spy)

    run(vacuum_rabi(), {})
    assert calls == []

    run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6})
    assert calls == [1]


def test_a_rotating_frame_builds_a_carrier_and_applies_rotframe(monkeypatch):
    """The carrier and rotating-frame loops of device.m, byte-identical to liquid.m's.

    No upstream caller sets `rframes`, so this is the only thing that exercises
    the two loops.
    """

    seen = []

    def spy_carrier(spin_system, spins):
        seen.append(('carrier', spins))
        return 0

    def spy_rotframe(spin_system, H0, H, isotope, order):
        seen.append(('rotframe', isotope, order))
        return H

    monkeypatch.setattr(device_module, 'carrier', spy_carrier)
    monkeypatch.setattr(device_module, 'rotframe', spy_rotframe)

    run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6, 'rframes': [['E', 2]]})

    assert seen == [('carrier', 'E'), ('rotframe', 'E', 2)]


# ---------------------------------------------------------------------------
# decouple
# ---------------------------------------------------------------------------


def test_the_three_decouple_calls_run_even_with_an_empty_list(monkeypatch):
    """DIV: 473b70ec352af7570c3339 -- these lines are NOT dead.

    The three calls on H, R and K are unconditional and all six upstream callers
    reach them, hitting decouple's empty-list early return. Only the fourth,
    inside the 'rho_eq' branch, is unreached by the corpus. Code that dropped the three
    calls as an optimisation would be removing live code, and no corpus run would
    notice.
    """

    calls = []
    real = device_module.decouple

    def spy(spin_system, L, rho, spins):
        calls.append(spins)
        return real(spin_system, L, rho, spins)

    monkeypatch.setattr(device_module, 'decouple', spy)

    seq, _, _ = run(vacuum_rabi(), {})

    assert calls == [[], [], []]
    assert seq.calls == 1


def test_decoupling_wipes_the_generators():
    """The three decouple calls with a non-empty list, against MATLAB.

    The electron is the only source of structure in this Hamiltonian, so wiping
    it wipes everything -- MATLAB's probe reports sum|H| = 0 and so does this.
    """

    seq, _, _ = run(jaynes_cummings(), {'decouple': ['E']})

    assert np.abs(dense(seq.H)).sum() == 0.0


def test_the_fourth_decouple_call_fires_only_for_rho_eq(monkeypatch):
    """The fourth decouple call, the second-output form, gated on the 'rho_eq' need."""

    calls = []
    real = device_module.decouple

    def spy(spin_system, L, rho, spins):
        calls.append(L is None)
        return real(spin_system, L, rho, spins)

    monkeypatch.setattr(device_module, 'decouple', spy)

    run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6})
    assert calls == [False, False, False]

    calls.clear()
    run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6, 'needs': ['rho_eq']})
    assert calls == [False, False, False, True]


# ---------------------------------------------------------------------------
# The rho_eq branch
# ---------------------------------------------------------------------------


def test_rho_eq_builds_a_thermal_equilibrium_state_matching_matlab():
    """The rho_eq branch, which needs assume's labframe branch to accept a bosonic system.

    The branch re-assumes 'labframe' on the already-assumed system, regardless of
    which of the three the caller chose.

    sum|rho0| is MATLAB's, from the second device probe, CASE 4.
    """

    seq, _, said = run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6, 'needs': ['rho_eq']})

    assert 'building the thermal equilibrium state...' in said
    assert np.abs(dense(seq.parameters['rho0'])).sum() == pytest.approx(ML_JC_RHO_EQ_ABS_SUM, rel=1e-9)


def test_no_rho0_is_invented_when_rho_eq_is_not_asked_for():
    """The `ismember` gate. A caller that supplies no rho0 and no need must not
    find one in the dict the sequence receives."""

    seq, _, said = run(jaynes_cummings(), {'decouple': ['E']})

    assert 'rho0' not in seq.parameters
    assert 'building the thermal equilibrium state' not in said


# ---------------------------------------------------------------------------
# End to end against the MATLAB oracle
# ---------------------------------------------------------------------------


def test_the_vacuum_rabi_generators_match_matlab():
    """spin_cavity_vacuum_rabi.m through device(), zeeman-hilb.

    Three aggregates, each to twelve significant figures. `nnz` is deliberately
    NOT asserted here: it happens to agree on this system, but it differs on
    others by a few entries of double-precision magnitude, and that residue
    arrives in `I` from hamiltonian() before device() touches anything.

    The formalism is NOT what decides it: the difference shows on a zeeman-hilb
    system too -- transmon_cavity_swap's {'T3','C3'}, where MATLAB carries three
    extra entries and device's H has exact zeros, the opposite sign to the
    sphten-liouv case. `nnz` counts what survived rounding; it is
    not a parity measure in either direction.
    """

    seq, _, _ = run(vacuum_rabi(), {'sweep': 1e9, 'npoints': 11})
    H = dense(seq.H)

    assert seq.parameters['spn_dim'] == ML_RABI_SPN_DIM
    assert np.abs(H).sum() == pytest.approx(ML_RABI_H_ABS_SUM, rel=1e-9)
    assert np.linalg.norm(H, 1) == pytest.approx(ML_RABI_H_NORM_1, rel=1e-9)


def test_the_vacuum_rabi_trajectory_matches_matlab():
    """The whole context driving a real pulse sequence, against MATLAB R2025b.

    zeeman-hilb, so `traject` returns a list of density matrices where MATLAB
    returns a 1x11 cell -- and the populations agree element for element.
    """

    spin_system = vacuum_rabi()
    parameters = {'rho0': state(spin_system, ['ZL2', 'BL1'], [0, 1]), 'sweep': 1e9, 'npoints': 11}

    trajectory = device(spin_system, traject, parameters, 'cavity')

    coil_s = state(spin_system, ['ZL2', 'E'], [0, 1])
    coil_c = state(spin_system, ['ZL1', 'BL2'], [0, 1])
    pop_s = [float(np.real(hdot(coil_s, rho))) for rho in trajectory]
    pop_c = [float(np.real(hdot(coil_c, rho))) for rho in trajectory]

    assert len(trajectory) == 11
    assert pop_s == pytest.approx(ML_RABI_POP_S, abs=1e-11)
    assert pop_c == pytest.approx(ML_RABI_POP_C, abs=1e-11)

    # The population conservation spin_cavity_vacuum_rabi.m itself validates
    assert max(abs(s + c - 1) for s, c in zip(pop_s, pop_c)) < 1e-6


def test_the_jaynes_cummings_generators_match_matlab():
    """jaynes_cummings_b.m through device(), sphten-liouv with a real offset.

    This is the one that exercises frqoffset: four of the six upstream callers
    skip it entirely.
    """

    seq, _, _ = run(jaynes_cummings(), {'spins': ['E'], 'offset': 5e6})
    H = dense(seq.H)

    assert seq.parameters['spn_dim'] == ML_JC_SPN_DIM
    assert np.abs(H).sum() == pytest.approx(ML_JC_H_ABS_SUM, rel=1e-9)
    assert np.linalg.norm(H, 1) == pytest.approx(ML_JC_H_NORM_1, rel=1e-9)


def test_the_jaynes_cummings_trajectory_matches_matlab():
    """sphten-liouv, so `traject` returns a (100, 11) bookshelf stack.

    The two observables are the example's own, S and B of jaynes_cummings_b.m.

    The rho0 below is FROZEN: its first term is {'Lx','E'}, where the example's
    is now {'Lx','BL1'}, because ML_JC_TRAJ_S/C beside it were measured under
    MATLAB against THIS state. What is pinned here is the device context, not
    the example's physics, so this state is a valid probe -- but re-pointing it
    needs those two rows re-measured, which is a MATLAB run.
    """

    spin_system = jaynes_cummings()
    parameters = {
        'spins': ['E'],
        'offset': 5e6,
        'rho0': state(spin_system, ['Lx', 'E'], [0, 1]) + state(spin_system, ['E', 'BL1'], [0, 1]) / 2,
        'sweep': 1e8,
        'npoints': 11,
    }

    trajectory = device(spin_system, traject, parameters, 'cavity')

    assert trajectory.shape == (ML_JC_SPN_DIM, 11)

    S = state(spin_system, ['Lx'], [0])
    B = (state(spin_system, ['C'], [1]) - state(spin_system, ['A'], [1])) / 2j
    traj_s = np.real(np.asarray(dense(S.conj().T @ trajectory)).ravel())
    traj_c = np.real(np.asarray(dense(B.conj().T @ trajectory)).ravel())

    assert list(traj_s) == pytest.approx(ML_JC_TRAJ_S, abs=1e-11)
    assert list(traj_c) == pytest.approx(ML_JC_TRAJ_C, abs=1e-11)
