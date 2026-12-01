"""Tests for kernel/assume.py, covering the spin-boson assumption sets.

Every test here is written to FAIL if the bosonic block it covers is skipped,
which is the only class of test that catches this file's failure mode. Asserting
that ``assume(ss, 'cavity')`` does not raise proves nothing: a branch that
reports its eight lines and never creates ``modes['strength']`` also does not
raise, and the error then surfaces two files away in ``hamiltonian.py``. So the
strength tests read the dict back.

Report output is captured by handing ``spin_system['sys']['output']`` a
StringIO. ``report()`` writes to stdout only for the integer file IDs 1 and 2;
anything with a ``write()`` method is written to directly, which is immune to
whatever else the session prints. This is the same capture the tests in
``tests/kernel/summaries/`` use.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from spintropy import assume, create

# A positive rotating-frame mode frequency, so create() does not demand a carrier
_MODE_FRQ = 6.02e9

# The eight assumption sets that refuse bosonic particles, in the seven case arms of assume.m that carry the
# refusal ('esr' and 'deer' share one)
_REFUSING_SETS = ('nmr', 'esr', 'deer', 'deer-zz', 'se_dnp_h+', 'se_dnp_h-', 'se_dnp_h0', 'qnmr')

# The eight strength keys, in the order assume.m writes them
_STRENGTH_KEYS = (
    'frqs',
    'anharms',
    'exchange',
    'kerr',
    'longitudinal',
    'dispersive',
    'coupling_mod',
    'zeeman_mod',
)

# The three sets that write mode strengths, read off assume.m
ORACLE_STRENGTHS = {
    'labframe': {
        'frqs': 'full',
        'anharms': 'full',
        'exchange': 'strong',
        'kerr': 'full',
        'longitudinal': 'full',
        'dispersive': 'full',
        'coupling_mod': 'full',
        'zeeman_mod': 'full',
    },
    'cavity': {
        'frqs': 'offset',
        'anharms': 'full',
        'exchange': 'rwa',
        'kerr': 'full',
        'longitudinal': 'ignore',
        'dispersive': 'full',
        'coupling_mod': 'ignore',
        'zeeman_mod': 'ignore',
    },
    'spin-phonon': {
        'frqs': 'full',
        'anharms': 'full',
        'exchange': 'nonelec',
        'kerr': 'full',
        'longitudinal': 'full',
        'dispersive': 'full',
        'coupling_mod': 'full',
        'zeeman_mod': 'full',
    },
}


def bosonic_system(isotopes=('E', 'C5'), output='hush', **modes) -> dict:
    """An {electron, cavity} system built through create(), so the tests read absorbed arrays.

    Reading the absorbed arrays rather than a hand-built dict is deliberate: the
    cavity refusals inspect ``spin_system['inter']['modes']``, which create() has
    already cutoff-filtered, and a hand-built fixture would never exercise that.
    """

    declared = {'frqs': [_MODE_FRQ if iso[0] in ('C', 'V', 'T') else None for iso in isotopes]}
    declared.update(modes)
    sys_in = {'magnet': 0.33, 'isotopes': list(isotopes), 'output': output}
    return create(sys_in, {'modes': declared})


def spin_system(isotopes=('1H', '13C'), output='hush') -> dict:
    """A purely fermionic system, for the branches that refuse modes."""

    return create({'magnet': 14.1, 'isotopes': list(isotopes), 'output': output}, {})


# ---------------------------------------------------------------------------
# The eight strength writes per set
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('assumptions', ['labframe', 'cavity', 'spin-phonon'])
def test_mode_strengths_match_the_dot_m(assumptions):
    """All eight entries, by value. A skipped block raises KeyError here."""

    result = assume(bosonic_system(), assumptions)
    assert result['inter']['modes']['strength'] == ORACLE_STRENGTHS[assumptions]


@pytest.mark.parametrize('assumptions', ['labframe', 'cavity', 'spin-phonon'])
def test_mode_strength_key_order_is_the_dot_m_order(assumptions):
    """Insertion order is load-bearing: hamiltonian.py's ham_cache key pickles this dict.

    md5_hash pickles, and pickle is insertion-order sensitive for a dict, so two
    physically identical runs that ordered these keys differently would miss
    each other's cache entries.
    """

    result = assume(bosonic_system(), assumptions)
    assert tuple(result['inter']['modes']['strength']) == _STRENGTH_KEYS


def test_cavity_is_the_odd_set_out_in_five_of_the_eight_channels():
    """The RWA is what makes cavity differ, and it differs in exactly the RWA channels."""

    built = {name: assume(bosonic_system(), name)['inter']['modes']['strength'] for name in ORACLE_STRENGTHS}

    differing = {k for k in _STRENGTH_KEYS if built['cavity'][k] != built['spin-phonon'][k]}
    assert differing == {'frqs', 'exchange', 'longitudinal', 'coupling_mod', 'zeeman_mod'}

    assert built['labframe']['exchange'] == 'strong'
    assert built['cavity']['exchange'] == 'rwa'
    assert built['spin-phonon']['exchange'] == 'nonelec'


def test_sets_without_a_modes_block_write_no_strength():
    """Seven of the ten sets never write strengths; they refuse bosonic particles instead."""

    result = assume(spin_system(), 'nmr')
    assert 'modes' not in result['inter']


# ---------------------------------------------------------------------------
# 'labframe' admits bosonic particles, and the other seven case arms refuse them
# ---------------------------------------------------------------------------


def test_labframe_accepts_bosonic_particles():
    """'labframe' admits bosonic particles, which relaxation.py's dibari path needs."""

    result = assume(bosonic_system(), 'labframe')
    assert result['inter']['assumptions'] == 'labframe'
    assert result['inter']['modes']['strength']['exchange'] == 'strong'


@pytest.mark.parametrize('assumptions', _REFUSING_SETS)
def test_the_other_seven_sets_still_refuse_bosonic_particles(assumptions):
    """A global find-and-replace deleting the guard would silently legalise modes here."""

    with pytest.raises(ValueError, match='Cavities, phonons, and transmons are not allowed'):
        assume(bosonic_system(), assumptions)


# ---------------------------------------------------------------------------
# The two cavity refusals
# ---------------------------------------------------------------------------


def test_cavity_refuses_longitudinal():
    """A longitudinal coupling averages to zero under a common RWA."""

    ss = bosonic_system(longitudinal=[[None, 1e5], [None, None]])
    with pytest.raises(ValueError, match='longitudinal couplings average to zero in this frame'):
        assume(ss, 'cavity')


@pytest.mark.parametrize('channel', ['coupling_mod', 'zeeman_mod'])
def test_cavity_refuses_modulation(channel):
    """Both modulation channels are refused, and each on its own."""

    if channel == 'zeeman_mod':
        block = [[None, None], [None, [[np.array([[1.0, 0.0, 0.0]]), None]]]]
    else:
        block = [[None, None], [None, [[[np.eye(3), None], [None, None]]]]]

    ss = bosonic_system(**{channel: block})
    with pytest.raises(ValueError, match='Hamiltonian modulation terms average to zero in this frame'):
        assume(ss, 'cavity')


def test_spin_phonon_permits_what_cavity_refuses():
    """There are no error() sites in the spin-phonon branch; all three channels stay 'full'."""

    ss = bosonic_system(longitudinal=[[None, 1e5], [None, None]])
    strength = assume(ss, 'spin-phonon')['inter']['modes']['strength']
    assert strength['longitudinal'] == 'full'
    assert strength['coupling_mod'] == 'full'
    assert strength['zeeman_mod'] == 'full'


def test_cavity_asks_presence_not_truthiness():
    """assume.m tests isempty(), and isempty(0) is false -- presence, not non-zero.

    The modes dict is built by hand here, deliberately reaching past create().
    That is the only way to observe the difference: create()'s cutoff filter
    drops a declared zero to None on both sides, so no input it produces can
    tell `entry is not None` from `if entry:`. Measured against MATLAB R2025b --
    declared 0, 1e-12 and 1e5 absorb identically in both, and cavity accepts the
    first two. This test pins the predicate the .m actually spells, so that a
    change to the filter cannot silently change the answer.
    """

    ss = bosonic_system()
    ss['inter']['modes']['longitudinal'][0][1] = 0.0

    with pytest.raises(ValueError, match='longitudinal couplings average to zero in this frame'):
        assume(ss, 'cavity')


def test_cavity_reads_the_post_filter_arrays_not_the_users_input():
    """A below-cutoff longitudinal coupling is dropped by create() and cavity then succeeds.

    tols.inter_cutoff defaults to 1e-10, so 1e-12 is filtered to None. assume.m
    reads spin_system.inter.modes -- the absorbed copy -- so upstream permits it
    too. Reading the user's inter instead would refuse it.
    """

    ss = bosonic_system(longitudinal=[[None, 1e-12], [None, None]])
    assert ss['inter']['modes']['longitudinal'] == [[None, None], [None, None]]

    result = assume(ss, 'cavity')
    assert result['inter']['modes']['strength']['longitudinal'] == 'ignore'


# ---------------------------------------------------------------------------
# Bosonic particles are swept up by the spin loops, and that is correct
# ---------------------------------------------------------------------------


def test_spin_phonon_mode_electron_coupling_is_star_z_not_strong():
    """A mode is not 'E', so the spin-phonon set gives a mode-electron pair '*z' / 'z*'.

    The entries are inert -- create.m forbids any inter.coupling touching a
    mode -- so nothing downstream would complain of a wrong one.
    """

    result = assume(bosonic_system(('E', 'C5')), 'spin-phonon')
    strength = result['inter']['coupling']['strength']

    assert strength[0][1] == 'z*'
    assert strength[1][0] == '*z'
    assert strength[1][1] == 'strong'
    assert strength[0][0] == 'secular'

    assert result['inter']['zeeman']['strength'] == ['secular', 'full']


def test_cavity_makes_every_pair_secular_with_no_isotope_test():
    """The cavity set's spin-spin loop has no isotope branch and no n==k case, unlike every other set."""

    result = assume(bosonic_system(('E', 'C5')), 'cavity')

    assert result['inter']['zeeman']['strength'] == ['secular', 'secular']
    assert result['inter']['giant']['strength'] == ['secular', 'secular']
    assert result['inter']['coupling']['strength'] == [['secular', 'secular'], ['secular', 'secular']]


# ---------------------------------------------------------------------------
# The retention refusal, and its position
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('retention', ['zeeman', 'couplings'])
def test_retention_refused_when_modes_are_present(retention):
    """The `.m` refuses retention at function scope, after the switch."""

    with pytest.raises(ValueError, match='retention options are undefined for spin-boson systems'):
        assume(bosonic_system(), 'labframe', retention)


def test_an_unrecognised_retention_is_not_refused():
    """ismember() only matches the two listed values; 'foo' silently does nothing, as upstream."""

    result = assume(bosonic_system(), 'labframe', 'foo')
    assert result['inter']['zeeman']['strength'] == ['full', 'full']
    assert result['inter']['modes']['strength']['frqs'] == 'full'


@pytest.mark.parametrize('retention', ['zeeman', 'couplings'])
def test_retention_still_works_without_modes(retention):
    """The refusal is conditional on inter.modes; a spin-only system is untouched by it."""

    result = assume(spin_system(), 'nmr', retention)
    if retention == 'couplings':
        assert result['inter']['zeeman']['strength'] == ['ignore', 'ignore']
    else:
        assert result['inter']['coupling']['strength'] == [['ignore', 'ignore'], ['ignore', 'ignore']]


@pytest.mark.parametrize(
    ('retention', 'warning'),
    [
        ('zeeman', 'WARNING - only Zeeman interactions will be included.'),
        ('couplings', 'WARNING - all Zeeman interactions will be ignored.'),
    ],
)
def test_the_refusal_precedes_the_retention_application(retention, warning):
    """Position is load-bearing, and the retention warning is what makes it observable.

    Sitting after the retention blocks the refusal would still raise, so no
    assertion on the returned system can tell the two positions apart -- the
    strength arrays are freshly allocated on assume()'s own copy and the raise
    discards them either way. What survives the raise is what was already
    PRINTED: the retention blocks report a warning before they finish, so a
    misplaced refusal announces a retention it then refuses to perform.
    """

    ss = bosonic_system()
    buffer = io.StringIO()
    ss['sys']['output'] = buffer

    with pytest.raises(ValueError, match='retention options are undefined'):
        assume(ss, 'cavity', retention)

    assert warning not in buffer.getvalue()
    assert 'strength' not in ss['inter']['modes']


# ---------------------------------------------------------------------------
# assume() must not mutate its caller's spin_system
# ---------------------------------------------------------------------------


def test_assume_does_not_mutate_the_callers_modes():
    """dict() is shallow, so inter['modes'] has to join the copy block explicitly."""

    ss = bosonic_system()
    before = sorted(ss['inter']['modes'])

    result = assume(ss, 'cavity')

    assert 'strength' not in ss['inter']['modes']
    assert sorted(ss['inter']['modes']) == before
    assert ss['inter']['modes'] is not result['inter']['modes']


def test_a_second_assume_does_not_disturb_the_first_result():
    """THE hazard: relaxation.py assumes 'labframe' on an already-'cavity'-assumed system.

    With inter['modes'] shared, the labframe strengths would overwrite the cavity
    ones in the first result, and its next hamiltonian() would silently build a
    lab-frame Hamiltonian while believing it was in the rotating frame.
    """

    cavity = assume(bosonic_system(), 'cavity')
    labframe = assume(cavity, 'labframe')

    assert cavity['inter']['modes']['strength'] == ORACLE_STRENGTHS['cavity']
    assert labframe['inter']['modes']['strength'] == ORACLE_STRENGTHS['labframe']
    assert cavity['inter']['modes']['strength'] is not labframe['inter']['modes']['strength']


def test_the_phase_one_payload_arrays_are_shared_not_deep_copied():
    """Shallow is correct here: assume() only reads them, and a deep copy would break
    ham_cache's object identity and duplicate the mode tables on every call."""

    ss = bosonic_system()
    payload = sorted(ss['inter']['modes'])
    result = assume(ss, 'cavity')

    assert payload, 'create() produced no mode arrays to check'
    for name in payload:
        assert ss['inter']['modes'][name] is result['inter']['modes'][name]


# ---------------------------------------------------------------------------
# The chain itself
# ---------------------------------------------------------------------------


def test_an_unknown_assumption_set_is_refused():
    """The `.m`'s `otherwise` arm refuses a set it does not know."""

    with pytest.raises(ValueError, match='unrecognized assumption set'):
        assume(spin_system(), 'no-such-set')
