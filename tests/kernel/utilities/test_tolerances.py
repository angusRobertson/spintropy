"""Tests for kernel/utilities/tolerances.py.

Target: src/spintropy/kernel/utilities/tolerances.py

`tolerances()` fills `spin_system['tols']` with accuracy cut-offs and
fundamental constants. Each cut-off comes from `sys['tols']` when the user
gives it, from the `'paranoia'` or `'cowboy'` entry of
`spin_system['sys']['enable']` when either is there, and from a safe default
otherwise. The claims pinned here:

- **The fundamental constants are CODATA 2022, as `tolerances.m` carries
  them.** The free-electron g-factor, the vacuum permeability and the Bohr
  magneton are its literals exactly, and hbar and the Boltzmann constant are
  the 2019 SI's exact values. The three adjusted constants are also checked
  against relations that owe nothing to `tolerances`, with CODATA 2022's electron
  mass m_e, fine-structure constant alpha and electron magnetic moment anomaly
  a_e: muB = e*hbar/(2*m_e), mu0 = 2*alpha*h/(e^2*c) and g = 2*(1 + a_e). Each
  holds to the rounding of the printed digits, at most 1.1e-11 relative for
  the first two and 7.5e-15 for the third, and the rtols sit just above those
  bounds. The CODATA 2018 values miss them by 1.35e-9, 6.8e-10 and 8.2e-13
  relative.
- **The constants give back the values CODATA 2022 derives from them.** Beside
  the adjusted constants, CODATA 2022 publishes quantities computed from them,
  and four of those need nothing but the three constants here and the 2019
  SI's exact values: the electron gyromagnetic ratio |g|*muB/hbar, muB/h in
  Hz/T, the electron magnetic moment in Bohr magnetons |g|/2, and the vacuum
  permittivity 1/(mu0*c^2). Neither `tolerances.m` nor the relations above use
  them, although |g|/2 is 1 + a_e, so that one repeats the third relation from
  a separately published entry. Each holds to the rounding of the printed
  digits, at most 9.7e-12 relative, and 7.5e-15 for |g|/2, and the rtols sit
  just above those bounds. The CODATA 2018 constants miss them by 1.35e-9,
  1.36e-9, 8.2e-13 and 6.8e-10.
- **Each cut-off takes the value `tolerances.m` assigns in each mode**: the
  safe default, paranoid and loose values below are transcribed from it.
  Where both modes are on, paranoia wins, except for the two zero-track
  elimination settings, whose `.m` branches ask for `'cowboy'` first.
- **A user's value wins over every mode and is consumed**: it lands in
  `spin_system['tols']`, and the `sys` returned has no `'tols'` left.
- **An option nobody parses is refused**, as `tolerances.m` refuses it.
- **Paranoia withdraws zero-track elimination and the operator, Hamiltonian and
  propagator caches from the enabled switches**, as `tolerances.m` does, and
  writes nothing into the disabled ones: zero-track elimination runs only
  where `'zte'` is enabled, so taking it out of that list is what turns it
  off.
- **`_grumble` refuses what the `.m`'s grumble refuses**: a value that is not
  a real scalar, a negative cut-off, a step count or a dimension that is not a
  positive integer, a density outside [0, 1], a non-positive integration
  accuracy and a derivative method that is not a string.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from spintropy import tolerances

# CODATA 2022, as tolerances.m carries them
FREE_ELECTRON_G = 2.00231930436092
VACUUM_PERMEABILITY = 1.25663706127e-6
BOHR_MAGNETON = 9.2740100657e-24

# Exact in the 2019 SI
PLANCK = 6.62607015e-34
BOLTZMANN = 1.380649e-23
ELEMENTARY_CHARGE = 1.602176634e-19
SPEED_OF_LIGHT = 299792458.0

# CODATA 2022: electron mass (kg), fine-structure constant, electron magnetic moment anomaly
ELECTRON_MASS = 9.1093837139e-31
FINE_STRUCTURE = 7.2973525643e-3
ELECTRON_ANOMALY = 1.15965218046e-3

# CODATA 2022's published values of four quantities derived from the adjusted constants, each with its
# expression in tolerances()'s constants and an rtol just above the rounding of the printed digits
CODATA_2022_DERIVED = [
    pytest.param(
        lambda tols: tols['freeg'] * tols['muB'] / (PLANCK / (2 * math.pi)),
        1.76085962784e11,
        1e-11,
        id='electron-gyromagnetic-ratio',
    ),
    pytest.param(lambda tols: tols['muB'] / PLANCK, 1.39962449171e10, 1e-11, id='bohr-magneton-in-hz-per-tesla'),
    pytest.param(lambda tols: tols['freeg'] / 2, 1.00115965218046, 1e-14, id='electron-moment-in-bohr-magnetons'),
    pytest.param(lambda tols: 1 / (tols['mu0'] * SPEED_OF_LIGHT**2), 8.8541878188e-12, 1e-11, id='vacuum-permittivity'),
]

# MATLAB's eps()
EPS = np.finfo(float).eps

# Each cut-off's value in tolerances.m: (safe default, paranoid, loose)
# fmt: off
MODE_VALUES = {
    'inter_cutoff':    (1e-10,    EPS,     1e-2),
    'liouv_zero':      (1e-10,    EPS,     1e-5),
    'rlx_zero':        (1e-10,    EPS,     1e-5),
    'prop_chop':       (1e-10,    EPS,     1e-8),
    'subs_drop':       (1e-10,    EPS,     1e-2),
    'irrep_drop':      (1e-10,    EPS,     1e-2),
    'stst_tol':        (1e-8,     EPS,     1e-6),
    'zte_nsteps':      (32,       np.nan,  16),
    'zte_tol':         (1e-24,    np.nan,  1e-6),
    'zte_maxden':      (0.5,      np.nan,  0.5),
    'prox_cutoff':     (100,      np.inf,  3.5),
    'krylov_tol':      (10000,    10000,   10000),
    'basis_hush':      (256,      256,     256),
    'merge_dim':       (1000,     1000,    1000),
    'dense_matrix':    (0.15,     0.15,    0.15),
    'small_matrix':    (200,      200,     200),
    'rlx_integration': (1e-4,     1e-6,    1e-2),
    'dP_method':       ('auxmat', 'auxmat', 'auxmat'),
    'dd_ncells':       (2,        2,       2),
    'cache_mem':       (365,      365,     365),
}
# fmt: on

# The settings whose tolerances.m branches test 'cowboy' before 'paranoia'
COWBOY_FIRST = ('zte_nsteps', 'zte_tol')

# A valid user value for every cut-off, none of them a mode's, the bounds of the closed ranges included
USER_VALUES = {
    'inter_cutoff': 0.0,
    'liouv_zero': 3e-9,
    'rlx_zero': 4e-9,
    'prop_chop': 5e-9,
    'subs_drop': 6e-9,
    'irrep_drop': 7e-9,
    'stst_tol': 8e-9,
    'zte_nsteps': 64,
    'zte_tol': 9e-20,
    'zte_maxden': 1.0,
    'prox_cutoff': 12.5,
    'krylov_tol': 5000,
    'basis_hush': 128,
    'merge_dim': 500,
    'dense_matrix': 0.0,
    'small_matrix': 50,
    'rlx_integration': 2e-5,
    'dP_method': 'expm',
    'dd_ncells': 3,
    'cache_mem': 0,
}


def _spin_system(*enable: str) -> dict:
    """The part of a spin system tolerances() reads: the enable and disable lists, with output hushed."""
    return {'sys': {'enable': list(enable), 'disable': [], 'output': 'hush'}}


def _constants() -> dict:
    """The tols dictionary of a default run."""
    spin_system, _ = tolerances(_spin_system(), {})
    return spin_system['tols']


def test_the_fundamental_constants_are_tolerances_m_s_codata_2022_values():
    tols = _constants()

    assert tols['freeg'] == FREE_ELECTRON_G
    assert tols['mu0'] == VACUUM_PERMEABILITY
    assert tols['muB'] == BOHR_MAGNETON
    assert tols['hbar'] == PLANCK / (2 * math.pi)
    assert tols['kbol'] == BOLTZMANN


def test_the_adjusted_constants_satisfy_codata_2022_s_relations():
    tols = _constants()
    hbar = PLANCK / (2 * math.pi)

    np.testing.assert_allclose(tols['muB'], ELEMENTARY_CHARGE * hbar / (2 * ELECTRON_MASS), rtol=2e-11, atol=0)
    np.testing.assert_allclose(
        tols['mu0'], 2 * FINE_STRUCTURE * PLANCK / (ELEMENTARY_CHARGE**2 * SPEED_OF_LIGHT), rtol=2e-11, atol=0
    )
    np.testing.assert_allclose(tols['freeg'], 2 * (1 + ELECTRON_ANOMALY), rtol=1e-14, atol=0)


@pytest.mark.parametrize(('expression', 'published', 'rtol'), CODATA_2022_DERIVED)
def test_the_constants_give_back_the_values_codata_2022_derives_from_them(expression, published, rtol):
    np.testing.assert_allclose(expression(_constants()), published, rtol=rtol, atol=0)


@pytest.mark.parametrize(
    ('mode', 'enable'),
    [
        pytest.param(0, (), id='safe-default'),
        pytest.param(1, ('paranoia',), id='paranoid'),
        pytest.param(2, ('cowboy',), id='loose'),
    ],
)
def test_each_cut_off_takes_tolerances_m_s_value_in_each_mode(mode, enable):
    spin_system, sys = tolerances(_spin_system(*enable), {})

    for name, values in MODE_VALUES.items():
        np.testing.assert_equal(spin_system['tols'][name], values[mode], err_msg=name)
    assert sys == {}


def test_paranoia_wins_over_cowboy_except_where_the_m_asks_cowboy_first():
    spin_system, _ = tolerances(_spin_system('paranoia', 'cowboy'), {})

    for name, (_, paranoid, loose) in MODE_VALUES.items():
        expected = loose if name in COWBOY_FIRST else paranoid
        np.testing.assert_equal(spin_system['tols'][name], expected, err_msg=name)


@pytest.mark.parametrize('enable', [(), ('paranoia',), ('cowboy',)], ids=['safe-default', 'paranoid', 'loose'])
def test_a_user_value_wins_over_every_mode_and_is_consumed(enable):
    sys = {'tols': dict(USER_VALUES)}

    spin_system, sys = tolerances(_spin_system(*enable), sys)

    for name, value in USER_VALUES.items():
        assert spin_system['tols'][name] == value, name
    assert 'tols' not in sys


def test_an_option_nobody_parses_is_refused():
    sys = {'tols': {'prop_chop': 1e-12, 'no_such_tolerance': 1.0}}

    with pytest.raises(ValueError, match='unrecognised options'):
        tolerances(_spin_system(), sys)


def test_the_derivative_method_is_absorbed_under_the_spelling_of_the_m():
    """MATLAB, measured: sys.tols.dP_method='auxmat' is absorbed, and stored under that field alone."""
    spin_system, sys = tolerances(_spin_system(), {'tols': {'dP_method': 'auxmat'}})

    assert spin_system['tols']['dP_method'] == 'auxmat'
    assert 'dp_method' not in spin_system['tols']
    assert 'tols' not in sys


def test_the_default_derivative_method_is_stored_under_the_spelling_of_the_m():
    spin_system, _ = tolerances(_spin_system(), {})

    assert spin_system['tols']['dP_method'] == 'auxmat'
    assert 'dp_method' not in spin_system['tols']


def test_the_lower_case_derivative_method_is_refused_as_the_m_refuses_it():
    """MATLAB, measured: sys.tols.dp_method='auxmat' raises 'unrecognised options in sys.tols'."""
    with pytest.raises(ValueError, match='unrecognised options'):
        tolerances(_spin_system(), {'tols': {'dp_method': 'auxmat'}})


def test_paranoia_disables_zero_track_elimination_and_the_operator_and_propagator_caches():
    """`setdiff(enable,{'zte','op_cache','prop_cache','ham_cache'})`: an explicit 'zte' does not survive paranoia."""
    spin_system = _spin_system('paranoia', 'zte', 'op_cache', 'gpu', 'prop_cache')

    spin_system, _ = tolerances(spin_system, {})

    assert sorted(spin_system['sys']['enable']) == ['gpu', 'paranoia']
    assert spin_system['sys']['disable'] == []


def test_paranoia_keeps_the_switches_matlab_kept_for_the_same_request():
    """MATLAB R2025b, create.m with sys.enable={'polyadic','paranoia','zte','greedy'}: greedy, paranoia, polyadic."""
    spin_system = _spin_system('polyadic', 'paranoia', 'zte', 'greedy')

    spin_system, _ = tolerances(spin_system, {})

    assert sorted(spin_system['sys']['enable']) == ['greedy', 'paranoia', 'polyadic']
    assert spin_system['sys']['disable'] == []


def test_paranoia_writes_nothing_into_the_disabled_switches():
    """Zero-track elimination is switched off through the enabled list alone: no disabled list is made or touched."""
    spin_system = {'sys': {'enable': ['paranoia', 'zte'], 'output': 'hush'}}

    spin_system, _ = tolerances(spin_system, {})

    assert spin_system['sys']['enable'] == ['paranoia']
    assert 'disable' not in spin_system['sys']

    spin_system = _spin_system('paranoia')
    spin_system['sys']['disable'] = ['pt']
    spin_system, _ = tolerances(spin_system, {})

    assert spin_system['sys']['disable'] == ['pt']


def test_a_paranoid_spin_system_gets_the_unit_projector_from_zte_even_when_zte_was_asked_for():
    """The paranoid zero-track settings are NaN, and zte() never reads them: it returns the scalar 1 at its gate."""
    import scipy.sparse as sps

    from spintropy import zte

    spin_system = _spin_system('zte', 'paranoia')
    spin_system['bas'] = {'formalism': 'sphten-liouv'}
    spin_system, _ = tolerances(spin_system, {})

    assert np.isnan(spin_system['tols']['zte_tol'])
    projector = zte(spin_system, sps.eye(3, format='csc'), np.array([1.0, 0.0, 0.0]))
    assert isinstance(projector, int) and projector == 1


def test_paranoia_disables_the_hamiltonian_cache():
    """`setdiff(enable,{'zte','op_cache','prop_cache','ham_cache'})`: the disk cache survives no paranoid run."""
    spin_system = _spin_system('paranoia', 'ham_cache')

    spin_system, _ = tolerances(spin_system, {})

    assert spin_system['sys']['enable'] == ['paranoia']


def test_paranoia_turns_the_hamiltonian_cache_off_for_all_of_create(tmp_path):
    """Through `create`, whose later code reads the list: no isotope hash, the key of the Hamiltonian cache files."""
    from spintropy import create

    sys = {
        'magnet': 1.0,
        'isotopes': ['1H'],
        'output': 'hush',
        'scratch': str(tmp_path),
        'enable': ['paranoia', 'ham_cache'],
    }

    spin_system = create(sys, {'zeeman': {'scalar': [0.0]}})

    assert 'ham_cache' not in spin_system['sys']['enable']
    assert 'iso_hash' not in spin_system['comp']


def test_without_paranoia_the_caches_and_zero_track_elimination_are_left_alone():
    spin_system = _spin_system('cowboy', 'zte', 'op_cache', 'prop_cache', 'ham_cache')

    spin_system, _ = tolerances(spin_system, {})

    assert spin_system['sys']['enable'] == ['cowboy', 'zte', 'op_cache', 'prop_cache', 'ham_cache']
    assert spin_system['sys']['disable'] == []


# fmt: off
REFUSED = [
    ('inter_cutoff',    -1e-3,                    'must be a non-negative real number'),
    ('inter_cutoff',    'small',                  'must be a non-negative real number'),
    ('inter_cutoff',    1e-3j,                    'must be a non-negative real number'),
    ('liouv_zero',      -1.0,                     'must be a non-negative real number'),
    ('prop_chop',       -1.0,                     'must be a non-negative real number'),
    ('subs_drop',       -1.0,                     'must be a non-negative real number'),
    ('irrep_drop',      -1.0,                     'must be a non-negative real number'),
    ('path_drop',       -1.0,                     'must be a non-negative real number'),
    ('zte_tol',         -1.0,                     'must be a non-negative real number'),
    ('zte_nsteps',      2.5,                      'must be a positive real integer'),
    ('zte_nsteps',      0,                        'must be a positive real integer'),
    ('zte_maxden',      1.5,                      'must be a real number between 0 and 1'),
    ('zte_maxden',      np.array([0.1, 0.2]),     'must be a real number between 0 and 1'),
    ('dense_matrix',    -0.1,                     'must be a real number between 0 and 1'),
    ('rlx_integration', 0.0,                      'must be a positive real number'),
    ('prox_cutoff',     -1.0,                     'must be a non-negative real number'),
    ('krylov_tol',      0.5,                      'must be a positive real integer'),
    ('basis_hush',      0,                        'must be a positive real integer'),
    ('merge_dim',       -3,                       'must be a positive real integer'),
    ('small_matrix',    1.5,                      'must be a positive real integer'),
    ('dd_ncells',       0,                        'must be a positive real integer'),
    ('cache_mem',       -1,                       'must be a non-negative real number'),
    ('dP_method',       3,                        'must be a character string'),
]
# fmt: on


@pytest.mark.parametrize(('name', 'value', 'message'), REFUSED)
def test_grumble_refuses_what_the_m_s_grumble_refuses(name, value, message):
    sys = {'tols': {name: value}}

    with pytest.raises(ValueError, match=re.escape(f"sys['tols']['{name}'] {message}")):
        tolerances(_spin_system(), sys)
