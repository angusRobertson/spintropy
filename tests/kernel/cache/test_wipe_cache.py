"""Bootstrap-default test for kernel/cache/wipe_cache.py.

wipe_cache.m supplies a default for command-line calls:

    if ~exist('spin_system','var')
        spin_system=bootstrap('hush');
    end

and wipe_cache does the same through interfaces/bootstrap.py, which mirrors
bootstrap.m including the volume argument.

wipe_cache DELETES cache entries, so these tests never let it loose on the
repository scratch folder: bootstrap is patched to return a spin_system whose
scratch is a pytest tmp_path.

Coverage: SCOPE31-PARTIAL — this pins the specific behaviour described
above. It is not full coverage of src/spintropy/kernel/cache/wipe_cache.py.
"""

from __future__ import annotations

import os
import time

import pytest

from spintropy import cacheman, wipe_cache


@pytest.fixture
def isolated_bootstrap(monkeypatch, tmp_path):
    """Patch bootstrap() so the zero-arg path wipes a throwaway directory.

    wipe_cache imports bootstrap function-locally, so patching the attribute
    on the interfaces module is what the call actually resolves.
    """
    import spintropy.interfaces.bootstrap as bootstrap_mod

    calls = []

    def fake_bootstrap(volume='console'):
        calls.append(volume)
        return {'sys': {'scratch': str(tmp_path), 'output': volume}, 'tols': {'cache_mem': 365}}

    monkeypatch.setattr(bootstrap_mod, 'bootstrap', fake_bootstrap)
    return calls, tmp_path


def test_zero_argument_call_no_longer_raises(isolated_bootstrap):
    """The MATLAB command-line entry point must work with no arguments."""
    calls, _ = isolated_bootstrap
    wipe_cache()
    assert calls == ['hush'], "wipe_cache must call bootstrap('hush'), matching wipe_cache.m:28"


def test_zero_argument_call_actually_wipes(isolated_bootstrap):
    """The bootstrapped default must reach cacheman and delete cache entries."""
    _, scratch = isolated_bootstrap
    stale = scratch / 'spinach_deadbeef.mat'
    stale.write_text('cached propagator')
    keep = scratch / 'unrelated.txt'
    keep.write_text('not ours')

    wipe_cache()

    assert not stale.exists(), 'spinach_* cache entry should have been wiped'
    assert keep.exists(), 'non-Spinach files must be left alone'


def test_explicit_argument_path_is_unchanged(tmp_path):
    """Passing a spin_system explicitly must behave exactly as before."""
    spin_system = {'sys': {'scratch': str(tmp_path), 'output': 'hush'}, 'tols': {'cache_mem': 365}}
    stale = tmp_path / 'spinach_cafe.mat'
    stale.write_text('cached')

    wipe_cache(spin_system)

    assert not stale.exists()


def test_the_callers_cache_horizon_is_not_changed(tmp_path):
    """wipe_cache.m sets tols.cache_mem on its own by-value copy: the caller's horizon stays 365 days."""
    spin_system = {'sys': {'scratch': str(tmp_path), 'output': 'hush'}, 'tols': {'cache_mem': 365}}

    wipe_cache(spin_system)

    assert spin_system['tols']['cache_mem'] == 365


def test_a_fresh_cache_record_is_wiped_whatever_the_callers_horizon(tmp_path):
    """The copy carries a zero horizon into cacheman, so even a record made just now goes."""
    spin_system = {'sys': {'scratch': str(tmp_path), 'output': 'hush'}, 'tols': {'cache_mem': 365}}
    fresh = tmp_path / 'spinach_fresh.mat'
    fresh.write_text('cached just now')

    wipe_cache(spin_system)

    assert not fresh.exists()


def test_a_spin_system_with_no_tolerances_is_wiped_and_left_alone(tmp_path):
    """Assigning tols.cache_mem creates tols in MATLAB; the caller's struct gains nothing."""
    spin_system = {'sys': {'scratch': str(tmp_path), 'output': 'hush'}}
    stale = tmp_path / 'spinach_beef.mat'
    stale.write_text('cached')

    wipe_cache(spin_system)

    assert not stale.exists()
    assert 'tols' not in spin_system


def test_a_later_cacheman_still_honours_the_callers_horizon(tmp_path):
    """The reported consequence: a record an hour old survives cacheman at 365 days, after a wipe as before one."""
    spin_system = {'sys': {'scratch': str(tmp_path), 'output': 'hush'}, 'tols': {'cache_mem': 365}}
    tolerances = spin_system['tols']
    system_part = spin_system['sys']
    wipe_cache(spin_system)
    assert spin_system['tols'] is tolerances
    assert spin_system['sys'] is system_part

    record = tmp_path / 'spinach_an_hour_old.mat'
    record.write_text('made after the wipe')
    an_hour_ago = time.time() - 3600.0
    os.utime(record, (an_hour_ago, an_hour_ago))

    cacheman(spin_system)
    assert record.exists()

    wipe_cache(spin_system)
    assert not record.exists()


def test_real_bootstrap_satisfies_the_validator():
    """bootstrap('hush') must produce a spin_system wipe_cache accepts.

    Exercises _grumble against the genuine bootstrap output (no patching), but
    stops short of calling wipe_cache itself so the repo scratch is untouched.
    """
    from spintropy import bootstrap
    from spintropy.kernel.cache.wipe_cache import _grumble

    spin_system = bootstrap('hush')
    assert os.path.isdir(spin_system['sys']['scratch'])
    _grumble(spin_system)


def test_the_notice_is_hushable_and_comes_after_the_check(tmp_path, capsys):
    """wipe_cache.m reports after grumble, so a hushed or invalid spin system prints nothing."""

    # A hushed spin system prints nothing
    wipe_cache({'sys': {'scratch': str(tmp_path), 'output': 'hush'}, 'tols': {'cache_mem': 365}})
    assert capsys.readouterr().out == ''

    # An invalid one raises before any notice
    with pytest.raises(ValueError):
        wipe_cache({'sys': {'output': 1}})
    assert capsys.readouterr().out == ''

    # A console one prints the notice
    wipe_cache({'sys': {'scratch': str(tmp_path), 'output': 1}, 'tols': {'cache_mem': 365}})
    assert 'cache wipe requested by the user...' in capsys.readouterr().out


def test_the_zero_argument_call_prints_nothing(isolated_bootstrap, capsys):
    """The default spin system is bootstrap('hush'), whose report() is silent."""
    wipe_cache()
    assert capsys.readouterr().out == ''
