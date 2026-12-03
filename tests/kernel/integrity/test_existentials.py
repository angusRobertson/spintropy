"""Tests for kernel/integrity/existentials.py.

`existentials()` runs on every `create()`. It refuses an interpreter or a
required package older than the floor the package declares, and warns about an
older matplotlib. Every floor here is read from `pyproject.toml` and never
written down a second time, so moving either side alone fails this module.
"""

from __future__ import annotations

import re
import types

import pytest

from _paths import ROOT
from spintropy.kernel.integrity import existentials as module


def _declared_floors() -> dict[str, str]:
    """The floors in `pyproject.toml`, keyed by distribution, the interpreter's as 'python'.

    Read with regular expressions, which is all these lines need.
    """
    manifest = (ROOT / 'pyproject.toml').read_text()
    dependencies = re.search(r'^dependencies = \[(.*?)^\]', manifest, re.DOTALL | re.MULTILINE)
    floors = dict(re.findall(r'^\s*"([a-z0-9-]+)>=([0-9.]+)"', dependencies.group(1), re.MULTILINE))
    floors['python'] = re.search(r'^requires-python = ">=([0-9.]+)[",]', manifest, re.MULTILINE).group(1)
    return floors


DECLARED = _declared_floors()


def _just_below(floor: str) -> str:
    """A version that sorts immediately below `floor`: '1.13' gives '1.12.9999'."""
    parts = [int(part) for part in floor.split('.')]
    while parts[-1] == 0:
        parts.pop()
    parts[-1] -= 1
    return '.'.join(str(part) for part in [*parts, 9999])


def _run_existentials(monkeypatch, missing: str | None = None, **versions: str) -> None:
    """Run existentials() with everything at its declared floor, except what is named.

    A package existentials() asks for that nothing declares raises KeyError, so
    a new check cannot arrive without its floor in `pyproject.toml`.
    """
    installed = {**DECLARED, **versions}

    def stand_in_import(package_name: str) -> types.SimpleNamespace:
        if package_name == missing:
            raise ImportError(package_name)
        return types.SimpleNamespace(__version__=installed[package_name])

    interpreter = tuple(int(part) for part in installed['python'].split('.'))
    monkeypatch.setattr(module, 'sys', types.SimpleNamespace(version_info=interpreter, version=installed['python']))
    monkeypatch.setattr(module, 'importlib', types.SimpleNamespace(import_module=stand_in_import))
    module.existentials()


def test_this_environment_passes():
    """The real interpreter and packages, with nothing stood in for."""
    module.existentials()


def test_everything_at_its_declared_floor_passes_with_no_warning(monkeypatch, capsys):
    """A floor is inclusive, and no check sits above what the package declares."""
    _run_existentials(monkeypatch)
    printed = capsys.readouterr().out
    assert 'WARNING' not in printed
    assert 'Startup checks passed.' not in printed


def test_an_interpreter_below_the_declared_floor_is_refused(monkeypatch):
    """`requires-python` and the check agree."""
    floor = DECLARED['python']
    with pytest.raises(ValueError, match=rf'requires Python {re.escape(floor)} or later'):
        _run_existentials(monkeypatch, python=_just_below(floor))


@pytest.mark.parametrize(('package', 'display_name'), [('numpy', 'NumPy'), ('scipy', 'SciPy')])
def test_a_required_package_below_its_declared_floor_is_refused(monkeypatch, package, display_name):
    """`dependencies` and the check agree."""
    floor = DECLARED[package]
    with pytest.raises(ValueError, match=rf'requires {display_name} >= {re.escape(floor)}\.'):
        _run_existentials(monkeypatch, **{package: _just_below(floor)})


@pytest.mark.parametrize(('package', 'display_name'), [('numpy', 'NumPy'), ('scipy', 'SciPy')])
def test_a_missing_required_package_is_refused(monkeypatch, package, display_name):
    """A required package that cannot be imported stops the run and says how to install it."""
    with pytest.raises(ValueError, match=rf'requires {display_name}\. Install it with: pip install {package}'):
        _run_existentials(monkeypatch, missing=package)


def test_matplotlib_below_its_declared_floor_only_warns(monkeypatch, capsys):
    """The floor is the declared one, and falling short of it stops nothing."""
    floor = DECLARED['matplotlib']
    _run_existentials(monkeypatch, matplotlib=_just_below(floor))
    printed = capsys.readouterr().out
    assert f'WARNING: Matplotlib (for plotting) >= {floor} is recommended.' in printed
    assert 'Startup checks passed.' not in printed


def test_a_missing_matplotlib_only_warns(monkeypatch, capsys):
    """Plotting is what goes missing, not the simulation."""
    _run_existentials(monkeypatch, missing='matplotlib')
    printed = capsys.readouterr().out
    assert 'WARNING: Matplotlib (for plotting) is not installed.' in printed
    assert 'Startup checks passed.' not in printed


def test_the_declared_scipy_floor_offers_modified_akima():
    """Akima1DInterpolator takes method='makima' from scipy 1.13, and four examples ask for it."""
    assert tuple(int(part) for part in DECLARED['scipy'].split('.')) >= (1, 13)


def test_the_declared_scipy_floor_offers_sph_harm_y_and_a_sound_one_dimensional_hdot():
    """sph_harm_y arrives in scipy 1.15, and hdot keeps its 1-D sparse imaginary part from 1.15.3."""
    assert tuple(int(part) for part in DECLARED['scipy'].split('.')) >= (1, 15, 3)


@pytest.mark.parametrize(
    ('version_string', 'expected'),
    [('1.13', (1, 13)), ('1.22.3rc1', (1, 22, 3)), ('2.0.dev0', (2, 0, 0))],
)
def test_a_version_string_reads_as_integers(version_string, expected):
    """Leading digits only, and a component with none reads as 0."""
    assert module._version_tuple(version_string) == expected


def test_a_clean_start_prints_the_one_line_the_m_prints(monkeypatch, capsys):
    """existentials.m disps 'Running startup checks...' and then nothing, when nothing is wrong."""
    _run_existentials(monkeypatch)
    assert capsys.readouterr().out == 'Running startup checks...\n'
