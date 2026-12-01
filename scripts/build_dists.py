"""Build every distribution in the Spintropy family and report what came out.

    .venv/bin/python scripts/build_dists.py             # build all seven
    .venv/bin/python scripts/build_dists.py --wheel-only
    .venv/bin/python scripts/build_dists.py spintropy-lite

Runs scripts/check_packaging.py first and refuses to build if it fails, because
every failure that check reports is one that produces a wheel which LOOKS fine:
a data file claimed by nobody just is not in the archive.

Artefacts land in `dist/`, which is .gitignore'd. Nothing here uploads
anything -- see packaging/README.md for the release path.

Each wheel is checked against PyPI's default **100 MiB per-file limit**. That
limit is the reason the demonstration data is split four ways at all, so a
build that silently produced a 120 MiB wheel would have defeated the design
without saying so.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGING = ROOT / 'packaging'
DIST = ROOT / 'dist'
TMP = ROOT / 'tmp'

# PyPI's default, confirmed against pypi.org/help. Individual projects can be
# granted more, and this project has not asked.
PYPI_FILE_LIMIT = 100 * 1024 * 1024

# UV overrides; otherwise `uv` on PATH, which is how the release workflow's
# runner provides it; otherwise ~/.local/bin, where uv's installer puts it and
# where a non-login shell may not look.
UV = os.environ.get('UV') or shutil.which('uv') or str(Path.home() / '.local' / 'bin' / 'uv')


def projects() -> list[tuple[str, Path]]:
    """(distribution name, directory holding its pyproject.toml)."""

    found = [('spintropy-lite', ROOT)]
    for path in sorted(PACKAGING.glob('*/pyproject.toml')):
        found.append((path.parent.name, path.parent))
    return found


def reaches_outside(directory: Path) -> bool:
    """Does this project force-include a path outside its own root?

    If it does, it can only be built as a wheel: `uv build` otherwise makes an
    sdist first and builds the wheel from the UNPACKED sdist, where `../../src`
    does not exist. The data distributions are all of this kind.
    """

    with (directory / 'pyproject.toml').open('rb') as handle:
        data = tomllib.load(handle)
    targets = data.get('tool', {}).get('hatch', {}).get('build', {}).get('targets', {})
    force = targets.get('wheel', {}).get('force-include', {})
    return any(source.startswith('..') for source in force)


def build(name: str, directory: Path, wheel_only: bool) -> list[Path]:
    """Build one distribution, returning the artefacts it produced."""

    before = set(DIST.glob('*')) if DIST.is_dir() else set()
    command = [UV, 'build', '--out-dir', str(DIST)]
    if wheel_only or reaches_outside(directory):
        command.append('--wheel')
    command.append(str(directory))

    environment = dict(os.environ)
    # TMPDIR: the system disk carrying /tmp can be small and near-full, and a
    # build of the trajectories group unpacks ~75 MB.
    environment['TMPDIR'] = str(TMP)
    environment.setdefault('UV_CACHE_DIR', str(TMP / 'uvcache'))

    result = subprocess.run(command, capture_output=True, text=True, env=environment)
    if result.returncode != 0:
        print(f'  FAILED: {name}')
        for line in (result.stdout + result.stderr).splitlines()[-12:]:
            print(f'    {line}')
        return []
    return sorted(set(DIST.glob('*')) - before)


def describe(path: Path) -> tuple[int, str]:
    """Size in bytes and a one-line summary of what is inside."""

    size = path.stat().st_size
    if path.suffix != '.whl':
        return size, ''
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if not n.endswith('/')]
    payload = [n for n in names if '.dist-info/' not in n]
    return size, f'{len(payload)} payload files'


def main() -> int:
    """Run the packaging check, build the selected distributions, and report their sizes; exit 1 on any failure."""
    arguments = [a for a in sys.argv[1:] if not a.startswith('--')]
    wheel_only = '--wheel-only' in sys.argv[1:]

    print('=== check_packaging ===')
    check = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'check_packaging.py')],
        capture_output=True,
        text=True,
    )
    print(check.stdout.rstrip())
    if check.returncode != 0:
        print(check.stderr.rstrip())
        print('\nrefusing to build: the packaging check failed')
        return 1

    # Start from an empty dist/
    TMP.mkdir(exist_ok=True)
    if DIST.is_dir():
        shutil.rmtree(DIST)
    DIST.mkdir()

    # The distributions named on the command line, or every one
    targets = [(n, d) for n, d in projects() if not arguments or n in arguments]
    if not targets:
        print(f'no distribution matches {arguments}')
        return 1

    print(f'\n=== building {len(targets)} distribution(s) into {DIST.relative_to(ROOT)}/ ===')
    artefacts: list[Path] = []
    failed = []
    for name, directory in targets:
        print(f'  {name} ...', flush=True)
        produced = build(name, directory, wheel_only)
        if not produced:
            failed.append(name)
        artefacts.extend(produced)

    print('\n=== artefacts ===')
    oversize = []
    total = 0
    for path in sorted(artefacts):
        size, note = describe(path)
        total += size
        flag = ''
        if path.suffix == '.whl' and size > PYPI_FILE_LIMIT:
            flag = '  <-- OVER PyPI 100 MiB LIMIT'
            oversize.append(path.name)
        print(f'  {size / 1048576:8.1f} MiB  {path.name:<58s} {note}{flag}')
    print(f'  {total / 1048576:8.1f} MiB  TOTAL')

    if failed:
        print(f'\nFAIL: {len(failed)} distribution(s) did not build: {", ".join(failed)}')
        return 1
    if oversize:
        print(f'\nFAIL: {len(oversize)} wheel(s) exceed the PyPI per-file limit: {", ".join(oversize)}')
        return 1
    print('\nOK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
