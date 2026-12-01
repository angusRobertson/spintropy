"""Verify the Spintropy distribution family is internally consistent.

Seven questions, none of which any other check in this repo asks:

  1. Is every file under src/spintropy/demodata/ claimed by EXACTLY ONE
     distribution? A file claimed by none silently disappears from every
     wheel; a file claimed by two is installed twice and pip's uninstall
     removes it once.

  2. Does every literal demodata_path(...) call in the tree name a file that
     is actually there? This is what makes moving data between groups a safe
     operation rather than a hopeful one -- the example corpus would
     otherwise be the first thing to notice, hours later.

  3. Does any tracked NON-Python file still spell the pre-rename
     `src/spintropy/demo/` directory (now `demodata/`)? A path in a TSV is
     as load-bearing as one in an import, and a check that reads only
     Python never sees it.

  4. Do the versions agree across the seven pyproject.toml files, including
     the `==` pins in the two metapackages?

  5. Does demodata/__init__.py's _DISTRIBUTIONS table agree with those
     force-include tables? It is what names the distribution to install when
     a data group is missing, so a drifted entry sends the user somewhere
     that does not help.

  6. Is any release placeholder still in what an upload carries? (warning;
     error under --release)

  7. Does every licence file a distribution names lie inside its own
     directory, and is each copy beside a packaging/ pyproject.toml the
     repository's own file of that name, byte for byte? A licence named from
     outside (`../../LICENSE`) is stored in the sdist as
     `<name>-<version>/../../LICENSE`, which uv refuses to unpack, and in the
     wheel as `.dist-info/licenses/../../LICENSE`, which pip and uv install at
     the top of site-packages.

Exit 0 on success, 1 on any failure. Run it before building distributions;
scripts/build_dists.py runs it first and refuses to build if it fails.

    .venv/bin/python scripts/check_packaging.py
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGING = ROOT / 'packaging'
DEMODATA = ROOT / 'src' / 'spintropy' / 'demodata'

# The accessor is code and belongs to the code distribution, not to any data
# group. It is the one thing under demodata/ that no force-include claims.
CODE_OWNED = {'__init__.py'}

# Anything matching these is a build artefact rather than data.
IGNORED_PARTS = {'__pycache__'}

PLACEHOLDERS = ('OWNER-TBD',)

# Composed rather than written out, so that this file does not contain the
# literal it searches for, which a tree-wide rewrite of the old path would
# otherwise rewrite along with the paths it is meant to find
_PRE_RENAME_DIR = 'demo'

# Demo data an example asks for that is deliberately NOT in the tree. Each
# entry needs a reason about size or licensing, never a preference, and each
# names the code-tag that carries the full account.
KNOWN_MISSING = {
    'mat/scope_readout/scope_readout.mat': (
        'GAP: 41bdd490acbfc1a23ba9cf -- 96.5 MB v7.3 HDF5, already gzipped '
        'internally so it does not compress further. Adding it needs a fifth '
        'data distribution at ~92 MiB against a 100 MiB limit, for one example.'
    ),
    'mat/scope_readout/ideal_pulse.mat': (
        'GAP: 41bdd490acbfc1a23ba9cf -- 172 kB, and cheap on its own, but '
        'pulse_heterodyne.py needs both files or neither.'
    ),
}


def distributions() -> dict[str, dict]:
    """Every pyproject.toml in the family, keyed by distribution name."""

    found = {}
    paths = [ROOT / 'pyproject.toml'] + sorted(PACKAGING.glob('*/pyproject.toml'))
    for path in paths:
        with path.open('rb') as handle:
            data = tomllib.load(handle)
        found[data['project']['name']] = {'path': path, 'data': data}
    return found


def claimed_directories(dists: dict[str, dict]) -> dict[str, str]:
    """demodata subdirectory -> the distribution that force-includes it."""

    owners: dict[str, str] = {}
    failures = []
    for name, entry in dists.items():
        table = entry['data'].get('tool', {}).get('hatch', {}).get('build', {})
        force = table.get('targets', {}).get('wheel', {}).get('force-include', {})
        for source in force:
            resolved = (entry['path'].parent / source).resolve()
            try:
                relative = resolved.relative_to(DEMODATA)
            except ValueError:
                continue
            key = str(relative)
            if key in owners:
                failures.append(f'  {key} claimed by BOTH {owners[key]} and {name}')
            owners[key] = name
    for line in failures:
        print(line)
    return owners if not failures else {}


def check_coverage(owners: dict[str, str]) -> list[str]:
    """Every data file lands in exactly one distribution."""

    problems = []
    if not owners:
        return ['no demodata directory is claimed by any distribution']
    for path in sorted(DEMODATA.rglob('*')):
        if path.is_dir() or IGNORED_PARTS.intersection(path.parts):
            continue
        relative = path.relative_to(DEMODATA)
        if str(relative) in CODE_OWNED:
            continue
        if relative.parts[0] not in owners:
            problems.append(f'unclaimed by any distribution: demodata/{relative}')
    return problems


def check_demodata_calls() -> list[str]:
    """Every literal demodata_path('a', 'b') names a file that exists."""

    problems = []
    checked = 0
    waived = 0
    for path in sorted((ROOT / 'src').rglob('*.py')):
        if IGNORED_PARTS.intersection(path.parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
        except SyntaxError as exc:
            problems.append(f'{path.relative_to(ROOT)}: will not parse: {exc}')
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, 'attr', None)
            if name != 'demodata_path':
                continue
            parts = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            # A computed path has nothing static to check
            if len(parts) != len(node.args):
                continue
            checked += 1
            relative = '/'.join(parts)
            if relative in KNOWN_MISSING:
                waived += 1
                continue
            # A directory is a legitimate target: the Karplus fitters are handed
            # demodata_path('gaussian', 'karplus_leu') and glob inside it.
            if not (DEMODATA.joinpath(*parts)).exists():
                problems.append(f'{path.relative_to(ROOT)}:{node.lineno}: missing demodata/{relative}')
    print(f'  demodata_path() literal call sites resolved: {checked - waived}')
    if waived:
        print(f'  waived by KNOWN_MISSING: {waived}')
    return problems


def check_paths_outside_python() -> list[str]:
    """No tracked file spells the pre-rename `spintropy/demo/` path.

    `check_demodata_calls()` reads Python and only Python, and a path spelled
    in a TSV, a shell script or a Markdown table is exactly as load-bearing as
    one spelled in an import.

    Prose that DISCUSSES the rename is not drift, so the development record of
    it is exempt: those directories are history, and history is supposed to
    say what used to be true. The agent skills are not exempt -- a skill is an
    instruction to the next agent.
    """

    stale = f'src/spintropy/{_PRE_RENAME_DIR}/'
    # The agent skills are deliberately NOT exempt: a skill is a live instruction
    # to the next agent, so a dead path there is a defect, not a record.
    exempt = ('Discourse/', 'SCRATCH/', 'attic/')
    problems = []
    listing = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, capture_output=True, text=True, check=True)
    scanned = 0
    for relative in listing.stdout.split('\0'):
        if not relative or relative.startswith(exempt) or relative.endswith('.py'):
            continue
        path = ROOT / relative
        if not path.is_file() or path.stat().st_size > 4_000_000:
            continue
        try:
            text = path.read_text(encoding='utf-8', errors='strict')
        except (UnicodeDecodeError, OSError):
            # A binary file is data, not a file that names one
            continue
        scanned += 1
        if stale in text:
            hits = [n for n, line in enumerate(text.splitlines(), 1) if stale in line]
            shown = ', '.join(str(n) for n in hits[:4])
            problems.append(f'{relative}: names the pre-rename path {stale!r} at line(s) {shown}')
    print(f'  non-Python tracked files scanned for stale demodata paths: {scanned}')
    return problems


def check_versions(dists: dict[str, dict]) -> list[str]:
    """One version across the family, and the metapackage pins agree with it."""

    problems = []
    versions = {name: entry['data']['project']['version'] for name, entry in dists.items()}
    distinct = set(versions.values())
    if len(distinct) != 1:
        for name, version in sorted(versions.items()):
            problems.append(f'version disagreement: {name} == {version}')
        return problems
    version = distinct.pop()
    for name, entry in dists.items():
        project = entry['data']['project']
        requirements = list(project.get('dependencies', []))
        for extra in project.get('optional-dependencies', {}).values():
            requirements.extend(extra)
        for requirement in requirements:
            if not requirement.startswith('spintropy'):
                continue
            if f'=={version}' not in requirement:
                problems.append(f'{name}: pin does not match version {version}: {requirement}')
    print(f'  family version: {version}')
    return problems


def check_license_files(dists: dict[str, dict]) -> list[str]:
    """Each named licence file lies inside its distribution's directory, and each packaging copy is the root's own."""

    problems = []
    checked = 0
    for name, entry in sorted(dists.items()):
        directory = entry['path'].parent.resolve()
        for listed in entry['data']['project'].get('license-files', []):
            checked += 1
            path = (directory / listed).resolve()
            # A path outside the project's directory is archived with a parent-directory component
            if not path.is_relative_to(directory):
                problems.append(f'{name}: license file {listed!r} lies outside {directory.relative_to(ROOT)}/')
                continue
            if not path.is_file():
                problems.append(f'{name}: license file {listed!r} is missing')
                continue
            # A copy beside a packaging pyproject.toml must not drift from the repository's own file
            original = ROOT / path.name
            if directory != ROOT and (not original.is_file() or path.read_bytes() != original.read_bytes()):
                problems.append(f"{name}: {path.relative_to(ROOT)} is not the repository root's {path.name}")
    print(f'  licence files named: {checked}')
    return problems


def check_code_wheel_excludes(dists: dict[str, dict], owners: dict[str, str]) -> list[str]:
    """The code distribution excludes every group a data distribution ships.

    Adding a group to a data distribution is only half the job: if the code
    distribution's `exclude` list is not extended to match, BOTH wheels carry
    those files and pip installs them twice, silently, while the ownership
    table still names one owner.
    """

    problems = []
    for target in ('wheel', 'sdist'):
        table = dists['spintropy-lite']['data']['tool']['hatch']['build']['targets']
        excluded = set(table.get(target, {}).get('exclude', []))
        for group in sorted(owners):
            wanted = f'src/spintropy/demodata/{group}'
            if wanted not in excluded:
                problems.append(
                    f'spintropy-lite {target}: {wanted} is shipped by {owners[group]} but not excluded here'
                )
    print(f'  code-distribution excludes cover all {len(owners)} data groups: {not problems}')
    return problems


def check_runtime_table(owners: dict[str, str]) -> list[str]:
    """demodata/__init__.py's _DISTRIBUTIONS agrees with the force-include tables.

    That table is what turns a missing data group into a sentence telling the
    user which distribution to install. It is a second copy of the ownership
    map, so it needs a check or it will drift the first time a group moves.
    """

    problems = []
    source = (DEMODATA / '__init__.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    table = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == '_DISTRIBUTIONS' for t in node.targets
        ):
            table = ast.literal_eval(node.value)
    if table is None:
        return ['demodata/__init__.py: _DISTRIBUTIONS not found']

    for group, distribution in sorted(table.items()):
        if group not in owners:
            problems.append(f'_DISTRIBUTIONS names {group!r}, which no distribution force-includes')
        elif owners[group] != distribution:
            problems.append(f'_DISTRIBUTIONS[{group!r}] == {distribution!r}, but {owners[group]!r} ships it')
    for group in sorted(owners):
        if group not in table:
            problems.append(f'{group!r} is shipped by {owners[group]} but missing from _DISTRIBUTIONS')
    print(f'  _DISTRIBUTIONS entries agreeing with packaging: {len(table) - len(problems)}/{len(table)}')
    return problems


def _strings(node: object, where: str = '') -> list[tuple[str, str]]:
    """Every key and string value in a parsed TOML document, with its dotted path."""

    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            path = f'{where}.{key}' if where else str(key)
            found.append((path, str(key)))
            found += _strings(value, path)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found += _strings(value, f'{where}[{index}]')
    elif isinstance(node, str):
        found.append((where, node))
    return found


def check_placeholders(dists: dict[str, dict], release: bool) -> list[str]:
    """Nothing marked TBD reaches an upload.

    It reads what an upload carries: every key and string value of the parsed
    pyproject.toml, and the README that the file names as the long
    description. It never reads the raw TOML text: a comment that mentions a
    placeholder is not one.

    A WARNING by default and an ERROR under --release. An unresolved
    placeholder is not a defect in the tree -- it is a decision nobody has
    taken yet -- so failing every routine run on it would train the reader to
    ignore this check, which is the one thing it cannot afford.
    """

    found = []
    for name, entry in dists.items():
        where = entry['path'].relative_to(ROOT)
        for path, value in _strings(entry['data']):
            for marker in PLACEHOLDERS:
                if marker in value:
                    found.append(f'{name}: unresolved release placeholder {marker!r} at {path} in {where}')
        readme = entry['data'].get('project', {}).get('readme')
        if isinstance(readme, dict):
            readme = readme.get('file')
        if isinstance(readme, str):
            readme_path = entry['path'].parent / readme
            text = readme_path.read_text(encoding='utf-8')
            for marker in PLACEHOLDERS:
                if marker in text:
                    found.append(
                        f'{name}: unresolved release placeholder {marker!r} in {readme_path.relative_to(ROOT)}'
                    )
    if not release:
        for line in found:
            print(f'  WARNING (fails under --release): {line}')
        return []
    return found


def main() -> int:
    """Run every check and print what each found; exit 1 on any failure."""
    release = '--release' in sys.argv[1:]
    dists = distributions()
    print(f'distributions found: {len(dists)}')
    for name in sorted(dists):
        print(f'  {name}')

    owners = claimed_directories(dists)
    print('\ndemodata directory ownership:')
    for directory, owner in sorted(owners.items()):
        print(f'  {directory:<12s} -> {owner}')

    problems = []
    print('\nchecks:')
    problems += check_coverage(owners)
    problems += check_demodata_calls()
    problems += check_paths_outside_python()
    problems += check_code_wheel_excludes(dists, owners)
    problems += check_runtime_table(owners)
    problems += check_versions(dists)
    problems += check_license_files(dists)
    problems += check_placeholders(dists, release)

    if problems:
        print(f'\nFAIL ({len(problems)}):')
        for problem in problems:
            print(f'  {problem}')
        return 1
    print('\nOK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
