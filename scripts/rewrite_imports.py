"""Normalise Spintropy imports to the flat top-level form.

Two passes, both idempotent, so the script can be re-run at any time.

PASS 1 -- rewrite deep imports to the flat form:

    from spintropy.kernel.assume import assume          ->  from spintropy import assume
    from spintropy.kernel.utilities.gripe_checks \\
        import check_type, check_sparse                 ->  from spintropy import check_type, check_sparse

A statement is rewritten only when EVERY name it imports is in the generated
export table AND the table agrees that this module is where the name comes
from. Anything else -- package-level names, the @class overload methods, an
alias whose target is not exported -- is left exactly as it was and counted,
so nothing is converted on a guess.

PASS 2 -- coalesce the one-name-per-line noise pass 1 leaves behind:

    from spintropy import report                        ->  from spintropy import report, clean_up, propagator
    from spintropy import clean_up
    from spintropy import propagator

Only ADJACENT statements at IDENTICAL indentation are merged. That is the
conservative rule and it is deliberate: a blank line, a comment or any
intervening code ends a run, and imports in different scopes are never
combined. Merging across scopes would be an outright bug -- many modules use
a function-level import to dodge a real import cycle, so lifting one to
module scope would resurrect the cycle it was written to avoid.

Order of first appearance is preserved rather than sorted, to keep the diff
readable and reviewable. Merged lines longer than 120 columns are wrapped one
name per line with a trailing comma -- black's shape, and therefore the one
`ruff format` will leave alone. Run this script BEFORE `ruff format`; the two
agree, and each is idempotent after the other.

Function-level imports are rewritten and merged in place, never hoisted.

    .venv/bin/python scripts/rewrite_imports.py --dry-run   # report only
    .venv/bin/python scripts/rewrite_imports.py             # apply
"""

from __future__ import annotations

import ast
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = (ROOT / 'src' / 'spintropy', ROOT / 'tests', ROOT / 'scripts')


def export_table() -> dict[str, str]:
    """Read _EXPORTS out of the generated __init__ without importing it."""
    init = (ROOT / 'src' / 'spintropy' / '__init__.py').read_text()
    tree = ast.parse(init)
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets and getattr(node.targets[0], 'id', None) == '_EXPORTS':
            return ast.literal_eval(node.value)
    raise SystemExit('could not find _EXPORTS in src/spintropy/__init__.py; run scripts/gen_exports.py build first.')


def rewrite_file(path: Path, table: dict[str, str], skipped: collections.Counter) -> tuple[str | None, int]:
    """Return (new_source, n_rewritten); new_source is None if unchanged."""
    source = path.read_text()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        skipped['unparseable'] += 1
        return None, 0

    lines = source.splitlines(keepends=True)
    edits = []

    # Rewrite each deep import whose every name the table places in that module, and count the rest
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level or not node.module or not node.module.startswith('spintropy.'):
            continue

        relative = node.module[len('spintropy.') :]
        if any(a.name == '*' for a in node.names):
            skipped['star import'] += 1
            continue
        if not all(table.get(a.name) == relative for a in node.names):
            skipped[relative.split('.')[0] if 'overloads' not in relative else 'kernel.overloads'] += 1
            continue

        names = ', '.join(a.name + (f' as {a.asname}' if a.asname else '') for a in node.names)
        indent = lines[node.lineno - 1][: len(lines[node.lineno - 1]) - len(lines[node.lineno - 1].lstrip())]
        edits.append((node.lineno - 1, node.end_lineno, f'{indent}from spintropy import {names}\n'))

    if not edits:
        return None, 0

    for start, end, text in sorted(edits, reverse=True):
        lines[start:end] = [text]
    return ''.join(lines), len(edits)


# The repo-wide wrap column, also set in .editorconfig and [tool.ruff].
# Keep the three in step.
WIDTH = 120


def render_import(indent: str, names: list[str]) -> list[str]:
    """One `from spintropy import ...` statement, wrapped if it must be.

    The wrapped form is black's, one name per line with a trailing comma,
    because `ruff format` rewrites it to that shape regardless, and any other
    shape would have the two tools undo each other's work.
    """
    single = f'{indent}from spintropy import {", ".join(names)}\n'
    if len(single.rstrip('\n')) <= WIDTH:
        return [single]

    lines = [f'{indent}from spintropy import (\n']
    lines += [f'{indent}    {name},\n' for name in names]
    lines.append(f'{indent})\n')
    return lines


def merge_file(path: Path) -> tuple[str | None, int]:
    """Coalesce adjacent same-indent `from spintropy import` statements."""
    source = path.read_text()
    if 'from spintropy import' not in source:
        return None, 0
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None, 0

    nodes = sorted(
        (n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == 'spintropy' and not n.level),
        key=lambda n: n.lineno,
    )
    if len(nodes) < 2:
        return None, 0

    # A run is broken by anything at all between two statements -- a blank
    # line, a comment, code -- or by a change of indentation.
    runs, current = [], [nodes[0]]
    for node in nodes[1:]:
        previous = current[-1]
        if node.lineno == previous.end_lineno + 1 and node.col_offset == previous.col_offset:
            current.append(node)
        else:
            runs.append(current)
            current = [node]
    runs.append(current)

    lines = source.splitlines(keepends=True)
    before = len(lines)
    # Every run is re-rendered, not just the ones with something to merge, so
    # that a change of WIDTH re-flows statements already wrapped at the old
    # column. Re-rendering a run that is already correct is a no-op.
    for run in sorted(runs, key=lambda r: r[0].lineno, reverse=True):
        names: list[str] = []
        for node in run:
            for alias in node.names:
                spelled = alias.name + (f' as {alias.asname}' if alias.asname else '')
                if spelled not in names:
                    names.append(spelled)
        raw = lines[run[0].lineno - 1]
        indent = raw[: len(raw) - len(raw.lstrip())]
        lines[run[0].lineno - 1 : run[-1].end_lineno] = render_import(indent, names)

    new = ''.join(lines)
    if new == source:
        return None, 0
    return new, before - len(lines)


def main(argv: list[str]) -> int:
    """Run both passes over every target, or with --dry-run only report what they would change."""
    dry = '--dry-run' in argv
    table = export_table()
    skipped: collections.Counter = collections.Counter()
    total_files = total_stmts = 0

    # Pass 1: rewrite deep imports, skipping the generated export table itself and the lazy loader
    for target in TARGETS:
        for path in sorted(target.rglob('*.py')):
            if path.name == '__init__.py' and path.parent.name == 'spintropy':
                continue
            if path.name == '_lazy.py':
                continue
            new, n = rewrite_file(path, table, skipped)
            if new is None:
                continue
            total_files += 1
            total_stmts += n
            if not dry:
                path.write_text(new)

    verb = 'would rewrite' if dry else 'rewrote'
    print(f'{verb} {total_stmts} import statements across {total_files} files')
    if skipped:
        print('\nleft alone (not in the flat export table):')
        for reason, n in skipped.most_common():
            print(f'  {n:5d}  {reason}')

    # Pass 2: merge adjacent flat imports, past the export table and the lazy loader again
    merge_files = merge_lines = 0
    for target in TARGETS:
        for path in sorted(target.rglob('*.py')):
            if path.name == '__init__.py' and path.parent.name == 'spintropy':
                continue
            if path.name == '_lazy.py':
                continue
            new, n = merge_file(path)
            if new is None:
                continue
            merge_files += 1
            merge_lines += n
            if not dry:
                path.write_text(new)

    verb = 'would merge' if dry else 'merged'
    print(f'\n{verb} adjacent imports: -{merge_lines} lines across {merge_files} files')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
