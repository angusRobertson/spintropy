"""Every upstream caller of `mas_drifts` reaches the kernel function.

Upstream moved `mqmas_drifts.m` out of
`examples/optimal_control/case_studies/Smelko_ChemRxiv_2026/` into
`kernel/optimcon/mas_drifts.m`, and the four examples that build their drift
ensembles with it call the kernel function. Their Python forms import it as
`from spintropy import mas_drifts`.

No other gate sees a caller left on the old deep import: the development
tooling's dangling-import check inspects only `from spintropy import X`, and the
four example test slots are stubs. So the case study is checked two ways:

  1. each caller is imported, and the name it calls must be the kernel function.
     That is safe: each one guards its work behind `if __name__ == '__main__':`,
     so only its imports run. It catches a top-level import of the old module
     path, a resurrected copy of that module, and an alias that keeps the old
     name;
  2. every module of the case study is parsed, and no code in it may name the
     old module or the old function. Importing cannot see an import deferred
     into a function body, which runs only when the example does.

A third test keeps the caller list honest: the modules whose code names
`mas_drifts` must be exactly the four whose `.m` calls it at upstream
`94507779`, or a fifth caller would escape the first check.

They span four example files and one kernel module, so they belong in
`tests/crosscutting/` rather than in `tests/kernel/optimcon/test_mas_drifts.py`,
which holds the unit tests for the function itself.

Coverage: SCOPE31-PARTIAL -- these are call-site invariants, not coverage of the
four examples.
"""

from __future__ import annotations

import ast
import importlib
import pathlib

import pytest

from spintropy.kernel.optimcon import mas_drifts as module

CASE_STUDY = 'spintropy.examples.optimal_control.case_studies.Smelko_ChemRxiv_2026'

# The four examples whose .m calls mas_drifts at upstream 94507779, sorted
CALLERS = ['ct_selective', 'mq_conversion', 'mq_excitation', 'mqmas_efficiency']

OLD_NAME = 'mqmas_drifts'


def _case_study_sources():
    """Every .py of the case study, read from the directory the import system loads it from."""
    package = importlib.import_module(CASE_STUDY)
    return sorted(path for directory in package.__path__ for path in pathlib.Path(directory).glob('*.py'))


def _names_in_code(path):
    """Every name the file's code uses: import paths, imported names, aliases, definitions, identifiers, attributes.

    Docstrings and comments are not code, so a sentence about the old name is
    not a failure. `encoding='utf-8'` is explicit, as in the sibling call-site
    tests: the box locale is not guaranteed.
    """
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module:
                names.update(node.module.split('.'))
            for alias in node.names:
                names.update(alias.name.split('.'))
                if alias.asname:
                    names.add(alias.asname)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    return names


@pytest.mark.parametrize('example', CALLERS)
def test_every_upstream_caller_reaches_the_kernel_function(example):
    """The name each example calls is the kernel function, and no old-name binding survives."""

    caller = importlib.import_module(f'{CASE_STUDY}.{example}')

    assert caller.mas_drifts is module.mas_drifts
    assert not hasattr(caller, OLD_NAME)


@pytest.mark.parametrize('path', _case_study_sources(), ids=lambda path: path.stem)
def test_no_case_study_code_names_the_old_module_or_function(path):
    """Catches what importing cannot: an old-path import deferred into a function body."""

    assert OLD_NAME not in _names_in_code(path)


def test_the_callers_are_exactly_the_four_upstream_ones():
    callers = sorted(path.stem for path in _case_study_sources() if 'mas_drifts' in _names_in_code(path))

    assert callers == CALLERS
