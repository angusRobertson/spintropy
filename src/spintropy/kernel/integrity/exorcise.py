"""
Searches Spintropy distribution folders for any functions that
do not conform to the house style. Opens the first one and
complains to the console. Syntax:

    exorcise(mode)

Parameters:

    mode   - 'online' checks the documentation
             Wiki for the corresponding page; 'offline'
             skips the Wiki check

Any user contribution that this function has something to
say about will either be brought under the house style, or
rejected back to the user, depending on the amount of work
involved. Always run this function before a commit if you
have write access to the Spintropy repository.

Translated from exorcise.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=exorcise.m

"""

from __future__ import annotations

import ast
import os
import re
import random
import urllib.request
import urllib.error
import time
import warnings


def exorcise(mode: str) -> None:
    """Searches the Spintropy distribution for Python files that do not
    conform to the house style. Reports the first offending file found
    to the console.

    Parameters
    ----------
    mode : str
        'online' checks the documentation Wiki for the corresponding
        page. 'offline' skips the Wiki check.
    """

    # Check consistency
    _grumble(mode)

    # List top level directories
    top_level = ['kernel', 'interfaces', 'experiments', 'etc']

    # External package directories to exclude
    foreign_dirs = ['jsonlab-1.5']

    # Get the path to the distribution root
    own_path = os.path.dirname(os.path.abspath(__file__))
    root_path = os.path.normpath(os.path.join(own_path, '..', '..'))

    # Collect all .py files from the top level directories
    pyfiles = []
    for top_dir in top_level:
        dir_path = os.path.join(root_path, top_dir)
        if not os.path.isdir(dir_path):
            continue
        for dirpath, dirnames, filenames in os.walk(dir_path):
            for fname in filenames:
                if fname.endswith('.py'):
                    pyfiles.append(os.path.join(dirpath, fname))

    # Shuffle the file list
    random.shuffle(pyfiles)

    # Process the files
    for k, file_name in enumerate(pyfiles):
        # Update the user
        print(f'inspecting file {k + 1} out of {len(pyfiles)}...')

        # Exclude foreign package directories
        if any(foreign in file_name for foreign in foreign_dirs):
            continue

        # Read the file
        with open(file_name, 'r', encoding='utf-8') as f:
            content = [line.rstrip() for line in f.readlines()]

        # Apply exceptions
        grumbler_ex = False
        header_ex = False
        wiki_ex = False
        norm_ex = False
        for line in content:
            if '#NGRUM' in line:
                grumbler_ex = True
            if '#NHEAD' in line:
                header_ex = True
            if '#NWIKI' in line:
                wiki_ex = True
            if '#NORMOK' in line:
                norm_ex = True

        # Check for excessive white space
        # DIV: 73be81498677984f954467
        blank_lines = [line == '' for line in content]
        for m in range(2, len(blank_lines)):
            if blank_lines[m - 2] and blank_lines[m - 1] and blank_lines[m]:
                raise ValueError(f'{file_name}: three sequential blank lines at line {m + 1}')

        # Check that the grumbler is present
        if not grumbler_ex:
            grumbler_found = False
            for line in content:
                if (
                    'def _grumble(' in line
                    or 'def grumble(' in line
                    or 'class ' in line
                    or '# Catch incorrect calls' in line
                    or ('def ' in line and '()' in line)
                ):
                    grumbler_found = True
                    break
                if any(d in file_name for d in ['legacy', 'includes', 'overloads']):
                    grumbler_found = True
                    break
            if not grumbler_found:
                raise ValueError(f'{file_name}: grumbler function missing')

        # Enforce the minimum doc header size (module docstring)
        if not header_ex:
            # Count the lines in the module docstring
            doc_header_lines = 0
            in_docstring = False
            for line in content:
                stripped = line.strip()
                if stripped.startswith('"""') and not in_docstring:
                    in_docstring = True
                    doc_header_lines += 1
                    # Check if single-line docstring
                    if stripped.endswith('"""') and len(stripped) > 3:
                        break
                    continue
                if in_docstring:
                    doc_header_lines += 1
                    if '"""' in stripped:
                        break
                elif stripped and not in_docstring:
                    break
            if doc_header_lines < 9:
                raise ValueError(f'{file_name}: documentation header too short')

        # Check that function header has a Wiki link
        wiki_address = None
        if not wiki_ex:
            # Look for a URL in the module docstring
            in_docstring = False
            for line in content:
                stripped = line.strip()
                if stripped.startswith('"""') and not in_docstring:
                    in_docstring = True
                    continue
                if in_docstring:
                    if '"""' in stripped:
                        break
                    if stripped.startswith('http://') or stripped.startswith('https://'):
                        wiki_address = stripped
            if wiki_address is None and not wiki_ex:
                raise ValueError(f'{file_name}: wiki link missing from the header')

        # Check that Python's syntax checker is on green
        # DIV: 59aa0a7a9f98ae44c3ff1b
        with open(file_name, 'r', encoding='utf-8') as f:
            file_text = f.read()
        with warnings.catch_warnings():
            warnings.simplefilter('error', SyntaxWarning)
            warnings.simplefilter('error', DeprecationWarning)
            try:
                compile(file_text, file_name, 'exec', dont_inherit=True)
            except SyntaxError as err:
                raise ValueError(f'{file_name}: the built-in syntax checker has something to say') from err

        # Check that the documentation page exists on the Wiki
        if mode == 'online' and (not wiki_ex) and wiki_address is not None:
            try:
                req = urllib.request.Request(wiki_address, headers={'User-Agent': 'spinach_exorcism_module'})
                with urllib.request.urlopen(req, timeout=10) as response:
                    response.read()
            except (urllib.error.URLError, urllib.error.HTTPError):
                raise ValueError(f'{file_name}: documentation page missing from the wiki')

            # Do not make too many requests all at once
            time.sleep(0.25)

        # Check that norms specify type explicitly
        for m, line in enumerate(content):
            if (
                line
                and 'norm(' in line
                and not re.search(r'norm\([^,]+,\s*\d\)', line)
                and 'fro' not in line
                and 'inf' not in line
                and 'cheap' not in line
                and not norm_ex
            ):
                raise ValueError(f'{file_name}: unspecified norm type in line {m + 1}')

        # Identify the top-level construct
        # DIV: 1f96d66fddb613d756b7f8
        tree = ast.parse(file_text)
        main_function, is_classdef = _main_construct(tree)
        has_input_args = main_function is not None and _has_input_args(main_function)

        # Check that the grumbler call is in the main body and the grumbler is the last function
        if (
            (not grumbler_ex)
            and main_function is not None
            and (not is_classdef)
            and has_input_args
            and not any(d in file_name for d in ['legacy', 'includes', 'overloads'])
        ):
            if not _calls_grumble(main_function):
                raise ValueError(f'{file_name}: grumbler call missing from main function body')
            function_names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
            if _grumble_name(function_names) and function_names[-1] != _grumble_name(function_names):
                raise ValueError(f'{file_name}: grumbler function must be last in file')

        # Check keywords in the documentation header
        if not header_ex:
            doc_header = ast.get_docstring(tree) or ''
            if 'Syntax' not in doc_header:
                raise ValueError(f'{file_name}: documentation header must contain Syntax section')
            if main_function is not None and has_input_args:
                if 'Parameters:' not in doc_header and 'Arguments:' not in doc_header:
                    raise ValueError(f'{file_name}: documentation header must contain Parameters or Arguments section')
            if main_function is not None and _has_output_args(main_function):
                if 'Output:' not in doc_header and 'Outputs:' not in doc_header:
                    raise ValueError(f'{file_name}: documentation header must contain Output or Outputs section')

        # print() instead of report() when spin_system is available
        if main_function is not None and _takes_spin_system(main_function):
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'print':
                    raise ValueError(f'{file_name}: print() used when spin_system is available, line {node.lineno}')

    # Report success
    print('Now ye are clean through the word which I have spoken unto you. - John 15:3')


def _main_construct(tree: ast.Module) -> tuple[ast.FunctionDef | None, bool]:
    """The file's main function, the first public one at the top level, and whether a class comes first."""

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith('_'):
            return None, True
        if isinstance(node, ast.FunctionDef) and not node.name.startswith('_'):
            return node, False
    return None, False


def _has_input_args(function: ast.FunctionDef) -> bool:
    """Whether the signature names any argument."""

    arguments = function.args
    return bool(arguments.posonlyargs or arguments.args or arguments.kwonlyargs or arguments.vararg or arguments.kwarg)


def _has_output_args(function: ast.FunctionDef) -> bool:
    """Whether the function hands back a value, by its annotation or by a return statement."""

    annotation = function.returns
    if annotation is not None:
        return not (isinstance(annotation, ast.Constant) and annotation.value is None)
    return any(isinstance(node, ast.Return) and node.value is not None for node in ast.walk(function))


def _takes_spin_system(function: ast.FunctionDef) -> bool:
    """Whether spin_system is among the names in the signature."""

    arguments = function.args
    return any(arg.arg == 'spin_system' for arg in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs])


def _calls_grumble(function: ast.FunctionDef) -> bool:
    """Whether a statement of the function's body is a call to the grumbler."""

    for node in ast.walk(function):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            if node.value.func.id in ('_grumble', 'grumble'):
                return True
    return False


def _grumble_name(function_names: list[str]) -> str | None:
    """The name the file's grumbler goes by, if it has one at the top level."""

    for name in ('_grumble', 'grumble'):
        if name in function_names:
            return name
    return None


def _grumble(mode: str) -> None:
    """Consistency enforcement for exorcise.

    Parameters
    ----------
    mode : str
        Must be 'online' or 'offline'.
    """
    if not isinstance(mode, str):
        raise ValueError('mode must be a character string.')
    if mode not in ('online', 'offline'):
        raise ValueError("mode can be either 'online' or 'offline'.")
