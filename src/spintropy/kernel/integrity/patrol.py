"""
This function runs continuously on one of the servers, and its
purpose is to catch any unintended consequences before they pro-
pagate too far down the development chain. Syntax:

    patrol(test_subject)

Parameters:

    test_subject - a character string; if it occurs anywhere
                   within the example file path, that file is
                   included into the patrol run

Outputs:

    whatever the individual examples return

Translated from patrol.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=patrol.m

"""

from __future__ import annotations

import ast
import os
import random
import importlib
import importlib.util

import matplotlib.pyplot as plt


def patrol(test_subject: str = '') -> None:
    """Runs example files continuously, selecting them at random from
    the examples directory. If test_subject is specified, only files
    whose path or content mentions that string are run. Each run calls
    the function the file is named after, from the file's own folder;
    files whose function needs arguments are helpers and are skipped.

    Parameters
    ----------
    test_subject : str, optional
        A filter string. If a file's path or content contains this
        string, the file is included in the patrol run. Empty string
        (default) means all example files are included.
    """

    # Check consistency
    _grumble(test_subject)

    # List exceptions
    exceptions: list = []

    # Get the directory tree
    own_path = os.path.dirname(os.path.abspath(__file__))
    examples_path = os.path.normpath(os.path.join(own_path, '..', '..', 'examples'))

    # Collect all .py files from the examples directory
    pyfiles = []
    if os.path.isdir(examples_path):
        for dirpath, dirnames, filenames in os.walk(examples_path):
            for fname in filenames:
                if fname.endswith('.py') and fname != '__init__.py':
                    pyfiles.append(
                        {
                            'folder': dirpath,
                            'name': fname,
                        }
                    )

    # Find relevant files
    if test_subject:
        # No file is initially relevant
        relevant_files = []

        # Loop over the file list
        for entry in pyfiles:
            # Get full name
            full_name = os.path.join(entry['folder'], entry['name'])

            # Read the file
            with open(full_name, 'r', encoding='utf-8') as f:
                content = f.readlines()

            # Files that mention the subject are relevant
            if test_subject in full_name:
                relevant_files.append(entry)
                continue
            for line in content:
                if test_subject in line:
                    relevant_files.append(entry)
                    break

        pyfiles = relevant_files

    # Drop the helpers that cannot be called without arguments
    pyfiles = [entry for entry in pyfiles if not _needs_arguments(entry)]

    # Inform the user
    if not pyfiles:
        raise ValueError('the file list is empty.')
    else:
        print(f'Patrol over {len(pyfiles)} files...')

    # Enter the main loop
    while True:
        # Pick a random file
        n = random.randint(0, len(pyfiles) - 1)
        entry = pyfiles[n]
        full_path = os.path.join(entry['folder'], entry['name'])

        # Check that Python's syntax checker is on green
        # DIV: 65f17e0209870c30a87b53
        with open(full_path, 'r', encoding='utf-8') as f:
            source = f.read()
        try:
            compile(source, full_path, 'exec')
        except SyntaxError as syntax_error:
            raise ValueError('the built-in syntax checker has something to say') from syntax_error

        # Run the file
        if entry['name'] not in exceptions:
            print(f'Running {entry["name"]} ...')
            os.chdir(entry['folder'])
            try:
                # Load the module and call the function it is named after
                spec = importlib.util.spec_from_file_location(entry['name'][:-3], full_path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                getattr(module, entry['name'][:-3])()
            except Exception as e:
                print(f'Error in {entry["name"]}: {e}')
                raise

        # Flush the display buffer
        plt.pause(1)


def _needs_arguments(entry: dict) -> bool:
    """Whether the function an example file is named after has required
    parameters, and so cannot be called the way patrol calls it.

    Parameters
    ----------
    entry : dict
        A file list entry with 'folder' and 'name' fields.

    Returns
    -------
    bool
        True if the file defines, at module level, a function named after
        the file whose signature has a parameter without a default.
    """

    # Parse the file without running it
    full_name = os.path.join(entry['folder'], entry['name'])
    with open(full_name, 'r', encoding='utf-8') as f:
        tree = ast.parse(f.read(), filename=full_name)

    # Find the function the file is named after
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry['name'][:-3]:
            # Count the parameters that have no default
            args = node.args
            n_positional = len(args.posonlyargs) + len(args.args) - len(args.defaults)
            n_keyword = sum(default is None for default in args.kw_defaults)
            return (n_positional + n_keyword) > 0

    # No such function, nothing to exclude on
    return False


def _grumble(test_subject: str) -> None:
    """Consistency enforcement for patrol.

    Parameters
    ----------
    test_subject : str
        Must be a character string.
    """
    if not isinstance(test_subject, str):
        raise ValueError('test_subject must be a character string')
