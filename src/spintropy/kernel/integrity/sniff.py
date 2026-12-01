"""
Kernel integrity control. Checks Spintropy distribution .py files
for any modifications that the user did since downloading Spintropy.
The function prints the list of files that have changed in any way
since the internal database has been rearmed.

The purpose is to catch local modifications that the user may have
made and forgotten about, that are causing some unintended conse-
quences elsewhere in Spintropy. Syntax:

    sniff(action)

Parameters:

    action - 'none' prints the names of fishy files to
              the console, 'open' opens them

Translated from sniff.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sniff.m

"""

from __future__ import annotations

import hashlib
import os
import pickle
import subprocess
import sys


def sniff(action: str = 'none') -> None:
    """Checks the distribution files against the sniffer database
    and reports any files that have been modified since the last
    rearm.

    Parameters
    ----------
    action : str, optional
        'none' (default) prints the names of modified files to
        the console. 'open' opens them in the default editor.
    """

    # Check consistency
    _grumble(action)

    # List top level directories
    top_level = ['kernel', 'interfaces', 'experiments', 'etc']

    # List exceptions
    exceptions: list = []

    # Get the directory trees
    own_path = os.path.dirname(os.path.abspath(__file__))
    root_path = os.path.normpath(os.path.join(own_path, '..', '..'))

    # Collect files by directory
    mfiles: dict = {}
    for top_dir in top_level:
        dir_path = os.path.join(root_path, top_dir)
        mfiles[top_dir] = []
        if not os.path.isdir(dir_path):
            continue
        for dirpath, dirnames, filenames in os.walk(dir_path):
            for fname in filenames:
                if fname.endswith('.py'):
                    mfiles[top_dir].append(
                        {
                            'folder': dirpath,
                            'name': fname,
                        }
                    )

    # Read the smells table
    smells_file = os.path.join(own_path, 'smells.pkl')
    if not os.path.exists(smells_file):
        raise ValueError('smells.pkl not found - run rearm() first.')
    with open(smells_file, 'rb') as f:
        smells = pickle.load(f)

    all_good = True

    # Start line counters
    code_line_count = 0
    comm_line_count = 0

    # Process the files
    for top_dir in top_level:
        for entry in mfiles[top_dir]:
            if entry['name'] not in exceptions:
                # Read the file
                file_name = os.path.join(entry['folder'], entry['name'])
                with open(file_name, 'r', encoding='utf-8') as f:
                    content = f.readlines()

                # Get the smell
                # DIV: 5a444b1b11e29b247b7108
                content_hash = hashlib.md5(''.join(content).encode('utf-8')).hexdigest()
                smell = hashlib.md5((entry['name'] + content_hash).encode('utf-8')).hexdigest()

                # Drop blank lines for line counting
                non_blank = [line for line in content if line.strip()]

                # Count comment lines
                comment_count = sum(1 for line in non_blank if line.strip().startswith('#'))
                comm_line_count += comment_count

                # Count code lines (non-blank, non-comment)
                code_line_count += len(non_blank) - comment_count

                # Check for a match
                if smell not in smells:
                    # Previously unseen file
                    print(f'smells fishy: {file_name}')
                    all_good = False

                    # Open the file
                    if action == 'open':
                        if sys.platform == 'darwin':
                            subprocess.Popen(['open', file_name])
                        elif sys.platform == 'linux':
                            subprocess.Popen(['xdg-open', file_name])
                        else:
                            subprocess.Popen(['notepad', file_name])

    # Give an all-clear if appropriate
    if all_good:
        print(f'sniff: {comm_line_count} lines of comments,')
        print(f'sniff: {code_line_count} lines of code,')
        print('sniff: everything smells fine.')


def _grumble(action: str) -> None:
    """Consistency enforcement for sniff.

    Parameters
    ----------
    action : str
        Must be 'none' or 'open'.
    """
    if not isinstance(action, str) or action not in ('none', 'open'):
        raise ValueError("action must be 'none' or 'open'.")
