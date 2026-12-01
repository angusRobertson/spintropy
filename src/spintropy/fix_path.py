"""
Spinach setup script. Nobody ever reads the documentation,
so hopefully they would see this function and run it. If
no input arguments are supplied, that means the user did
not even read this header - oy vey, then we assume a PhD
student with a laptop. Otherwise, there are a few specific
config options for different system types. Manages the
Python path for Spintropy and runs startup checks. Syntax:

    fix_path(config_style)

Parameters:

    config_style - 'noob' (default), 'reset', 'add', or 'remove'

        'noob' or 'reset' : clears any previous Spintropy path
            entries and re-adds the package directories

        'add' : keeps the existing path and adds Spintropy
            package directories

        'remove' : removes Spintropy package directories from
            the Python path

Translated from fix_path.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=fix_path.m

"""

from __future__ import annotations

import os
import sys


def fix_path(config_style: str = 'noob') -> None:
    """Sets up the Python path for Spintropy and runs startup checks.

    Parameters
    ----------
    config_style : str
        One of 'noob', 'reset', 'add', or 'remove'.
    """

    # Check consistency
    _grumble(config_style)

    # Locate the Spintropy package root
    package_root = os.path.dirname(os.path.abspath(__file__))

    # Subdirectories to add to the path, the last one added coming first
    subdirs = ['kernel', 'interfaces', 'experiments', 'etc']

    # Class folders, which class dispatch reaches and which stay off the path
    class_folders = os.path.join(package_root, 'kernel', 'overloads')

    # Collect all subdirectory paths (recursively)
    spinach_paths = []
    for subdir in subdirs:
        subdir_path = os.path.join(package_root, subdir)
        if os.path.isdir(subdir_path):
            for dirpath, dirnames, filenames in os.walk(subdir_path):
                # Skip __pycache__ directories and walk in a fixed order
                dirnames[:] = sorted(d for d in dirnames if d != '__pycache__')

                # Stop at the class folders
                if dirpath == class_folders:
                    dirnames[:] = []
                spinach_paths.append(dirpath)

    # Run the configuration
    if config_style in ('noob', 'reset'):
        # Status report
        print('Resetting Python path...')

        # Remove any existing Spintropy entries from path
        sys.path[:] = [p for p in sys.path if not p.startswith(package_root) or p == package_root]

        # Status report
        print('Updating Python path...')

        # Add Spinach directories to path
        sys.path[:] = spinach_paths + [p for p in sys.path if p not in spinach_paths]

        # Run existential checks
        from spintropy import existentials

        existentials()

        # Report to the console
        print('Spinach is ready to run.')

    elif config_style == 'add':
        # Status report
        print('Updating Python path...')

        # Keep previous path, add Spinach, moving what is already there to the top
        sys.path[:] = spinach_paths + [p for p in sys.path if p not in spinach_paths]

        # Run existential checks
        from spintropy import existentials

        existentials()

        # Report to the console
        print('Spinach is ready to run.')

    elif config_style == 'remove':
        # Status report
        print('Updating Python path...')

        # Keep previous path, remove Spinach
        sys.path[:] = [p for p in sys.path if p not in spinach_paths]

        # Report to the console
        print('Spinach folders have been removed from Python path.')

    else:
        # Complain and bomb out
        raise ValueError('unknown configuration style.')


def _grumble(config_style: str) -> None:
    """Input validation for fix_path."""
    if not isinstance(config_style, str):
        raise ValueError('config_style must be a character string.')
