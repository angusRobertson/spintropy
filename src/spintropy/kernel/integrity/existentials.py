"""
Kernel integrity control. Checks that the Python interpreter and
the required Python packages are available and have acceptable
versions, and warns when an optional package is missing or old.

Collisions of function names and path problems are the most fre-
quent support topic at the forum.

Translated from existentials.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    david.goodwin@kit.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=existentials.m

"""

from __future__ import annotations

import sys
import importlib


def existentials() -> None:
    """
    Verifies the computational environment is sane by checking
    that all required Python packages are installed and importable,
    and that their versions meet minimum requirements.

    Raises ValueError if any required package is missing or if
    the Python version is too old.
    """

    # Inform the user
    print('Running startup checks...')

    ###########################################
    # NO, IT WILL NOT MAGICALLY START WORKING #
    #     IF YOU COMMENT ANY OF THIS OUT      #
    ###########################################

    # Check Python version (require 3.11 or later)
    if sys.version_info < (3, 11):
        raise ValueError(f'Spintropy requires Python 3.11 or later. Current version: {sys.version}')

    # Required packages and their minimum versions
    required_packages = {
        'numpy': ('2.0.2', 'NumPy'),
        'scipy': ('1.15.3', 'SciPy'),
    }

    # Optional but recommended packages
    optional_packages = {
        'matplotlib': ('3.10.7', 'Matplotlib (for plotting)'),
    }

    # Check required packages
    for package_name, (min_version, display_name) in required_packages.items():
        # Attempt to import the package
        try:
            mod = importlib.import_module(package_name)
        except ImportError:
            raise ValueError(f'Spintropy requires {display_name}. Install it with: pip install {package_name}')

        # Check the version
        pkg_version = getattr(mod, '__version__', None)
        if pkg_version is not None:
            if _version_tuple(pkg_version) < _version_tuple(min_version):
                raise ValueError(
                    f'Spintropy requires {display_name} >= {min_version}. '
                    f'Current version: {pkg_version}. '
                    f'Upgrade with: pip install --upgrade {package_name}'
                )

    # Check optional packages (warn but do not error)
    for package_name, (min_version, display_name) in optional_packages.items():
        # Attempt to import the package
        try:
            mod = importlib.import_module(package_name)

            # Check the version
            pkg_version = getattr(mod, '__version__', None)
            if pkg_version is not None:
                if _version_tuple(pkg_version) < _version_tuple(min_version):
                    print(f'WARNING: {display_name} >= {min_version} is recommended. Current version: {pkg_version}.')
        except ImportError:
            print(f'WARNING: {display_name} is not installed. Some functionality may be unavailable.')


def _version_tuple(version_string: str) -> tuple[int, ...]:
    """
    Converts a version string like '1.22.3' into a tuple of
    integers (1, 22, 3) for reliable comparison.

    Parameters
    ----------
    version_string : str
        A dot-separated version string.

    Returns
    -------
    tuple of int
        Version components as integers.
    """

    # Split on dots and convert to integers
    parts = []
    for part in version_string.split('.'):
        # Extract leading digits only (handles '1.22.3rc1' etc.)
        digits = ''
        for char in part:
            if char.isdigit():
                digits += char
            else:
                break

        # Append the numeric part, defaulting to 0
        if digits:
            parts.append(int(digits))
        else:
            parts.append(0)

    return tuple(parts)
