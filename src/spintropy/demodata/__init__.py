"""Centralized demonstration data for Spintropy example scripts.

All auxiliary data files (PDB, BMRB, MAT, Gaussian output, etc.) used by
example scripts are stored in subdirectories organized by file type.

Nothing here is integral to the library. If a file lives under this package
it is read by an example, by a test, or by one of the spintropy.etc helpers
that build ready-made molecules and phantoms, and never by the kernel, the
experiments or the interfaces, which is what lets the data ship as its own
distributions -- see packaging/README.md.

Usage
-----
    from spintropy.demodata import demodata_path

    data = scipy.io.loadmat(demodata_path('mat', 'menthol.mat'))
    sys_info = gparse(demodata_path('gaussian', 'standard_systems', 'sucrose.log'))
    pdb_aa, _, pdb_id, coords, _ = read_pdb_pro(demodata_path('pdb', '2N9K.pdb'), 1)
"""

import os

_DEMODATA_DIR = os.path.dirname(os.path.abspath(__file__))

# Which distribution ships each group. No PyPI file may exceed 100 MiB, so the
# data ships in four parts and a missing group is routine; scripts/check_packaging.py
# verifies this table against the packaging's force-include tables, so the two cannot drift
_DISTRIBUTIONS = {
    'bmrb': 'spintropy-demodata-systems',
    'csa': 'spintropy-demodata-systems',
    'expt': 'spintropy-demodata-spectra',
    'gaussian': 'spintropy-demodata-gaussian',
    'magres': 'spintropy-demodata-systems',
    'mat': 'spintropy-demodata-systems',
    'pdb': 'spintropy-demodata-systems',
    'phantoms': 'spintropy-demodata-systems',
    'spc': 'spintropy-demodata-spectra',
    'spindens': 'spintropy-demodata-trajectories',
    'traj': 'spintropy-demodata-trajectories',
    'txt': 'spintropy-demodata-systems',
    'xml': 'spintropy-demodata-systems',
}


def demodata_path(*parts):
    """Return absolute path to a demonstration data file.

    Parameters
    ----------
    *parts : str
        Path components relative to the demodata directory.
        First component is typically the file-type subdirectory.

    Returns
    -------
    str
        Absolute path to the requested data file.

    Raises
    ------
    FileNotFoundError
        If the file is not present, naming the distribution that ships it.

    Examples
    --------
    >>> demodata_path('pdb', '2N9K.pdb')
    '/path/to/spintropy/demodata/pdb/2N9K.pdb'

    >>> demodata_path('mat', 'fluoroalkanes', 'anti_dfb_proton.mat')
    '/path/to/spintropy/demodata/mat/fluoroalkanes/anti_dfb_proton.mat'

    >>> demodata_path('gaussian', 'standard_systems', 'sucrose.log')
    '/path/to/spintropy/demodata/gaussian/standard_systems/sucrose.log'
    """

    path = os.path.join(_DEMODATA_DIR, *parts)

    # A directory is a legitimate answer: the Karplus fitters are handed
    # demodata_path('gaussian', 'karplus_leu') and glob inside it.
    if os.path.exists(path):
        return path

    wanted = os.path.join(*parts) if parts else ''
    group = parts[0] if parts else ''
    distribution = _DISTRIBUTIONS.get(group)

    if distribution is None:
        raise FileNotFoundError(
            f'demonstration data not found: {wanted}\n'
            f'There is no demonstration data group named {group!r}. The groups are:\n'
            f'    {", ".join(sorted(_DISTRIBUTIONS))}'
        )

    # The group is real, so either its distribution is not installed (the ordinary
    # case: spintropy-lite carries none of this) or the file name is wrong; say which
    installed = os.path.isdir(os.path.join(_DEMODATA_DIR, group))
    if installed:
        raise FileNotFoundError(
            f'demonstration data not found: {wanted}\n'
            f'{distribution} IS installed and the {group!r} directory is present, '
            f'so this is a wrong file name rather than a missing package.'
        )

    # Name the three installs that would supply the group
    commands = [
        (f'pip install {distribution}', 'this group only'),
        ('pip install spintropy-demodata', 'every data group, no library'),
        ('pip install spintropy', 'the library and every data group'),
    ]
    width = max(len(command) for command, _ in commands)
    lines = '\n'.join(f'    {command:<{width}}   # {note}' for command, note in commands)
    raise FileNotFoundError(
        f'demonstration data not found: {wanted}\n'
        f'The {group!r} group ships in {distribution}, which is not installed.\n\n{lines}\n'
    )
