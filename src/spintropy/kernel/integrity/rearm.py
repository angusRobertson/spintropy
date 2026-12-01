"""
Rearms the sniffer database. The sniffer checks Spintropy
distribution .py files for any modifications that the user
did since downloading Spintropy. The function prints the
list of files that have changed in any way since the in-
ternal database has been rearmed.

The purpose is to catch local modifications that the user
may have made and forgotten about, that are causing some un-
intended consequences elsewhere in Spintropy.

Translated from rearm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rearm.m

"""

from __future__ import annotations

import hashlib
import os
import pickle


def rearm() -> None:
    """Rearms the sniffer database by computing MD5 hashes of all
    distribution .py files and saving them to a pickle file.

    The saved hashes are later used by ``sniff()`` to detect any
    modifications to the distribution files.
    """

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

    # Get the table going
    smells = []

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
                smells.append(hashlib.md5((entry['name'] + content_hash).encode('utf-8')).hexdigest())

    # Overwrite the file
    smells_file = os.path.join(own_path, 'smells.pkl')
    if os.path.exists(smells_file):
        os.remove(smells_file)
    # DIV: e52bdd71dda05fd9731211
    with open(smells_file, 'wb') as f:
        pickle.dump(smells, f, protocol=4)

    # Inform the user
    print('rearm: sniffer rearmed.')
