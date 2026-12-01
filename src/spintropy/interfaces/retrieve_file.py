"""
Retrieves a file from an HTTPS link and stores it in a
user-specified directory. Syntax:

    file_path = retrieve_file(file_url, file_name, dest_dir)

Parameters:

    file_url  - HTTPS URL pointing to the file to retrieve

    file_name - name of the file to be stored on disk

    dest_dir  - destination directory for the downloaded file

Outputs:

    file_path - full path of the downloaded file on disk

Note: the destination directory is created, together with any missing
      parent directories, when it does not already exist.

Note: the file is written to exactly dest_dir/file_name and is never
      renamed; no extension is added when file_name carries none.

Translated from retrieve_file.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=retrieve_file.m

"""

from __future__ import annotations

import os
import shutil
import urllib.request

# Connection and read timeout in seconds, websave's default when no options are given
_WEBOPTIONS_TIMEOUT = 5.0


def retrieve_file(file_url: str, file_name: str, dest_dir: str) -> str:
    """Retrieve a file over HTTPS into a user-specified directory.

    The file is written to dest_dir/file_name and that path is returned.

    Parameters
    ----------
    file_url : str
        HTTPS URL pointing to the file to retrieve.
    file_name : str
        Name of the file to be stored on disk.
    dest_dir : str
        Destination directory for the downloaded file.

    Returns
    -------
    file_path : str
        Path of the downloaded file on disk, as joined from dest_dir and
        file_name.
    """

    # Check consistency
    _grumble(file_url, file_name, dest_dir)

    # Ensure destination directory exists
    if not os.path.isdir(dest_dir):
        # Create destination directory
        # DIV: 16d430a73ae3a2c276c76b
        os.makedirs(dest_dir, exist_ok=True)

    # Build destination path
    # DIV: 7f6dc630482faeb28408cb
    file_path = os.path.join(dest_dir, file_name)

    # Retrieve the file
    _websave(file_path, file_url)

    # Report the destination path
    return file_path


def _grumble(file_url: str, file_name: str, dest_dir: str) -> None:
    """Consistency enforcement for retrieve_file."""

    # Check URL string type
    if not isinstance(file_url, str):
        raise ValueError('file_url must be a character string.')

    # Check file name string type
    if not isinstance(file_name, str):
        raise ValueError('file_name must be a character string.')

    # Check destination string type
    if not isinstance(dest_dir, str):
        raise ValueError('dest_dir must be a character string.')

    # Check URL scheme
    if not file_url.startswith('https://'):
        raise ValueError('file_url must begin with https://')

    # Check file name content
    if len(file_name) == 0:
        raise ValueError('file_name must be a non-empty string.')

    # Check destination content
    if len(dest_dir) == 0:
        raise ValueError('dest_dir must be a non-empty string.')


# DIV: 4cf4dcf0230f7674197698
def _websave(file_path: str, file_url: str) -> str:
    """MATLAB websave(filename, url) for the two-argument, no-options case.

    Parameters
    ----------
    file_path : str
        Path of the file to write; an existing file is overwritten.
    file_url : str
        URL to fetch.

    Returns
    -------
    saved_path : str
        Absolute path of the file that was written, which is what
        MATLAB's websave returns. retrieve_file discards it.
    """

    # Fetch the resource; urllib raises HTTPError on a 4xx or 5xx status and
    # URLError when the host cannot be reached
    with urllib.request.urlopen(file_url, timeout=_WEBOPTIONS_TIMEOUT) as response:
        # Stream the response body into the destination file, which is opened
        # only once the server has answered so that a failed request leaves no
        # truncated file behind
        with open(file_path, 'wb') as file_handle:
            shutil.copyfileobj(response, file_handle)

    # Report the location of the saved file
    return os.path.abspath(file_path)
