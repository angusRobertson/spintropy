"""The package names no per-job directory, its tests name it only to say it is gone, and no new named call makes one.

THE FAILURE THIS PINS. `create.m` makes a directory of its own under scratch on
every call, for its parallel pool's job records, and keeps its path in
`sys.job_dir`. The package has no such pool, so `create()` makes no such directory
and sets no such key (`DIV: 98e6ee92d6087e471c0b69`). Made all the same, each call
would draw a new name and nothing would remove the result, so every `create()` on
every machine would leave one empty directory for good, which a home directory's
quota on files counts and `du` does not show.

A test of what `create()` leaves shows only what a run reaches, so these read the
code instead:

* **The words.** A reader of the key through `.get`, inside `except Exception`, or
  on a branch no test reaches can raise nothing and leave nothing behind. So
  `job_dir` and `spinach_job` appear nowhere in `src/spintropy` outside its `scratch/`,
  and nowhere in `tests/` outside `dev_only`, this module and, for `job_dir`,
  `kernel/test_create.py`, which holds it for its tests that the key is gone.
* **The identifier.** `job_id` appears only in `kernel/create.py`, which sets and
  reports it, and, outside `dev_only`, in those two test modules. A path rebuilt from it elsewhere is the
  same directory by another name.
* **The calls.** A directory under a new name, in a new root or behind a new gate
  names none of those words, so `DIRECTORY_CALLS` lists every place in the package,
  outside its own tests and `scratch/`, whose code names one of the five calls. A new
  entry is a stated decision.

The scans read text and `ast`, the code's own strings with `+`, f-strings and a
constant's `join` of a literal list folded. The word scans assert a floor on the files
read and the list is compared for equality, so a scan of nothing cannot read as a pass.

WHAT THESE CANNOT SEE, among other things. A name assembled at run time in any other
way (`chr`, `%`, a value read from a file), reached or not. A directory made by a route
that names none of the five calls, by `mkdir` in a shell string when it is not the
string's first word, from a file that is not `.py`, or by a call in the package's own
tests or `scratch/`. An allow-listed call changed to draw a new name on each call. A
per-call file with no watched word, because no scan looks for `open`.
`tests/kernel/test_create.py` sees such a directory or file only if one of its runs
reaches it and it lands where that module looks. So the promise is that these named
routes back fail a check, and not that no route exists.
"""

from __future__ import annotations

import ast
import collections
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from _paths import PACKAGE, ROOT

TESTS = ROOT / 'tests'

#: The words that name the per-job directory and the key that held it
DIRECTORY_WORDS = ('job_dir', 'spinach_job')

#: What that directory was named from, which create() still sets and reports
IDENTIFIER_WORD = 'job_id'

#: What a scan reads: what can hold code or prose. The rest of the package is data (.mat, .npz, .pk, logs)
TEXT_SUFFIXES = frozenset({'.py', '.pyi', '.md', '.txt', '.json', '.toml', '.yaml', '.yml', '.cfg', '.ini', '.sh'})

#: The one file of the package that may name any of the words, and what it may name
PACKAGE_MENTIONS = {'kernel/create.py': {IDENTIFIER_WORD}}

#: The one test file that may, for its own assertions that the key is gone and the identifier is not
TEST_MENTIONS = {'kernel/test_create.py': {'job_dir', IDENTIFIER_WORD}}

#: This module, which has to spell the words to look for them
THIS_MODULE = 'crosscutting/test_no_job_directory.py'

#: Fewer text files than these (1937 and 1643 when they were set) means that a scan read the wrong place
PACKAGE_FILE_FLOOR = 1500
TESTS_FILE_FLOOR = 1300

#: The calls the list counts, each of which makes a directory
DIRECTORY_MAKERS = frozenset({'makedirs', 'mkdir', 'mkdtemp', 'TemporaryDirectory', 'copytree'})

#: Every place in the package, outside its own tests and scratch/, whose code names one of those calls: how
#: many, and for each where the directory goes and what removes it. None draws a new name on each call
DIRECTORY_CALLS = {
    # scratch_dir(create=True) and table_cache_dir(create=True): one fixed directory each in the user's
    # cache, which stays, as a cache does
    '_paths.py': {'makedirs': 2},
    # The parent of the file SPINTROPY_TESTRECORD names, at the end of a pytest session: whoever set it owns it
    '_testrecord.py': {'mkdir': 1},
    # The output_dir the caller names for its Gaussian inputs: the caller owns it
    'interfaces/gaussian/gslice.py': {'mkdir': 1},
    # The dest_dir the caller names for a download: the caller owns it
    'interfaces/retrieve_file.py': {'makedirs': 1},
    # The default scratch itself, one fixed directory in the user's cache, which stays, as a cache does
    'kernel/create.py': {'makedirs': 1},
    # The folder of the file SPINTROPY_CAPTURE names: whoever set it owns it
    'kernel/utilities/spinach_capture.py': {'makedirs': 1},
}


def _text_files(root: Path, pruned: frozenset[str] = frozenset()) -> list[Path]:
    """Every text file under a root, less __pycache__ anywhere, and less `pruned` directly under the root."""
    found = []
    for folder, subfolders, names in os.walk(root):
        skipped = pruned | {'__pycache__'} if Path(folder) == root else {'__pycache__'}
        subfolders[:] = [name for name in subfolders if name not in skipped]
        found += [Path(folder, name) for name in names if Path(name).suffix in TEXT_SUFFIXES]
    return found


def _assembled(node: ast.AST) -> str | None:
    """The text an expression spells, with a NUL for each part known only at run time, or None if it is not text."""

    # A part known only at run time stands as a NUL, so that no word forms across it
    def part(inner: ast.AST) -> str:
        text = _assembled(inner)
        return '\0' if text is None else text

    # A constant is its own text
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value

    # A concatenation and an f-string are their parts
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return part(node.left) + part(node.right)
    if isinstance(node, ast.JoinedStr):
        return ''.join(part(value.value if isinstance(value, ast.FormattedValue) else value) for value in node.values)

    # A join of a literal list by a constant separator is its elements
    is_join = isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'join'
    if is_join and isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str):
        if len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
            return node.func.value.value.join(part(element) for element in node.args[0].elts)
    return None


def _words_in(path: Path) -> set[str]:
    """Which words a file holds, in its text, or in what its code assembles."""

    # The file's text, and for code the strings it assembles
    text = path.read_text(encoding='utf-8', errors='replace')
    pieces = [text]
    if path.suffix == '.py':
        assembled = (_assembled(node) for node in ast.walk(ast.parse(text, filename=str(path))))
        pieces += [piece for piece in assembled if piece]

    # A NUL between the pieces, so that no word forms across two of them
    whole = '\0'.join(pieces)
    return {word for word in (*DIRECTORY_WORDS, IDENTIFIER_WORD) if word in whole}


def _mentions(root: Path, pruned: frozenset[str] = frozenset()) -> dict[str, set[str]]:
    """Each file under a root that holds a word, as its path relative to the root, with the words it holds."""
    found = {path.relative_to(root).as_posix(): _words_in(path) for path in _text_files(root, pruned)}
    return {path: words for path, words in found.items() if words}


def _directory_makers(source: str, filename: str = '<planted>') -> collections.Counter[str]:
    """Each place a module's code names something that makes a directory, counted by that name.

    A call is the usual form, and the name alone is enough: `partial(os.makedirs)`,
    `from os import makedirs as make`, `getattr(os, 'makedirs')`. So is a string that
    starts with one, which is `os.system('mkdir -p ...')` and `subprocess.run(['mkdir', ...])`.
    """

    # A set of places, because nested nodes of one expression can start at one place
    places = set()
    for node in ast.walk(ast.parse(source, filename=filename)):
        # What the node names: an attribute, a bare name, an import, or a string's first word
        if isinstance(node, ast.Attribute):
            name = node.attr
        elif isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.alias):
            name = node.name.rsplit('.', 1)[-1]
        else:
            words = (_assembled(node) or '').split()
            name = words[0] if words else None
        if name in DIRECTORY_MAKERS:
            places.add((name, node.lineno, node.col_offset))
    return collections.Counter(place[0] for place in places)


def _directory_calls(root: Path) -> dict[str, dict[str, int]]:
    """Every place under a package root, outside its own tests and scratch/, whose code names one of the calls."""

    # Only Python is read, and the package's own tests and scratch are left out
    found = {}
    for path in _text_files(root, frozenset({'scratch', 'tests'})):
        if path.suffix == '.py':
            makers = _directory_makers(path.read_text(encoding='utf-8', errors='replace'), str(path))
            if makers:
                found[path.relative_to(root).as_posix()] = dict(makers)
    return found


def _directory_calls_message(found: dict[str, dict[str, int]]) -> str:
    """What a failure of the allow-list says, which is the decision it asks for."""
    changed = sorted(path for path in {*found, *DIRECTORY_CALLS} if found.get(path) != DIRECTORY_CALLS.get(path))
    lines = [
        f'  {path}: found {found.get(path, {})}, DIRECTORY_CALLS has {DIRECTORY_CALLS.get(path, {})}'
        for path in changed
    ]
    return (
        'the calls in the package that can make a directory differ from DIRECTORY_CALLS:\n'
        + '\n'.join(lines)
        + '\nA new entry is a stated decision, not a formality. Say where the directory goes and what removes it, '
        'in a comment above the entry. A directory with a new name on every call is what this list is here to '
        'guard against: it fills a quota on files with nothing to show for it. An entry that no longer has its '
        'call comes out.'
    )


@pytest.fixture(scope='module')
def package_mentions() -> dict[str, set[str]]:
    """What the package names, which one scan reads once."""
    return _mentions(PACKAGE, frozenset({'scratch'}))


@pytest.fixture(scope='module')
def mentions_in_tests() -> dict[str, set[str]]:
    """What the tests name, outside the ones withheld from the public tree and this module."""
    found = _mentions(TESTS, frozenset({'dev_only'}))
    assert found.pop(THIS_MODULE) == {*DIRECTORY_WORDS, IDENTIFIER_WORD}
    return found


@pytest.fixture
def planted(tmp_path: Path) -> Iterator[Path]:
    """An empty stand-in for a package root."""
    root = tmp_path / 'package'
    root.mkdir()
    yield root


def _plant(root: Path, relative: str, text: str) -> None:
    """Write one file under a stand-in root."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def test_the_package_names_no_job_directory(package_mentions: dict[str, set[str]]) -> None:
    """Equality, so that the one expected mention is also a positive control on the scan."""
    assert package_mentions == PACKAGE_MENTIONS, (
        'the package names the per-job directory, its key, or the identifier it was named from. '
        "create() keeps sys['job_id'] for its report and nothing else reads it. A new reader of the key, "
        'or a new per-job directory, is not a fix to make here: the key was removed on purpose '
        '(DIV: 98e6ee92d6087e471c0b69).'
    )


def test_the_tests_name_no_job_directory(mentions_in_tests: dict[str, set[str]]) -> None:
    """A fixture that supplies the key by hand would let a reader of it pass, so tests may not name it either."""
    assert mentions_in_tests == TEST_MENTIONS, (
        'a test names the per-job directory, its key, or the identifier it was named from. '
        'A fixture that supplies the key would hide a reader of it (DIV: 98e6ee92d6087e471c0b69).'
    )


def test_the_scans_read_a_plausible_number_of_files() -> None:
    """A scan of the wrong place matches nothing, which must not read as a pass."""
    package_files = _text_files(PACKAGE, frozenset({'scratch'}))
    test_files = _text_files(TESTS, frozenset({'dev_only'}))

    assert len(package_files) >= PACKAGE_FILE_FLOOR
    assert len(test_files) >= TESTS_FILE_FLOOR
    assert PACKAGE / 'kernel' / 'create.py' in package_files
    assert TESTS / 'kernel' / 'test_create.py' in test_files
    assert not any('dev_only' in path.parts for path in test_files)


@pytest.mark.parametrize(
    'relative, text, word',
    [
        ('code.py', "value = spin_system['sys']['job_dir']\n", 'job_dir'),
        ('code.py', "value = spin_system['sys'].get('job_dir')\n", 'job_dir'),
        ('code.py', 'job_dir = 1\n', 'job_dir'),
        ('code.py', 'def reader(job_dir):\n    return job_dir\n', 'job_dir'),
        ('code.py', '# job_dir, in a comment\n', 'job_dir'),
        ('code.py', '"""job_dir, in a docstring."""\n', 'job_dir'),
        ('code.py', "value = 'spinach_job_' + name\n", 'spinach_job'),
        ('code.py', "value = spin_system['sys']['job_id']\n", 'job_id'),
        ('stub.pyi', 'job_dir: str\n', 'job_dir'),
        ('note.md', 'The `job_dir` key.\n', 'job_dir'),
        ('note.txt', 'spinach_job_1234\n', 'spinach_job'),
        ('record.json', '{"job_dir": "x"}\n', 'job_dir'),
        ('deep/er/code.py', 'job_dir = 1\n', 'job_dir'),
        ('kernel/scratch/code.py', 'job_dir = 1\n', 'job_dir'),
    ],
)
def test_the_scan_finds_each_word_wherever_it_is_written(planted: Path, relative: str, text: str, word: str) -> None:
    """Negative control: each form must fire, or the two tests above could pass having read nothing."""
    _plant(planted, relative, text)

    assert _mentions(planted, frozenset({'scratch'})) == {relative: {word}}


@pytest.mark.parametrize(
    'source, word',
    [
        ("value = 'job' + '_dir'\n", 'job_dir'),
        ("value = 'job' '_dir'\n", 'job_dir'),
        ("value = 'job' + '_' + 'dir'\n", 'job_dir'),
        ("value = '_'.join(['job', 'dir'])\n", 'job_dir'),
        ("value = '_'.join(('spinach', 'job', name))\n", 'spinach_job'),
        ('value = f\'spinach_{"job"}_{name}\'\n', 'spinach_job'),
        ("value = 'job' + '_id'\n", 'job_id'),
    ],
)
def test_the_scan_folds_a_name_split_over_constants(planted: Path, source: str, word: str) -> None:
    """A long string split over two lines is the honest way to reach this, and a text search does not see it."""
    _plant(planted, 'code.py', source)

    assert _mentions(planted) == {'code.py': {word}}


@pytest.mark.parametrize(
    'relative, text',
    [
        ('scratch/code.py', 'job_dir = 1\n'),
        ('__pycache__/code.py', 'job_dir = 1\n'),
        ('deep/__pycache__/code.py', 'job_dir = 1\n'),
        ('data.mat', 'job_dir'),
        ('code.py', "report(spin_system, 'job identifier: ' + identifier)\n"),
        ('code.py', "value = 'job' + other + '_dir'\n"),
    ],
)
def test_the_scan_stays_quiet_where_it_should(planted: Path, relative: str, text: str) -> None:
    """Negative control the other way: what is pruned, what is data, and a name split by a run-time value."""
    _plant(planted, relative, text)

    assert _mentions(planted, frozenset({'scratch'})) == {}


def test_the_package_makes_directories_only_where_it_says_it_does() -> None:
    """A new place that names one of the calls fails here, whatever name it gives the directory, reached or not."""
    found = _directory_calls(PACKAGE)

    assert found == DIRECTORY_CALLS, _directory_calls_message(found)


def test_the_allow_list_says_what_a_new_entry_must_answer() -> None:
    """The message is the rule, so it is checked, on a call the list does not have."""
    message = _directory_calls_message({**DIRECTORY_CALLS, 'kernel/new.py': {'mkdir': 1}})

    assert 'kernel/new.py: found ' in message
    assert 'stated decision' in message
    assert 'where the directory goes' in message
    assert 'what removes it' in message


@pytest.mark.parametrize(
    'source, name',
    [
        ('import os\nos.makedirs(path)\n', 'makedirs'),
        ('import os\nos.mkdir(path)\n', 'mkdir'),
        ('from pathlib import Path\nPath(path).mkdir()\n', 'mkdir'),
        ('import tempfile\ntempfile.mkdtemp()\n', 'mkdtemp'),
        ('import tempfile\nwith tempfile.TemporaryDirectory() as folder:\n    pass\n', 'TemporaryDirectory'),
        ('import shutil\nshutil.copytree(path, other)\n', 'copytree'),
        ("__import__('tempfile').mkdtemp(prefix='x')\n", 'mkdtemp'),
        ('import functools, os\nmake = functools.partial(os.makedirs, exist_ok=True)\n', 'makedirs'),
        ("import os\nfolder_maker = getattr(os, 'makedirs')\n", 'makedirs'),
        ("import os\nfolder_maker = getattr(os, 'make' + 'dirs')\n", 'makedirs'),
        ("import os\nos.system('mkdir -p ' + path)\n", 'mkdir'),
        ("import subprocess\nsubprocess.run(['mkdir', '-p', path])\n", 'mkdir'),
    ],
)
def test_the_allow_list_sees_each_way_of_naming_a_maker(source: str, name: str) -> None:
    """Negative control: each form must count, once, or the allow-list could pass having read nothing."""
    assert _directory_makers(source) == {name: 1}


def test_the_allow_list_sees_an_import_and_each_call() -> None:
    """A renamed import counts where it is imported, because the name is gone from the call."""
    assert _directory_makers('from os import makedirs as make\nmake(path)\n') == {'makedirs': 1}
    assert _directory_makers('import os\nos.mkdir(one); os.mkdir(two)\n') == {'mkdir': 2}


@pytest.mark.parametrize(
    'source',
    [
        '# os.makedirs, in a comment\n',
        '"""Makes no directory; mkdir is not called here."""\n',
        "report(spin_system, 'could not mkdir the folder')\n",
        "with open(path, 'w') as handle:\n    pass\n",
    ],
)
def test_the_allow_list_stays_quiet_where_it_should(source: str) -> None:
    """Negative control the other way: a mention in prose is the text scan's business, not a maker."""
    assert _directory_makers(source) == {}


def test_the_allow_list_walks_the_package_but_not_its_tests(planted: Path) -> None:
    """A test's own directory is its own business; scratch is not code; everything else is walked."""
    _plant(planted, 'kernel/new.py', 'import os\nos.mkdir(path)\n')
    _plant(planted, 'tests/kernel/test_new.py', 'import os\nos.mkdir(path)\n')
    _plant(planted, 'scratch/draft.py', 'import os\nos.mkdir(path)\n')
    _plant(planted, 'examples/deep/example.py', 'import tempfile\ntempfile.mkdtemp()\n')
    _plant(planted, 'kernel/tests/code.py', 'import os\nos.mkdir(path)\n')

    assert _directory_calls(planted) == {
        'kernel/new.py': {'mkdir': 1},
        'examples/deep/example.py': {'mkdtemp': 1},
        'kernel/tests/code.py': {'mkdir': 1},
    }
