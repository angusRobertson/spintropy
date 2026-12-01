"""Tests for the parity-capture hook (kernel/utilities/spinach_capture.py).

This is Spintropy-only infrastructure with no MATLAB counterpart to mirror --
its job is to make the two codebases comparable, not to reproduce one of them.
Its MATLAB twin lives in the development tooling, and the property that
matters is that both write the same key set from the same call.

The switched-off case is the one worth guarding hardest: an instrumented
example must behave exactly as it did before instrumentation, so a capture
call with SPINTROPY_CAPTURE unset has to cost nothing and touch nothing.

One key is written that no example declares -- `spintropy_provenance`, the
record of which source file produced the capture and what its bytes hashed to.
It is recorded on the first call only, it is never allowed to raise, and a
consumer comparing two captures key for key has to strip it first. All three
of those are tested here, because all three are what the record is worth.

The record also makes a failed capture dangerous, so
TestAFailedCallLeavesNoTrace guards the atomicity that answers it: a call
that raises, or that declares nothing, must leave no file rather than a file
holding the record and no outputs. Downstream that file is not a smaller
claim than a real capture -- it is a confident and checkable wrong one.

Coverage: FULL for spinach_capture.py.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import scipy.sparse as sps

import spintropy.kernel.utilities.spinach_capture as capture_module
from _device_standin import DeviceArray, DeviceSparse, install_cupy_backend, install_device_backend
from spintropy import spinach_capture

PROVENANCE_KEY = 'spintropy_provenance'
ROOT = pathlib.Path(__file__).resolve().parents[3]


def parse_block(text):
    """Read a spintropy_provenance block back into a dict, order preserved."""
    return dict(line.split('=', 1) for line in text.splitlines())


def read_provenance(path):
    """The provenance block stored in a capture file, as a string."""
    with np.load(path) as handle:
        return handle[PROVENANCE_KEY].item()


def expected_source_path():
    """Where this test file sits relative to the repo root, POSIX-style."""
    here = pathlib.Path(os.path.abspath(__file__))
    for parent in here.parents:
        if (parent / 'pyproject.toml').is_file():
            return here.relative_to(parent).as_posix()
    return here.as_posix()


def capture_from(filename, **outputs):
    """Call spinach_capture from a frame whose source file is `filename`.

    Compiling with an explicit filename is how the example runner runs an
    example, so this exercises the same co_filename path the corpus does.
    """
    code = compile('spinach_capture(**outputs)', filename, 'exec')
    exec(code, {'spinach_capture': spinach_capture, 'outputs': outputs})


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    """Every test gets an empty buffer and capture switched off."""
    monkeypatch.setattr(capture_module, '_BUFFER', {})
    monkeypatch.setattr(capture_module, '_REGISTERED', False)
    monkeypatch.delenv('SPINTROPY_CAPTURE', raising=False)


@pytest.fixture
def sandbox():
    """A throwaway directory under the REPO's tmp/, not pytest's tmp_path.

    tmp_path lands under /tmp by default, and the project keeps scratch files
    out of /tmp without exception: on many machines /tmp is the root disk.
    """
    scratch = ROOT / 'tmp'
    scratch.mkdir(exist_ok=True)
    path = pathlib.Path(tempfile.mkdtemp(prefix='spinach-capture-', dir=scratch))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def capture_to(sandbox, monkeypatch):
    """Switch capture on, pointed at a file in the sandbox."""

    def _enable(name='out.npz'):
        path = sandbox / name
        monkeypatch.setenv('SPINTROPY_CAPTURE', str(path))
        return path

    return _enable


class TestSwitchedOff:
    def test_capture_is_a_noop_without_the_env_var(self):
        spinach_capture(anything=np.arange(4))
        assert capture_module._BUFFER == {}

    def test_no_atexit_handler_is_registered(self):
        spinach_capture(anything=np.arange(4))
        assert capture_module._REGISTERED is False

    def test_an_empty_env_var_counts_as_off(self, monkeypatch):
        """Set-but-empty must not be read as a path to the current directory."""
        monkeypatch.setenv('SPINTROPY_CAPTURE', '')
        spinach_capture(anything=np.arange(4))
        assert capture_module._BUFFER == {}

    def test_no_provenance_is_recorded_when_capture_is_off(self):
        """The hook is a no-op, and that includes not hashing anything."""
        spinach_capture(anything=np.arange(4))
        assert PROVENANCE_KEY not in capture_module._BUFFER


class TestRoundTrip:
    def test_arrays_survive_a_write_and_read(self, capture_to):
        path = capture_to()
        data = np.arange(15, dtype=float).reshape(3, 5)
        spinach_capture(data=data)
        capture_module._flush()

        with np.load(path) as handle:
            np.testing.assert_array_equal(handle['data'], data)

    def test_complex_arrays_keep_both_parts(self, capture_to):
        path = capture_to()
        value = np.array([1 + 2j, 3 - 4j])
        spinach_capture(value=value)
        capture_module._flush()

        with np.load(path) as handle:
            np.testing.assert_array_equal(handle['value'], value)

    def test_sparse_input_is_densified(self, capture_to):
        """Outputs are archived for comparison, not used as operands."""
        path = capture_to()
        value = sps.csr_matrix(np.eye(3))
        spinach_capture(value=value)
        capture_module._flush()

        with np.load(path) as handle:
            assert handle['value'].shape == (3, 3)
            np.testing.assert_array_equal(handle['value'], np.eye(3))

    def test_the_parent_directory_is_created(self, sandbox, monkeypatch):
        path = sandbox / 'nested' / 'deeper' / 'out.npz'
        monkeypatch.setenv('SPINTROPY_CAPTURE', str(path))
        spinach_capture(x=np.ones(2))
        capture_module._flush()
        assert path.exists()


class TestAccumulation:
    def test_separate_calls_accumulate(self, capture_to):
        path = capture_to()
        spinach_capture(first=np.ones(2))
        spinach_capture(second=np.zeros(3))
        capture_module._flush()

        with np.load(path) as handle:
            assert sorted(handle.files) == ['first', 'second', PROVENANCE_KEY]

    def test_a_repeated_key_keeps_the_last_value(self, capture_to):
        """An example capturing inside a loop records the final iteration."""
        path = capture_to()
        for n in range(3):
            spinach_capture(iterate=np.full(2, float(n)))
        capture_module._flush()

        with np.load(path) as handle:
            np.testing.assert_array_equal(handle['iterate'], np.full(2, 2.0))

    def test_an_in_place_change_after_the_last_capture_is_not_recorded(self, capture_to):
        """The capture is the value at the call: 0.5**4 at the fifth of five captures, as the MATLAB twin saves."""
        path = capture_to()
        rho = np.ones(3)
        for _ in range(5):
            spinach_capture(rho=rho)
            rho *= 0.5
        capture_module._flush()

        with np.load(path) as handle:
            np.testing.assert_array_equal(handle['rho'], np.full(3, 0.0625))

    def test_a_write_to_the_base_of_a_captured_view_is_not_recorded(self, capture_to):
        """A slice and a real part are views: the base changing afterwards leaves the capture alone."""
        path = capture_to()
        fid = np.array([[1.0, 2.0], [3.0, 4.0]])
        signal = np.array([1.0 + 2.0j, 3.0 + 4.0j])
        spinach_capture(column=fid[:, 0], real_part=np.real(signal))
        fid[0, 0] = -1.0
        signal[0] = -1.0
        capture_module._flush()

        with np.load(path) as handle:
            np.testing.assert_array_equal(handle['column'], np.array([1.0, 3.0]))
            np.testing.assert_array_equal(handle['real_part'], np.array([1.0, 3.0]))

    def test_the_buffer_shares_no_memory_with_an_array_or_any_view_of_one(self, capture_to):
        """Whatever owns the data, nothing the caller holds can reach the buffer afterwards."""
        capture_to()
        owner = np.arange(6.0).reshape(2, 3, order='F')
        signal = np.array([1.0 + 2.0j, 3.0 + 4.0j])
        captured = {
            'owner': owner,
            'column': owner[:, 0],
            'transpose': owner.T,
            'real_part': np.real(signal),
            'zero_dimensional': np.array(1.5),
        }
        spinach_capture(**captured)

        for name, original in captured.items():
            assert not np.shares_memory(capture_module._BUFFER[name], original), name
            np.testing.assert_array_equal(capture_module._BUFFER[name], original)

    def test_the_buffer_keeps_type_shape_and_values_of_what_was_captured(self, capture_to):
        """The copy changes nothing else: dtype, shape and values come through as they did from the array itself."""
        capture_to()
        for value in (np.arange(6.0).reshape(2, 3, order='F'), np.array(1.5 + 2.0j), [1, 2, 3], 2.5, True):
            spinach_capture(item=value)
            expected = np.asarray(value)
            buffered = capture_module._BUFFER['item']
            assert buffered.dtype == expected.dtype
            assert buffered.shape == expected.shape
            np.testing.assert_array_equal(buffered, expected)


class TestRejectsWhatCannotBeCompared:
    def test_object_dtype_is_refused(self, capture_to):
        """An object array cannot be compared numerically against MATLAB."""
        capture_to()
        with pytest.raises(TypeError, match='dtype object'):
            spinach_capture(ragged=np.array([np.ones(2), np.ones(3)], dtype=object))

    def test_the_error_names_the_offending_key(self, capture_to):
        capture_to()
        with pytest.raises(TypeError, match='ragged'):
            spinach_capture(ragged=np.array([{'a': 1}], dtype=object))

    def test_the_reserved_name_is_refused_as_an_output(self, capture_to):
        """Letting it through would destroy the record the capture carries."""
        capture_to()
        with pytest.raises(ValueError, match='reserved'):
            spinach_capture(**{PROVENANCE_KEY: np.ones(2)})


class TestAFailedCallLeavesNoTrace:
    """A capture that contributed nothing must leave NO file, not an empty one.

    Buffering the reserved key before coercing the outputs would make a failed
    call indistinguishable from a good one on disk: the archive would exist,
    hold the record and hash correct, so the comparison tooling would book a
    real comparison with every MATLAB key landing in keys_matlab_only instead
    of the honest MISSING(python), and `captures` would book it current. The
    whole call is therefore atomic -- every value is coerced into a local dict,
    and only a call that gets through that may touch the buffer at all.
    """

    def test_a_coerce_failure_leaves_the_buffer_empty(self, capture_to):
        capture_to()
        with pytest.raises(TypeError, match='dtype object'):
            spinach_capture(ragged=np.array([np.ones(2), np.ones(3)], dtype=object))
        assert capture_module._BUFFER == {}

    def test_a_coerce_failure_writes_no_file(self, capture_to):
        """Not an empty file and not a one-key file -- no file."""
        path = capture_to()
        with pytest.raises(TypeError, match='dtype object'):
            spinach_capture(ragged=np.array([np.ones(2), np.ones(3)], dtype=object))
        capture_module._flush()
        assert not path.exists()

    def test_a_coerce_failure_arms_no_exit_flush(self, capture_to):
        """The exit flush is what would turn a raised call into a file."""
        capture_to()
        with pytest.raises(TypeError, match='dtype object'):
            spinach_capture(ragged=np.array([np.ones(2), np.ones(3)], dtype=object))
        assert capture_module._REGISTERED is False

    def test_one_bad_output_discards_the_good_ones_in_the_same_call(self, capture_to):
        """All-or-nothing is per call, so a partial capture cannot be written."""
        capture_to()
        with pytest.raises(TypeError, match='ragged'):
            spinach_capture(fid=np.ones(4), ragged=np.array([{'a': 1}], dtype=object))
        assert capture_module._BUFFER == {}

    def test_the_reserved_name_refusal_also_leaves_no_trace(self, capture_to):
        """The other way a call can raise, held to the same standard."""
        path = capture_to()
        with pytest.raises(ValueError, match='reserved'):
            spinach_capture(**{PROVENANCE_KEY: np.ones(2)})
        assert capture_module._BUFFER == {}
        capture_module._flush()
        assert not path.exists()

    def test_a_zero_argument_call_leaves_no_trace(self, capture_to):
        """It declared nothing, so there is nothing to archive."""
        path = capture_to()
        spinach_capture()
        assert capture_module._BUFFER == {}
        assert capture_module._REGISTERED is False
        capture_module._flush()
        assert not path.exists()

    def test_a_failed_call_does_not_disturb_an_earlier_good_one(self, capture_to):
        """Accumulation still holds: what was captured stays captured."""
        path = capture_to()
        spinach_capture(fid=np.arange(3.0))
        with pytest.raises(TypeError, match='dtype object'):
            spinach_capture(ragged=np.array([np.ones(2), np.ones(3)], dtype=object))
        capture_module._flush()

        with np.load(path) as handle:
            assert sorted(handle.files) == ['fid', PROVENANCE_KEY]
            np.testing.assert_array_equal(handle['fid'], np.arange(3.0))

    def test_a_zero_argument_call_does_not_disturb_an_earlier_good_one(self, capture_to):
        path = capture_to()
        spinach_capture(fid=np.arange(3.0))
        spinach_capture()
        capture_module._flush()

        with np.load(path) as handle:
            assert sorted(handle.files) == ['fid', PROVENANCE_KEY]

    def test_the_record_names_the_first_call_that_SUCCEEDED(self, capture_to):
        """First-call-only survives, and "first" means first to contribute.

        The record describes what is IN the artefact. A call that raised put
        nothing in it, so recording its source would name a file none of the
        stored outputs came from -- the staleness check would then compare the
        stored hash against the wrong source and report a verdict about it.
        """
        path = capture_to()
        with pytest.raises(TypeError, match='dtype object'):
            capture_from('/nonexistent/failed_first.py', ragged=np.array([np.ones(2), np.ones(3)], dtype=object))
        capture_from('/nonexistent/succeeded_second.py', fid=np.arange(3.0))
        capture_from('/nonexistent/third.py', spectrum=np.ones(2))
        capture_module._flush()

        fields = parse_block(read_provenance(path))
        assert fields['source_path'] == '/nonexistent/succeeded_second.py'

    def test_nothing_reaches_disk_at_exit_in_a_real_interpreter(self, sandbox):
        """End to end, because atexit is how a wrong file would land.

        The direct _flush() tests above call the handler; this one lets the
        interpreter do it, which is the path an example takes.
        """
        path = sandbox / 'exit.npz'
        script = sandbox / 'failing_example.py'
        script.write_text(
            'import numpy as np\n'
            'from spintropy import spinach_capture\n'
            'try:\n'
            '    spinach_capture(ragged=np.array([np.ones(2), np.ones(3)], dtype=object))\n'
            'except TypeError:\n'
            "    print('raised')\n"
            'spinach_capture()\n'
        )
        environment = dict(os.environ, SPINTROPY_CAPTURE=str(path))
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(ROOT),
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.strip() == 'raised'
        assert not path.exists()


class TestProvenanceRoundTrip:
    """The reserved key survives the .npz and parses back into four fields."""

    def test_the_reserved_key_is_written_alongside_the_outputs(self, capture_to):
        path = capture_to()
        spinach_capture(fid=np.ones(4))
        capture_module._flush()

        with np.load(path) as handle:
            assert sorted(handle.files) == ['fid', PROVENANCE_KEY]

    def test_the_value_reads_back_as_a_string(self, capture_to):
        """np.array(text) in, .item() out -- no pickle, no object dtype."""
        path = capture_to()
        spinach_capture(fid=np.ones(4))
        capture_module._flush()
        assert isinstance(read_provenance(path), str)

    def test_the_block_has_the_four_fields_in_order(self, capture_to):
        path = capture_to()
        spinach_capture(fid=np.ones(4))
        capture_module._flush()

        block = read_provenance(path)
        assert block.endswith('\n')
        assert [line.split('=', 1)[0] for line in block.splitlines()] == [
            'schema',
            'source_path',
            'source_sha256',
            'captured_utc',
        ]

    def test_the_schema_is_one(self, capture_to):
        path = capture_to()
        spinach_capture(fid=np.ones(4))
        capture_module._flush()
        assert parse_block(read_provenance(path))['schema'] == '1'

    def test_the_path_is_repo_relative_and_posix(self, capture_to):
        """This test file is the caller, so the record names this test file."""
        path = capture_to()
        spinach_capture(fid=np.ones(4))
        capture_module._flush()

        recorded = parse_block(read_provenance(path))['source_path']
        assert recorded == expected_source_path()
        assert not recorded.startswith('/')

    def test_the_hash_is_the_hash_of_the_calling_file(self, capture_to):
        """The hash is the check, so it has to be the bytes and nothing else."""
        path = capture_to()
        spinach_capture(fid=np.ones(4))
        capture_module._flush()

        recorded = parse_block(read_provenance(path))['source_sha256']
        assert recorded == hashlib.sha256(pathlib.Path(os.path.abspath(__file__)).read_bytes()).hexdigest()

    def test_the_timestamp_is_iso_8601_utc(self, capture_to):
        path = capture_to()
        spinach_capture(fid=np.ones(4))
        capture_module._flush()

        stamp = parse_block(read_provenance(path))['captured_utc']
        assert re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z', stamp)
        datetime.datetime.strptime(stamp, '%Y-%m-%dT%H:%M:%SZ')


class TestProvenanceIsRecordedOnce:
    """A second call must not overwrite the first call's record."""

    def test_a_later_call_from_another_file_does_not_move_the_record(self, capture_to):
        path = capture_to()
        spinach_capture(first=np.ones(2))
        capture_from('/nonexistent/other_example.py', second=np.zeros(2))
        capture_module._flush()

        with np.load(path) as handle:
            assert sorted(handle.files) == ['first', 'second', PROVENANCE_KEY]
        assert parse_block(read_provenance(path))['source_path'] == expected_source_path()

    def test_the_buffered_entry_is_left_untouched(self, capture_to):
        """Direct test of the guard: the key is written only when absent."""
        capture_to()
        spinach_capture(first=np.ones(2))
        capture_module._BUFFER[PROVENANCE_KEY] = np.array('sentinel')
        spinach_capture(second=np.zeros(2))
        assert capture_module._BUFFER[PROVENANCE_KEY].item() == 'sentinel'


class TestProvenanceWhenTheSourceCannotBeHashed:
    """The key is written whatever happens, with the reason in place of the hash."""

    def test_a_missing_source_still_writes_the_key(self, capture_to):
        path = capture_to()
        capture_from('/nonexistent/other_example.py', fid=np.ones(2))
        capture_module._flush()

        fields = parse_block(read_provenance(path))
        assert fields['source_sha256'] == 'unavailable:no-source-file'
        assert fields['source_path'] == '/nonexistent/other_example.py'
        assert fields['schema'] == '1'

    def test_a_source_outside_any_repo_is_recorded_absolute(self, capture_to):
        """No pyproject.toml above it, so there is no relative path to report."""
        path = capture_to()
        capture_from('/nonexistent/other_example.py', fid=np.ones(2))
        capture_module._flush()
        assert parse_block(read_provenance(path))['source_path'].startswith('/')

    def test_the_outputs_are_captured_normally_alongside_it(self, capture_to):
        """An unhashable source must cost the capture nothing else."""
        path = capture_to()
        capture_from('/nonexistent/other_example.py', fid=np.arange(3.0))
        capture_module._flush()

        with np.load(path) as handle:
            np.testing.assert_array_equal(handle['fid'], np.arange(3.0))

    def test_an_unreadable_source_names_the_error(self, monkeypatch):
        def _refuse(*args, **kwargs):
            raise PermissionError(13, 'Permission denied')

        monkeypatch.setattr('builtins.open', _refuse)
        assert capture_module._sha256(os.path.abspath(__file__)) == 'unavailable:unreadable-PermissionError'

    def test_a_readable_source_hashes_to_its_bytes(self):
        here = os.path.abspath(__file__)
        assert capture_module._sha256(here) == hashlib.sha256(pathlib.Path(here).read_bytes()).hexdigest()

    def test_no_caller_frame_is_recorded_in_both_fields(self):
        """Neither field may look like a path a checker could act on."""
        fields = parse_block(capture_module._provenance(''))
        assert fields['source_path'] == 'unavailable:no-caller-frame'
        assert fields['source_sha256'] == 'unavailable:no-caller-frame'

    def test_the_block_is_still_well_formed_when_everything_fails(self, monkeypatch):
        """A capture hook must never be the reason an eight-hour example dies."""

        def _explode(caller):
            raise RuntimeError('disk went away')

        monkeypatch.setattr(capture_module, '_describe_source', _explode)
        fields = parse_block(capture_module._provenance('anything.py'))
        assert fields['source_path'] == 'unavailable:RuntimeError'
        assert fields['source_sha256'] == 'unavailable:RuntimeError'
        assert fields['schema'] == '1'


class TestRepoRoot:
    def test_the_root_is_the_nearest_pyproject_ancestor(self):
        here = os.path.abspath(__file__)
        root = capture_module._repo_root(here)
        assert root is not None
        assert os.path.isfile(os.path.join(root, 'pyproject.toml'))
        assert here.startswith(root + os.sep)

    def test_a_file_under_no_repo_has_no_root(self):
        assert capture_module._repo_root('/nonexistent/other_example.py') is None


class TestComparabilityIsPreserved:
    def test_two_captures_still_compare_key_for_key_once_stripped(self, capture_to, monkeypatch):
        """What the comparison tooling does: drop the reserved name, then join."""
        one = capture_to('one.npz')
        spinach_capture(fid=np.arange(4.0), spectrum=np.array([1 + 2j, 3 - 4j]))
        capture_module._flush()

        monkeypatch.setattr(capture_module, '_BUFFER', {})
        two = capture_to('two.npz')
        spinach_capture(fid=np.arange(4.0), spectrum=np.array([1 + 2j, 3 - 4j]))
        capture_module._flush()

        with np.load(one) as first, np.load(two) as second:
            keys_one = set(first.files) - {PROVENANCE_KEY}
            keys_two = set(second.files) - {PROVENANCE_KEY}
            assert keys_one == keys_two == {'fid', 'spectrum'}
            for key in sorted(keys_one):
                np.testing.assert_array_equal(first[key], second[key])

    def test_the_reserved_key_is_the_only_addition(self, capture_to):
        """Nothing else the example did not declare gets into the file."""
        path = capture_to()
        spinach_capture(fid=np.ones(2), spectrum=np.ones(3))
        capture_module._flush()

        with np.load(path) as handle:
            assert set(handle.files) - {PROVENANCE_KEY} == {'fid', 'spectrum'}


def test_flush_without_a_destination_does_nothing(sandbox):
    """Belt and braces: _flush is registered at exit and may fire late."""
    capture_module._BUFFER['x'] = np.ones(2)

    # The autouse fixture has unset the destination's env var
    capture_module._flush()
    assert not list(sandbox.iterdir())


class TestADeviceValue:
    """A GPU run hands the hook device arrays: `step()` returns them, as `step.m` returns gpuArrays, and NumPy refuses
    to convert one implicitly. The hook gathers each value before it reduces it, and is the identity on the CPU."""

    def test_a_device_array_is_gathered_into_the_archive(self, capture_to, monkeypatch):
        path = capture_to()
        install_device_backend(monkeypatch)
        value = np.array([[1 + 2j, 3 - 4j], [0.5, -1j]])
        spinach_capture(rho=DeviceArray(value.copy()))
        capture_module._flush()
        with np.load(path) as handle:
            np.testing.assert_array_equal(handle['rho'], value)

    def test_a_device_sparse_matrix_is_gathered_and_densified(self, capture_to, monkeypatch):
        path = capture_to()
        install_device_backend(monkeypatch)
        spinach_capture(value=DeviceSparse(sps.csr_matrix(np.eye(3))))
        capture_module._flush()
        with np.load(path) as handle:
            np.testing.assert_array_equal(handle['value'], np.eye(3))

    def test_the_buffer_holds_a_host_array(self, capture_to, monkeypatch):
        capture_to()
        install_device_backend(monkeypatch)
        spinach_capture(rho=DeviceArray(np.arange(4.0)))
        assert type(capture_module._BUFFER['rho']) is np.ndarray

    def test_on_the_cpu_the_value_is_coerced_as_before(self, capture_to):
        """The gather is the identity under the NumPy backend, so a host value meets the same coercion."""
        capture_to()
        value = np.arange(6.0).reshape(2, 3)
        spinach_capture(value=value)
        np.testing.assert_array_equal(capture_module._BUFFER['value'], value)
        assert not np.shares_memory(capture_module._BUFFER['value'], value)

    def test_a_cupy_array_is_gathered(self, capture_to, monkeypatch):
        """Skipped where CuPy or a device is absent."""
        path = capture_to()
        cupy = install_cupy_backend(monkeypatch)
        value = np.array([1 + 2j, 3 - 4j])
        spinach_capture(value=cupy.asarray(value))
        capture_module._flush()
        with np.load(path) as handle:
            np.testing.assert_array_equal(handle['value'], value)
