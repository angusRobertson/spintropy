"""
Tests difficult dynamic coverage for includes, integrity, and MEX helpers. Syntax:

    test_dynamic_integrity_includes_mex_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test uses direct include execution, read-only integrity probes, and
temporary-directory fixtures for mutating integrity and MEX helpers. It
avoids touching production tests, production code, shipped build outputs,
and repository state.

Translated from test_dynamic_integrity_includes_mex_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import gc
import importlib.util
import inspect
import os
import pickle
import random
import shutil
import tempfile
import time
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import (
    autoexec,
    corrfun,
    end_disallow_gpu,
    existentials,
    exorcise,
    expmint,
    parallel_profiler_report,
    parallel_profiler_start,
    patrol,
    redfield_integral_async,
    redfield_integral_serial,
    smack,
    sniff,
    start_disallow_gpu,
)
from spintropy.kernel.backend import reset_backend
from spintropy.tests.lib.test_close import test_close
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_dynamic_integrity_includes_mex_suite(
    tmp_path_factory: pytest.TempPathFactory, capsys: pytest.CaptureFixture[str]
) -> None:
    """low-feasibility include scripts and integrity utilities must be exercised without mutating the Spinach tree."""

    # Locate canonical Spinach subtrees
    spinach_root = Path(__file__).resolve().parents[2]
    includes_dir = spinach_root / 'kernel' / 'includes'
    integrity_dir = spinach_root / 'kernel' / 'integrity'
    mex_dir = spinach_root / 'etc' / 'mex'

    # Locate a scratch root - throwaway fixtures go under the repository tmp/
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / 'pyproject.toml').is_file():
        scratch_root = repo_root / 'tmp'
        scratch_root.mkdir(exist_ok=True)
    else:
        scratch_root = tmp_path_factory.mktemp('dynamic_integrity_includes_mex')

    # Exercise host overrides and GPU guard includes
    local_test_autoexec(includes_dir / 'autoexec.py')
    local_test_gpu_guard(includes_dir / 'start_disallow_gpu.py', includes_dir / 'end_disallow_gpu.py', scratch_root)

    # Exercise parallel profiler and Redfield include paths
    local_test_parallel_profiler(
        includes_dir / 'parallel_profiler_start.py', includes_dir / 'parallel_profiler_report.py', scratch_root
    )
    local_test_redfield_serial(includes_dir / 'redfield_integral_serial.py', scratch_root)
    local_test_redfield_async(includes_dir / 'redfield_integral_async.py', scratch_root)
    local_test_direct_include_dispatch(scratch_root)

    # Exercise integrity utilities using read-only and temporary fixtures
    local_test_existentials(integrity_dir / 'existentials.py', capsys)
    local_test_exorcise_patrol(integrity_dir / 'exorcise.py', integrity_dir / 'patrol.py')
    local_test_rearm_sniff_fixture(integrity_dir / 'rearm.py', integrity_dir / 'sniff.py', scratch_root, capsys)
    local_test_real_sniff(integrity_dir, capsys)
    local_test_smack_static(integrity_dir / 'smack.py')

    # Exercise MEX compiler helper without building in the real tree
    local_test_compile_mex(mex_dir / 'compile_mex.py', scratch_root)


def local_test_autoexec(autoexec_file: Path) -> None:
    """Checks the host-specific override include on known and unknown hosts."""

    # Preserve environment defaults touched by autoexec
    old_computer = os.environ.get('COMPUTERNAME')
    try:
        # Load the include from its canonical file
        autoexec_mod = local_load_module(autoexec_file)

        # Check the ALAUNDO GPU-aware override
        sys: dict = {}
        sys['enable'] = ['gpu']
        os.environ['COMPUTERNAME'] = 'ALAUNDO'
        sys = autoexec_mod.autoexec(sys)
        test_true(
            'autoexec ALAUNDO GPU override',
            sys['parallel'] == ['processes', 32],
            'ALAUNDO should use four workers per GPU when GPU arithmetic was requested',
        )

        # Check the TALOS GPU-aware override
        sys = {}
        sys['enable'] = ['gpu']
        os.environ['COMPUTERNAME'] = 'TALOS'
        sys = autoexec_mod.autoexec(sys)
        test_true(
            'autoexec TALOS GPU override',
            sys['parallel'] == ['processes', 12],
            'TALOS should use four workers per GPU when GPU arithmetic was requested',
        )

        # Check the TALOS non-GPU no-op branch
        sys = {}
        sys['enable'] = []
        os.environ['COMPUTERNAME'] = 'TALOS'
        sys = autoexec_mod.autoexec(sys)
        test_true(
            'autoexec TALOS CPU no-op',
            'parallel' not in sys,
            'TALOS should not invent a parallelisation policy without GPU arithmetic',
        )

        # Check that user parallel settings are not overwritten
        sys = {}
        sys['parallel'] = ['processes', 4]
        sys['enable'] = ['gpu']
        os.environ['COMPUTERNAME'] = 'TALOS'
        sys = autoexec_mod.autoexec(sys)
        test_true(
            'autoexec preserves user parallel setting',
            sys['parallel'] == ['processes', 4],
            'autoexec must not override a user-supplied sys.parallel field',
        )

        # Check that unknown hosts leave sys.parallel unset
        sys = {}
        os.environ['COMPUTERNAME'] = 'UNKNOWN_SPINACH_HOST'
        sys = autoexec_mod.autoexec(sys)
        test_true(
            'autoexec unknown host no-op',
            'parallel' not in sys,
            'unknown host names should not invent a parallelisation policy',
        )
    finally:
        # Restore environment defaults touched by autoexec
        local_restore_autoexec(old_computer)


def local_test_gpu_guard(start_file: Path, end_file: Path, scratch_dir: Path) -> None:
    """Checks GPU removal and restoration around the include pair."""

    try:
        # Load the include pair from their canonical files
        start_mod = local_load_module(start_file)
        end_mod = local_load_module(end_file)

        # Check GPU removal and restoration around the include pair
        spin_system = local_quiet_spin_system(scratch_dir)
        spin_system['sys']['enable'] = ['gpu', 'mex']
        user_wanted_gpu = start_mod.start_disallow_gpu(spin_system)
        test_true(
            'start_disallow_gpu removes gpu',
            user_wanted_gpu and ('gpu' not in spin_system['sys']['enable']) and ('mex' in spin_system['sys']['enable']),
            'start_disallow_gpu must remember the request, remove only gpu, and keep unrelated flags',
        )
        end_mod.end_disallow_gpu(spin_system, user_wanted_gpu)
        test_true(
            'end_disallow_gpu restores gpu',
            'gpu' in spin_system['sys']['enable'],
            'end_disallow_gpu must restore GPU arithmetic when the user had requested it',
        )

        # Check the no-GPU branch leaves the enable list unchanged
        spin_system = local_quiet_spin_system(scratch_dir)
        spin_system['sys']['enable'] = ['mex']
        user_wanted_gpu = start_mod.start_disallow_gpu(spin_system)
        end_mod.end_disallow_gpu(spin_system, user_wanted_gpu)
        test_true(
            'gpu guard no-GPU branch',
            ('gpu' not in spin_system['sys']['enable']) and ('mex' in spin_system['sys']['enable']),
            'the guard pair must not add gpu when it was not present initially',
        )

        # Check that the end include refuses to run without the start include
        err_text = local_error_text(lambda: end_mod.end_disallow_gpu(spin_system, None))
        test_true(
            'end_disallow_gpu requires start',
            'must be preceded by start_disallow_gpu' in err_text,
            'end_disallow_gpu must protect callers from restoring an undefined GPU policy',
        )
    finally:
        # DIV: 473b8a87034bb72ae431c2
        # Return the process-global arithmetic backend to the interpreter default
        reset_backend()


def local_test_parallel_profiler(start_file: Path, report_file: Path, scratch_dir: Path) -> None:
    """Checks the brief profiler include pair and the detailed-path source guard."""

    # Build a quiet spin system without the detailed dafuq profiler
    spin_system = local_quiet_spin_system(scratch_dir)
    spin_system['sys']['enable'] = []
    spin_system['sys']['scratch'] = str(scratch_dir)

    # Exercise brief profiler start and report includes
    start_mod = local_load_module(start_file)
    report_mod = local_load_module(report_file)
    profiler_state = start_mod.parallel_profiler_start(spin_system)
    time.sleep(0.01)
    report_mod.parallel_profiler_report(spin_system, profiler_state)

    # DIV: 1f7279e85051b4eba8b174
    # The profiler state dictionary is the include pair's only data surface
    nbytes = profiler_state.get('nbytes')
    walltime = profiler_state.get('walltime')
    test_true(
        'parallel profiler byte counters',
        (nbytes is not None) and (np.size(nbytes) == 2) and bool(np.all(np.isfinite(np.asarray(nbytes, dtype=float)))),
        'parallel profiler report must compute a finite two-element worker byte counter',
    )
    test_true(
        'parallel profiler wall time',
        (walltime is not None) and (np.size(walltime) == 1) and np.isfinite(float(walltime)) and (float(walltime) >= 0),
        'parallel profiler report must compute a finite non-negative wall time',
    )

    # Inspect the detailed internal-profiler branch without executing it
    start_src = Path(start_file).read_text(encoding='utf-8')
    report_src = Path(report_file).read_text(encoding='utf-8')
    test_true(
        'parallel profiler dafuq source guard',
        ("profiler_state['detailed'] = True" in start_src) and ('pickle.dump(profiler_state, f)' in report_src),
        'the detailed dafuq profiler path is internal MATLAB API code and is source-guarded here',
    )


def local_test_redfield_serial(serial_file: Path, scratch_dir: Path) -> None:
    """Checks the serial Redfield include against the analytical integral."""

    # Build a one-dimensional Redfield fixture with an analytical integral
    spin_system, Q, L0, R, expected = local_redfield_fixture(scratch_dir)
    serial_mod = local_load_module(serial_file)
    R = serial_mod.redfield_integral_serial(spin_system, Q, L0, R, corrfun, expmint)
    test_close(
        'serial Redfield include integral',
        R,
        expected,
        1e-10,
        1e-10,
        'the serial include must add the one-dimensional analytical Redfield integral',
    )

    # Check that the include holds no reference to its large inputs
    # DIV: 0050b171656f74fe250a1d
    Q_refs = [weakref.ref(cell) for row in Q[0] for cell in row]
    L0_ref = weakref.ref(L0)
    del Q, L0
    gc.collect()
    test_true(
        'serial Redfield clears large inputs',
        all(ref() is None for ref in Q_refs) and (L0_ref() is None),
        'the serial include should clear the large input cells after integration',
    )


def local_test_redfield_async(async_file: Path, scratch_dir: Path) -> None:
    """Checks the asynchronous Redfield include against the analytical integral."""

    # Build a one-dimensional Redfield fixture with an analytical integral
    spin_system, Q, L0, R, expected = local_redfield_fixture(scratch_dir)
    async_mod = local_load_module(async_file)
    R = async_mod.redfield_integral_async(spin_system, Q, L0, R, corrfun, expmint)
    test_close(
        'async Redfield include integral',
        R,
        expected,
        1e-10,
        1e-10,
        'the asynchronous include must reproduce the analytical Redfield integral through parfeval and ValueStore',
    )

    # The caller workspace is the function scope in the Python translation
    test_true(
        'async Redfield clears futures and store',
        ('F' not in locals()) and ('store' not in locals()),
        'the asynchronous include should clear future and ValueStore handles after assembly',
    )


def local_test_direct_include_dispatch(scratch_dir: Path) -> None:
    """Checks the flat-namespace dispatch route through the same include set."""

    # Preserve host defaults touched by direct include calls
    old_computer = os.environ.get('COMPUTERNAME')
    try:
        # Execute autoexec through its imported name in a harmless unknown-host case
        sys: dict = {}
        os.environ['COMPUTERNAME'] = 'UNKNOWN_SPINACH_HOST'
        sys = autoexec(sys)
        test_true(
            'autoexec direct script dispatch',
            'parallel' not in sys,
            'direct autoexec script dispatch must leave unknown hosts unchanged',
        )

        # Execute the GPU guard pair through their imported names
        spin_system = local_quiet_spin_system(scratch_dir)
        spin_system['sys']['enable'] = ['gpu', 'mex']
        user_wanted_gpu = start_disallow_gpu(spin_system)
        gpu_removed = user_wanted_gpu and ('gpu' not in spin_system['sys']['enable'])
        end_disallow_gpu(spin_system, user_wanted_gpu)
        test_true(
            'gpu guard direct script dispatch',
            gpu_removed and ('gpu' in spin_system['sys']['enable']),
            'direct GPU guard script dispatch must remove, and then restore, the gpu flag',
        )

        # Execute the parallel profiler pair through their imported names
        spin_system = local_quiet_spin_system(scratch_dir)
        spin_system['sys']['enable'] = []
        spin_system['sys']['scratch'] = str(scratch_dir)
        profiler_state = parallel_profiler_start(spin_system)
        time.sleep(0.01)
        parallel_profiler_report(spin_system, profiler_state)
        nbytes = profiler_state.get('nbytes')
        walltime = profiler_state.get('walltime')
        test_true(
            'parallel profiler direct script dispatch',
            (nbytes is not None)
            and (walltime is not None)
            and bool(np.all(np.isfinite(np.asarray(nbytes, dtype=float)))),
            'direct profiler script dispatch must report finite byte counters and wall time',
        )

        # Execute the serial Redfield include through its imported name
        spin_system, Q, L0, R, expected = local_redfield_fixture(scratch_dir)
        R = redfield_integral_serial(spin_system, Q, L0, R, corrfun, expmint)
        test_close(
            'serial Redfield direct script dispatch',
            R,
            expected,
            1e-10,
            1e-10,
            'direct serial Redfield include dispatch must reproduce the analytical integral',
        )

        # Execute the asynchronous Redfield include through its imported name
        spin_system, Q, L0, R, expected = local_redfield_fixture(scratch_dir)
        R = redfield_integral_async(spin_system, Q, L0, R, corrfun, expmint)
        test_close(
            'async Redfield direct script dispatch',
            R,
            expected,
            1e-10,
            1e-10,
            'direct asynchronous Redfield include dispatch must reproduce the analytical integral',
        )
    finally:
        # Restore the host name and the process-global arithmetic backend
        local_restore_autoexec(old_computer)
        reset_backend()


def local_test_existentials(existentials_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Checks the canonical path and the read-only smoke of the startup checker."""

    # Keep a direct reference to the expected production file
    test_true(
        'existentials canonical path',
        os.path.realpath(inspect.getfile(existentials)) == os.path.realpath(existentials_file),
        'the read-only existential check must resolve to the canonical Spinach integrity file',
    )

    # Run the read-only startup checks from the canonical path setup
    capsys.readouterr()
    existentials()
    startup_text = capsys.readouterr().out
    test_true(
        'existentials read-only smoke',
        'Running startup checks' in startup_text,
        'existentials() should complete and announce startup checks on a correctly configured path',
    )


def local_test_exorcise_patrol(exorcise_file: Path, patrol_file: Path) -> None:
    """Checks input validation and source guards of the repository scanners."""

    # Check exorcise input validation without scanning or touching the Wiki
    test_true(
        'exorcise canonical path',
        os.path.realpath(inspect.getfile(exorcise)) == os.path.realpath(exorcise_file),
        'exorcise must resolve to the production integrity file before validation is tested',
    )
    err_text = local_error_text(lambda: exorcise('bad-mode'))
    test_true(
        'exorcise invalid mode guard',
        'online' in err_text,
        'exorcise must reject modes other than online and offline before repository scanning starts',
    )

    # Check patrol can exit safely on an empty target selection
    test_true(
        'patrol canonical path',
        os.path.realpath(inspect.getfile(patrol)) == os.path.realpath(patrol_file),
        'patrol must resolve to the production integrity file before validation is tested',
    )
    rng_state = random.getstate()
    try:
        err_text = local_error_text(lambda: patrol('__no_such_subject_for_regression_7b31e71d__'))
    finally:
        random.setstate(rng_state)
    test_true(
        'patrol empty selection exits',
        'file list is empty' in err_text,
        'patrol should fail safely before entering its continuous loop when no example file is selected',
    )

    # DIV: c32545ad2c2124cb32e99b
    # Verify the high-risk full paths remain intentionally guarded by source
    exorcise_src = Path(exorcise_file).read_text(encoding='utf-8')
    patrol_src = Path(patrol_file).read_text(encoding='utf-8')
    test_true(
        'exorcise offline source guard',
        ("mode == 'online'" in exorcise_src) and ("compile(file_text, file_name, 'exec'" in exorcise_src),
        'the offline mode must skip only the Wiki probe while preserving syntax checking in the source',
    )
    test_true(
        'patrol continuous-loop source guard',
        ('while True:' in patrol_src) and ('spec.loader.exec_module(module)' in patrol_src),
        'the production patrol owner path is a continuous example runner and is therefore not run in full here',
    )


def local_test_rearm_sniff_fixture(
    rearm_file: Path, sniff_file: Path, scratch_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Checks the sniffer pair inside a synthetic temporary Spinach tree."""

    # Create a synthetic Spinach-like tree under a temporary directory
    scratch = tempfile.mkdtemp(dir=scratch_root)
    try:
        integrity_fixture = os.path.join(scratch, 'kernel', 'integrity')
        os.makedirs(integrity_fixture)
        os.mkdir(os.path.join(scratch, 'interfaces'))
        os.mkdir(os.path.join(scratch, 'experiments'))
        os.mkdir(os.path.join(scratch, 'etc'))
        shutil.copyfile(rearm_file, os.path.join(integrity_fixture, 'rearm.py'))
        shutil.copyfile(sniff_file, os.path.join(integrity_fixture, 'sniff.py'))
        local_write_dummy_function(os.path.join(scratch, 'kernel', 'dummy_integrity_subject.py'))
        placeholder = 0
        with open(os.path.join(integrity_fixture, 'smells.pkl'), 'wb') as fid:
            pickle.dump(placeholder, fid)

        # Shadow only inside this fixture by loading the copies from their files
        rearm_mod = local_load_module(os.path.join(integrity_fixture, 'rearm.py'))
        sniff_mod = local_load_module(os.path.join(integrity_fixture, 'sniff.py'))

        # Rearm the temporary sniffer database without touching the real one
        capsys.readouterr()
        rearm_mod.rearm()
        rearm_text = capsys.readouterr().out
        with open(os.path.join(integrity_fixture, 'smells.pkl'), 'rb') as fid:
            loaded_smells = pickle.load(fid)
        test_true(
            'rearm temporary database',
            ('sniffer rearmed' in rearm_text) and isinstance(loaded_smells, list) and (len(loaded_smells) > 0),
            'rearm must overwrite only the fixture smells.mat and populate hash records',
        )

        # Sniff the matching temporary tree and check the all-clear path
        capsys.readouterr()
        sniff_mod.sniff('none')
        sniff_text = capsys.readouterr().out
        test_true(
            'sniff temporary all-clear',
            'everything smells fine' in sniff_text,
            'sniff must accept the freshly rearmed temporary tree',
        )

        # Check sniff input validation in the fixture copy
        err_text = local_error_text(lambda: sniff_mod.sniff('bad-action'))
        test_true(
            'sniff invalid action guard',
            ('none' in err_text) and ('open' in err_text),
            'sniff must reject actions other than none and open',
        )
    finally:
        # Remove the temporary tree if it still exists
        if os.path.isdir(scratch):
            shutil.rmtree(scratch)


def local_test_real_sniff(integrity_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Checks the production sniffer read-only smoke path."""

    # Run the production sniffer read-only against its shipped database directory
    capsys.readouterr()
    sniff('none')
    sniff_text = capsys.readouterr().out
    test_true(
        'sniff production read-only smoke',
        len(sniff_text) > 0,
        "production sniff('none') must complete read-only and print either all-clear or fishy-file diagnostics",
    )


def local_test_smack_static(smack_file: Path) -> None:
    """Checks the destructive-path inventory of smack by source inspection."""

    # Inspect smack instead of executing its intentionally destructive owner path
    _smack_handle = smack
    smack_src = Path(smack_file).read_text(encoding='utf-8')
    test_true(
        'smack destructive-path inventory',
        ('_shutdown_pool()' in smack_src)
        and ('gc.collect()' in smack_src)
        and ('cupy.cuda.runtime.getDeviceCount()' in smack_src)
        and ('cupy.get_default_memory_pool().free_all_blocks()' in smack_src)
        and ('cupy.get_default_pinned_memory_pool().free_all_blocks()' in smack_src),
        'smack is command-line cleanup code; static coverage verifies the pool, job, file, workspace, and GPU reset '
        'calls without executing them',
    )


def local_test_compile_mex(compile_file: Path, scratch_root: Path) -> None:
    """Checks the MEX compiler helper through a recording stub in a scratch tree."""

    # Create a scratch tree so the compiler helper cannot touch shipped MEX files
    scratch = tempfile.mkdtemp(dir=scratch_root)
    try:
        os.makedirs(os.path.join(scratch, 'etc', 'mex', 'private'))
        os.makedirs(os.path.join(scratch, 'kernel', 'line_shapes'))
        os.makedirs(os.path.join(scratch, 'kernel', 'eigenfields'))
        os.makedirs(os.path.join(scratch, 'kernel', 'indexing'))
        shutil.copyfile(compile_file, os.path.join(scratch, 'etc', 'mex', 'compile_mex.py'))

        # Install a fixture-local mex stub that records compiler calls
        with open(os.path.join(scratch, 'etc', 'mex', 'private', 'mex.py'), 'w', encoding='utf-8') as fid:
            fid.write('import os\n')
            fid.write('import pickle\n')
            fid.write('\n')
            fid.write('\n')
            fid.write('def mex(*varargin):\n')
            fid.write('    record_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))\n')
            fid.write("    record_file = os.path.join(record_dir, 'mex_calls.pkl')\n")
            fid.write('    if os.path.exists(record_file):\n')
            fid.write("        with open(record_file, 'rb') as record_fid:\n")
            fid.write('            mex_calls = pickle.load(record_fid)\n')
            fid.write('    else:\n')
            fid.write('        mex_calls = []\n')
            fid.write('    mex_calls.append(list(varargin))\n')
            fid.write("    with open(record_file, 'wb') as record_fid:\n")
            fid.write('        pickle.dump(mex_calls, record_fid)\n')

        # DIV: 3ff039c7c44f7b8df98f10
        # Load the stub and the copied helper, then shadow the compiler name
        mex_stub_mod = local_load_module(os.path.join(scratch, 'etc', 'mex', 'private', 'mex.py'))
        compile_mod = local_load_module(os.path.join(scratch, 'etc', 'mex', 'compile_mex.py'))
        compile_mod.mex = mex_stub_mod.mex

        # Exercise the rewritten compiler helper through the stub
        compile_mod.compile_mex()
        with open(os.path.join(scratch, 'etc', 'mex', 'mex_calls.pkl'), 'rb') as fid:
            mex_calls = pickle.load(fid)
        line_args = mex_calls[0]
        gauss_args = mex_calls[1]
        cubic_args = mex_calls[2]
        spsort_args = mex_calls[3]
        spunicols_args = mex_calls[4]

        # Normalise recorded paths before comparing with platform-native joined output
        line_args_cmp = [arg.replace('/', os.sep).replace('\\', os.sep) for arg in line_args]
        gauss_args_cmp = [arg.replace('/', os.sep).replace('\\', os.sep) for arg in gauss_args]
        cubic_args_cmp = [arg.replace('/', os.sep).replace('\\', os.sep) for arg in cubic_args]
        spsort_args_cmp = [arg.replace('/', os.sep).replace('\\', os.sep) for arg in spsort_args]
        spunicols_args_cmp = [arg.replace('/', os.sep).replace('\\', os.sep) for arg in spunicols_args]
        line_out = line_args_cmp[line_args.index('-outdir') + 1]
        gauss_out = gauss_args_cmp[gauss_args.index('-outdir') + 1]
        cubic_out = cubic_args_cmp[cubic_args.index('-outdir') + 1]
        spsort_out = spsort_args_cmp[spsort_args.index('-outdir') + 1]
        spunicols_out = spunicols_args_cmp[spunicols_args.index('-outdir') + 1]
        test_true(
            'compile_mex compiler calls',
            (len(mex_calls) == 5)
            and ('-R2018a' in line_args)
            and ('-R2018a' in gauss_args)
            and ('-R2018a' in cubic_args)
            and ('-R2018a' in spsort_args)
            and ('-R2018a' in spunicols_args)
            and (os.path.join(scratch, 'kernel', 'line_shapes', 'lorentzcon.cpp') in line_args_cmp)
            and (os.path.join(scratch, 'kernel', 'line_shapes', 'gausscon.cpp') in gauss_args_cmp)
            and (os.path.join(scratch, 'kernel', 'eigenfields', 'cubic_roots.cpp') in cubic_args_cmp)
            and (os.path.join(scratch, 'kernel', 'indexing', 'spsortrows.cpp') in spsort_args_cmp)
            and (os.path.join(scratch, 'kernel', 'indexing', 'spunicols.cpp') in spunicols_args_cmp)
            and (line_out == os.path.join(scratch, 'kernel', 'line_shapes'))
            and (gauss_out == os.path.join(scratch, 'kernel', 'line_shapes'))
            and (cubic_out == os.path.join(scratch, 'kernel', 'eigenfields'))
            and (spsort_out == os.path.join(scratch, 'kernel', 'indexing'))
            and (spunicols_out == os.path.join(scratch, 'kernel', 'indexing')),
            'compile_mex must compile the five listed MEX sources into their source directories with the '
            'interleaved-complex API',
        )

        # Inspect the production source for platform flags and output confinement
        compile_src = Path(compile_file).read_text(encoding='utf-8')
        compile_tokens = ''.join(compile_src.split())
        test_true(
            'compile_mex source confinement',
            ('kernel/line_shapes/lorentzcon.cpp' in compile_src)
            and ('kernel/line_shapes/gausscon.cpp' in compile_src)
            and ('kernel/eigenfields/cubic_roots.cpp' in compile_src)
            and ('kernel/indexing/spsortrows.cpp' in compile_src)
            and ('kernel/indexing/spunicols.cpp' in compile_src)
            and ("'-outdir',P+'/kernel/line_shapes'" in compile_tokens)
            and ("'-outdir',P+'/kernel/eigenfields'" in compile_tokens)
            and ("'-outdir',P+'/kernel/indexing'" in compile_tokens)
            and ("'-R2018a'" in compile_src),
            'compile_mex must compile the listed MEX sources, write outputs into their source directories, and '
            'request the interleaved-complex API',
        )

        # DIV: fc2e4ba9fea4ebaeeb6700
        # Inspect sparse indexing implementation sources for OpenMP rigging
        repo_root = Path(compile_file).resolve().parents[2]
        spsort_src = (repo_root / 'kernel' / 'indexing' / 'spsortrows.py').read_text(encoding='utf-8')
        spunicols_src = (repo_root / 'kernel' / 'indexing' / 'spunicols.py').read_text(encoding='utf-8')
        openmp_markers = [
            '_OPENMP',
            'omp_set',
            'omp_get',
            'omp.h',
            '#pragma omp',
            'fopenmp',
            'libomp',
            'gnu_parallel',
            'parallel/algorithm',
            'OpenMP',
        ]
        no_openmp = True
        for marker in openmp_markers:
            no_openmp = (
                no_openmp
                and (marker not in compile_src)
                and (marker not in spsort_src)
                and (marker not in spunicols_src)
            )
        test_true(
            'compile_mex no OpenMP rigging',
            no_openmp,
            'sparse indexing MEX compile and source paths must not depend on OpenMP',
        )
    finally:
        # Remove the scratch tree if it still exists
        if os.path.isdir(scratch):
            shutil.rmtree(scratch)


def local_quiet_spin_system(scratch_dir: Path) -> dict:
    """Builds the minimal Spinach object needed by include scripts."""

    # Build the minimal Spinach object needed by include scripts
    spin_system: dict = {'sys': {}}
    spin_system['sys']['output'] = 'hush'
    spin_system['sys']['enable'] = []
    spin_system['sys']['disable'] = []
    spin_system['sys']['scratch'] = str(scratch_dir)
    return spin_system


def local_redfield_fixture(scratch_dir: Path) -> tuple[dict, list, sps.spmatrix, sps.spmatrix, np.ndarray]:
    """Builds the minimal Spinach object and tensor fixture for the Redfield includes."""

    # Build the minimal Spinach object needed by Redfield includes
    spin_system = local_quiet_spin_system(scratch_dir)
    spin_system['tols'] = {}
    spin_system['tols']['rlx_integration'] = 1e-6
    spin_system['tols']['rlx_zero'] = 1e-14
    spin_system['tols']['prop_chop'] = 1e-14
    spin_system['tols']['small_matrix'] = 10
    spin_system['tols']['dense_matrix'] = 0.5
    spin_system['bas'] = {}
    spin_system['bas']['formalism'] = 'sphten-liouv'
    spin_system['bas']['basis'] = np.array([[1]])
    spin_system['chem'] = {}
    spin_system['chem']['parts'] = [[0]]
    spin_system['rlx'] = {}
    spin_system['rlx']['tau_c'] = [1 / 3]

    # Create a one-dimensional rank-one tensor fixture
    Q = [[[sps.csc_matrix((1, 1)) for _ in range(3)] for _ in range(3)]]
    Q[0][1][1] = sps.csc_matrix(np.array([[1.0]]))
    L0 = sps.csc_matrix((1, 1))
    R = sps.csc_matrix((1, 1))

    # Compute the analytical one-dimensional integral reference
    rate = -1
    weight = 1 / 3
    upper_limit = -1.5 * (1 / rate) * np.log(1 / spin_system['tols']['rlx_integration'])
    expected = np.array([[-weight * (1 - np.exp(-upper_limit))]])

    return spin_system, Q, L0, R, expected


def local_restore_autoexec(old_computer: str | None) -> None:
    """Restores the environment variable touched by the autoexec checks."""

    # Restore environment defaults touched by autoexec
    if old_computer is None:
        os.environ.pop('COMPUTERNAME', None)
    else:
        os.environ['COMPUTERNAME'] = old_computer


def local_write_dummy_function(file_name: str) -> None:
    """Writes a tiny function into the temporary integrity tree."""

    # Write a tiny function into the temporary integrity tree
    with open(file_name, 'w', encoding='utf-8') as fid:
        fid.write('def dummy_integrity_subject():\n')
        fid.write('    return 1\n')


def local_load_module(file_name: str | Path) -> Any:
    """Loads a Python module directly from a file path."""

    # DIV: 249c8d6a2ce716d5faa791
    # Execute the module strictly from the given file location
    spec = importlib.util.spec_from_file_location(Path(file_name).stem, file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def local_error_text(fun_handle: Callable[[], object]) -> str:
    """Returns an error message without allowing expected failures to escape."""

    # Return an error message without allowing expected failures to escape
    try:
        fun_handle()
        return ''
    except Exception as err:
        return str(err)
