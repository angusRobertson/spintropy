"""Contract tests for examples/nmr_paramag/calbindin/tm_1igv_distr_fit.py.

The example refines an unpaired electron density by four ipcs() solves on
grids of 64, 128, 256 and 384 points a side, which take longer than twelve
hours, and then fits an effective susceptibility tensor with chi_eff(). The
Spinach original prints that refined tensor, chi, after overwriting the chi it
loaded from tm_1igv_chi_eff.mat. The parity harness compares the refined chi
with MATLAB's, so these tests pin that the example hands spinach_capture() the
tensor chi_eff() returned, and not the one it loaded, under the name chi, once.

The solves are replaced by stand-ins in the example's own namespace, so the
whole function body runs in milliseconds:

- ipcs returns a cube and ranges tagged with the grid edge it was asked for,
  so the refinement order and the guess hand-over can be checked;
- chi_eff returns a sentinel 3x3 tensor that differs from the loaded one, so a
  capture placed before the refinement, or of the loaded tensor, fails;
- spinach_capture is a recorder, so the call is counted and its keys are read.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import pathlib

import numpy as np
import scipy.io as sio

from spintropy.demodata import demodata_path

import spintropy.examples.nmr_paramag.calbindin.tm_1igv_distr_fit as example_module

# A tensor chi_eff() cannot return on its own, so only a pass-through matches it
SENTINEL_CHI = np.arange(9.0).reshape(3, 3) + 0.5


def _run_with_stand_ins(monkeypatch, tmp_path):
    """Run the example with ipcs, chi_eff and spinach_capture replaced, from a folder of its own."""

    # The example saves by a bare name, as the original does, so it runs from here
    monkeypatch.chdir(tmp_path)

    # Calls seen by each stand-in, in order
    ipcs_calls = []
    chi_eff_calls = []
    capture_calls = []

    # ipcs stand-in: a cube and ranges tagged by the grid edge requested
    def fake_ipcs(parameters, grid_edge, lam):
        ipcs_calls.append((grid_edge, lam, parameters.get('guess'), parameters['chi']))
        return (f'cube_{grid_edge}', f'ranges_{grid_edge}', None, 0.0, None, 0.0)

    # chi_eff stand-in: record its inputs, return the sentinel tensor
    def fake_chi_eff(source_cube, ranges, xyz, expt_pcs):
        chi_eff_calls.append((source_cube, ranges))
        return SENTINEL_CHI.copy(), None

    # Capture stand-in: record every call's keyword arguments
    def fake_capture(**outputs):
        capture_calls.append(outputs)

    # Install the stand-ins where the example looks them up
    monkeypatch.setattr(example_module, 'ipcs', fake_ipcs)
    monkeypatch.setattr(example_module, 'chi_eff', fake_chi_eff)
    monkeypatch.setattr(example_module, 'spinach_capture', fake_capture, raising=False)

    # Run the whole example body
    example_module.tm_1igv_distr_fit()
    return ipcs_calls, chi_eff_calls, capture_calls


def test_the_sentinel_differs_from_the_loaded_tensor():
    """The shipped input chi is not the sentinel, so the tests can tell them apart."""

    # Read the tensor the example loads before refining it
    loaded_chi = sio.loadmat(demodata_path('mat', 'tm_1igv_chi_eff.mat'))['chi']

    # A 3x3 tensor that is not the sentinel
    assert loaded_chi.shape == (3, 3)
    assert not np.array_equal(loaded_chi, SENTINEL_CHI)


def test_the_refined_tensor_is_saved_in_the_working_folder(monkeypatch, tmp_path):
    """The file the original's save() leaves holds chi_eff()'s answer under the name chi."""

    # Run the example with the expensive calls stood in
    _run_with_stand_ins(monkeypatch, tmp_path)

    # Only the saved file appears, and load(...,'chi') would find the refined tensor in it
    assert [entry.name for entry in tmp_path.iterdir()] == ['tm_1igv_chi_eff.mat']
    saved = sio.loadmat(tmp_path / 'tm_1igv_chi_eff.mat')
    np.testing.assert_array_equal(saved['chi'], SENTINEL_CHI)


def test_a_file_left_in_the_working_folder_is_replaced_and_never_read(monkeypatch, tmp_path):
    """A second run overwrites the first's file, as save() does, and still starts from the package's tensor."""

    # What an earlier run left, which is neither the shipped tensor nor the refined one
    left_behind = -np.eye(3)
    sio.savemat(tmp_path / 'tm_1igv_chi_eff.mat', {'chi': left_behind})

    # Every solve is handed the shipped tensor
    ipcs_calls, _, _ = _run_with_stand_ins(monkeypatch, tmp_path)
    shipped = sio.loadmat(demodata_path('mat', 'tm_1igv_chi_eff.mat'))['chi']
    for call in ipcs_calls:
        np.testing.assert_array_equal(call[3], shipped)

    # The file holds one 3 x 3 real variable named chi, as MATLAB's save and load read it, and it is the refined one
    assert sio.whosmat(tmp_path / 'tm_1igv_chi_eff.mat') == [('chi', (3, 3), 'double')]
    np.testing.assert_array_equal(sio.loadmat(tmp_path / 'tm_1igv_chi_eff.mat')['chi'], SENTINEL_CHI)


def test_the_shipped_tensor_is_not_overwritten(monkeypatch, tmp_path):
    """The save goes to the working folder, and the demodata file stays as it shipped."""

    # The bytes the example loads from the package
    shipped = pathlib.Path(demodata_path('mat', 'tm_1igv_chi_eff.mat'))
    before = shipped.read_bytes()

    # Run the example with the expensive calls stood in
    _run_with_stand_ins(monkeypatch, tmp_path)

    # The package's file is byte for byte what it was
    assert shipped.read_bytes() == before


def test_the_capture_records_the_refined_tensor_as_chi(monkeypatch, tmp_path):
    """spinach_capture(chi=chi) is called once, with what chi_eff() returned."""

    # Run the example with the expensive calls stood in
    _, _, capture_calls = _run_with_stand_ins(monkeypatch, tmp_path)

    # One call, one key, and the key is the .m's variable name
    assert len(capture_calls) == 1, f'expected one capture call, saw {len(capture_calls)}'
    assert set(capture_calls[0]) == {'chi'}

    # The captured value is the refined tensor, not the loaded one
    np.testing.assert_array_equal(capture_calls[0]['chi'], SENTINEL_CHI)


def test_the_capture_follows_the_whole_refinement(monkeypatch, tmp_path):
    """The capture comes after the four solves and the chi_eff() fit."""

    # Run the example with the expensive calls stood in
    ipcs_calls, chi_eff_calls, capture_calls = _run_with_stand_ins(monkeypatch, tmp_path)

    # Four solves on the .m's grid edges, each seeded with the previous cube
    assert [call[0] for call in ipcs_calls] == [64, 128, 256, 384]
    assert [call[1] for call in ipcs_calls] == [0.34] * 4
    assert [call[2] for call in ipcs_calls] == [None, 'cube_64', 'cube_128', 'cube_256']

    # chi_eff() fitted the last cube on its own ranges
    assert chi_eff_calls == [('cube_384', 'ranges_384')]

    # And the capture holds that fit's answer
    assert len(capture_calls) == 1
    np.testing.assert_array_equal(capture_calls[0]['chi'], SENTINEL_CHI)
