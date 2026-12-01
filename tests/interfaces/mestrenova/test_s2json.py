"""Parity tests for interfaces/mestrenova/s2json.py.

`s2json.m` is four lines of work: check the inputs, assemble
`spinach.{sys,inter,parameters,fid}`, and hand the lot to `savejson`, and
s2json does the same. The complex FID therefore comes out in JData form,
byte-identical to MATLAB, which is the schema MestReNova accepts.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from _reference import load_reference
from spintropy.interfaces.jsonlab_1_5.loadjson import loadjson
from spintropy.interfaces.mestrenova.s2json import s2json

SYS = {'magnet': 14.1, 'isotopes': ['1H', '13C']}
INTER = {'zeeman': {'scalar': [1.5, 2.5]}, 'coupling': {'scalar': [[0, 140], [0, 0]]}}
PARAMETERS = {'spins': ['1H'], 'sweep': 5000, 'npoints': 8}


def _fid():
    n = np.arange(1, 9)
    return (n * np.exp(-1j * n / 3)).reshape(-1, 1)


@pytest.fixture
def written(tmp_path):
    target = tmp_path / 'export.json'
    s2json(str(target), SYS, INTER, PARAMETERS, _fid())
    return target


class TestItMatchesMatlab:
    def test_the_file_is_byte_identical_to_savejson_in_matlab(self, written):
        """The golden is savejson('spinach', <this structure>) run on R2025b."""
        assert written.read_text() == load_reference('jsonlab_reference')['s2json_payload']

    def test_the_states_quadrature_form_matches_too(self, tmp_path):
        """fid as a struct of cos/sin matrices, per the .m's Notes block."""
        target = tmp_path / 'states.json'
        fid = {
            'cos': np.arange(1, 7).reshape(3, 2, order='F') + 0.5j,
            'sin': np.arange(6, 0, -1).reshape(3, 2, order='F') - 0.25j,
        }
        s2json(str(target), SYS, INTER, PARAMETERS, fid)
        assert target.read_text() == load_reference('jsonlab_reference')['s2json_states']

    def test_a_1d_fid_is_written_as_matlabs_column(self, tmp_path):
        """acquire returns a 1-D array here and an Nx1 column in MATLAB, so the file is the column's."""
        target = tmp_path / 'one_dimensional.json'
        s2json(str(target), SYS, INTER, PARAMETERS, _fid().reshape(-1))
        text = target.read_text()
        assert '"_ArraySize_": [8,1],' in text
        assert text == load_reference('jsonlab_reference')['s2json_payload']

    def test_1d_states_quadrature_fids_are_columns_too(self, tmp_path):
        target = tmp_path / 'states_one_dimensional.json'
        s2json(str(target), SYS, INTER, PARAMETERS, {'cos': _fid().reshape(-1), 'sin': _fid().reshape(-1)})
        assert target.read_text().count('"_ArraySize_": [8,1],') == 2

    def test_a_row_stays_a_row(self, tmp_path):
        """MATLAB R2025b's s2json writes [1,8] for a 1x8 FID, and the data as for the column."""
        target = tmp_path / 'row.json'
        s2json(str(target), SYS, INTER, PARAMETERS, _fid().reshape(1, -1))
        text = target.read_text()
        assert '"_ArraySize_": [1,8],' in text
        assert text == load_reference('jsonlab_reference')['s2json_payload'].replace('[8,1]', '[1,8]')

    def test_the_caller_keeps_its_arrays(self, tmp_path):
        fid = _fid().reshape(-1)
        states = {'cos': fid, 'sin': fid}
        s2json(str(tmp_path / 'kept.json'), SYS, INTER, PARAMETERS, states)
        assert fid.ndim == 1
        assert states['cos'] is fid


SMALL_HEAD = (
    '{\n\t"spinach": {\n\t\t"sys": {\n\t\t\t"magnet": 14.1\n\t\t},\n\t\t"inter": {\n\t\t\t"zeeman": {\n'
    '\t\t\t\t"scalar": 1.5\n\t\t\t}\n\t\t},\n\t\t"parameters": {\n\t\t\t"sweep": 5000\n\t\t},\n'
)
SMALL_SYS = {'magnet': 14.1}
SMALL_INTER = {'zeeman': {'scalar': 1.5}}
SMALL_PARAMETERS = {'sweep': 5000.0}


class TestWhatMatlabWritesForAColumn:
    """Each file is what MATLAB R2025b's s2json.m wrote for the column a 1-D array here stands for."""

    def _written(self, tmp_path, fid):
        target = tmp_path / 'fid.json'
        s2json(str(target), SMALL_SYS, SMALL_INTER, SMALL_PARAMETERS, fid)
        return target.read_text()

    def test_a_real_fid(self, tmp_path):
        """s2json(...,[1.5;2;-3]): a real array has no _ArraySize_, so only the nesting shows the column."""
        expected = SMALL_HEAD + '\t\t"fid": [\n\t\t\t[1.5],\n\t\t\t[2],\n\t\t\t[-3]\n\t\t]\n\t}\n}\n'
        assert self._written(tmp_path, np.array([1.5, 2.0, -3.0])) == expected

    def test_one_point(self, tmp_path):
        """s2json(...,1+2i)."""
        expected = SMALL_HEAD + (
            '\t\t"fid": {\n\t\t\t"_ArrayType_": "double",\n\t\t\t"_ArraySize_": [1,1],\n'
            '\t\t\t"_ArrayIsComplex_": 1,\n\t\t\t"_ArrayData_": [1,2]\n\t\t}\n\t}\n}\n'
        )
        assert self._written(tmp_path, np.array([1 + 2j])) == expected

    def test_a_states_pair_of_one_complex_and_one_real(self, tmp_path):
        """s2json(...,struct('cos',[1.5+1i;2],'sin',[1;2]))."""
        expected = SMALL_HEAD + (
            '\t\t"fid": {\n\t\t\t"cos": {\n\t\t\t\t"_ArrayType_": "double",\n\t\t\t\t"_ArraySize_": [2,1],\n'
            '\t\t\t\t"_ArrayIsComplex_": 1,\n\t\t\t\t"_ArrayData_": [\n\t\t\t\t\t[1.5,1],\n\t\t\t\t\t[2,0]\n'
            '\t\t\t\t]\n\t\t\t},\n\t\t\t"sin": [\n\t\t\t\t[1],\n\t\t\t\t[2]\n\t\t\t]\n\t\t}\n\t}\n}\n'
        )
        fid = {'cos': np.array([1.5 + 1j, 2.0]), 'sin': np.array([1.0, 2.0])}
        assert self._written(tmp_path, fid) == expected


class TestTheSchema:
    def test_the_fid_is_jdata_not_a_real_imag_pair(self, written):
        """The complex FID is written as a JData object, not as a real and an imaginary list."""
        text = written.read_text()
        assert '"real"' not in text and '"imag"' not in text
        assert '"_ArrayIsComplex_": 1' in text

    def test_the_root_object_is_named_spinach(self, written):
        assert json.loads(written.read_text()).keys() == {'spinach'}

    def test_all_four_structures_are_present(self, written):
        payload = json.loads(written.read_text())['spinach']
        assert set(payload) == {'sys', 'inter', 'parameters', 'fid'}

    def test_the_fid_survives_a_round_trip(self, written):
        back = loadjson(str(written))['spinach']['fid']
        assert np.allclose(back, _fid())
        assert back.shape == _fid().shape


class TestGrumble:
    """The .m rejects each of these, and so does s2json."""

    @pytest.mark.parametrize(
        'bad, message',
        [
            ({'file_name': 1}, 'file_name'),
            ({'sys': 'no'}, 'sys'),
            ({'inter': 'no'}, 'inter'),
            ({'parameters': 'no'}, 'parameters'),
            ({'fid': 'no'}, 'fid'),
        ],
    )
    def test_it_refuses_a_malformed_input(self, tmp_path, bad, message):
        call = {
            'file_name': str(tmp_path / 'x.json'),
            'sys': SYS,
            'inter': INTER,
            'parameters': PARAMETERS,
            'fid': _fid(),
        }
        call.update(bad)
        with pytest.raises(ValueError, match=message):
            s2json(call['file_name'], call['sys'], call['inter'], call['parameters'], call['fid'])

    def test_a_dict_fid_is_accepted(self, tmp_path):
        """isstruct(fid) is explicitly allowed by the .m's grumble."""
        target = tmp_path / 'ok.json'
        s2json(str(target), SYS, INTER, PARAMETERS, {'cos': _fid(), 'sin': _fid()})
        assert target.exists()
