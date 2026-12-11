"""Tests for examples/nmr_proteins/noesyhsqc_ubiquitin_deut.py (SCOPE31-PARTIAL).

`noesyhsqc_ubiquitin_deut.m` imports ubiquitin, deuterated at named positions, with a table of computed chemical shift
tensors and asks for zero-track elimination:

    options.pdb_mol=1;
    options.select='all';
    options.noshift='delete';
    options.csa_file='1D3Z.csa';
    options.deuterate={'HA','HB','HB1','HB2','HB3','HG','HG1','HG2','HG3',...
                       'HD','HD1','HD2','HD3','HE','HE1','HE2','HE3','HZ',...
                       'HZ1','HZ2','HZ3','HH','HH1','HH2','HH3'};
    [sys,inter]=protein('1D3Z.pdb','1D3Z.bmrb',options);
    ...
    sys.enable={'zte','prop_cache','greedy'};
    sys.disable={'asyredf'};

The example is `hours` tier, so it cannot run here as written. The tests run the
example's OWN text as far as its `create(sys,inter)`: `protein` is the real
function, recorded on its way in, and `create` records what it is handed and
stops the run. The expected values are transcribed from the `.m`, and the
tensors are compared with the shipped table as this module reads it.

Coverage: SCOPE31-PARTIAL -- what the example hands `protein()` and `create()`.
Nothing after `create()` runs, so the spectrum is not checked.
"""

from __future__ import annotations

import contextlib
import copy
import io
import os

import numpy as np
import pytest

from spintropy import protein
from spintropy.demodata import demodata_path
from spintropy.examples.nmr_proteins import noesyhsqc_ubiquitin_deut as module

# The options of noesyhsqc_ubiquitin_deut.m, in its order, with the table by its file name
# fmt: off
MATLAB_OPTIONS = {'pdb_mol': 1,
                  'select': 'all',
                  'noshift': 'delete',
                  'csa_file': '1D3Z.csa',
                  'deuterate': ['HA', 'HB', 'HB1', 'HB2', 'HB3', 'HG', 'HG1', 'HG2', 'HG3',
                                'HD', 'HD1', 'HD2', 'HD3', 'HE', 'HE1', 'HE2', 'HE3', 'HZ',
                                'HZ1', 'HZ2', 'HZ3', 'HH', 'HH1', 'HH2', 'HH3']}
# fmt: on

# The live `sys.enable` of noesyhsqc_ubiquitin_deut.m
MATLAB_ENABLE = ['zte', 'prop_cache', 'greedy']

# The number of atoms in the table, one block of four lines each after five comment lines
TABLE_ATOMS = 1231


class _CreateReached(Exception):
    """Raised by the recording create(), so that nothing after it runs."""


def _table_tensors(table_file: str) -> list:
    """The tensors of a shift tensor table: five comment lines, then blocks of one atom line and three rows."""
    with open(table_file, encoding='utf-8') as handle:
        rows = handle.read().splitlines()[5:]
    return [
        np.array([[float(field) for field in row.split()] for row in rows[first + 1 : first + 4]])
        for first in range(0, len(rows), 4)
    ]


@pytest.fixture(scope='module')
def recorded():
    """Run the example up to its create(), recording what protein() and create() are handed."""
    seen: dict = {}

    def recording_protein(pdb_file, bmrb_file, options):
        seen['protein'] = {'pdb_file': pdb_file, 'bmrb_file': bmrb_file, 'options': copy.deepcopy(options)}
        return protein(pdb_file, bmrb_file, options)

    def recording_create(system_input, interactions):
        seen['create'] = {'sys': copy.deepcopy(system_input), 'inter': copy.deepcopy(interactions)}
        raise _CreateReached

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'protein', recording_protein)
        patch.setattr(module, 'create', recording_create)
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(_CreateReached):
            module.noesyhsqc_ubiquitin_deut()

    return seen


def test_protein_is_handed_the_structure_and_the_shifts_of_the_m(recorded):
    """`protein('1D3Z.pdb','1D3Z.bmrb',options)`, each file the shipped one."""
    assert recorded['protein']['pdb_file'] == demodata_path('pdb', '1D3Z.pdb')
    assert recorded['protein']['bmrb_file'] == demodata_path('bmrb', '1D3Z.bmrb')


def test_protein_is_handed_the_options_of_the_m_in_its_order(recorded):
    """Field for field, with `csa_file` the shipped table of that name."""
    options = recorded['protein']['options']
    assert list(options) == list(MATLAB_OPTIONS)
    assert {**options, 'csa_file': os.path.basename(options['csa_file'])} == MATLAB_OPTIONS
    assert options['csa_file'] == demodata_path('csa', '1D3Z.csa')
    assert os.path.isfile(options['csa_file'])


def test_create_is_handed_the_enable_and_disable_lists_of_the_m(recorded):
    """`sys.enable={'zte','prop_cache','greedy'}` and `sys.disable={'asyredf'}`, switch for switch and in order."""
    assert recorded['create']['sys']['enable'] == MATLAB_ENABLE
    assert recorded['create']['sys']['disable'] == ['asyredf']


def test_create_is_handed_the_settings_of_the_m(recorded):
    """The magnet, the tolerances and the relaxation theory set between `protein` and `create`."""
    system_input, interactions = recorded['create']['sys'], recorded['create']['inter']
    assert system_input['magnet'] == 21.1356
    assert system_input['tols'] == {'inter_cutoff': 2.0, 'prox_cutoff': 4.0}
    assert interactions['relaxation'] == ['redfield', 't1_t2']
    assert interactions['rlx_keep'] == 'kite'
    assert interactions['equilibrium'] == 'zero'
    assert interactions['tau_c'] == [1e-8]


def test_the_deuterons_and_no_other_spin_take_the_extra_relaxation_rates(recorded):
    """`num2cell(100*strcmp('2H',sys.isotopes))` for both rates, on a system that has deuterons and other spins."""
    system_input, interactions = recorded['create']['sys'], recorded['create']['inter']
    deuterons = [isotope == '2H' for isotope in system_input['isotopes']]
    assert any(deuterons) and not all(deuterons)
    assert interactions['r1_rates'] == [100 if deuteron else 0 for deuteron in deuterons]
    assert interactions['r2_rates'] == [100 if deuteron else 0 for deuteron in deuterons]


def test_every_spin_handed_to_create_carries_a_tensor_of_the_table(recorded):
    """With the table named, each atom's anisotropy is one of its blocks; the estimator gives most atoms none."""
    table = _table_tensors(demodata_path('csa', '1D3Z.csa'))
    assert len(table) == TABLE_ATOMS
    blocks = {tensor.tobytes() for tensor in table}
    tensors = recorded['create']['inter']['zeeman']['matrix']
    assert len(tensors) == len(recorded['create']['sys']['isotopes']) > TABLE_ATOMS // 2
    assert all(tensor is not None and np.asarray(tensor, dtype=float).tobytes() in blocks for tensor in tensors)
