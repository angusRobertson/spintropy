"""Tests for interfaces/spinxml/x2spinach.py: guards, accumulation, spin-rotation units, cleared temporaries.

The behaviours pinned:

- Each particle is classified with iselectron() and isnucleus() before the kind
  switch, and every particle guard reads those flags. So the bare 'E' electron
  the schema allows (isotope_name, '...|E|E[1-9][0-9]*') is accepted at the
  gtensor, zfs and exchange sites, where a pattern such as ^E\\d, which needs a
  digit after the E, would reject it. The nucleus guards on shielding, shift,
  quadrupolar, jcoupling and spinrotation, and the one-electron-one-nucleus
  guard on hfc, refuse a particle of the wrong class.
- jcoupling and exchange add into inter.coupling.matrix{a,b}, as hfc and
  dipolar do, so a J or exchange record keeps any earlier record for the same
  ordered pair.

Every expected value and message below is the live x2spinach.m's own arithmetic
and text on the fixture, and was read back from x2spinach.m under MATLAB R2026a
on the same SpinXML bytes, the CASES table written out one file per case. The
orientation is the identity and every sum is of integers well inside 2**53, so
the comparisons are exact to rtol=1e-15.

Two more behaviours of the live .m are pinned at the end, each read back from
x2spinach.m under MATLAB R2025b on the same SpinXML bytes. Spin-rotation takes
four units. And the .m clears each record's temporaries, so a record that omits
a required attribute cannot inherit the previous record's value; a tensor grows
with zeros element by element, and a 1x1 one multiplies as a scalar.

Coverage: SCOPE31-PARTIAL -- the particle-class guards, pair accumulation, the
spin-rotation units and the cleared temporaries. The other unit switches, the
shielding-to-shift conversion, the id checks and _grumble are not covered.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from spintropy import x2spinach

# The repository scratch tier; pytest's tmp_path resolves under /tmp, which is forbidden here
_SCRATCH_ROOT = Path(__file__).resolve().parents[3] / 'tmp'


@pytest.fixture
def xml_dir():
    """A fresh directory under tmp/ for one test's SpinXML files."""
    _SCRATCH_ROOT.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='x2spinach-', dir=_SCRATCH_ROOT))
    yield scratch
    shutil.rmtree(scratch, ignore_errors=True)


def scalar(iso):
    """An isotropic interaction body."""
    return f'<scalar iso="{iso}"/>'


def tensor(matrix):
    """A full Cartesian interaction body, element by element."""
    names = (('xx', 'xy', 'xz'), ('yx', 'yy', 'yz'), ('zx', 'zy', 'zz'))
    attrs = ' '.join(f'{names[r][c]}="{matrix[r][c]}"' for r in range(3) for c in range(3))
    return f'<tensor {attrs}/>'


def interaction(inter_id, kind, units, spin_a, body, spin_b=None):
    """One <interaction> record."""
    pair = f' spin_a="{spin_a}"' + ('' if spin_b is None else f' spin_b="{spin_b}"')
    return f'<interaction kind="{kind}" id="{inter_id}" units="{units}"{pair}>{body}</interaction>'


def spinxml(isotopes, records):
    """A SpinXML document whose spins are numbered from 1 in the order given."""
    lines = ['<?xml version="1.0" encoding="utf-8"?>', '<spin_system>']
    lines += [f'  <spin id="{n + 1}" isotope="{isotope}"/>' for n, isotope in enumerate(isotopes)]
    lines += ['  ' + record for record in records]
    lines.append('</spin_system>')
    return '\n'.join(lines) + '\n'


# Traceless axial tensors for the dipolar, quadrupolar and ZFS records
AXIAL = [[-1, 0, 0], [0, -1, 0], [0, 0, 2]]
DIPOLAR_HZ = [[-1000, 0, 0], [0, -1000, 0], [0, 0, 2000]]
J_ANISO = [[0, 5, 0], [5, 0, 0], [0, 0, 0]]

# Every fixture, keyed by name: (isotopes, interaction records)
# fmt: off
CASES = {
    # the bare 'E' electron at the gtensor, exchange and zfs sites
    'gtensor_bare_e':            (['E'],         [interaction(1, 'gtensor', 'bohr', 1, scalar(2.0023))]),
    'gtensor_numbered_e':        (['E2'],        [interaction(1, 'gtensor', 'bohr', 1, scalar(2.0023))]),
    'gtensor_nucleus':           (['1H'],        [interaction(1, 'gtensor', 'bohr', 1, scalar(2.0023))]),
    'exchange_bare_e':           (['E', 'E'],    [interaction(1, 'exchange', 'MHz', 1, scalar(5), 2)]),
    'exchange_electron_nucleus': (['E', '1H'],   [interaction(1, 'exchange', 'MHz', 1, scalar(5), 2)]),
    'zfs_bare_e':                (['E'],         [interaction(1, 'zfs', 'MHz', 1, tensor(AXIAL))]),
    # the nucleus and electron-nucleus guards
    'hfc_electron_nucleus':      (['E', '1H'],   [interaction(1, 'hfc', 'MHz', 1, scalar(1.5), 2)]),
    'hfc_nucleus_electron':      (['1H', 'E'],   [interaction(1, 'hfc', 'MHz', 1, scalar(1.5), 2)]),
    'hfc_two_nuclei':            (['1H', '13C'], [interaction(1, 'hfc', 'MHz', 1, scalar(1.5), 2)]),
    'hfc_two_electrons':         (['E', 'E2'],   [interaction(1, 'hfc', 'MHz', 1, scalar(1.5), 2)]),
    'shielding_electron':        (['E'],         [interaction(1, 'shielding', 'ppm', 1, scalar(30))]),
    'shift_electron':            (['E'],         [interaction(1, 'shift', 'ppm', 1, scalar(5))]),
    'quadrupolar_electron':      (['E3'],        [interaction(1, 'quadrupolar', 'MHz', 1, tensor(AXIAL))]),
    'jcoupling_electron':        (['E', '1H'],   [interaction(1, 'jcoupling', 'Hz', 1, scalar(10), 2)]),
    'spinrotation_electron':     (['E'],         [interaction(1, 'spinrotation', 'Hz', 1, scalar(1))]),
    # J and exchange accumulate into the pair slot
    'dipolar_then_j':            (['1H', '13C'], [interaction(1, 'dipolar', 'Hz', 1, tensor(DIPOLAR_HZ), 2),
                                                  interaction(2, 'jcoupling', 'Hz', 1, scalar(140), 2)]),
    'j_then_dipolar':            (['1H', '13C'], [interaction(1, 'jcoupling', 'Hz', 1, scalar(140), 2),
                                                  interaction(2, 'dipolar', 'Hz', 1, tensor(DIPOLAR_HZ), 2)]),
    'j_then_j':                  (['1H', '13C'], [interaction(1, 'jcoupling', 'Hz', 1, scalar(140), 2),
                                                  interaction(2, 'jcoupling', 'Hz', 1, tensor(J_ANISO), 2)]),
    'dipolar_then_exchange':     (['E2', 'E2'],  [interaction(1, 'dipolar', 'kHz', 1, tensor(AXIAL), 2),
                                                  interaction(2, 'exchange', 'MHz', 1, scalar(5), 2)]),
    'exchange_then_exchange':    (['E2', 'E2'],  [interaction(1, 'exchange', 'MHz', 1, scalar(5), 2),
                                                  interaction(2, 'exchange', 'GHz', 1, scalar(2), 2)]),
}
# fmt: on


def run_case(xml_dir, name):
    """Write one fixture to disk and import it with no shielding references."""
    isotopes, records = CASES[name]
    path = xml_dir / f'{name}.xml'
    path.write_text(spinxml(isotopes, records))
    return x2spinach(str(path), [])


@pytest.mark.parametrize(
    'name, kind, index, expected',
    [
        # iselectron() is true for the bare 'E', so these two import
        ('gtensor_bare_e', 'zeeman', (0,), 2.0023 * np.eye(3)),
        ('exchange_bare_e', 'coupling', (0, 1), 5e6 * np.eye(3)),
        ('gtensor_numbered_e', 'zeeman', (0,), 2.0023 * np.eye(3)),
        # hfc is accepted with the electron on either side
        ('hfc_electron_nucleus', 'coupling', (0, 1), 1.5e6 * np.eye(3)),
        ('hfc_nucleus_electron', 'coupling', (0, 1), 1.5e6 * np.eye(3)),
        # diag(-1000,-1000,2000) + 140*eye(3), whichever record comes first
        ('dipolar_then_j', 'coupling', (0, 1), np.diag([-860.0, -860.0, 2140.0])),
        ('j_then_dipolar', 'coupling', (0, 1), np.diag([-860.0, -860.0, 2140.0])),
        # 140*eye(3) + [[0,5,0],[5,0,0],[0,0,0]]
        ('j_then_j', 'coupling', (0, 1), np.array([[140.0, 5.0, 0.0], [5.0, 140.0, 0.0], [0.0, 0.0, 140.0]])),
        # 1e3*diag(-1,-1,2) + 1e6*5*eye(3)
        ('dipolar_then_exchange', 'coupling', (0, 1), np.diag([4999000.0, 4999000.0, 5002000.0])),
        # 1e6*5*eye(3) + 1e9*2*eye(3)
        ('exchange_then_exchange', 'coupling', (0, 1), 2005000000.0 * np.eye(3)),
    ],
)
def test_record_is_imported_as_matlab_does(xml_dir, name, kind, index, expected):
    """The slot holds what x2spinach.m stores for the same file."""
    _, inter = run_case(xml_dir, name)
    stored = inter[kind]['matrix'][index[0]] if len(index) == 1 else inter[kind]['matrix'][index[0]][index[1]]
    np.testing.assert_allclose(stored, expected, rtol=1e-15, atol=0)


def test_accumulation_leaves_the_reverse_pair_slot_empty(xml_dir):
    """Accumulation is per ordered pair: records on (1,2) never touch (2,1)."""
    _, inter = run_case(xml_dir, 'dipolar_then_j')
    assert inter['coupling']['matrix'][1][0] is None


@pytest.mark.parametrize(
    'name, message',
    [
        # the electron guards, which read iselectron()
        ('gtensor_nucleus', 'g-tensor specified for something that is not an electron.'),
        ('exchange_electron_nucleus', 'exchange coupling specified for something that is not an electron.'),
        # a bare 'E' passes the electron guard and is refused as spin-1/2
        ('zfs_bare_e', 'quadratic coupling specified for a spin-1/2 particle.'),
        # the nucleus and electron-nucleus guards
        ('hfc_two_nuclei', 'hyperfine coupling must connect one electron and one nucleus.'),
        ('hfc_two_electrons', 'hyperfine coupling must connect one electron and one nucleus.'),
        ('shielding_electron', 'chemical shielding specified for something that is not a nucleus.'),
        ('shift_electron', 'chemical shift specified for something that is not a nucleus.'),
        ('quadrupolar_electron', 'quadrupolar interaction specified for something that is not a nucleus.'),
        ('jcoupling_electron', 'J-coupling must connect two nuclei.'),
        ('spinrotation_electron', 'spin-rotation tensor specified for something that is not a nucleus.'),
    ],
)
def test_particle_class_guard_refuses_with_matlab_message(xml_dir, name, message):
    """Each guard raises, with x2spinach.m's message verbatim."""
    with pytest.raises(ValueError) as caught:
        run_case(xml_dir, name)
    assert str(caught.value) == message


def run_body(xml_dir, body):
    """Write one document whose spin_system holds the XML given, and import it."""
    path = xml_dir / 'record.xml'
    path.write_text(f'<?xml version="1.0" encoding="utf-8"?>\n<spin_system>{body}</spin_system>\n')
    return x2spinach(str(path), [])


_ONE_SPIN = '<spin id="1" isotope="1H"/>'
_TWO_SPINS = '<spin id="1" isotope="1H"/><spin id="2" isotope="13C"/>'
_DIAGONAL = '<tensor xx="1" xy="0" xz="0" yx="0" yy="2" yz="0" zx="0" zy="0" zz="3"/>'
_J_FIRST = '<interaction kind="jcoupling" id="1" units="Hz" spin_a="1" spin_b="2"><scalar iso="5"/></interaction>'


def second_j(attributes):
    """A second J-coupling record after the first, with the attributes given."""
    return f'<interaction {attributes}><scalar iso="7"/></interaction>'


def shift_record(body, inter_id=1, spin_a=1):
    """One chemical shift record with the specification given."""
    return f'<interaction kind="shift" id="{inter_id}" units="ppm" spin_a="{spin_a}">{body}</interaction>'


@pytest.mark.parametrize('units, factor', [('Hz', 1.0), ('kHz', 1e3), ('MHz', 1e6), ('GHz', 1e9)])
def test_spin_rotation_units_scale_as_the_m_does(xml_dir, units, factor):
    """The four schema units: GHz is 1e9, not 1e6, and MHz is a case at all."""
    record = f'<interaction kind="spinrotation" id="1" units="{units}" spin_a="1"><scalar iso="1"/></interaction>'
    _, inter = run_body(xml_dir, _ONE_SPIN + record)
    np.testing.assert_array_equal(inter['spinrot']['matrix'][0], factor * np.eye(3))


# Each kind's isotopes, body and the units its switch takes, with the scale MATLAB R2025b's x2spinach applied
_FACTORS = {'Hz': 1.0, 'kHz': 1e3, 'MHz': 1e6, 'GHz': 1e9}
_UNIT_KINDS = {
    'hfc': (['E', '1H'], scalar(1), np.eye(3), (0, 1)),
    'dipolar': (['E2', 'E2'], tensor(AXIAL), np.array(AXIAL, dtype=float), (0, 1)),
    'quadrupolar': (['2H'], tensor(AXIAL), np.array(AXIAL, dtype=float), (0, 0)),
    'zfs': (['E3'], tensor(AXIAL), np.array(AXIAL, dtype=float), (0, 0)),
    'exchange': (['E', 'E'], scalar(1), np.eye(3), (0, 1)),
}


def run_units(xml_dir, kind, units):
    """Import one record of the kind and the units given, and return its coupling matrix."""
    isotopes, body, _, slot = _UNIT_KINDS[kind]
    spin_b = 2 if slot == (0, 1) else None
    path = xml_dir / 'units.xml'
    path.write_text(spinxml(isotopes, [interaction(1, kind, units, 1, body, spin_b)]))
    _, inter = x2spinach(str(path), [])
    return inter['coupling']['matrix'][slot[0]][slot[1]]


@pytest.mark.parametrize('units', sorted(_FACTORS))
@pytest.mark.parametrize('kind', sorted(_UNIT_KINDS))
def test_every_unit_of_every_kind_scales_as_the_m_does(xml_dir, kind, units):
    """The schema's four units on every kind whose switch takes them."""
    expected = _FACTORS[units] * _UNIT_KINDS[kind][2]
    np.testing.assert_array_equal(run_units(xml_dir, kind, units), expected)


def test_hyperfine_gauss_is_unchanged(xml_dir):
    """MATLAB R2025b reads 2802495.620913 Hz for 1 gauss, to the 13 significant digits mat2str prints."""
    np.testing.assert_allclose(run_units(xml_dir, 'hfc', 'gauss'), 2802495.620913 * np.eye(3), rtol=1e-12)


@pytest.mark.parametrize(
    'kind, units, message',
    [
        ('hfc', 'THz', 'unknown hyperfine coupling units.'),
        ('dipolar', 'gauss', 'unknown dipolar coupling units.'),
        ('quadrupolar', 'gauss', 'unknown quadrupolar coupling units.'),
        ('zfs', 'gauss', 'unknown ZFS units.'),
        ('exchange', 'gauss', 'unknown exchange coupling units.'),
    ],
)
def test_a_unit_outside_the_switch_is_refused(xml_dir, kind, units, message):
    """Anything else is the .m's own error."""
    with pytest.raises(ValueError) as caught:
        run_units(xml_dir, kind, units)
    assert str(caught.value) == message


@pytest.mark.parametrize(
    'kind, isotopes, first, second, expected',
    [
        ('exchange', ['E', 'E'], 'Hz', 'kHz', 1001.0),
        ('exchange', ['E', 'E'], 'kHz', 'MHz', 1001000.0),
        ('hfc', ['E', '1H'], 'kHz', 'GHz', 1000001000.0),
    ],
)
def test_the_new_units_accumulate_into_the_pair_slot(xml_dir, kind, isotopes, first, second, expected):
    """MATLAB R2025b: exchange in Hz then kHz reads 1001 times the identity."""
    records = [interaction(1, kind, first, 1, scalar(1), 2), interaction(2, kind, second, 1, scalar(1), 2)]
    path = xml_dir / 'two.xml'
    path.write_text(spinxml(isotopes, records))
    _, inter = x2spinach(str(path), [])
    np.testing.assert_array_equal(inter['coupling']['matrix'][0][1], expected * np.eye(3))


def test_unknown_spin_rotation_units_are_refused(xml_dir):
    """Anything else is the .m's own error."""
    record = '<interaction kind="spinrotation" id="1" units="THz" spin_a="1"><scalar iso="1"/></interaction>'
    with pytest.raises(ValueError) as caught:
        run_body(xml_dir, _ONE_SPIN + record)
    assert str(caught.value) == 'unknown spin-rotation tensor units.'


# fmt: off
ROTATED = '<tensor xx="1" xy="0" xz="0" yx="0" yy="2" yz="0" zx="0" zy="0" zz="3"/><orientation>{}</orientation>'
MISSING = {
    'spin_no_isotope':  '<spin id="1" isotope="1H"/><spin id="2"/>',
    'spin_no_id':       '<spin id="1" isotope="1H"/><spin isotope="13C"/>',
    'inter_no_units':   _TWO_SPINS + _J_FIRST + second_j('kind="jcoupling" id="2" spin_a="1" spin_b="2"'),
    'inter_no_kind':    _TWO_SPINS + _J_FIRST + second_j('id="2" units="Hz" spin_a="1" spin_b="2"'),
    'inter_no_id':      _TWO_SPINS + _J_FIRST + second_j('kind="jcoupling" units="Hz" spin_a="1" spin_b="2"'),
    'inter_no_spin_a':  _TWO_SPINS + _J_FIRST + second_j('kind="jcoupling" id="2" units="Hz" spin_b="2"'),
    'no_body':          _ONE_SPIN + '<interaction kind="shift" id="1" units="ppm" spin_a="1"/>',
    'no_body_second':   _TWO_SPINS + shift_record('<scalar iso="5"/>')
                        + '<interaction kind="shift" id="2" units="ppm" spin_a="2"/>',
    'scalar_no_iso':    _ONE_SPIN + shift_record('<scalar/>'),
    'eig_empty':        _ONE_SPIN + shift_record('<eigenvalues/>'),
    'aniso_no_asymm':   _ONE_SPIN + shift_record('<aniso_asymm iso="1" aniso="2"/>'),
    'aniso_inherit':    _TWO_SPINS + shift_record('<aniso_asymm iso="1" aniso="2" asymm="0.5"/>')
                        + shift_record('<aniso_asymm iso="1" aniso="2"/>', 2, 2),
    'axrh_no_rh':       _ONE_SPIN + shift_record('<axiality_rhombicity iso="1" ax="2"/>'),
    'spsk_no_skew':     _ONE_SPIN + shift_record('<span_skew iso="1" span="2"/>'),
    'euler_no_gamma':   _ONE_SPIN + shift_record(ROTATED.format('<euler_angles alpha="0.1" beta="0.2"/>')),
    'axis_no_z':        _ONE_SPIN + shift_record(ROTATED.format(
                            '<angle_axis><angle phi="0.5"/><axis x="0" y="1"/></angle_axis>')),
    'axis_no_angle':    _ONE_SPIN + shift_record(ROTATED.format('<angle_axis><axis x="0" y="1" z="0"/></angle_axis>')),
}
# fmt: on


@pytest.mark.parametrize('name', sorted(MISSING))
def test_a_missing_required_attribute_raises(xml_dir, name):
    """The .m reports an undefined or cleared variable; nothing is inherited, nothing defaults."""
    with pytest.raises(NameError):
        run_body(xml_dir, MISSING[name])


def test_the_previous_records_guards_still_come_first(xml_dir):
    """A missing unit is only read after the particle guard, as in the .m."""
    record = '<interaction kind="jcoupling" id="2" spin_a="1"><scalar iso="7"/></interaction>'
    with pytest.raises(ValueError) as caught:
        run_body(xml_dir, _TWO_SPINS + _J_FIRST + record)
    assert str(caught.value) == 'J-coupling must connect two nuclei.'


@pytest.mark.parametrize(
    'body, message',
    [
        ('<quaternion re="1" i="0" j="0"/>', 'quaternion data structure must contain u, i, j, and k fields.'),
        ('<quaternion/>', 'quaternion data structure must contain u, i, j, and k fields.'),
    ],
)
def test_a_partial_quaternion_is_refused(xml_dir, body, message):
    """qter2dcm refuses a missing component rather than reading it as zero."""
    with pytest.raises(ValueError) as caught:
        run_body(xml_dir, _ONE_SPIN + shift_record(ROTATED.format(body)))
    assert str(caught.value) == message


# fmt: off
FILLED = [
    # A(1,1) alone is 1x1, which multiplies dcm*dcm' as a scalar
    ('tensor_xx_only',  '<tensor xx="5"/>',                              5.0 * np.eye(3)),
    ('eig_xx_only',     '<eigenvalues xx="5"/>',                         5.0 * np.eye(3)),
    # A(3,3) alone makes a 3x3, padded with zeros
    ('tensor_zz_only',  '<tensor zz="5"/>',                              np.diag([0.0, 0.0, 5.0])),
    ('eig_zz_only',     '<eigenvalues zz="5"/>',                         np.diag([0.0, 0.0, 5.0])),
    # An element assigned over a scalar specification, and one tensor grown by a second
    ('over_scalar',     '<scalar iso="5"/><tensor xy="1"/>',
     np.array([[5.0, 1.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])),
    ('grown_twice',     '<tensor xx="1"/><tensor yy="2" zz="3"/>',       np.diag([1.0, 2.0, 3.0])),
    # A complete tensor, the well-formed case
    ('full',            _DIAGONAL,                                       np.diag([1.0, 2.0, 3.0])),
    # The amplitude and orientation forms, complete
    ('aniso_full',      '<aniso_asymm iso="1" aniso="2" asymm="0.5"/>',
     np.diag([0.0, 0.66666666666666674, 2.333333333333333])),
    ('axrh_full',       '<axiality_rhombicity iso="1" ax="2" rh="0.5"/>',
     np.diag([0.41666666666666663, 0.91666666666666663, 1.6666666666666665])),
    ('spsk_full',       '<span_skew iso="1" span="2" skew="0.5"/>',
     np.diag([-0.16666666666666652, 1.3333333333333333, 1.8333333333333333])),
    ('euler_full',      ROTATED.format('<euler_angles alpha="0.1" beta="0.2" gamma="0.3"/>'),
     np.array([[1.2252682484918775, -0.34566361764227538, 0.36495393117924135],
               [-0.34566361764227538, 1.8502237992697048, 0.09298772031410743],
               [0.36495393117924146, 0.09298772031410743, 2.9245079522384168]])),
    ('quat_full',       ROTATED.format('<quaternion re="1" i="0" j="0" k="0"/>'), np.diag([1.0, 2.0, 3.0])),
    ('axis_full',       ROTATED.format('<angle_axis><angle phi="0.5"/><axis x="0" y="1" z="0"/></angle_axis>'),
     np.array([[1.4596976941318602, 0.0, 0.84147098480789662],
               [0.0, 2.0, 0.0],
               [0.84147098480789662, 0.0, 2.5403023058681402]])),
]
# fmt: on


@pytest.mark.parametrize('name, body, expected', FILLED, ids=[case[0] for case in FILLED])
def test_a_specification_fills_as_the_m_does(xml_dir, name, body, expected):
    """The stored tensor is what x2spinach.m stored for the same record."""
    _, inter = run_body(xml_dir, _ONE_SPIN + shift_record(body))
    np.testing.assert_allclose(inter['zeeman']['matrix'][0], expected, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize(
    'body', ['<tensor xy="5"/>', '<tensor xx="5" yy="6"/>', '<tensor xx="5" yz="6"/>', '<eigenvalues xx="5" yy="6"/>']
)
def test_a_partial_tensor_of_another_shape_cannot_rotate(xml_dir, body):
    """Neither 1x1 nor 3x3, so dcm*A*dcm' has no meaning, in MATLAB or in numpy."""
    with pytest.raises(ValueError, match='matmul'):
        run_body(xml_dir, _ONE_SPIN + shift_record(body))


def test_a_tensor_does_not_inherit_the_previous_records(xml_dir):
    """The second record starts from no matrix, so its A(3,3) pads with zeros, not with the first's."""
    _, inter = run_body(
        xml_dir, _TWO_SPINS + shift_record('<scalar iso="5"/>') + shift_record('<tensor zz="7"/>', 2, 2)
    )
    np.testing.assert_array_equal(inter['zeeman']['matrix'][0], 5.0 * np.eye(3))
    np.testing.assert_array_equal(inter['zeeman']['matrix'][1], np.diag([0.0, 0.0, 7.0]))


def test_a_well_formed_file_is_unchanged(xml_dir):
    """Several complete records read one after another, each from nothing."""
    sys_out, inter = run_body(xml_dir, _TWO_SPINS + _J_FIRST + shift_record(_DIAGONAL, 2))
    assert sys_out['isotopes'] == ['1H', '13C']
    np.testing.assert_array_equal(inter['zeeman']['matrix'][0], np.diag([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(inter['coupling']['matrix'][0][1], 5.0 * np.eye(3))


# A second set of specifications, from a separate reading of x2spinach.m under MATLAB R2025b
# fmt: off
_EULER = '<orientation><euler_angles alpha="0.1" beta="0.2" gamma="0.3"/></orientation>'
SECOND_READING = [
    ('<eigenvalues zz="5" xx="1"/>',          np.diag([1.0, 0.0, 5.0])),
    ('<tensor xx="5"/><scalar iso="7"/>',     7.0 * np.eye(3)),
    ('<scalar iso="7"/><eigenvalues zz="9"/>', np.diag([7.0, 7.0, 9.0])),
    ('<tensor zz="1"/><span_skew iso="1" span="2" skew="0.5"/>',
     np.diag([-0.16666666666666652, 1.3333333333333333, 1.8333333333333333])),
    ('<eigenvalues zz="5"/>' + _EULER,
     np.array([[0.19538060932862072, 0.019603449368842681, 0.9686821815819282],
               [0.019603449368842681, 0.001966905664166563, 0.097192409044041639],
               [0.96868218158192809, 0.097192409044041625, 4.8026524850072123]])),
    ('<tensor xx="5"/>' + _EULER,             5.0 * np.eye(3)),
]
ROTATED_SPIN_ROTATION = np.array([[0.066489312971061365, 0.67426611287957772, 0.98143064942462588],
                                  [0.67426611287957783, 4.1290670981456596, -0.11837240027646118],
                                  [0.98143064942462566, -0.11837240027646122, 4.8044435888832773]])
# fmt: on


@pytest.mark.parametrize('body, expected', SECOND_READING)
def test_a_second_reading_of_a_specification(xml_dir, body, expected):
    """Later elements write over earlier ones, and a partial tensor rotates as the .m rotates it."""
    _, inter = run_body(xml_dir, _ONE_SPIN + shift_record(body))
    np.testing.assert_allclose(inter['zeeman']['matrix'][0], expected, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize(
    'body', ['<tensor zx="1"/>', '<tensor xz="1"/>', '<tensor yy="1"/>', '<tensor zy="1" xx="2"/>']
)
def test_a_second_reading_of_tensors_that_cannot_rotate(xml_dir, body):
    """3x1, 1x3, 2x2 and 3x2 all fail in the product, on both sides."""
    with pytest.raises(ValueError, match='matmul'):
        run_body(xml_dir, _ONE_SPIN + shift_record(body))


def test_a_specification_of_orientation_alone_is_refused(xml_dir):
    """An orientation is checked and then has nothing to rotate."""
    with pytest.raises(NameError):
        run_body(xml_dir, _ONE_SPIN + shift_record(_EULER))


@pytest.mark.parametrize('units, factor', [('Hz', 1.0), ('kHz', 1e3), ('MHz', 1e6), ('GHz', 1e9)])
def test_a_rotated_spin_rotation_tensor_scales_after_the_rotation(xml_dir, units, factor):
    """The four units on a rotated tensor: the .m's matrix, and the eigenvalues the rotation must preserve."""
    body = '<tensor xx="1" xy="2" xz="0" yx="2" yy="3" yz="0" zx="0" zy="0" zz="5"/>' + _EULER
    record = f'<interaction kind="spinrotation" id="1" units="{units}" spin_a="1">{body}</interaction>'
    _, inter = run_body(xml_dir, _ONE_SPIN + record)
    stored = inter['spinrot']['matrix'][0]
    np.testing.assert_allclose(stored, factor * ROTATED_SPIN_ROTATION, rtol=1e-12, atol=0)
    unrotated = factor * np.array([[1.0, 2.0, 0.0], [2.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
    np.testing.assert_allclose(
        np.linalg.eigvalsh((stored + stored.T) / 2), np.linalg.eigvalsh(unrotated), rtol=1e-12, atol=0
    )


@pytest.mark.parametrize('units', ['ghz', 'GHZ', 'MHz '])
def test_spin_rotation_units_are_matched_exactly(xml_dir, units):
    """switch on a character vector is exact, so a near miss is the .m's own error."""
    record = f'<interaction kind="spinrotation" id="1" units="{units}" spin_a="1"><scalar iso="1"/></interaction>'
    with pytest.raises(ValueError) as caught:
        run_body(xml_dir, _ONE_SPIN + record)
    assert str(caught.value) == 'unknown spin-rotation tensor units.'
