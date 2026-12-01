"""Tests for aht_benchmark: its reference calculation chops at eps, as the .m does."""

from __future__ import annotations

from _paths import EXAMPLES

SOURCE = EXAMPLES / 'fundamentals' / 'quadratures' / 'aht_benchmark.py'


def test_the_reference_calculation_chops_at_eps() -> None:
    """`spin_system.tols.prop_chop=eps();` is 2.2e-16, which `tiny`, 2.2e-308, is not."""

    # Read and never run: the point is which constant the line names
    text = SOURCE.read_text(encoding='utf-8')
    assert "spin_system['tols']['prop_chop'] = np.finfo(float).eps" in text
    assert 'np.finfo(float).tiny' not in text
