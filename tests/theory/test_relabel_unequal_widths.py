"""Relabel is exact when the candidate hosts' prior widths differ.

The heat-bath weights must be the NORMALISED prior densities phi_j(c - A_j): the
1 / width factor differs from host to host.  Until 2026-12-10 the weights left it
out, which biases the host distribution by width_s / width_j per move; the toy of
test_relabel_invariance (host widths within ~15%) could not see it.  Here the three
strong hosts have widths 30, 48 and 21 kHz (fraction 0.3), and the old weights fail.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from nuclear_spin_recovery import Relabel

from . import test_relabel_invariance as T

pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def unequal_widths(monkeypatch):
    a_par = np.array([100.0, 160.0, 70.0, 30.0, 33.0, 2.0])
    a_perp = np.array([40.0, 64.0, 30.0, 12.0, 10.0, 1.0])
    fraction = 0.3
    table = T.SiteTable(distance=T.TABLE.distance, positions=T.POSITIONS, a_par=a_par,
                        a_perp=a_perp, isotope=T.TABLE.isotope, gyro=T.TABLE.gyro)
    width = np.column_stack([np.maximum(T.FLOOR, fraction * np.abs(a_par)),
                             np.maximum(T.FLOOR, fraction * np.abs(a_perp))])
    for name, value in dict(A_PAR=a_par, A_PERP=a_perp, FRACTION=fraction, TABLE=table,
                            WIDTH=width).items():
        monkeypatch.setattr(T, name, value)
    monkeypatch.setattr(T.CouplingToy, "site_table", table)


@pytest.mark.parametrize("weights", ["prior", "uniform"])
def test_relabel_exact_with_unequal_widths(weights):
    trace, relabel = T.run(3, T.N_STEPS, weights=weights)
    st = relabel.stats
    assert st["relabel_accepted"] > 0.1 * st["relabel_proposed"] > 100
    assert T.occupancy_p(trace, T.BURN, T.THIN) > T.P_MIN
    for site in (0, 1, 2, 3, 4):
        for c, vals in enumerate(T.offsets_of(trace, site, T.BURN, T.THIN)):
            if vals.size >= 50:
                assert stats.kstest(vals, T.exact_offset_cdf(site, c)).pvalue > T.P_MIN, (site, c)


class Unnormalised(Relabel):
    """The weights before the fix: exp(-z^2 / 2) without the 1 / width factor."""

    def log_w(self, c_par, c_perp):
        lw = super().log_w(c_par, c_perp)
        return lw + np.log(np.where(self.width > 0, self.width, 1.0)).sum(axis=1)


def test_unnormalised_weights_fail_here():
    # occupancy p with the old weights: 2.5e-4, 5.2e-7, 6.3e-10 for seeds 3, 4, 5;
    # with the fixed ones 0.74, 0.066, 0.75 (2026-12-10)
    trace, _ = T.run(5, T.N_STEPS, weights="prior", relabel_cls=Unnormalised)
    p = T.occupancy_p(trace, T.BURN, T.THIN)
    off = min(stats.kstest(v, T.exact_offset_cdf(s, c)).pvalue
              for s in (0, 1, 2) for c, v in enumerate(T.offsets_of(trace, s, T.BURN, T.THIN))
              if v.size >= 50)
    assert min(p, off) < 1e-6
