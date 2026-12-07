"""Residual births sample the exact law, however good or bad the gains are.

The proposal may be any function of the current configuration; what the
acceptance ratio must get right is its value in both directions.  Two gain
functions are tried: the toy's own exact likelihood change (a good proposal)
and an arbitrary one that points the wrong way (a bad proposal).
"""

from __future__ import annotations

import numpy as np
import pytest

from nuclear_spin_recovery import (
    RJMCMC,
    RWMH,
    BirthDeathKernel,
    DiscreteLatticeWalk,
    HybridDriver,
    NeighborIndex,
    ParallelTempering,
    ParameterBlock,
    ResidualBirths,
    Schedule,
    Step,
    Trace,
)

from .exact_toy import K_MAX, N_SITES, P_MIN, POSITIONS, Toy, chi_square_p, log_like, state

pytestmark = pytest.mark.slow


class ExactGain(Toy):
    def site_gain(self, st, beta=1.0):
        out = np.zeros((st.n_replicas, N_SITES))
        for r in range(st.n_replicas):
            cur = [int(x) for x in st.site_idx[r, :st.k[r]]]
            for s in range(N_SITES):
                if s not in cur:
                    out[r, s] = beta * (log_like(cur + [s]) - log_like(cur))
        return out


class WrongGain(Toy):
    """Prefers the sites the field disfavours, and depends on k."""

    def site_gain(self, st, beta=1.0):
        out = np.zeros((st.n_replicas, N_SITES))
        for r in range(st.n_replicas):
            out[r] = -2.0 * np.arange(N_SITES) * (1 + st.k[r]) % 5
        return out


def _rj(births):
    return RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=K_MAX), births=births)


def _walk():
    return RWMH(ParameterBlock("sites"), DiscreteLatticeWalk(NeighborIndex(POSITIONS, 1.2)))


@pytest.mark.parametrize("target", [ExactGain(), WrongGain()], ids=["exact", "wrong"])
@pytest.mark.parametrize("mix", [0.2, 0.9])
def test_residual_births_reproduce_the_exact_law(target, mix):
    births = ResidualBirths(mix=mix, sharpness=1.5)
    sched = Schedule([Step(_rj(births), 1), Step(_walk(), 1)])
    trace = Trace(n_sites=N_SITES, k_max=K_MAX, n_exp=1)
    HybridDriver(sched).run(state(), target, np.random.default_rng(21), n_total=100_000,
                            trace=trace)
    p, _ = chi_square_p(trace, 5_000, 20)
    assert p > P_MIN


def test_residual_births_inside_tempering_reproduce_the_exact_law():
    births = ResidualBirths(mix=0.2)
    pt = ParallelTempering(Schedule([Step(_walk(), 1), Step(_rj(births), 1)]), n_replicas=3)
    sched = Schedule([Step(_rj(births), 2), Step(pt, 2)])
    trace = Trace(n_sites=N_SITES, k_max=K_MAX, n_exp=1)
    HybridDriver(sched).run(state(), ExactGain(), np.random.default_rng(22), n_total=40_000,
                            trace=trace)
    p, _ = chi_square_p(trace, 4_000, 10)
    assert p > P_MIN
