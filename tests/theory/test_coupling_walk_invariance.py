"""The coupling-space walk samples the exact law, alone with births and in tempering."""

from __future__ import annotations

import numpy as np
import pytest

from nuclear_spin_recovery import (
    RJMCMC,
    BirthDeathKernel,
    CouplingNeighborIndex,
    CouplingWalk,
    DiscreteLatticeWalk,
    HybridDriver,
    ParallelTempering,
    ParameterBlock,
    Schedule,
    Step,
    Trace,
)

from .exact_toy import K_MAX, N_SITES, P_MIN, Toy, chi_square_p, state

pytestmark = pytest.mark.slow

# Six toy couplings with uneven gaps, so neighbour counts differ (the walk's
# proposal ratio has something to correct), and one connected component.
A_PAR = np.array([10.0, 11.0, 11.6, 12.1, 13.1, 14.1])
A_PERP = np.zeros(6)


def _walk():
    idx = CouplingNeighborIndex(A_PAR, A_PERP, radius=1.2, scale=100.0)
    return CouplingWalk(DiscreteLatticeWalk(idx))


def _rj():
    return RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=K_MAX))


def test_toy_neighbour_counts_vary():
    idx = CouplingNeighborIndex(A_PAR, A_PERP, radius=1.2, scale=100.0)
    assert len({len(idx.neighbors(i)) for i in range(N_SITES)}) > 1


def test_coupling_walk_with_births_reproduces_the_exact_law():
    trace = Trace(n_sites=N_SITES, k_max=K_MAX, n_exp=1)
    HybridDriver(Schedule([Step(_rj(), 1), Step(_walk(), 2)])).run(
        state(), Toy(), np.random.default_rng(31), n_total=100_000, trace=trace)
    p, _ = chi_square_p(trace, 5_000, 20)
    assert p > P_MIN


def test_coupling_walk_inside_tempering_reproduces_the_exact_law():
    pt = ParallelTempering(Schedule([Step(_walk(), 1), Step(_rj(), 1)]), n_replicas=3)
    trace = Trace(n_sites=N_SITES, k_max=K_MAX, n_exp=1)
    HybridDriver(Schedule([Step(_rj(), 2), Step(pt, 2)])).run(
        state(), Toy(), np.random.default_rng(32), n_total=40_000, trace=trace)
    p, _ = chi_square_p(trace, 4_000, 10)
    assert p > P_MIN
