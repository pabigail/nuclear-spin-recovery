"""Every new move at once samples the exact law.

Persistent even-odd tempering whose rungs run the spatial walk, the coupling
walk and residual-informed births, interleaved with cold residual births and a
cold coupling walk: the configuration the combined arm of the sampler study
runs, on the toy whose law is enumerated.
"""

from __future__ import annotations

import numpy as np
import pytest

from nuclear_spin_recovery import (
    RJMCMC,
    RWMH,
    BirthDeathKernel,
    CouplingNeighborIndex,
    CouplingWalk,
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

from .exact_toy import K_MAX, N_SITES, P_MIN, POSITIONS, chi_square_p, state
from .test_informed_births_invariance import ExactGain

pytestmark = pytest.mark.slow

A_PAR = np.array([10.0, 11.0, 11.6, 12.1, 13.1, 14.1])


def test_all_new_moves_together_reproduce_the_exact_law():
    def rj():
        return RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=K_MAX),
                      births=ResidualBirths(mix=0.2))

    def cw():
        return CouplingWalk(DiscreteLatticeWalk(
            CouplingNeighborIndex(A_PAR, np.zeros(6), radius=1.2, scale=100.0)))

    walk = RWMH(ParameterBlock("sites"), DiscreteLatticeWalk(NeighborIndex(POSITIONS, 1.2)))
    pt = ParallelTempering(Schedule([Step(walk, 1), Step(cw(), 1), Step(rj(), 1)]),
                           n_replicas=4, swap="even_odd", persistent=True)
    sched = Schedule([Step(rj(), 3), Step(pt, 2), Step(cw(), 2)])
    trace = Trace(n_sites=N_SITES, k_max=K_MAX, n_exp=1)
    HybridDriver(sched).run(state(), ExactGain(), np.random.default_rng(41), n_total=50_000,
                            trace=trace)
    p, _ = chi_square_p(trace, 5_000, 10)
    assert p > P_MIN
