"""Adjacent / even-odd swaps and a persistent ladder sample the exact law.

The persistent ladder is the case that needs checking: its hot rungs outlive
the tempering block, while other blocks change the cold chain in between.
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
    Schedule,
    Step,
    Trace,
)

from .exact_toy import K_MAX, N_SITES, P_MIN, POSITIONS, Toy, chi_square_p, state

pytestmark = pytest.mark.slow


def _walk():
    return RWMH(ParameterBlock("sites"), DiscreteLatticeWalk(NeighborIndex(POSITIONS, 1.2)))


def _rj():
    return RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=K_MAX))


@pytest.mark.parametrize("swap", ["adjacent", "even_odd"])
@pytest.mark.parametrize("persistent", [False, True])
def test_tempering_options_reproduce_the_exact_law(swap, persistent):
    pt = ParallelTempering(Schedule([Step(_walk(), 1), Step(_rj(), 1)]), n_replicas=4,
                           swap=swap, persistent=persistent)
    sched = Schedule([Step(_rj(), 3), Step(pt, 2)])
    trace = Trace(n_sites=N_SITES, k_max=K_MAX, n_exp=1)
    HybridDriver(sched).run(state(), Toy(), np.random.default_rng(11), n_total=60_000,
                            trace=trace)
    p, _ = chi_square_p(trace, 5_000, 10)
    assert p > P_MIN
