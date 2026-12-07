"""Exact posterior over configurations on a toy lattice, for invariance tests.

The target is any function of the occupied set.  The prior is the package's
RJMCMC prior: uniform on k in 0..k_max, and uniform over configurations of a
given k, so p(config) = 1 / ((k_max + 1) C(n, k)).  Enumerating every
configuration gives the stationary law a correct sampler must reproduce.

The likelihood all but excludes k = 0 and k = k_max (BOUNDARY).  The shipped
birth/death kernel is wrong exactly there -- see
test_toy_exact.test_birth_death_boundary_is_biased -- and these tests are about
the moves under test, not that.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
from scipy import stats

from nuclear_spin_recovery import State

N_SITES, K_MAX = 6, 4
BOUNDARY = -9.0                          # log-likelihood added at k = 0 and k = K_MAX
FIELD = np.array([1.2, -0.4, 0.8, 0.0, -1.0, 0.5])
PAIR = {(0, 2): -2.5, (1, 4): 1.5}       # a frustrated pair: two separated modes
POSITIONS = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.6, 0, 0], [2.1, 0, 0],
                      [3.1, 0, 0], [4.1, 0, 0]])
P_MIN = 1e-3


def log_like(sites):
    s = set(int(x) for x in sites)
    out = float(sum(FIELD[i] for i in s))
    out += sum(v for (a, b), v in PAIR.items() if a in s and b in s)
    if len(s) in (0, K_MAX):
        out += BOUNDARY
    return out


class Toy:
    """log pi = beta * log_like(occupied set); has no data, so works for any move."""

    def log_prob(self, state, beta=1.0):
        return beta * np.array([log_like(state.site_idx[r, :state.k[r]])
                                for r in range(state.n_replicas)])


def configurations():
    return [frozenset(c) for k in range(K_MAX + 1) for c in combinations(range(N_SITES), k)]


def exact():
    cfg = configurations()
    logp = np.array([log_like(c) - np.log(comb(N_SITES, len(c))) for c in cfg])
    p = np.exp(logp - logp.max())
    return cfg, p / p.sum()


def state(sites=(0,)):
    return State.from_sites(sites, n_sites=N_SITES, n_exp=1, lam=np.array([[3e-3]]),
                            n_stretch=np.ones((1, 1)), sigma=np.full((1, 1), 0.1),
                            k_max=K_MAX)


def chi_square_p(trace, burn, thin):
    """p-value of the visited configurations against the exact law."""
    cfg, p = exact()
    index = {c: i for i, c in enumerate(cfg)}
    k = np.asarray(trace.k)[burn::thin]
    sites = np.asarray(trace.site_idx)[burn::thin]
    counts = np.zeros(len(cfg))
    for kk, row in zip(k, sites):
        counts[index[frozenset(int(x) for x in row[:kk])]] += 1
    # Pool every cell expected fewer than 5 times into one (the usual validity
    # rule for the chi-square approximation): a single visit to a configuration
    # expected 0.002 times otherwise dominates the statistic.
    expected = p * counts.sum()
    rare = expected < 5
    obs = np.append(counts[~rare], counts[rare].sum())
    exp = np.append(expected[~rare], expected[rare].sum())
    return stats.chisquare(obs, exp).pvalue, counts
