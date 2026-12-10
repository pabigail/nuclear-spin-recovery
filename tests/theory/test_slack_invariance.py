"""Hierarchical slack (Strategy 3) samples the exact law, hyperparameters included.

A toy with six sites at distances 1-12 A from the defect and a distance-dependent
offset prior (DistanceSlackOffset) whose slack scale s_par and fall-off length are
LEARNED (log-uniform hyperprior); the likelihood rewards each occupied site's A_par
offset through a bump.  With site memory the exact law is

    p(S, theta) ∝ p(theta) p(k) / C(n, k) prod_{s in S} Z_s(theta),
    Z_s(theta) = E_{phi_s(. | theta)}[exp bump_s(o_par)]

(unoccupied sites' offsets integrate to one), and an occupied site's offset follows
a theta-mixture of phi_s(o | theta) exp bump_s(o) / Z_s(theta).  All of it is
computed on a grid in log theta and compared with what the chain visits: the
marginals of s_par and length, the occupancy, and the offsets of occupied sites.

The chain runs every move that reads the prior: the slack update, births and
deaths, the offset walk (with memory redraws), relabel, and the strong merge with
a capped search grid.  A slack update that does not redraw the free sites' memories
must fail.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pytest
from scipy import stats

from nuclear_spin_recovery import (
    RJMCMC,
    RWMH,
    BirthDeathKernel,
    DistanceSlackOffset,
    HybridDriver,
    OffsetPeaks,
    ParameterBlock,
    Relabel,
    Schedule,
    SiteSelector,
    SiteTable,
    SlackUpdate,
    State,
    Step,
    StrongJump,
    Trace,
)

pytestmark = pytest.mark.slow
P_MIN = 1e-3

R = np.array([1.0, 2.0, 3.0, 5.0, 8.0, 12.0])          # distance from the defect, A
A_PAR = np.array([100.0, -60.0, 20.0, 2.0, 80.0, 30.0])
A_PERP = np.array([45.0, 30.0, 10.0, 1.0, 5.0, 25.0])
N_SITES, K_MAX = len(R), 4
FRACTION, FLOOR, N_SIGMA, R0 = 0.05, 0.5, 5.0, 2.0
S0, L0 = 20.0, 2.0                                      # starting theta
BOUNDS = {"s_par": [2.0, 200.0], "length": [0.5, 8.0]}
LOG_PK = np.array([-9.0, 0.0, 0.3, 0.0, -9.0])          # ends suppressed (birth-death xfail)
BUMP_MU = np.array([25.0, 12.0, 6.0, 1.0, 4.0, 1.5])    # A_par offset each site's data favour
BUMP_SD = np.array([4.0, 3.0, 2.0, 0.8, 1.0, 0.8])
BUMP_H = 2.5
POSITIONS = np.column_stack([R, np.zeros(N_SITES), np.zeros(N_SITES)])
TABLE = SiteTable(distance=R, positions=POSITIONS, a_par=A_PAR, a_perp=A_PERP,
                  isotope=np.array(["13C"] * N_SITES), gyro=np.full(N_SITES, 6.7283))
CANDIDATES = np.array([0, 1, 4])


def bump(site, o_par):
    return BUMP_H * np.exp(-0.5 * ((o_par - BUMP_MU[site]) / BUMP_SD[site]) ** 2)


class SlackToy:
    site_table = TABLE

    def _one(self, sites, dpar):
        return LOG_PK[len(sites)] + sum(float(bump(int(s), a)) for s, a in zip(sites, dpar))

    def log_prob(self, state, beta=1.0):
        return beta * np.array([self._one(state.site_idx[r, :state.k[r]], state.dA_par[r, :state.k[r]])
                                for r in range(state.n_replicas)])

    def offset_gain(self, state, r, site, o_par, o_perp, beta=1.0):
        k = int(state.k[r])
        d = LOG_PK[min(k + 1, K_MAX)] - LOG_PK[k]
        return beta * (d + bump(site, np.asarray(o_par)) + np.zeros(np.size(o_par)))


def _prior(learn=("s_par", "length")):
    return DistanceSlackOffset(20.0, TABLE, fraction_par=FRACTION, fraction_perp=FRACTION,
                               floor=FLOOR, n_sigma=N_SIGMA, redraw_unoccupied=True,
                               s_par=S0, s_perp=0.0, length=L0, r0=R0, learn=learn,
                               bounds=BOUNDS)


# ------------------------------------------------------------------ exact law on a grid

U_S = np.linspace(np.log(BOUNDS["s_par"][0]), np.log(BOUNDS["s_par"][1]), 121)
U_L = np.linspace(np.log(BOUNDS["length"][0]), np.log(BOUNDS["length"][1]), 81)


def width_par(s, length):
    return np.sqrt(FLOOR ** 2 + (FRACTION * A_PAR[:, None]) ** 2
                   + (s * np.exp(-(R[:, None] - R0) / length)) ** 2)


def _site_z(w, site, n=401):
    """Z_s for every width in ``w`` (1-D array): normalised truncated Gaussian x exp bump."""
    t = np.linspace(-N_SIGMA, N_SIGMA, n)
    o = w[:, None] * t[None, :]
    phi = np.exp(-0.5 * t * t)
    return (phi[None, :] * np.exp(bump(site, o))).sum(axis=1) / phi.sum()


def exact():
    """Grid weights: q[S, i, j] over configurations x (u_s, u_l), and the configs."""
    S, Lg = np.meshgrid(np.exp(U_S), np.exp(U_L), indexing="ij")
    w = width_par(S.ravel(), Lg.ravel())                        # (sites, grid)
    z = np.array([_site_z(w[s], s) for s in range(N_SITES)])    # (sites, grid)
    cfg = [frozenset(c) for k in range(K_MAX + 1) for c in combinations(range(N_SITES), k)]
    logq = np.array([LOG_PK[len(c)] - np.log(comb(N_SITES, len(c)))
                     + sum((np.log(z[s]) for s in c), np.zeros(z.shape[1])) for c in cfg])
    q = np.exp(logq - logq.max())
    return cfg, q.reshape(len(cfg), U_S.size, U_L.size), w.reshape(N_SITES, U_S.size, U_L.size), \
        z.reshape(N_SITES, U_S.size, U_L.size)


def theta_cdfs():
    _, q, _, _ = exact()
    m = q.sum(axis=0)
    cs = np.cumsum(m.sum(axis=1)); cs /= cs[-1]
    cl = np.cumsum(m.sum(axis=0)); cl /= cl[-1]
    return (lambda v: np.interp(np.log(v), U_S, cs)), (lambda v: np.interp(np.log(v), U_L, cl))


def occupancy_p(trace, burn, thin):
    cfg, q, _, _ = exact()
    p = q.sum(axis=(1, 2)); p /= p.sum()
    index = {c: i for i, c in enumerate(cfg)}
    k = np.asarray(trace.k)[burn::thin]
    sites = np.asarray(trace.site_idx)[burn::thin]
    counts = np.zeros(len(cfg))
    for kk, row in zip(k, sites):
        counts[index[frozenset(int(x) for x in row[:kk])]] += 1
    expected = p * counts.sum()
    rare = expected < 5
    obs, exp = counts[~rare], expected[~rare]
    if rare.any():
        obs, exp = np.append(obs, counts[rare].sum()), np.append(exp, expected[rare].sum())
    return stats.chisquare(obs, exp).pvalue


def offset_cdf(site, n=401):
    """CDF of an occupied site's A_par offset: a theta-mixture of per-theta CDFs,
    each on its own grid (widths span 0.5 to ~1500 kHz, so no common grid will do)."""
    cfg, q, w, z = exact()
    W = sum(q[i] for i, c in enumerate(cfg) if site in c).ravel()
    keep = W > 1e-10 * W.max()
    W, ws = W[keep] / W[keep].sum(), w[site].ravel()[keep]
    t = np.linspace(-N_SIGMA, N_SIGMA, n)
    o = ws[:, None] * t[None, :]                                   # (theta, n)
    dens = np.exp(-0.5 * t * t)[None, :] * np.exp(bump(site, o))
    cdfs = np.cumsum(dens, axis=1) / dens.sum(axis=1, keepdims=True)

    def cdf(v):
        v = np.atleast_1d(np.asarray(v, float))
        out = np.zeros(v.size)
        for wt, oi, ci in zip(W, o, cdfs):
            out += wt * np.interp(v, oi, ci, left=0.0, right=1.0)
        return out
    return cdf


# ------------------------------------------------------------------ the chain

def run(seed, n_steps, slack_cls=SlackUpdate, with_jump=True):
    prior = _prior()
    steps = [Step(slack_cls(prior, step=0.4, repeats=1), 2),
             Step(RJMCMC(ParameterBlock("sites"), BirthDeathKernel(k_max=K_MAX)), 1),
             Step(RWMH(ParameterBlock("offsets"), prior), 3),
             Step(Relabel(prior, TABLE), 1)]
    if with_jump:
        jump = StrongJump(CANDIDATES, K_MAX,
                          OffsetPeaks(prior, grid_sigma=3.0, grid_step=0.5, peak_sd=0.5,
                                      mix=0.3, sharpness=0.5, grid_points=25),
                          m_max=1, merge_prob=0.4,
                          selector=SiteSelector(prior, step=1.0, rank_scale=1.0, mix=0.2,
                                                grid_points=15))
        steps.append(Step(jump, 1))
    state = State.from_sites((0, 2), n_sites=N_SITES, n_exp=1, lam=np.array([[3e-3]]),
                             n_stretch=np.ones((1, 1)), sigma=np.array([[0.1]]),
                             k_max=K_MAX, site_memory=True)
    trace = Trace(n_sites=N_SITES, k_max=K_MAX, n_exp=1)
    HybridDriver(Schedule(steps)).run(state, SlackToy(), np.random.default_rng(seed),
                                      n_steps, trace=trace)
    return trace, steps


def offsets_of(trace, site, burn, thin):
    s = np.asarray(trace.site_idx)[burn::thin]
    k = np.asarray(trace.k)[burn::thin]
    live = (np.arange(K_MAX)[None, :] < k[:, None]) & (s == site)
    return np.asarray(trace.dA_par)[burn::thin][live]


# Measured 2026-12-10: at 400k steps, thin 200, seeds 11 / 12 / 13 give every p >= 0.01
# (theta marginals, occupancy, six offset KS tests).  The no-redraw guard gives
# theta-marginal p of 2e-7, 9e-4, 1.4e-8 and 5e-6 on seeds 11-14.
BURN, THIN, N_STEPS = 5_000, 200, 400_000


def check_law(trace, burn=BURN, thin=THIN):
    """(min p over theta marginals and occupancy, min p over offsets)."""
    th = np.asarray(trace.slack)[burn::thin]
    assert np.isfinite(th).all(), "the slack block must set State.slack"
    cs, cl = theta_cdfs()
    p_theta = min(stats.kstest(th[:, 0], cs).pvalue, stats.kstest(th[:, 2], cl).pvalue)
    p_occ = occupancy_p(trace, burn, thin)
    p_off = min(stats.kstest(v, offset_cdf(s)).pvalue
                for s in range(N_SITES) for v in [offsets_of(trace, s, burn, thin)] if v.size >= 100)
    return min(p_theta, p_occ), p_off


def test_slack_samples_the_exact_law():
    trace, steps = run(11, N_STEPS)
    st = steps[0].algorithm.stats
    assert st["slack_accepted"] > 0.1 * st["slack_proposed"]
    jump = steps[-1].algorithm.stats
    assert jump.get("merge_accepted", 0) > 100 and jump.get("split_accepted", 0) > 100
    p_law, p_off = check_law(trace)
    assert p_law > P_MIN and p_off > P_MIN, (p_law, p_off)


class SlackNoRedraw(SlackUpdate):
    """Changes theta without redrawing the free sites' memories (scored as if it did)."""

    def step(self, state, target, rng, beta=1.0):
        out = self.ensure(state.copy(), self.prior)
        for r in range(out.n_replicas):
            theta = out.slack[r].copy()
            new = theta.copy()
            i = int(rng.choice(self.prior.learn_idx))
            new[i] = theta[i] * np.exp(self.log_step * rng.normal())
            if self.prior.in_bounds(new) and np.log(rng.uniform()) < self.log_ratio_occupied(
                    out, r, theta, new):
                free = np.flatnonzero(~out.occupied[r])
                w = self.prior.widths(new)[free]
                old = np.column_stack([out.site_dA_par[r, free], out.site_dA_perp[r, free]])
                if np.all(np.abs(old) <= N_SIGMA * w):        # keep the state valid
                    out.slack[r] = new
        return out


def test_the_slack_check_can_fail():
    trace, _ = run(13, N_STEPS, slack_cls=SlackNoRedraw, with_jump=False)
    assert min(check_law(trace)) < 1e-6


def test_widths_follow_the_formula():
    prior = _prior()
    w = prior.widths()
    expect = width_par(np.array([S0]), np.array([L0]))[:, 0]
    assert np.allclose(w[:, 0], expect)
    assert np.allclose(w[:, 1], np.sqrt(FLOOR ** 2 + (FRACTION * A_PERP) ** 2))
    assert np.allclose(prior.widths([50.0, 0.0, 1.0])[:, 0],
                       width_par(np.array([50.0]), np.array([1.0]))[:, 0])
