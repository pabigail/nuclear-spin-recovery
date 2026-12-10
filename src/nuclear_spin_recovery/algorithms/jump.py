"""Data-informed jumps of strong spins: merge and split.

Why
---
Off-DFT, a strong spin's true coupling can sit tens of kHz from its table value,
while its likelihood basin is a fraction of a kHz wide.  No local move finds it,
and the sampler instead explains the strong spin's signal with a crowd of wrong
spins (k inflates toward k_max).  But the coupling is visible directly: the
log-likelihood gain of adding the site at offset ``o`` to the current
configuration, as a function of ``o``, has a sharp peak at the true offset, even
when the rest of the configuration is wrong.  This move proposes from that peak.

The move pair
-------------
The state carries site memory: every site has an offset, live or remembered,
with the site's offset prior.  Occupancy changes do not change the dimension, so
no Jacobian appears; the new offset is an ordinary independence-type draw.

**Merge** x -> x'.  Draw m uniformly from {0, ..., min(m_max, k)}; remove an
m-subset D of the live spins (uniform, or weighted toward the spins x needs least:
:class:`RemovalWeights`), giving y = x minus D; pick a strong
candidate site t not occupied in x, uniformly; draw a new offset o' for t from
q_t(. | y); x' = y plus t at o'.  With m = 0 this is a birth of a strong spin at
a data-chosen coupling; with m > 0 the new spin replaces m others.

**Split** x' -> x, its reverse.  Pick an occupied candidate t uniformly; remove
it, giving y; draw the offset t will remember, o, from q_t(. | y); draw m
uniformly from {0, ..., min(m_max, k_max - k' + 1, n - k')}; add a uniform
m-subset E of the free sites of x' (at the offsets they remember).

q_t(. | y) depends on y and t only (and the temperature), and y is the same
configuration in both directions, so it is evaluated identically forward and
back.  With p(config) = p(k) / C(n, k) and offsets independent with prior
phi_t, the merge acceptance is

    log A = beta * (log L(x') - log L(x))
          + log p(k') - log p(k) + log C(n, k) - log C(n, k')       prior on S
          + log phi_t(o') - log phi_t(o)                             prior on o_t
          + log q_t(o | y) - log q_t(o' | y)                         offset draw
          + log p_split - log p_merge                                move choice
          + log |C free in x| - log |C occupied in x'|               choice of t
          + log P_split(m | k') - log P_merge(m | k)                 choice of m
          - log q(D | x) - log C(n - k', m)                          choice of D, E

with q(D | x) = 1 / C(k, m) for uniform removal

and the split's is its negative with the roles exchanged.  o is the offset t
remembered in x.  An offset outside the prior's support makes the proposal a
state of zero density, which is rejected.

q_t is a mixture: (1 - mix) over Gaussians of width ``peak_sd`` at the top
peaks of the gain surface, weighted by exp(sharpness * gain), plus ``mix`` of
the offset prior itself, so every offset in the support stays reachable.  The
peaks come from a grid of spacing ``grid_step`` over +-``grid_sigma`` prior
widths, refined on a ten-times finer local grid.  The whole construction is
deterministic given (y, t, beta).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp

from ..forward.analytic import AnalyticCCE1, single_spin_modulation
from ..likelihood.gaussian import GaussianL2
from .base import Algorithm, ParameterBlock


def _log_comb(n, k):
    return float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))


def offset_gains(target, state, r, site, o_par, o_perp, beta=1.0, exp=None, terms=None):
    """Tempered log-likelihood gain of adding ``site`` at each offset pair. (G,)

    ``state`` replica ``r`` must not occupy ``site``.  A target may supply its
    own ``offset_gain(state, r, site, o_par, o_perp, beta)``; otherwise the
    closed form for a Gaussian likelihood and the analytic CCE-1 model is used:
    with h = f - 1/2, residual rho = d - f, weight c = w / sigma^2 and
    U = 1 - M_site(o), the gain is -sum c rho h U - 1/2 sum c h^2 U^2.

    ``exp`` restricts the sum to one experiment's points (a cheaper, broader
    surface, used to rank sites); ``terms`` reuses :func:`_base_terms`.
    """
    custom = getattr(target, "offset_gain", None)
    if custom is not None:
        return np.asarray(custom(state, r, site, o_par, o_perp, beta), float)
    ex, table = target.expset, target.site_table
    pts, a, b = terms if terms is not None else _base_terms(target, state, r, exp)
    tau, n = ex.tau_all[pts][None, :], ex.n_pulses_per_point[pts][None, :]
    bz = ex.b_z_per_point[pts][None, :]
    o_par, o_perp = np.asarray(o_par, float), np.asarray(o_perp, float)
    out = np.empty(o_par.size)
    for lo in range(0, o_par.size, 2048):
        sl = slice(lo, lo + 2048)
        u = 1.0 - single_spin_modulation(tau, table.a_par[site] + o_par[sl, None],
                                         table.a_perp[site] + o_perp[sl, None], n, bz,
                                         table.gyro[site])
        out[sl] = -(u @ a) - 0.5 * ((u * u) @ b)
    return beta * out


def _base_terms(target, state, r, exp=None):
    """Points used and the per-point sums a = c rho h, b = c h^2 of replica ``r``."""
    if not isinstance(target.likelihood, GaussianL2) or not isinstance(target.model,
                                                                       AnalyticCCE1):
        raise TypeError("strong jumps need a GaussianL2 likelihood and the AnalyticCCE1 "
                        "model, or a target with offset_gain()")
    ex, table = target.expset, target.site_table
    live = np.asarray(ex.weight_all, float) > 0
    if exp is not None:
        live &= np.asarray(ex.exp_id) == int(exp)
    pts = np.flatnonzero(live)
    f = target.model.coherence(_row(state, r), ex, table)[0, pts]
    h = f - 0.5
    rho = ex.data_all[pts] - f
    c = ex.weight_all[pts] / state.sigma[r, ex.exp_id[pts]] ** 2
    return pts, c * rho * h, c * h * h


def _row(state, r, times=1):
    """A copy of replica ``r`` alone (``times`` identical replicas of it)."""
    out = state.copy()
    keep = np.full(times, r)
    for name in out.replica_fields():
        setattr(out, name, getattr(out, name)[keep])
    out._occupied = out._occupied[keep]
    return out


@dataclass
class Peaks:
    mu: np.ndarray            # (K, 2) peak offsets, kHz
    log_w: np.ndarray         # (K,) normalised log weights
    gain: np.ndarray          # (K,) gains at the peaks
    width: tuple              # prior width per component at the site
    flat: bool                # prior is flat (uniform box) rather than Gaussian


class OffsetPeaks:
    """q_t(o | y): a mixture over the peaks of the single-spin gain surface."""

    def __init__(self, prior, grid_sigma=4.0, grid_step=1.0, n_seeds=12, n_peaks=6,
                 refine=10, peak_sd=0.25, mix=0.2, sharpness=0.01, grid_points=None):
        self.prior = prior
        self.grid_sigma = float(grid_sigma)
        self.grid_step = float(grid_step)
        # With grid_points, a site whose +-grid_sigma box would need more than that
        # many points per axis at grid_step gets a coarser step, and the peaks are
        # refined level by level (each 1 / refine of the last) down to grid_step / refine.
        self.grid_points = None if grid_points is None else int(grid_points)
        self.n_seeds = int(n_seeds)
        self.n_peaks = int(n_peaks)
        self.refine = int(refine)
        self.peak_sd = float(peak_sd)
        self.mix = float(mix)
        self.sharpness = float(sharpness)
        if not 0.0 < self.mix <= 1.0:
            raise ValueError(f"mix must be in (0, 1], got {mix}: the prior part keeps "
                             "every offset reachable")

    def _step(self, w):
        """The coarse grid step at a site of widths ``w``."""
        if self.grid_points is None:
            return self.grid_step
        return max(self.grid_step, 2.0 * self.grid_sigma * max(w) / max(1, self.grid_points - 1))

    def fit(self, target, y, r, site, beta=1.0):
        hyper = self.prior.hyper_of(y, r) if hasattr(self.prior, "hyper_of") else None
        w = ((self.prior.width(site, 0, hyper), self.prior.width(site, 1, hyper))
             if hyper is not None else (self.prior.width(site, 0), self.prior.width(site, 1)))
        flat = self.prior.prior == "flat"
        if self.mix == 1.0:
            return Peaks(np.zeros((0, 2)), np.zeros(0), np.zeros(0), w, flat)
        step = self._step(w)
        axes = [np.arange(-self.grid_sigma * wc, self.grid_sigma * wc + 1e-9, step)
                for wc in w]
        gp, gq = (x.ravel() for x in np.meshgrid(*axes, indexing="ij"))
        terms = None if hasattr(target, "offset_gain") else _base_terms(target, y, r)
        g = offset_gains(target, y, r, site, gp, gq, beta, terms=terms)
        seeds = []
        for i in np.argsort(-g, kind="stable"):
            if all(np.hypot(gp[i] - a, gq[i] - b) > 1.5 * step for a, b in seeds):
                seeds.append((gp[i], gq[i]))
                if len(seeds) == self.n_seeds:
                    break
        peaks = []
        for a, b in seeds:
            h, best = step, None
            while True:                    # one level at the default (step == grid_step)
                fine = np.linspace(-h, h, 2 * self.refine + 1)
                fp, fq = (x.ravel() for x in np.meshgrid(fine, fine, indexing="ij"))
                g2 = offset_gains(target, y, r, site, a + fp, b + fq, beta, terms=terms)
                j = int(np.argmax(g2))
                a, b, best = a + fp[j], b + fq[j], g2[j]
                h /= self.refine
                if h < self.grid_step * (1 - 1e-9):
                    break
            peaks.append((a, b, best))
        peaks.sort(key=lambda p: -p[2])
        kept = []
        for p in peaks:
            if all(np.hypot(p[0] - a, p[1] - b) > 0.5 * self.grid_step for a, b, _ in kept):
                kept.append(p)
        kept = kept[: self.n_peaks]
        mu = np.array([(a, b) for a, b, _ in kept])
        gain = np.array([v for _, _, v in kept])
        z = self.sharpness * (gain - gain.max())
        return Peaks(mu, z - logsumexp(z), gain, w, flat)

    def _log_prior_density(self, pk, o):
        out = 0.0
        for c in range(2):
            if pk.flat:
                if abs(o[c]) > pk.width[c]:
                    return -np.inf
                out -= np.log(2.0 * pk.width[c])
            else:
                out += -0.5 * (o[c] / pk.width[c]) ** 2 - np.log(np.sqrt(2 * np.pi) * pk.width[c])
        return out

    def log_q(self, pk, o):
        terms = [np.log(self.mix) + self._log_prior_density(pk, o)]
        if pk.mu.size and self.mix < 1.0:
            d2 = ((pk.mu - np.asarray(o)[None, :]) ** 2).sum(axis=1)
            comp = -0.5 * d2 / self.peak_sd ** 2 - np.log(2 * np.pi * self.peak_sd ** 2)
            terms.append(np.log1p(-self.mix) + logsumexp(pk.log_w + comp))
        return float(logsumexp(terms))

    def draw(self, rng, pk):
        if pk.mu.size == 0 or rng.uniform() < self.mix:
            if pk.flat:
                return tuple(float(rng.uniform(-wc, wc)) for wc in pk.width)
            return tuple(float(rng.normal(0.0, wc)) for wc in pk.width)
        i = int(rng.choice(len(pk.log_w), p=np.exp(pk.log_w)))
        return tuple(float(v) for v in pk.mu[i] + rng.normal(0.0, self.peak_sd, 2))


class SiteSelector:
    """P(t | y, F): which free candidate a merge lands on.

    Each site in F is scored by the best gain of adding it to y over a coarse
    offset grid (spacing ``step`` over +-``grid_sigma`` prior widths), on one
    experiment's points only (``exp``; the fewest pulses give the broadest
    resonances, so a coarse grid does not miss them).  Sites are ranked, and

        P(t) = (1 - mix) * exp(-rank_t / rank_scale) / Z + mix / |F|.

    Any rule is valid that is evaluated identically in both directions; this one
    depends only on (y, F), which the merge and its reverse share.
    """

    def __init__(self, prior, exp=None, step=4.0, grid_sigma=4.0, rank_scale=5.0, mix=0.1,
                 grid_points=None):
        self.prior = prior
        self.exp = exp
        self.step = float(step)
        self.grid_points = None if grid_points is None else int(grid_points)
        self.grid_sigma = float(grid_sigma)
        self.rank_scale = float(rank_scale)
        self.mix = float(mix)
        if not 0.0 < self.mix <= 1.0:
            raise ValueError(f"mix must be in (0, 1], got {mix}")

    def _exp(self, target):
        """The experiment to score on; "fewest" is the one with fewest pulses."""
        if self.exp != "fewest":
            return self.exp
        ex = target.expset
        ids = np.asarray(ex.exp_id)
        pulses = np.asarray(ex.n_pulses_per_point)
        return int(ids[np.argmin(pulses)])

    def log_p(self, target, y, r, free):
        """log P(t) for every t in ``free`` (an index array)."""
        n = free.size
        if self.mix == 1.0:
            return np.full(n, -np.log(n))
        custom = hasattr(target, "offset_gain")
        terms = None if custom else _base_terms(target, y, r, self._exp(target))
        score = np.empty(n)
        hyper = self.prior.hyper_of(y, r) if hasattr(self.prior, "hyper_of") else None
        for i, t in enumerate(free):
            w = ((self.prior.width(int(t), 0, hyper), self.prior.width(int(t), 1, hyper))
                 if hyper is not None else (self.prior.width(int(t), 0), self.prior.width(int(t), 1)))
            step = self.step if self.grid_points is None else max(
                self.step, 2.0 * self.grid_sigma * max(w) / max(1, self.grid_points - 1))
            axes = [np.arange(-self.grid_sigma * wc, self.grid_sigma * wc + 1e-9, step)
                    for wc in w]
            gp, gq = (x.ravel() for x in np.meshgrid(*axes, indexing="ij"))
            score[i] = offset_gains(target, y, r, int(t), gp, gq, terms=terms).max()
        rank = np.empty(n)
        rank[np.argsort(-score, kind="stable")] = np.arange(n)
        z = -rank / self.rank_scale
        soft = np.exp(z - logsumexp(z))
        return np.log((1.0 - self.mix) * soft + self.mix / n)


class RemovalWeights:
    """q(D | x): which m live spins a merge removes, informed by the data.

    Each live spin i of x is scored by the tempered log-likelihood of x without
    it, s_i = beta * log L(x minus i): a spurious spin costs little to drop, a
    real strong one costs a great deal.  The spins are drawn one at a time
    without replacement with fixed weights

        w_i = (1 - mix) * softmax(s / scale)_i + mix / k,

    and the probability of the unordered set D sums over its orderings.  The
    weights depend on x alone, which the split rebuilds exactly (offsets of the
    spins it adds come from site memory), so the same q is evaluated forward
    and back.  The scores enter through a softmax, not ranks, so rounding
    differences between slot orders cannot change them discontinuously.
    """

    def __init__(self, scale=10.0, mix=0.2):
        self.scale = float(scale)
        self.mix = float(mix)
        if not 0.0 < self.mix <= 1.0:
            raise ValueError(f"mix must be in (0, 1], got {mix}")
        if self.scale <= 0.0:
            raise ValueError("scale must be positive")

    def weights(self, target, state, r, beta=1.0, add=None):
        """(sites, w): the live sites of replica ``r`` and their draw weights.

        ``add = (t, (o_par, o_perp))`` scores each spin i by the likelihood of x
        minus i *plus t at that offset* (add-then-prune): spins that only stood
        in for t then cost nothing to drop.
        """
        k = int(state.k[r])
        sites = np.array(state.site_idx[r, :k], int)
        if self.mix == 1.0 or k <= 1:
            return sites, np.full(k, 1.0 / max(k, 1))
        loo = _row(state, r, times=k)
        for i in range(k):
            loo.remove_spin(i, i)
            if add is not None:
                loo.add_spin(i, int(add[0]))
                loo.set_offset(i, k - 1, 0, add[1][0])
                loo.set_offset(i, k - 1, 1, add[1][1])
        z = np.asarray(target.log_prob(loo, beta=beta), float) / self.scale
        soft = np.exp(z - logsumexp(z))
        return sites, (1.0 - self.mix) * soft + self.mix / k

    @staticmethod
    def log_q(w, idx):
        """log P(unordered set ``idx``) under sequential draws with weights ``w``."""
        from itertools import permutations
        idx = list(idx)
        if not idx:
            return 0.0
        terms = []
        for order in permutations(idx):
            left, lp = 1.0, 0.0
            for i in order:
                lp += np.log(w[i]) - np.log(left)
                left -= w[i]
            terms.append(lp)
        return float(logsumexp(terms))

    @staticmethod
    def draw(rng, w, m):
        """``m`` distinct indices drawn sequentially with weights ``w``."""
        w = np.array(w, float)
        out = []
        for _ in range(m):
            i = int(rng.choice(w.size, p=w / w.sum()))
            out.append(i)
            w[i] = 0.0
        return out


class StrongJump(Algorithm):
    """Merge / split of a strong spin at a data-chosen coupling (module docstring)."""

    def __init__(self, candidates, k_max, peaks, m_max=0, merge_prob=0.5,
                 log_prior_k=None, selector=None, removal=None, order="remove_first"):
        self.block = ParameterBlock("sites")
        self.candidates = np.asarray(candidates, int)
        self.k_max = int(k_max)
        self.peaks = peaks
        self.m_max = int(m_max)
        self.merge_prob = float(merge_prob)
        self.log_prior_k = log_prior_k
        self.selector = selector if selector is not None else SiteSelector(peaks.prior, mix=1.0)
        self.removal = removal          # None: D uniform among the live spins
        if order not in ("remove_first", "add_first"):
            raise ValueError(f"order must be 'remove_first' or 'add_first', got {order!r}")
        self.order = order
        if not 0.0 < self.merge_prob < 1.0:
            raise ValueError("merge_prob must be in (0, 1): each direction needs the other")
        if self.candidates.size == 0:
            raise ValueError("no candidate sites: lower a_min")

    @property
    def label(self) -> str:
        return "strongjump:sites"

    def _lpk(self, k):
        return 0.0 if self.log_prior_k is None else float(self.log_prior_k(k))

    def _offset_lp(self, site, o):
        """Log prior of offset pair ``o`` at ``site``; -inf outside the support.

        Under the hyperparameters of the replica being moved (``self._hyper``,
        set by :meth:`step`); a merge or split never changes them.
        """
        prior = self.peaks.prior
        hyper = getattr(self, "_hyper", None)
        kw = {} if hyper is None else {"hyper": hyper}
        out = 0.0
        for c in range(2):
            w = prior.width(site, c, hyper) if hyper is not None else prior.width(site, c)
            if abs(o[c]) > prior.bound(w):
                return -np.inf
            out += prior.log_prior(o[c], site=site, component=c, **kw)
        return out

    def _log_q_removal(self, target, state, r, beta, sites):
        """log q(D | x) for the set of live ``sites`` of replica ``r`` (state = x)."""
        k, m = int(state.k[r]), len(sites)
        if self.removal is None:
            return -_log_comb(k, m)
        live, w = self.removal.weights(target, state, r, beta)
        pos = {int(s): i for i, s in enumerate(live)}
        return self.removal.log_q(w, [pos[int(s)] for s in sites])

    def _merge_log_ratio(self, n, k, kp, m, log_p_t, n_cand_occ_xp, o_old, o_new, site, pk,
                         log_q_d):
        """log A for merge x -> x' (excluding the likelihood, added by the caller)."""
        m_hi_merge = min(self.m_max, k)
        m_hi_split = min(self.m_max, self.k_max - kp + 1, n - kp)
        return (self._lpk(kp) - self._lpk(k) + _log_comb(n, k) - _log_comb(n, kp)
                + self._offset_lp(site, o_new) - self._offset_lp(site, o_old)
                + self.peaks.log_q(pk, o_old) - self.peaks.log_q(pk, o_new)
                + np.log((1.0 - self.merge_prob) / self.merge_prob)
                - log_p_t - np.log(n_cand_occ_xp)
                - np.log(m_hi_split + 1) + np.log(m_hi_merge + 1)
                - log_q_d - _log_comb(n - kp, m))

    def step(self, state, target, rng, beta=1.0):
        if not state.has_site_memory:
            raise ValueError("strong jumps need site memory: the jump sets the offset of a "
                             "site, and the reverse move needs the one it remembered")
        current_lp = target.log_prob(state, beta=beta)
        proposed = state.copy()
        log_ratio = np.zeros(state.n_replicas)
        moves = [None] * state.n_replicas
        n = state.n_sites
        prior = self.peaks.prior
        for r in range(state.n_replicas):
            self._hyper = prior.hyper_of(proposed, r) if hasattr(prior, "hyper_of") else None
            first = self.order == "add_first"
            if rng.uniform() < self.merge_prob:
                go = self._merge_add_first if first else self._merge
            else:
                go = self._split_add_first if first else self._split
            moves[r], log_ratio[r] = go(proposed, target, rng, r, n, beta)
        self._hyper = None
        proposed_lp = target.log_prob(proposed, beta=beta)
        with np.errstate(invalid="ignore"):
            accept = np.log(rng.uniform(size=state.n_replicas)) < (
                proposed_lp - current_lp + log_ratio)
        for r, move in enumerate(moves):
            if move is None:
                accept[r] = False
                continue
            self._count(f"{move}_proposed")
            self._count(f"{move}_accepted", bool(accept[r]))
        out = state.copy()
        for name in out.replica_fields():
            getattr(out, name)[accept] = getattr(proposed, name)[accept]
        out.occupied[accept] = proposed.occupied[accept]
        return out

    def _merge(self, st, target, rng, r, n, beta):
        k = int(st.k[r])
        free_c = self.candidates[~st.occupied[r, self.candidates]]
        if free_c.size == 0:
            return None, 0.0
        m = int(rng.integers(min(self.m_max, k) + 1))
        kp = k - m + 1
        if kp > self.k_max:
            return None, 0.0
        if self.removal is None or m == 0:
            slots = np.sort(rng.choice(k, m, replace=False))[::-1] if m else []
            log_q_d = -_log_comb(k, m)
        else:
            live, w = self.removal.weights(target, st, r, beta)
            pick = self.removal.draw(rng, w, m)
            slots = sorted(pick, reverse=True)       # live[i] sits in slot i
            log_q_d = self.removal.log_q(w, pick)
        for s in slots:
            st.remove_spin(r, int(s))
        log_p = self.selector.log_p(target, st, r, free_c)
        i = int(rng.choice(free_c.size, p=np.exp(log_p - logsumexp(log_p))))
        t = int(free_c[i])
        o_old = (float(st.site_dA_par[r, t]), float(st.site_dA_perp[r, t]))
        pk = self.peaks.fit(target, st, r, t, beta)
        o_new = self.peaks.draw(rng, pk)
        st.add_spin(r, t)
        st.set_offset(r, kp - 1, 0, o_new[0])
        st.set_offset(r, kp - 1, 1, o_new[1])
        n_occ_c = int(st.occupied[r, self.candidates].sum())
        lr = self._merge_log_ratio(n, k, kp, m, float(log_p[i]), n_occ_c, o_old, o_new, t, pk,
                                   log_q_d)
        return "merge", lr

    def _split(self, st, target, rng, r, n, beta):
        kp = int(st.k[r])
        occ_c = self.candidates[st.occupied[r, self.candidates]]
        if occ_c.size == 0:
            return None, 0.0
        t = int(rng.choice(occ_c))
        m = int(rng.integers(min(self.m_max, self.k_max - kp + 1, n - kp) + 1))
        free = np.flatnonzero(~st.occupied[r])
        add = rng.choice(free, m, replace=False) if m else []
        slot = int(np.flatnonzero(st.site_idx[r, :kp] == t)[0])
        o_cur = (float(st.dA_par[r, slot]), float(st.dA_perp[r, slot]))
        st.remove_spin(r, slot)
        pk = self.peaks.fit(target, st, r, t, beta)
        o_old = self.peaks.draw(rng, pk)
        st.site_dA_par[r, t], st.site_dA_perp[r, t] = o_old
        # the merge from x chooses t among the candidates free in x: those free
        # in y (t among them) less any that E is about to occupy
        free_x = np.array([c for c in self.candidates
                           if not st.occupied[r, c] and c not in set(int(a) for a in add)])
        log_p = self.selector.log_p(target, st, r, free_x)
        log_p_t = float(log_p[int(np.flatnonzero(free_x == t)[0])])
        for s in add:
            st.add_spin(r, int(s))
        k = kp - 1 + m
        log_q_d = self._log_q_removal(target, st, r, beta, [int(a) for a in add]) if m else 0.0
        lr = -self._merge_log_ratio(n, k, kp, m, log_p_t, occ_c.size, o_old, o_cur, t, pk,
                                    log_q_d)
        return "split", lr

    # ---------------------------------------------------------- add, then prune
    #
    # Merge x -> x': t and its offset are chosen on x itself; the m spins removed
    # are drawn from q(D | x, t at o'), each spin of x scored by the likelihood of
    # (x minus it) plus t.  Spins that only compensated for t's absence become
    # cheap to drop, which a removal scored on x alone protects instead.
    # Split x' -> x: pick t (uniform among occupied candidates), m, and E
    # (uniform among free sites of x'); x = x' minus t plus E.  P(t | x),
    # q_t(. | x) and q(E | x, t at its offset in x') are then evaluated on the
    # rebuilt x exactly as the merge from x evaluates them.  The acceptance ratio
    # has the same terms as the remove-first pair, evaluated at x instead of y.

    def _removal_lq(self, target, st, r, beta, idx, add):
        """log q(D | x, t) for slots ``idx`` of replica ``r`` (st = x)."""
        k, m = int(st.k[r]), len(idx)
        if m == 0:
            return 0.0
        if self.removal is None:
            return -_log_comb(k, m)
        _, w = self.removal.weights(target, st, r, beta, add=add)
        return self.removal.log_q(w, list(idx))

    def _merge_add_first(self, st, target, rng, r, n, beta):
        k = int(st.k[r])
        free_c = self.candidates[~st.occupied[r, self.candidates]]
        if free_c.size == 0:
            return None, 0.0
        m = int(rng.integers(min(self.m_max, k) + 1))
        kp = k - m + 1
        if kp > self.k_max:
            return None, 0.0
        log_p = self.selector.log_p(target, st, r, free_c)
        i = int(rng.choice(free_c.size, p=np.exp(log_p - logsumexp(log_p))))
        t = int(free_c[i])
        o_old = (float(st.site_dA_par[r, t]), float(st.site_dA_perp[r, t]))
        pk = self.peaks.fit(target, st, r, t, beta)
        o_new = self.peaks.draw(rng, pk)
        if m == 0:
            slots, log_q_d = [], 0.0
        elif self.removal is None:
            slots = list(rng.choice(k, m, replace=False))
            log_q_d = -_log_comb(k, m)
        else:
            _, w = self.removal.weights(target, st, r, beta, add=(t, o_new))
            slots = self.removal.draw(rng, w, m)
            log_q_d = self.removal.log_q(w, slots)
        for s_ in sorted(slots, reverse=True):
            st.remove_spin(r, int(s_))
        st.add_spin(r, t)
        st.set_offset(r, kp - 1, 0, o_new[0])
        st.set_offset(r, kp - 1, 1, o_new[1])
        n_occ_c = int(st.occupied[r, self.candidates].sum())
        lr = self._merge_log_ratio(n, k, kp, m, float(log_p[i]), n_occ_c, o_old, o_new, t, pk,
                                   log_q_d)
        return "merge", lr

    def _split_add_first(self, st, target, rng, r, n, beta):
        kp = int(st.k[r])
        occ_c = self.candidates[st.occupied[r, self.candidates]]
        if occ_c.size == 0:
            return None, 0.0
        t = int(rng.choice(occ_c))
        m = int(rng.integers(min(self.m_max, self.k_max - kp + 1, n - kp) + 1))
        free = np.flatnonzero(~st.occupied[r])
        add = rng.choice(free, m, replace=False) if m else []
        slot = int(np.flatnonzero(st.site_idx[r, :kp] == t)[0])
        o_cur = (float(st.dA_par[r, slot]), float(st.dA_perp[r, slot]))
        st.remove_spin(r, slot)
        for s_ in add:
            st.add_spin(r, int(s_))
        k = kp - 1 + m                                  # st is now x
        pk = self.peaks.fit(target, st, r, t, beta)
        o_old = self.peaks.draw(rng, pk)
        st.site_dA_par[r, t], st.site_dA_perp[r, t] = o_old
        free_x = self.candidates[~st.occupied[r, self.candidates]]
        log_p = self.selector.log_p(target, st, r, free_x)
        log_p_t = float(log_p[int(np.flatnonzero(free_x == t)[0])])
        idx = [int(np.flatnonzero(st.site_idx[r, :k] == s_)[0]) for s_ in add]
        log_q_d = self._removal_lq(target, st, r, beta, idx, (t, o_cur))
        lr = -self._merge_log_ratio(n, k, kp, m, log_p_t, occ_c.size, o_old, o_cur, t, pk,
                                    log_q_d)
        return "split", lr

