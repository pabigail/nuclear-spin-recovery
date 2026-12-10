"""Coupling-preserving relabel: move a spin to another site that can host its coupling.

Why
---
What the data identify is a set of hyperfine couplings, not lattice sites.  Off
the DFT table a coupling c = A_s + o_s is reachable from every site j whose
offset prior covers c - A_j: three to nine sites for a strong coupling, tens to
over a hundred for a weak one.  Local moves cross between those hosts only by
leaving the coupling (a lattice step changes A by tens of kHz, far outside the
likelihood basin), so the chain sees one host and calls it the answer.  This
move keeps the coupling and changes the host, so the posterior over hosts is
sampled, not frozen at whichever one the chain found first.

It also frees sites.  A strong coupling held at a wrong host blocks nothing in
the likelihood, but it holds a site that a merge or birth may want to use.

The move
--------
State with site memory: every site has an offset, live or remembered, with prior
phi_j.  Pick a live spin uniformly (slot i, site s, coupling c = A_s + o_s).
Candidate hosts are s itself and every free site j with the same gyromagnetic
ratio, weighted by

    w_j = phi_j(c - A_j)        (zero outside j's support)

Draw j with probability w_j / Z.  If j = s nothing changes.  Otherwise the spin
moves to j with offset c - A_j (its coupling is unchanged), and s, now free,
remembers an offset drawn fresh from phi_s.

Reverse: pick the same spin (now at j, same k, so the same 1/k), candidates j
and the free sites of x', which are the free sites of x less j plus s: the same
set, so the same Z.  It draws s with probability w_s / Z and redraws j's memory
from phi_j.  The map (o_s, memory_j, u) -> (o'_j = o_s + A_s - A_j, memory'_s = u,
memory_j) is a translation, with unit Jacobian.  The density ratio is

    phi_j(o'_j) phi_s(u) / (phi_s(o_s) phi_j(memory_j))

and the proposal ratio is (w_s / Z) phi_j(memory_j) / ((w_j / Z) phi_s(u)), and
w_s = phi_s(o_s), w_j = phi_j(o'_j): everything cancels.  k is unchanged, so
p(k) / C(n, k) is too.  The acceptance is the likelihood ratio alone, which is 1
for a model that depends on the coupling and gyromagnetic ratio only (the
analytic CCE-1 model does).  It is still computed, so the move stays exact for a
target that is not of that kind.

So the move is a heat-bath (Gibbs) update of the host of one coupling given
everything else.  ``weights="uniform"`` replaces w_j by the support indicator;
the ratio then is phi_j(o'_j) / phi_s(o_s) times |H(x)| / |H(x')|, with H the
candidate set, which is the same set both ways, so it is phi_j(o'_j) / phi_s(o_s).
"""

from __future__ import annotations

import numpy as np

from .base import Algorithm, ParameterBlock


class Relabel(Algorithm):
    """Move one live spin to another host of its coupling (module docstring)."""

    WEIGHTS = ("prior", "uniform")

    def __init__(self, prior, site_table, a_min=0.0, weights="prior"):
        self.block = ParameterBlock("sites")
        self.prior = prior
        if weights not in self.WEIGHTS:
            raise ValueError(f"weights must be one of {list(self.WEIGHTS)}, got {weights!r}")
        self.weights_mode = weights
        self.a_par = np.asarray(site_table.a_par, float)
        self.a_perp = np.asarray(site_table.a_perp, float)
        self.gyro = np.asarray(site_table.gyro, float)
        n = self.a_par.size
        self.width = np.array([[prior.width(j, c) for c in range(2)] for j in range(n)])
        self.bound = np.array([[prior.bound(w) for w in row] for row in self.width])
        self._default = (self.width, self.bound)
        self.flat = getattr(prior, "prior", "gaussian") == "flat"
        self.a_min = float(a_min)       # only spins with |coupling| >= a_min are picked

    @property
    def label(self) -> str:
        return "relabel:sites"

    def log_w(self, c_par, c_perp):
        """log phi_j(c - A_j) for every site j, NORMALISED; -inf off support.

        The normalisation (1 / width for a Gaussian, 1 / (2 width) for a box)
        differs from site to site, so it must be kept: the cancellation in the
        module docstring needs w_j = phi_j(o'_j) exactly, up to a constant
        shared by all j.  (The truncation factor erf(n_sigma / sqrt 2) is shared.)
        """
        o = np.column_stack([c_par - self.a_par, c_perp - self.a_perp])
        inside = (np.abs(o) <= self.bound).all(axis=1)
        safe = np.where(self.width > 0, self.width, 1.0)
        if self.flat:
            lw = -np.log(2.0 * safe).sum(axis=1)
        else:
            z = np.where(self.width > 0, o / safe, 0.0)
            lw = -0.5 * (z * z).sum(axis=1) - np.log(safe).sum(axis=1)
        return np.where(inside, lw, -np.inf)

    def _log_phi(self, j, o):
        """Normalised log phi_j(o) (see :meth:`log_w`); -inf off support."""
        lw = 0.0
        for c in range(2):
            if abs(o[c]) > self.bound[j, c]:
                return -np.inf
            w = self.width[j, c]
            if w <= 0:
                continue
            lw += -np.log(2.0 * w) if self.flat else -0.5 * (o[c] / w) ** 2 - np.log(w)
        return lw

    def _use_hyper(self, state, r):
        """Set the widths to replica r's (a hierarchical prior); returns its hyper."""
        hyper = self.prior.hyper_of(state, r) if hasattr(self.prior, "hyper_of") else None
        if hyper is None:
            self.width, self.bound = self._default
        else:
            self.width = np.asarray(self.prior.widths(hyper))
            self.bound = self.prior.bound(self.width)
        return hyper

    def hosts(self, state, r, slot):
        """(candidate sites, their log weights) for the spin in ``slot`` of replica r."""
        s = int(state.site_idx[r, slot])
        c_par = self.a_par[s] + float(state.dA_par[r, slot])
        c_perp = self.a_perp[s] + float(state.dA_perp[r, slot])
        lw = self.log_w(c_par, c_perp)
        ok = (~state.occupied[r]) & (self.gyro == self.gyro[s]) & np.isfinite(lw)
        ok[s] = True
        cand = np.flatnonzero(ok)
        lw_c = lw[cand]
        if self.weights_mode == "uniform":
            lw_c = np.zeros(cand.size)
        if not np.isfinite(lw[s]):
            # the spin's own offset lies outside its support: a zero-density
            # state the chain cannot be in; keep it from being drawn
            lw_c[cand == s] = 0.0
        return cand, lw_c, (c_par, c_perp)

    def step(self, state, target, rng, beta=1.0):
        if not state.has_site_memory:
            raise ValueError("relabel needs site memory: the vacated site's offset is "
                             "redrawn from its prior, and the destination's is set")
        current_lp = target.log_prob(state, beta=beta)
        proposed = state.copy()
        log_ratio = np.zeros(state.n_replicas)
        moved = np.zeros(state.n_replicas, bool)
        for r in range(state.n_replicas):
            k = int(state.k[r])
            if k == 0:
                continue
            slots = np.arange(k)
            if self.a_min > 0:
                s_all = state.site_idx[r, :k]
                mag = np.hypot(self.a_par[s_all] + state.dA_par[r, :k],
                               self.a_perp[s_all] + state.dA_perp[r, :k])
                slots = slots[mag >= self.a_min]
                if slots.size == 0:
                    continue
            slot = int(rng.choice(slots))
            hyper = self._use_hyper(proposed, r)
            cand, lw, (c_par, c_perp) = self.hosts(proposed, r, slot)
            p = np.exp(lw - lw.max())
            p /= p.sum()
            j = int(cand[rng.choice(cand.size, p=p)])
            s = int(proposed.site_idx[r, slot])
            if j == s:
                continue
            o_old = (float(proposed.dA_par[r, slot]), float(proposed.dA_perp[r, slot]))
            o_new = (c_par - self.a_par[j], c_perp - self.a_perp[j])
            proposed.move_spin(r, slot, j)
            proposed.set_offset(r, slot, 0, o_new[0])
            proposed.set_offset(r, slot, 1, o_new[1])
            kw = {} if hyper is None else {"hyper": hyper}
            proposed.site_dA_par[r, s] = self.prior.draw_prior(rng, site=s, component=0, **kw)
            proposed.site_dA_perp[r, s] = self.prior.draw_prior(rng, site=s, component=1, **kw)
            if self.weights_mode == "uniform":
                log_ratio[r] = self._log_phi(j, o_new) - self._log_phi(s, o_old)
            # "prior": the ratio is exactly zero (module docstring)
            moved[r] = True
        # an a_min filter must pick from the same set both ways: it does, since
        # the coupling, and so its magnitude, is unchanged by the move
        proposed_lp = target.log_prob(proposed, beta=beta)
        with np.errstate(invalid="ignore"):
            accept = moved & (np.log(rng.uniform(size=state.n_replicas))
                              < proposed_lp - current_lp + log_ratio)
        self._count("relabel_proposed", int(moved.sum()))
        self._count("relabel_accepted", int(accept.sum()))
        out = state.copy()
        for name in out.replica_fields():
            getattr(out, name)[accept] = getattr(proposed, name)[accept]
        out.occupied[accept] = proposed.occupied[accept]
        return out
