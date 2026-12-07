"""Reversible-jump MCMC: birth and death of nuclear spins.

The number of spins is not known a priori, so the model dimension is inferred
alongside the parameters.  See docs/model-specification.md Sec. 8.3.

The prior on k is carried by the dimension kernel rather than appearing as a
separate factor in the acceptance ratio.  Swapping the kernel therefore changes
the effective prior on bath size without touching the sampler.
"""

from __future__ import annotations

import numpy as np

from .base import Algorithm


class BirthDeathKernel:
    """Proposes k -> k+1 or k -> k-1, and reports the kernel ratio.

    Births draw a site uniformly from those unoccupied; deaths remove one of
    the k live spins uniformly.  Those combinatorial factors are where the
    effective prior on bath size lives.
    """

    def __init__(self, k_max, birth_prob=0.5, log_prior_k=None):
        self.k_max = int(k_max)
        self.birth_prob = float(birth_prob)
        #: Callable k -> log p(k).  None means uniform on k up to k_max, which
        #: is the prior the published acceptance ratio implies.
        self.log_prior_k = log_prior_k

    def propose(self, rng, k, n_free):
        """Return ``(k_proposed, move)`` with move in {"birth", "death"}.

        At k = 0 only birth is possible; at k_max only death.  A proposal that
        cannot be made returns the current k with move None.
        """
        k = int(k)
        can_birth = k < self.k_max and n_free > 0
        can_death = k > 0
        if not can_birth and not can_death:
            return k, None
        if not can_birth:
            return k - 1, "death"
        if not can_death:
            return k + 1, "birth"
        if rng.uniform() < self.birth_prob:
            return k + 1, "birth"
        return k - 1, "death"

    def log_ratio(self, k, move, n_free):
        """log gamma(k', k) - log gamma(k, k') for the proposed move.

        Two terms, and omitting the second is a trap.

        The **proposal** ratio for a birth is (p_d / (k+1)) / (p_b / n_free):
        forward draws a site uniformly from the n_free unoccupied ones,
        backward removes one of the k+1 spins uniformly.

        The **prior** ratio carries a combinatorial factor, because a prior that
        is uniform over *configurations* is not uniform over *k* -- there are
        C(n, k) configurations of size k, and that count grows fast.  Writing
        p(config) = p(k) / C(n, k) so the induced prior on k is p(k),

            C(n, k) / C(n, k+1) = (k + 1) / (n - k) = (k + 1) / n_free

        since every unoccupied admissible site is available.  That is exactly
        the inverse of the proposal ratio, so the two cancel and

            log_ratio(birth) = log(p_d / p_b) + log p(k+1) - log p(k)

        with no dependence on n_free at all.

        Dropping the combinatorial term leaves log(n_free / (k+1)), which on a
        3557-site table is about +5.9 for a small bath -- a factor of 365
        favouring every birth, whatever the data says.  The model dimension then
        runs to k_max regardless of the evidence.
        """
        k = int(k)
        p_b, p_d = self.birth_prob, 1.0 - self.birth_prob
        if move == "birth":
            return float(np.log(p_d / p_b) + self._delta_log_prior(k, k + 1))
        if move == "death":
            return float(np.log(p_b / p_d) + self._delta_log_prior(k, k - 1))
        return 0.0

    def _delta_log_prior(self, k_from, k_to):
        """log p(k_to) - log p(k_from); zero for a uniform prior on k."""
        if self.log_prior_k is None:
            return 0.0
        return float(self.log_prior_k(k_to) - self.log_prior_k(k_from))


class RJMCMC(Algorithm):
    """Trans-dimensional moves over the number of spins.

    ``births`` chooses where a birth lands: ``None`` uniformly among the free
    sites (the original kernel), or a :class:`~.informed.ResidualBirths`, which
    prefers sites that would improve the fit and corrects the acceptance ratio
    for it, in deaths as well as births.
    """

    def __init__(self, block, kernel, births=None):
        self.block = block
        self.kernel = kernel
        self.births = births

    def step(self, state, target, rng, beta=1.0):
        current_lp = target.log_prob(state, beta=beta)
        proposed = state.copy()
        log_ratio = np.zeros(state.n_replicas)
        moves = [None] * state.n_replicas
        informed = self.births is not None
        gains = None
        dead_site = np.full(state.n_replicas, -1)

        for r in range(state.n_replicas):
            free = np.flatnonzero(~proposed.occupied[r])
            k_new, move = self.kernel.propose(rng, int(proposed.k[r]), free.size)
            if move is None:
                continue
            moves[r] = move
            log_ratio[r] = self.kernel.log_ratio(int(proposed.k[r]), move, free.size)
            if move == "birth":
                if informed:
                    if gains is None:
                        gains = self.births.gains(target, state, beta)
                    log_q = self.births.log_q(gains[r], free)
                    pick = int(np.searchsorted(np.cumsum(np.exp(log_q)),
                                               rng.uniform() * np.exp(log_q).sum()))
                    pick = min(pick, free.size - 1)
                    log_ratio[r] -= np.log(free.size) + log_q[pick]
                    self._birth(proposed, r, int(free[pick]))
                else:
                    self._birth(proposed, r, int(rng.choice(free)))
            else:
                slot = int(rng.integers(proposed.k[r]))
                dead_site[r] = int(proposed.site_idx[r, slot])
                self._death(proposed, r, slot)

        if informed and np.any(dead_site >= 0):
            # the reverse of each death is a birth into the post-death state
            post = self.births.gains(target, proposed, beta)
            for r in np.flatnonzero(dead_site >= 0):
                free = np.flatnonzero(~proposed.occupied[r])
                log_q = self.births.log_q(post[r], free)
                where = int(np.flatnonzero(free == dead_site[r])[0])
                log_ratio[r] += np.log(free.size) + log_q[where]

        proposed_lp = target.log_prob(proposed, beta=beta)
        accept = np.log(rng.uniform(size=state.n_replicas)) < (
            proposed_lp - current_lp + log_ratio)
        for move, ok in zip(moves, accept):
            if move is not None:
                self._count(f"{move}_proposed")
                self._count(f"{move}_accepted", bool(ok))
        return self._merge(state, proposed, accept)

    @staticmethod
    def _birth(state, r, site):
        """Append a spin at ``site``.

        It starts at its table value, or with site memory at the offset the
        site remembers.
        """
        state.add_spin(r, site)

    @staticmethod
    def _death(state, r, slot):
        """Remove one spin, keeping slots [0:k) contiguous."""
        state.remove_spin(r, slot)

    @staticmethod
    def _merge(current, proposed, accept):
        out = current.copy()
        for name in out.replica_fields():
            getattr(out, name)[accept] = getattr(proposed, name)[accept]
        out.occupied[accept] = proposed.occupied[accept]
        return out
