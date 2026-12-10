"""Strategy 3 plumbing: the distance-dependent prior, State.slack, the slack block.

The exact-law checks are in tests/theory/test_slack_invariance.py; these pin the
wiring that a sweep depends on: what the configuration builds, that per-replica
hyperparameters travel with their replica, are recorded and saved, and that every
move reads the widths of the replica it acts on.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from nuclear_spin_recovery import (
    DistanceSlackOffset,
    RunConfig,
    SiteTable,
    SlackUpdate,
    State,
    Trace,
)

from .test_config_relaxation import raw  # noqa: F401  (fixture)

DIST = {"algorithm": "offsets", "n_steps": 10, "radius": 1.0, "width": "distance",
        "fraction_par": 0.05, "fraction_perp": 0.05, "floor": 0.5, "s_par": 100.0,
        "s_perp": 20.0, "length": 1.5, "r0": 5.0, "centre": [0.0, 0.0, -2.27]}
LEARN = {"learn": ["s_par", "s_perp", "length"],
         "bounds": {"s_par": [1.0, 3000.0], "s_perp": [1.0, 3000.0], "length": [0.3, 5.0]}}


def with_blocks(raw, *blocks, memory="site"):
    out = copy.deepcopy(raw)
    out["state"]["offset_memory"] = memory
    out["schedule"] += [dict(b) for b in blocks]
    return out


def small_table(n=5):
    pos = np.column_stack([np.arange(1.0, n + 1), np.zeros(n), np.zeros(n)])
    return SiteTable(distance=pos[:, 0], positions=pos, a_par=np.linspace(-80, 80, n),
                     a_perp=np.linspace(5, 40, n), isotope=np.array(["13C"] * n),
                     gyro=np.full(n, 6.7283))


# ----------------------------------------------------------------- the prior

def test_widths_add_the_decaying_slack_in_quadrature():
    t = small_table()
    p = DistanceSlackOffset(1.0, t, fraction_par=0.1, fraction_perp=0.0, floor=0.5,
                            s_par=30.0, s_perp=3.0, length=2.0, r0=1.0)
    r = np.arange(1.0, 6.0)
    decay = np.exp(-(r - 1.0) / 2.0)
    assert np.allclose(p.widths()[:, 0], np.sqrt(0.25 + (0.1 * t.a_par) ** 2 + (30 * decay) ** 2))
    assert np.allclose(p.widths()[:, 1], np.sqrt(0.25 + (3 * decay) ** 2))
    assert p.width(2, 0) == pytest.approx(p.widths()[2, 0])
    assert not p.hierarchical and p.hyper_of(None, 0) is None


def test_centre_moves_the_distances():
    t = small_table()
    p = DistanceSlackOffset(1.0, t, s_par=1.0, centre=[3.0, 0.0, 0.0])
    assert np.allclose(p.r, [2, 1, 0, 1, 2])


def test_learned_hyperparameters_need_bounds_containing_the_default():
    t = small_table()
    with pytest.raises(ValueError, match="needs bounds"):
        DistanceSlackOffset(1.0, t, s_par=10.0, learn=("s_par",))
    with pytest.raises(ValueError, match="outside its bounds"):
        DistanceSlackOffset(1.0, t, s_par=10.0, learn=("s_par",), bounds={"s_par": [20, 30]})
    with pytest.raises(ValueError, match="unknown hyperparameters"):
        DistanceSlackOffset(1.0, t, learn=("s",), bounds={"s": [1, 2]})


def test_normalised_density_includes_the_width():
    t = small_table()
    p = DistanceSlackOffset(1.0, t, floor=1.0, s_par=0.0, length=1.0)
    lp = p.log_density_sites(np.zeros((1, 2)), [0], None)
    assert lp == pytest.approx(-2 * np.log(1.0))
    q = DistanceSlackOffset(1.0, t, floor=2.0, s_par=0.0, length=1.0)
    assert q.log_density_sites(np.zeros((1, 2)), [0], None) == pytest.approx(-2 * np.log(2.0))
    assert p.log_density_sites(np.array([[6.0, 0.0]]), [0], None) == -np.inf


# ----------------------------------------------------------------- state and trace

def test_slack_travels_with_its_replica():
    st = State.from_sites([0, 2], n_sites=5, n_exp=1, lam=np.array([[3e-3]]),
                          n_stretch=np.ones((1, 1)), sigma=np.array([[0.1]]), k_max=4,
                          site_memory=True)
    assert st.slack is None and "slack" not in st.replica_fields()
    st.slack = np.array([[10.0, 2.0, 1.5]])
    assert "slack" in st.replica_fields()
    many = st.expand_replicas(3)
    assert many.slack.shape == (3, 3)
    many.slack[1] = [99.0, 1.0, 1.0]
    c = many.copy()
    c.slack[1, 0] = 5.0
    assert many.slack[1, 0] == 99.0
    assert np.array_equal(many.collapse_to_cold().slack, [[10.0, 2.0, 1.5]])


def test_trace_records_and_saves_slack(tmp_path):
    st = State.from_sites([0], n_sites=5, n_exp=1, lam=np.array([[3e-3]]),
                          n_stretch=np.ones((1, 1)), sigma=np.array([[0.1]]), k_max=4,
                          site_memory=True)
    tr = Trace(n_sites=5, k_max=4, n_exp=1)
    tr.append(st, [0.0])
    st.slack = np.array([[7.0, 3.0, 2.0]])
    tr.append(st, [0.0])
    assert np.isnan(tr.slack[0]).all() and np.array_equal(tr.slack[1], [7, 3, 2])
    tr.save(tmp_path / "t.npz")
    back = Trace.load(tmp_path / "t.npz")
    assert np.array_equal(back.slack[1], [7, 3, 2])
    assert np.array_equal(tr.discard_burn_in(1).slack, [[7, 3, 2]])


# ----------------------------------------------------------------- configuration

def test_distance_width_builds_the_distance_prior(raw):  # noqa: F811
    config = RunConfig.from_dict(with_blocks(raw, DIST))
    table = config.build_table()
    prior = config.build_schedule(table).steps[1].algorithm.proposal
    assert isinstance(prior, DistanceSlackOffset)
    assert not prior.hierarchical
    assert np.allclose(prior.centre, [0, 0, -2.27])
    assert RunConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()


def test_slack_block_needs_learned_hyperparameters(raw):  # noqa: F811
    slack = {"algorithm": "slack", "n_steps": 2}
    with pytest.raises(ValueError, match="non-empty learn"):
        RunConfig.from_dict(with_blocks(raw, DIST, slack)).build_schedule(
            RunConfig.from_dict(with_blocks(raw, DIST)).build_table())
    config = RunConfig.from_dict(with_blocks(raw, {**DIST, **LEARN}, {**slack, "step": 0.3}))
    sched = config.build_schedule(config.build_table())
    move = sched.steps[2].algorithm
    assert isinstance(move, SlackUpdate) and move.log_step == 0.3
    assert move.prior.hierarchical


def test_learn_outside_distance_width_raises(raw):  # noqa: F811
    site = {**DIST, "width": "site"}
    for k in ("s_par", "s_perp", "length", "r0", "centre"):
        site.pop(k)
    with pytest.raises(ValueError, match="only with width = 'distance'"):
        RunConfig.from_dict(with_blocks(raw, {**site, **LEARN}))


def test_distance_width_needs_site_memory(raw):  # noqa: F811
    with pytest.raises(ValueError, match="needs state.offset_memory"):
        RunConfig.from_dict(with_blocks(raw, DIST, memory="spin"))


def test_strong_jump_and_relabel_accept_the_distance_prior(raw):  # noqa: F811
    blocks = [{**DIST, **LEARN}, {"algorithm": "slack", "n_steps": 1},
              {"algorithm": "strong_jump", "n_steps": 1, "m_max": 2, "grid_points": 101,
               "select_points": 41},
              {"algorithm": "relabel", "n_steps": 1}]
    config = RunConfig.from_dict(with_blocks(raw, *blocks))
    table = config.build_table()
    sched = config.build_schedule(table)
    jump = sched.steps[3].algorithm
    assert jump.peaks.grid_points == 101 and jump.selector.grid_points == 41
    # every move's prior reads the replica's theta
    st = config._state(table, [0, 1])
    st.slack = np.array([[500.0, 20.0, 1.5]])
    assert jump.peaks.prior.hyper_of(st, 0) is not None
    w_default = jump.peaks.prior.width(0, 0)
    w_rep = jump.peaks.prior.width(0, 0, jump.peaks.prior.hyper_of(st, 0))
    assert w_rep > w_default
    relabel = sched.steps[4].algorithm
    relabel._use_hyper(st, 0)
    assert relabel.width[0, 0] == pytest.approx(w_rep)
