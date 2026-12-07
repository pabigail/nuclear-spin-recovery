"""The coupling-space walk: its neighbourhood, and its place in a schedule."""

from __future__ import annotations

import numpy as np
import pytest

from nuclear_spin_recovery import (
    CouplingNeighborIndex,
    CouplingWalk,
    DiscreteLatticeWalk,
    SiteTable,
)


@pytest.fixture(scope="module")
def table(nv2_path_module):
    return SiteTable.from_ivady_file(nv2_path_module, strong_thresh=750.0, weak_thresh=5.0)


@pytest.fixture(scope="module")
def nv2_path_module():
    from pathlib import Path
    return Path(__file__).resolve().parents[2] / "nv-2.txt"


@pytest.fixture(scope="module")
def index(table):
    return CouplingNeighborIndex(table.a_par, table.a_perp, radius=1.5, scale=5.0)


def test_neighbourhood_is_symmetric(index):
    rng = np.random.default_rng(0)
    for i in rng.choice(len(index), 300, replace=False):
        for j in index.neighbors(i):
            assert i in index.neighbors(j)


def test_symmetry_equivalent_sites_are_not_neighbours(table, index):
    groups = table.symmetry_groups(tol=0.01)
    for i in range(0, len(table), 7):
        assert not np.any(groups[index.neighbors(i)] == groups[i])


def test_weak_sites_have_competitors_strong_ones_few(table, index):
    mag = np.hypot(table.a_par, table.a_perp)
    n = np.array([len(index.neighbors(i)) for i in range(len(table))])
    assert np.median(n[(mag > 10) & (mag < 20)]) >= 10
    assert np.median(n[mag > 200]) <= 10


def test_neighbours_are_close_in_coupling_not_in_space(table, index):
    i = int(np.flatnonzero((np.hypot(table.a_par, table.a_perp) > 10)
                           & (np.hypot(table.a_par, table.a_perp) < 20))[0])
    nb = index.neighbors(i)
    dA = np.hypot(table.a_par[nb] - table.a_par[i], table.a_perp[nb] - table.a_perp[i])
    dr = np.linalg.norm(table.positions[nb] - table.positions[i], axis=1)
    assert dA.max() <= 1.5 * np.sqrt(1 + (np.hypot(table.a_par[i], table.a_perp[i]) / 5) ** 2) * 1.5
    assert dr.max() > 5.0          # at least one neighbour the 5 A lattice walk cannot reach


def test_scale_must_be_positive(table):
    with pytest.raises(ValueError, match="scale"):
        CouplingNeighborIndex(table.a_par, table.a_perp, radius=1.0, scale=0.0)


def test_label_is_distinct_from_the_spatial_walk(index):
    walk = CouplingWalk(DiscreteLatticeWalk(index))
    assert walk.label == "coupling_walk:sites"
