# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pandas as pd
import pytest
from numpy.testing import assert_allclose

import pypsa

GENS_0 = ["g0", "g1", "g2"]
GENS_1 = ["h0", "h1"]


@pytest.fixture
def network():
    """Two unbalanced AC sub-networks ("0" and "1") with two snapshots."""
    n = pypsa.Network()
    n.set_snapshots(range(2))

    n.add("Bus", ["a0", "a1", "a2", "b0", "b1"], v_nom=110.0)
    n.add(
        "Line",
        ["a01", "a12", "a02", "b01"],
        bus0=["a0", "a1", "a0", "b0"],
        bus1=["a1", "a2", "a2", "b1"],
        x=[0.1, 0.2, 0.3, 0.1],
    )
    # g1 and g2 share a bus
    n.add(
        "Generator",
        GENS_0 + GENS_1,
        bus=["a0", "a1", "a1", "b0", "b1"],
        control=["Slack", "PV", "PV", "Slack", "PV"],
        p_nom=[100.0, 100.0, 300.0, 50.0, 150.0],
        p_nom_opt=[300.0, 100.0, 100.0, 150.0, 50.0],
    )
    n.c.generators.dynamic.p_set = pd.DataFrame(
        [[10.0, 30.0, 60.0, 20.0, 20.0], [50.0, 25.0, 25.0, 10.0, 30.0]],
        index=n.snapshots,
        columns=GENS_0 + GENS_1,
    )
    n.add("Load", "la", bus="a2", p_set=[150.0, 60.0])
    n.add("Load", "lb", bus="b1", p_set=[30.0, 80.0])
    return n


def expected_shares(n, slack_weights):
    """Share of each generator in the slack power of its sub-network."""
    static = n.c.generators.static
    if slack_weights == "p_set":
        weights = n.c.generators.dynamic.p_set
    elif slack_weights in ["p_nom", "p_nom_opt"]:
        weights = pd.DataFrame(static[slack_weights].to_dict(), index=n.snapshots)
    elif slack_weights == "generators":
        weights = pd.DataFrame(
            {"g0": 1.0, "g1": 0.0, "g2": 3.0, "h0": 1.0, "h1": 1.0}, index=n.snapshots
        )
    elif slack_weights == "buses":
        # a1 takes 80 % and splits it among g1 and g2 by p_nom
        weights = pd.DataFrame(
            {"g0": 0.2, "g1": 0.2, "g2": 0.6, "h0": 1.0, "h1": 0.0}, index=n.snapshots
        )
    return pd.concat(
        [weights[g].div(weights[g].sum(axis=1), axis=0) for g in (GENS_0, GENS_1)],
        axis=1,
    )


def manual_lpf(n, shares):
    """Add the weighted share of the mismatch to `p_set`, then run a plain lpf."""
    m = n.copy()
    p_set = m.c.generators.dynamic.p_set.copy()
    for load, gens in (("la", GENS_0), ("lb", GENS_1)):
        mismatch = m.c.loads.dynamic.p_set[load] - p_set[gens].sum(axis=1)
        p_set[gens] += shares[gens].mul(mismatch, axis=0)
    m.c.generators.dynamic.p_set = p_set
    m.lpf()
    return m


def assert_same_results(n, m):
    for c, attr in [
        ("generators", "p"),
        ("buses", "p"),
        ("buses", "v_ang"),
        ("lines", "p0"),
        ("lines", "p1"),
    ]:
        assert_allclose(n.c[c].dynamic[attr], m.c[c].dynamic[attr], atol=1e-9)


@pytest.mark.parametrize(
    "slack_weights", ["p_set", "p_nom", "p_nom_opt", "generators", "buses"]
)
def test_lpf_distributed_slack(network, slack_weights):
    """Distributing the slack equals adjusting `p_set` by hand and a plain lpf."""
    n = network
    custom = {
        "generators": {
            "0": pd.Series({"g0": 1.0, "g1": 0.0, "g2": 3.0}),
            "1": {"h0": 1.0, "h1": 1.0},
        },
        "buses": {"0": pd.Series({"a0": 1.0, "a1": 4.0}), "1": {"b0": 1.0}},
    }
    shares = expected_shares(n, slack_weights)

    n.lpf(distribute_slack=True, slack_weights=custom.get(slack_weights, slack_weights))

    m = manual_lpf(n, shares)
    assert_same_results(n, m)

    # each sub-network is balanced by its own generators
    slack = n.c.generators.dynamic.p - n.c.generators.dynamic.p_set
    for gens in (GENS_0, GENS_1):
        total = slack[gens].sum(axis=1)
        assert_allclose(slack[gens], shares[gens].mul(total, axis=0), atol=1e-9)
    assert_allclose(n.c.buses.dynamic.p.sum(axis=1), 0.0, atol=1e-9)


def test_lpf_distributed_slack_default_weights(network):
    n = network
    m = n.copy()
    n.lpf(distribute_slack=True)
    m.lpf(distribute_slack=True, slack_weights="p_set")
    assert_same_results(n, m)


def test_lpf_distributed_slack_snapshot_subset(network):
    n = network
    n.lpf()
    m = n.copy()

    n.lpf(n.snapshots[1], distribute_slack=True)

    # the first snapshot keeps the single slack results
    assert_allclose(n.c.generators.dynamic.p.loc[0], m.c.generators.dynamic.p.loc[0])
    m = manual_lpf(n, expected_shares(n, "p_set"))
    assert_allclose(n.c.generators.dynamic.p.loc[1], m.c.generators.dynamic.p.loc[1])
    assert_allclose(n.c.lines.dynamic.p0.loc[1], m.c.lines.dynamic.p0.loc[1])


def test_sub_network_lpf_distributed_slack(network):
    n = network
    n.lpf()
    p_single_slack = n.c.generators.dynamic.p.copy()

    n.c.sub_networks.static.obj["0"].lpf(distribute_slack=True, slack_weights="p_nom")

    m = manual_lpf(n, expected_shares(n, "p_nom"))
    assert_allclose(n.c.generators.dynamic.p[GENS_0], m.c.generators.dynamic.p[GENS_0])
    # the other sub-network is untouched
    assert_allclose(n.c.generators.dynamic.p[GENS_1], p_single_slack[GENS_1])


def test_lpf_default_unchanged(network):
    """Without `distribute_slack` only the slack generators take up the mismatch."""
    n = network
    m = n.copy()

    n.lpf()
    m.lpf(distribute_slack=False, slack_weights="p_nom")

    assert_same_results(n, m)
    slack = n.c.generators.dynamic.p - n.c.generators.dynamic.p_set
    assert_allclose(slack["g0"], [50.0, -40.0])
    assert_allclose(slack["h0"], [-10.0, 40.0])
    assert_allclose(slack[["g1", "g2", "h1"]], 0.0)


def test_lpf_distributed_slack_zero_weights_raise(network):
    n = network
    n.c.generators.static.p_nom = 0.0
    with pytest.raises(ValueError, match="Invalid slack weights"):
        n.lpf(distribute_slack=True, slack_weights="p_nom")


def test_lpf_distributed_slack_cancelling_weights_raise(network):
    n = network
    n.c.generators.dynamic.p_set.loc[:, GENS_0] = [10.0, -30.0, 20.0]
    with pytest.raises(ValueError, match="Invalid slack weights"):
        n.lpf(distribute_slack=True)


@pytest.mark.parametrize("slack_weights", ["foo", {"0": {"foo": 1.0}, "1": "p_set"}])
def test_lpf_distributed_slack_invalid_weights_raise(network, slack_weights):
    with pytest.raises(ValueError, match="slack"):
        network.lpf(distribute_slack=True, slack_weights=slack_weights)
