"""Lattice layer: pyrochlore loop counts and the two site orders (geometry only, no reference data)."""
import numpy as np
import pytest

import qmc_suite as q
from qmc_suite.lattice import loop_counts


@pytest.mark.parametrize("spec", ["pyrochlore:N=128", "pyrochlore:L=3"])
def test_pyrochlore_loop_counts_per_site(spec):
    """Away from small-cluster wrap-around, a pyrochlore lattice has per site 1 hexagon, 3/2 eight-site loops, 9
    ten-site loops made of two hexagons sharing a site and 3 ten-site chains of three hexagons, and no other
    contractible loop up to 10 sites."""
    cl = q.Cluster.named(spec)
    c = loop_counts(cl, 10)
    n = cl.n
    assert (c["hexagon"], c["eight"], c["ten_site_sharing"], c["ten_chain"], c["other"]) == (n, 3 * n // 2, 9 * n, 3 * n, 0)
    if spec.endswith("L=3"):
        assert c["winding_by_length"] == {}      # 432 sites: no winding cycle up to 10 sites


@pytest.mark.parametrize("spec,order", [("pyrochlore:L=1", "cubic"), ("pyrochlore:L=2", "cubic"),
                                        ("pyrochlore:L=3", "cubic"), ("pyrochlore:N=32", "primitive_scan"),
                                        ("pyrochlore:N=128", "primitive_scan"), ("pyrochlore:L=2", "primitive_scan")])
def test_site_orders_are_permutations_by_tetrahedron(spec, order):
    """Both orders list the sites tetrahedron by tetrahedron: every block of 4 is one up tetrahedron."""
    cl = q.Cluster.named(spec)
    p = np.asarray(cl.site_order(order))
    assert sorted(p) == list(range(cl.n))
    up = {tuple(sorted(t)) for t in cl.tets[: cl.n // 4]}
    assert {tuple(sorted(p[4 * k: 4 * k + 4])) for k in range(cl.n // 4)} == up


def test_site_order_refusals():
    with pytest.raises(ValueError):
        q.Cluster.named("pyrochlore:N=32").site_order("cubic")      # not an L^3 conventional-cube cluster
    with pytest.raises(ValueError):
        q.Cluster.named("pyrochlore:L=1").site_order("no-such-order")
    with pytest.raises(ValueError):
        q.Cluster.named("square:L=4").site_order("cubic")
