# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import numpy as np
import pytest

from pandapower.create import (
    create_buses,
    create_ext_grid,
    create_gen,
    create_lines,
    create_load,
    create_poly_cost,
    create_pwl_cost,
)
from pandapower.network import pandapowerNet
from pandapower.run import runopp


def test_cost_mixed():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_cost_mixed")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_gen(net, 1, p_mw=-0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_ext_grid(net, 0)
    create_load(net, 1, p_mw=0.02, controllable=False, max_q_mvar=0.05, max_p_mw=0.1, min_p_mw=0.0050, min_q_mvar=-0.05)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={
            "r_ohm_per_km": 0.876,
            "c_nf_per_km": 260.0,
            "max_i_ka": 0.123,
            "x_ohm_per_km": 0.1159876,
        },
        max_loading_percent=100 * 690,
    )

    # testing some combinations
    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=1)
    runopp(net)
    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, net.res_gen.p_mw.values[0])

    net.poly_cost.at[0, "cp1_eur_per_mw"] = 0
    net.poly_cost.at[0, "cp2_eur_per_mw2"] = 1
    runopp(net)
    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, net.res_gen.p_mw.values**2)

    net.poly_cost.at[0, "cp0_eur"] = 1
    runopp(net)
    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, net.res_gen.p_mw.values**2 + 1)

    net.load.at[0, "controllable"] = True
    runopp(net)
    assert np.isclose(net.res_cost, net.res_gen.p_mw.values**2 + 1)

    net.load.at[0, "controllable"] = False
    net.pwl_cost = net.pwl_cost.drop(net.pwl_cost.index)
    create_pwl_cost(net, 0, "ext_grid", [[-1000, 0, -2000], [0, 1000, 2000]], power_type="p")

    net.poly_cost.at[0, "cp1_eur_per_mw"] = 1000
    net.poly_cost.at[0, "cp2_eur_per_mw2"] = 0
    runopp(net)
    assert np.isclose(net.res_ext_grid.p_mw.values[0], 0, atol=1e-4)
    # cp0_eur = 1 is still set and is part of the costs
    assert np.isclose(net.res_cost, net.res_gen.p_mw.values[0] * 1000 + 1, atol=1e-3)


def test_mixed_p_q_pol():
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_mixed_p_q_pol")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_gen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_ext_grid(net, 0)
    create_load(net, 1, p_mw=0.02, controllable=False, max_q_mvar=0.05, max_p_mw=0.1, min_p_mw=0.0050, min_q_mvar=-0.05)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={
            "r_ohm_per_km": 0.876,
            "c_nf_per_km": 260.0,
            "max_i_ka": 0.123,
            "x_ohm_per_km": 0.1159876,
        },
        max_loading_percent=100 * 690,
    )

    # testing some combinations
    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=1, cq1_eur_per_mvar=1)
    runopp(net)
    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, (net.res_gen.p_mw.values + net.res_gen.q_mvar.values))


def test_mixed_p_q_pwl():
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_mixed_p_q_pwl")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_gen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_ext_grid(net, 0)
    create_load(net, 1, p_mw=0.02, controllable=False, min_p_mw=0.005, max_p_mw=0.1, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={
            "r_ohm_per_km": 0.876,
            "c_nf_per_km": 260.0,
            "max_i_ka": 0.123,
            "x_ohm_per_km": 0.1159876,
        },
        max_loading_percent=100 * 690,
    )

    # testing some combinations
    create_pwl_cost(net, 0, "gen", [[-150, 150, 1]])
    create_pwl_cost(net, 0, "gen", [[-150, 150, 1]], power_type="q")
    runopp(net)
    assert net["OPF_converged"]
    assert np.allclose(net.res_cost, net.res_gen.p_mw.values + net.res_gen.q_mvar.values)


def _two_bus_net_with_gen(name):
    net = pandapowerNet(name=name)
    create_buses(net, 2, max_vm_pu=1.05, min_vm_pu=0.95, vn_kv=[10.0, 0.4])
    create_gen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_ext_grid(net, 0)
    create_load(net, 1, p_mw=0.02, controllable=False)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={
            "r_ohm_per_km": 0.876,
            "c_nf_per_km": 260.0,
            "max_i_ka": 0.123,
            "x_ohm_per_km": 0.1159876,
        },
        max_loading_percent=100 * 690,
    )
    return net


def test_mixed_pwl_poly_keeps_constant_and_q_costs():
    """A pwl_cost that costs nothing must not change the result of linear poly_cost entries.

    With a pwl_cost in the net, linear poly_cost entries are converted to piecewise linear
    costs. This dropped cp0_eur, cq0_eur and cq1_eur_per_mvar.
    """
    net = _two_bus_net_with_gen("test_mixed_pwl_poly_keeps_constant_and_q_costs")
    create_poly_cost(net, 0, "gen", cp0_eur=2.0, cp1_eur_per_mw=1.0, cq0_eur=0.5, cq1_eur_per_mvar=3.0)

    runopp(net)
    assert net["OPF_converged"]
    poly_cost = net.res_cost
    poly_q = net.res_gen.q_mvar.values[0]
    assert np.isclose(poly_cost, net.res_gen.p_mw.values[0] + 2.0 + 3.0 * poly_q + 0.5, atol=1e-4)

    # adds a pwl cost of zero for the ext_grid, which switches all costs to piecewise linear
    create_pwl_cost(net, 0, "ext_grid", [[-1000, 1000, 0]])
    runopp(net)
    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, poly_cost, atol=1e-4)
    assert np.isclose(net.res_gen.q_mvar.values[0], poly_q, atol=1e-4)


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
