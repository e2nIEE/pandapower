# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import logging

import numpy as np
import pytest

from pandapower.create import (
    create_buses,
    create_dcline,
    create_ext_grid,
    create_gen,
    create_lines,
    create_load,
    create_poly_cost,
    create_sgen,
)
from pandapower.network import pandapowerNet
from pandapower.run import rundcopp, runopp


def test_cost_pol_gen():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""
    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_cost_pol_gen")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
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

    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=1)

    runopp(net)

    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, net.res_gen.p_mw.values)

    net.poly_cost.at[0, "cp1_eur_per_mw"] = 0
    net.poly_cost.at[0, "cp2_eur_per_mw2"] = 1
    # run OPF
    runopp(net)

    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, net.res_gen.p_mw.values**2)


def test_cost_pol_all_elements():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""
    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_cost_pol_all_elements")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_gen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_sgen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.05)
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

    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=1)
    create_poly_cost(net, 0, "sgen", cp1_eur_per_mw=1)
    # run OPF
    runopp(net)

    assert net["OPF_converged"]
    assert abs(net.res_cost - (net.res_gen.p_mw.values + net.res_sgen.p_mw.values)) < 1e-2

    net.poly_cost.at[0, "cp1_eur_per_mw"] = 0
    net.poly_cost.at[0, "cp2_eur_per_mw2"] = 1

    runopp(net)

    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, net.res_gen.p_mw.values**2 + net.res_sgen.p_mw.values)


def test_cost_pol_q():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""
    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_cost_pol_q")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_sgen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.05)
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

    create_poly_cost(net, 0, "sgen", cp1_eur_per_mw=0, cq1_eur_per_mvar=-1)
    # run OPF
    runopp(net)

    assert net["OPF_converged"]
    assert abs(net.res_cost + net.res_sgen.q_mvar.values) < 1e-2

    net.poly_cost.at[0, "cq1_eur_per_mvar"] = 0
    net.poly_cost.at[0, "cq2_eur_per_mvar2"] = 1
    #    net.poly_cost.at[0, "c"] = np.array([[1, 0, 0]])
    # run OPF
    runopp(net)

    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, net.res_sgen.q_mvar.values**2)


@pytest.mark.parametrize("gen_index", [0, 1, 2])
def test_cost_pol_dcline_with_gen_index(gen_index):
    """The dcline cost must stay on the dcline when the gen labels do not start at 0."""
    net = pandapowerNet(name="test_cost_pol_dcline_with_gen_index")
    b5, b3, b2, b4, b1 = create_buses(net, 5, 380)
    create_ext_grid(net, b1, 1.02, min_p_mw=0.0, max_p_mw=1e9)
    create_lines(net, [b1, b3, b4], [b2, b4, b5], [30, 20, 20], "490-AL1/64-ST1A 380.0")
    create_dcline(
        net,
        from_bus=b2,
        to_bus=b3,
        p_mw=200,
        loss_percent=0.0,
        loss_mw=0.0,
        vm_from_pu=1.01,
        vm_to_pu=1.012,
        max_p_mw=1000,
        index=4,
    )
    create_load(net, bus=b4, p_mw=800, controllable=False)
    create_ext_grid(net, b5, 1.02, min_p_mw=0.0, max_p_mw=1e9)
    create_gen(net, b4, p_mw=0, min_p_mw=0, max_p_mw=100, index=gen_index)
    net.line["max_loading_percent"] = 1000

    create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=10)
    create_poly_cost(net, 1, "ext_grid", cp1_eur_per_mw=20)
    create_poly_cost(net, gen_index, "gen", cp1_eur_per_mw=50)
    # 10 + 15 for power sent over the dcline is more than the 20 of the second ext_grid
    create_poly_cost(net, 4, "dcline", cp1_eur_per_mw=15)

    rundcopp(net)
    assert net["OPF_converged"]
    assert np.isclose(net.res_dcline.p_from_mw.at[4], 0, atol=1e-3)
    assert np.allclose(net.res_ext_grid.p_mw.values, [0, 800], atol=1e-3)
    assert np.isclose(net.res_cost, 800 * 20, atol=1e-2)


if __name__ == "__main__":
    logger = logging.getLogger(__name__)
    logger.setLevel("DEBUG")
    pytest.main([__file__, "-xs"])
