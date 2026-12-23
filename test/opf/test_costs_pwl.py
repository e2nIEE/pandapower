# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


import logging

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
    create_sgen,
    create_storage,
)
from pandapower.create._utils import add_column_to_df
from pandapower.network import pandapowerNet
from pandapower.opf.make_objective import _costs_from_areas_mirrored
from pandapower.run import runopp


def test_cost_piecewise_linear_gen():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""
    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_cost_piecewise_linear_gen")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_gen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.05, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_ext_grid(net, 0)
    create_load(net, 1, p_mw=0.02, controllable=False)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={"r_ohm_per_km": 0.876, "c_nf_per_km": 260.0, "max_i_ka": 0.123, "x_ohm_per_km": 0.1159876},
        max_loading_percent=100 * 690,
    )

    create_pwl_cost(net, 0, "gen", [[0, 75, 1.5], [75, 150, 1.5]])

    runopp(net)

    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, net.res_gen.p_mw.values * 1.5, atol=1e-3)


def test_cost_piecewise_linear_eg():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""

    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_cost_piecewise_linear_eg")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=10.0)
    create_ext_grid(net, 0, min_p_mw=0, max_p_mw=0.050)
    create_gen(net, 1, p_mw=0.01, min_p_mw=0, max_p_mw=0.050, controllable=True)
    add_column_to_df(net, "gen", "min_q_mvar")
    add_column_to_df(net, "gen", "max_q_mvar")
    # create_ext_grid(net, 0)
    create_load(net, 1, p_mw=0.02, controllable=False)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={"r_ohm_per_km": 0.876, "c_nf_per_km": 260.0, "max_i_ka": 0.123, "x_ohm_per_km": 0.1159876},
        max_loading_percent=100 * 690,
    )

    create_pwl_cost(net, 0, "ext_grid", [[0, 50, -10]])
    # run OPF
    runopp(net)

    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, -10 * net.res_ext_grid.p_mw.values)


def test_get_costs():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""

    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_get_costs")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_gen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.05, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_ext_grid(net, 0)
    create_load(net, 1, p_mw=0.02, controllable=False)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={"r_ohm_per_km": 0.876, "c_nf_per_km": 260.0, "max_i_ka": 0.123, "x_ohm_per_km": 0.1159876},
        max_loading_percent=100 * 690,
    )

    create_pwl_cost(net, 0, "gen", [[0, 150, 2]])
    # run OPF
    runopp(net)

    assert net["OPF_converged"]
    assert net.res_gen.p_mw.values[0] - net.gen.min_p_mw.values[0] < 1e-2
    assert np.isclose(net.res_cost, 2 * net.res_gen.p_mw.values[0])
    # check and assert result


def test_cost_piecewise_linear_sgen():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""

    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_cost_piecewise_linear_sgen")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_sgen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.05, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_ext_grid(net, 0)
    create_load(net, 1, p_mw=0.02, controllable=False)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={"r_ohm_per_km": 0.876, "c_nf_per_km": 260.0, "max_i_ka": 0.123, "x_ohm_per_km": 0.1159876},
        max_loading_percent=100 * 690,
    )

    create_pwl_cost(net, 0, "sgen", [[0, 150, 2]])
    # run OPF
    runopp(net)

    assert net["OPF_converged"]
    assert net.res_sgen.p_mw.values[0] - net.sgen.min_p_mw.values[0] < 1e-2
    assert np.isclose(net.res_cost, 2 * net.res_sgen.p_mw.values[0])


def test_cost_piecewise_linear_load():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""

    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_cost_piecewise_linear_load")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_load(net, 1, p_mw=0.1, controllable=True, max_p_mw=0.15, min_p_mw=0.050, max_q_mvar=0, min_q_mvar=0)
    create_ext_grid(net, 0)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={"r_ohm_per_km": 0.876, "c_nf_per_km": 260.0, "max_i_ka": 0.123, "x_ohm_per_km": 0.1159876},
        max_loading_percent=100 * 690,
    )

    create_pwl_cost(net, 0, "load", [[0, 75, 1.5], [75, 150, 1.5]])

    runopp(net)

    assert net["OPF_converged"]
    assert abs(net.res_cost - net.res_load.p_mw.values * 1.5) < 1e-3


def test_cost_piecewise_linear_sgen_uneven_slopes():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""

    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_cost_piecewise_linear_sgen_uneven_slopes")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_sgen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.05, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_ext_grid(net, 0)
    create_load(net, 1, p_mw=0.02, controllable=False)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={"r_ohm_per_km": 0.876, "c_nf_per_km": 260.0, "max_i_ka": 0.123, "x_ohm_per_km": 0.1159876},
        max_loading_percent=100 * 690,
    )

    create_pwl_cost(net, 0, "sgen", [[0, 75, 1.5], [75, 150, 1.5]])
    # run OPF
    runopp(net)

    assert net["OPF_converged"]
    assert net.res_cost - net.res_sgen.p_mw.values * 1.5 < 1e-3


def test_cost_piecewise_linear_load_uneven_slopes():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""

    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_cost_piecewise_linear_load_uneven_slopes")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_load(net, 1, p_mw=0.050)
    create_ext_grid(net, 0)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={"r_ohm_per_km": 0.876, "c_nf_per_km": 260.0, "max_i_ka": 0.123, "x_ohm_per_km": 0.1159876},
        max_loading_percent=100 * 690,
    )

    create_pwl_cost(net, 0, "ext_grid", [(0, 0.075, 1), (0.075, 150, 2)])

    runopp(net)
    assert net["OPF_converged"]
    assert np.isclose(net.res_cost, net.res_ext_grid.p_mw.values[0])

    net.load.p_mw = 0.1
    runopp(net)
    assert np.isclose(net.res_cost, (0.075 + 2 * (net.res_ext_grid.p_mw.values[0] - 0.075)), rtol=1e-2)


def test_cost_piecewise_linear_sgen_very_unsteady_slopes():
    """Testing a very simple network for the resulting cost value
    constraints with OPF"""

    # boundaries:
    vm_max = 1.5
    vm_min = 0.5

    # create net
    net = pandapowerNet(name="test_cost_piecewise_linear_sgen_very_unsteady_slopes")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_sgen(net, 1, p_mw=0.10, controllable=True, min_p_mw=0, max_p_mw=1.50, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_ext_grid(net, 0)
    create_load(net, 1, p_mw=0.02, controllable=False)
    create_lines(
        net,
        0,
        1,
        50,
        name="line2",
        line_params={"r_ohm_per_km": 0.876, "c_nf_per_km": 260.0, "max_i_ka": 0.123, "x_ohm_per_km": 0.1159876},
        max_loading_percent=100 * 690,
    )

    create_pwl_cost(net, 0, "sgen", [[0, 0.75, -1], [0.75, 1500, 2]])
    # run OPF
    runopp(net)

    assert net["OPF_converged"]
    assert np.isclose(net.res_sgen.p_mw.values[0], 0.75, rtol=1e-2)
    assert np.isclose(net.res_sgen.p_mw.values[0], -net.res_cost, rtol=1e-2)


@pytest.mark.parametrize("element_type", ["load", "storage"])
def test_cost_piecewise_linear_uneven_slopes_load_and_storage(element_type):
    """A load or storage with two different pwl slopes takes the segment that matches its power.

    The element values the first 0.1 MW at 3 EUR/MW and the next 0.05 MW at 1 EUR/MW, and the
    ext_grid sells at 2 EUR/MW, so the optimum is to take 0.1 MW.
    """
    net = pandapowerNet(name=f"test_cost_piecewise_linear_uneven_slopes_{element_type}")
    create_buses(net, 2, max_vm_pu=1.1, min_vm_pu=0.9, vn_kv=10.0)
    create_ext_grid(net, 0, min_p_mw=-1.0, max_p_mw=1.0, min_q_mvar=-1.0, max_q_mvar=1.0)
    create_lines(
        net,
        0,
        1,
        1,
        line_params={"r_ohm_per_km": 0.1, "c_nf_per_km": 0.0, "max_i_ka": 1.0, "x_ohm_per_km": 0.1},
        max_loading_percent=100,
    )
    limits = {"controllable": True, "min_p_mw": 0.0, "max_p_mw": 0.15, "min_q_mvar": 0.0, "max_q_mvar": 0.0}
    if element_type == "load":
        create_load(net, 1, p_mw=0.05, **limits)
    else:
        create_storage(net, 1, p_mw=0.05, max_e_mwh=1.0, **limits)
    create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=2.0)
    create_pwl_cost(net, 0, element_type, [[0, 0.1, -3.0], [0.1, 0.15, -1.0]])

    runopp(net)

    assert net["OPF_converged"]
    p = net[f"res_{element_type}"].p_mw.at[0]
    assert np.isclose(p, 0.1, atol=5e-3)
    element_cost = -3.0 * min(p, 0.1) - 1.0 * max(p - 0.1, 0.0)
    assert np.isclose(net.res_cost, element_cost + 2.0 * net.res_ext_grid.p_mw.at[0], atol=1e-3)


def test_cost_piecewise_linear_load_uneven_slopes_gencost():
    """The pwl points of a load are mirrored to the ppc generator power, which is minus the load."""
    points = [[0, 0.1, 1.0], [0.1, 0.15, 3.0]]
    assert np.allclose(_costs_from_areas_mirrored(points), [-0.15, 0.25, -0.1, 0.1, 0.0, 0.0])


if __name__ == "__main__":
    logger = logging.getLogger(__name__)
    logger.setLevel("DEBUG")
    pytest.main([__file__, "-xs"])
