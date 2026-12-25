# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import numpy as np
import pytest

from pandapower.create import (
    create_buses,
    create_ext_grid,
    create_impedance,
    create_lines,
    create_sgen,
    create_transformer,
)
from pandapower.network import pandapowerNet
from pandapower.shortcircuit.calc_sc import calc_sc
from test.shortcircuit.test_meshing_detection import (
    meshed_grid,  # noqa: F401
)


# @pytest.fixture  # TODO: convert to fixture: duplicate as fixture in test_sc_multi_bus.py
def radial_grid():
    net = pandapowerNet(name="radial_grid", sn_mva=2.0)
    (b0,) = create_buses(net, 1, 220)
    b1, b2, b3 = create_buses(net, 3, 110)
    create_ext_grid(net, b0, s_sc_max_mva=100.0, s_sc_min_mva=80.0, rx_min=0.4, rx_max=0.4)
    create_transformer(net, b0, b1, "100 MVA 220/110 kV")
    create_lines(
        net,
        [b1, b2],
        [b2, b3],
        line_params=["305-AL1/39-ST1A 110.0", "N2XS(FL)2Y 1x185 RM/35 64/110 kV"],
        length_km=[20.0, 15.0],
    )
    return net


# @pytest.fixture  # TODO: convert to fixture: duplicate as fixture in test_sc_multi_bus.py
def three_bus_big_sgen_example():
    net = pandapowerNet(name="three_bus_big_sgen_example", sn_mva=4)
    b1, b2, b3 = create_buses(net, 3, 110)

    create_ext_grid(net, b1, s_sc_max_mva=100.0, s_sc_min_mva=80.0, rx_min=0.4, rx_max=0.4)
    create_lines(
        net,
        [b1, b2],
        [b2, b3],
        line_params=["305-AL1/39-ST1A 110.0", "N2XS(FL)2Y 1x185 RM/35 64/110 kV"],
        length_km=[20.0, 15.0],
    )
    net.line["endtemp_degree"] = 80

    create_sgen(net, b2, sn_mva=200.0, p_mw=0, k=1.2)
    return net


def test_radial_network():
    net = radial_grid()
    sc_bus = 3
    calc_sc(net)
    ik = net.res_bus_sc.ikss_ka.at[sc_bus]
    calc_sc(net, bus=sc_bus, branch_results=True)

    assert np.isclose(net.res_line_sc.ikss_ka.at[1], ik)
    assert np.isclose(net.res_line_sc.ikss_ka.at[0], ik)
    assert np.isclose(net.res_trafo_sc.ikss_lv_ka.at[0], ik)
    trafo_ratio = net.trafo.vn_lv_kv.values / net.trafo.vn_hv_kv.values
    assert np.isclose(net.res_trafo_sc.ikss_hv_ka.at[0], ik * trafo_ratio)

    for inv_y in (False, True):
        sc_bus = 2
        calc_sc(net, inverse_y=inv_y, branch_results=True)
        ik = net.res_bus_sc.ikss_ka.at[sc_bus]
        calc_sc(net, bus=sc_bus, branch_results=True)

        assert np.isclose(net.res_line_sc.ikss_ka.at[1], 0)
        assert np.isclose(net.res_line_sc.ikss_ka.at[0], ik)
        assert np.isclose(net.res_trafo_sc.ikss_lv_ka.at[0], ik)
        trafo_ratio = net.trafo.vn_lv_kv.values / net.trafo.vn_hv_kv.values
        assert np.isclose(net.res_trafo_sc.ikss_hv_ka.at[0], ik * trafo_ratio)


def test_meshed_network(meshed_grid):
    net = meshed_grid
    calc_sc(net)
    sc_bus = 5
    ik = net.res_bus_sc.ikss_ka.at[sc_bus]

    for inv_y in (False, True):
        calc_sc(net, bus=sc_bus, inverse_y=inv_y, branch_results=True)

        line_flow_into_sc = net.res_line_sc.ikss_ka[(net.line.to_bus == sc_bus) | (net.line.from_bus == sc_bus)].sum()
        assert np.isclose(line_flow_into_sc, ik, atol=2e-3)


def test_big_gen_network_calc_sc():
    net = three_bus_big_sgen_example()

    for inv_y in (False, True):
        sc_bus = 0
        calc_sc(net, bus=sc_bus, branch_results=True, inverse_y=inv_y)

        assert np.isclose(net.res_line_sc.ikss_ka.at[0], 1.25967331, atol=1e-3)
        assert np.isclose(net.res_line_sc.ikss_ka.at[1], 0.0, atol=1e-3)

        sc_bus = 2
        calc_sc(net, bus=sc_bus, branch_results=True, inverse_y=inv_y)
        assert np.isclose(net.res_line_sc.ikss_ka.at[0], 0.46221808, atol=1e-3)
        assert np.isclose(net.res_line_sc.ikss_ka.at[1], 1.72233192, atol=1e-3)


cases = [
    (10, "min", [72.16878364, 49.868725]),
    (10, "max", [144.337567, 81.818773]),
    (6, "min", [72.168784, 50.761055]),
    (6, "max", [144.337567, 80.016087]),
]


@pytest.mark.parametrize("tolerance, case, values", cases)
def test_iec60909_on_single_branch(tolerance, case, values):
    net = pandapowerNet(name="test_iec60909_on_single_branch")
    b1, b2 = create_buses(net, 2, vn_kv=0.4)
    create_ext_grid(net, b1, s_sc_max_mva=100.0, s_sc_min_mva=50.0, rx_min=1, rx_max=1)
    create_impedance(net, b1, b2, 0.01, 0, 1)
    calc_sc(net, case=case, lv_tol_percent=tolerance)
    assert np.allclose(net.res_bus_sc.ikss_ka, values, atol=1e-3)


def test_check_connectivity_false_does_not_need_or_reuse_earlier_masks():
    net = radial_grid()
    calc_sc(net, check_connectivity=False)
    expected = net.res_bus_sc.ikss_ka.copy()

    net.line.loc[1, "in_service"] = False
    calc_sc(net)
    net.line.loc[1, "in_service"] = True
    calc_sc(net, check_connectivity=False)

    assert not expected.isna().any()
    assert np.allclose(net.res_bus_sc.ikss_ka, expected)


def test_check_connectivity_false_ignores_elements_at_isolated_buses():
    net = radial_grid()
    create_sgen(net, 3, p_mw=1, sn_mva=1, k=1.2)
    net.line.loc[1, "in_service"] = False

    calc_sc(net, check_connectivity=False)

    assert not net.res_bus_sc.ikss_ka.iloc[:3].isna().any()
    assert np.isnan(net.res_bus_sc.ikss_ka.iloc[3])


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
