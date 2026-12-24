# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import re
import warnings

import numpy as np
import pytest

from pandapower.create import (
    create_buses,
    create_ext_grid,
    create_load,
    create_shunt,
    create_switch,
    create_trafo_characteristic,
    create_transformer3w_from_parameters,
    create_transformer_from_parameters,
)
from pandapower.network import pandapowerNet
from pandapower.run import runpp
from pandapower.shortcircuit.calc_sc import calc_sc


@pytest.fixture
def net_transformer():
    net = pandapowerNet(name="net_transformer", sn_mva=2)
    b1a, b1b, b2 = create_buses(net, 3, vn_kv=[10.0, 10.0, 0.4])
    create_buses(net, 1, vn_kv=0.4, in_service=False)  # add out of service bus to test oos indexing
    create_ext_grid(net, b1a, s_sc_max_mva=100.0, s_sc_min_mva=40.0, rx_min=0.1, rx_max=0.1)
    create_switch(net, b1a, b1b, et="b")
    create_transformer_from_parameters(
        net,
        b1b,
        b2,
        vn_hv_kv=11.0,
        vn_lv_kv=0.42,
        vk_percent=6.0,
        vkr_percent=0.5,
        pfe_kw=14,
        shift_degree=0.0,
        tap_side="hv",
        tap_neutral=0,
        tap_min=-2,
        tap_max=2,
        tap_pos=2,
        tap_step_percent=2.5,
        parallel=2,
        sn_mva=0.4,
        i0_percent=0.5,
        tap_changer_type="Ratio",
    )
    # adding a shunt shouldn't change the result:
    create_shunt(net, b2, q_mvar=0.050, p_mw=0.0500)
    return net


def test_max_10_trafo(net_transformer):
    net = net_transformer
    calc_sc(net, case="max", ip=True, ith=True, lv_tol_percent=10.0)
    assert abs(net.res_bus_sc.ikss_ka.at[0] - 5.77350301940194) < 1e-5
    assert abs(net.res_bus_sc.ikss_ka.at[1] - 5.77350301940194) < 1e-5
    assert abs(net.res_bus_sc.ikss_ka.at[2] - 16.992258758) < 1e-5

    assert abs(net.res_bus_sc.ip_ka.at[0] - 14.25605) < 1e-5
    assert abs(net.res_bus_sc.ip_ka.at[1] - 14.25605) < 1e-5
    assert abs(net.res_bus_sc.ip_ka.at[2] - 42.739927153) < 1e-5

    assert abs(net.res_bus_sc.ith_ka.at[0] - 5.8711913689) < 1e-5
    assert abs(net.res_bus_sc.ith_ka.at[1] - 5.8711913689) < 1e-5
    assert abs(net.res_bus_sc.ith_ka.at[2] - 17.328354145) < 1e-5


def test_max_6_trafo(net_transformer):
    net = net_transformer
    with pytest.warns(UserWarning, match="Calculation does not support calculation of voltages and .*"):
        calc_sc(net, case="max", ip=True, ith=True, lv_tol_percent=6.0)
    assert abs(net.res_bus_sc.ikss_ka.at[0] - 5.77350301940194) < 1e-5
    assert abs(net.res_bus_sc.ikss_ka.at[1] - 5.77350301940194) < 1e-5
    assert abs(net.res_bus_sc.ikss_ka.at[2] - 16.905912296) < 1e-5

    assert abs(net.res_bus_sc.ip_ka.at[0] - 14.256046241) < 1e-5
    assert abs(net.res_bus_sc.ip_ka.at[1] - 14.256046241) < 1e-5
    assert abs(net.res_bus_sc.ip_ka.at[2] - 42.518706441) < 1e-5

    assert abs(net.res_bus_sc.ith_ka.at[0] - 5.8711913689) < 1e-5
    assert abs(net.res_bus_sc.ith_ka.at[1] - 5.8711913689) < 1e-5
    assert abs(net.res_bus_sc.ith_ka.at[2] - 17.240013111) < 1e-5


def test_min_10_trafo(net_transformer):
    net = net_transformer
    calc_sc(net, case="min", ip=True, ith=True, lv_tol_percent=10.0)
    assert abs(net.res_bus_sc.ikss_ka.at[0] - 2.309401) < 1e-5
    assert abs(net.res_bus_sc.ikss_ka.at[1] - 2.309401) < 1e-5
    assert abs(net.res_bus_sc.ikss_ka.at[2] - 12.317352187) < 1e-5

    assert abs(net.res_bus_sc.ip_ka.at[0] - 5.702418) < 1e-5
    assert abs(net.res_bus_sc.ip_ka.at[1] - 5.702418) < 1e-5
    assert abs(net.res_bus_sc.ip_ka.at[2] - 30.911013102) < 1e-5

    assert abs(net.res_bus_sc.ith_ka.at[0] - 2.348476) < 1e-5
    assert abs(net.res_bus_sc.ith_ka.at[1] - 2.348476) < 1e-5
    assert abs(net.res_bus_sc.ith_ka.at[2] - 12.556071768) < 1e-5


def test_min_6_trafo(net_transformer):
    net = net_transformer
    calc_sc(net, case="min", ip=True, ith=True, lv_tol_percent=6.0)
    assert abs(net.res_bus_sc.ikss_ka.at[0] - 2.309401) < 1e-5
    assert abs(net.res_bus_sc.ikss_ka.at[1] - 2.309401) < 1e-5
    assert abs(net.res_bus_sc.ikss_ka.at[2] - 13.001649531) < 1e-5

    assert abs(net.res_bus_sc.ip_ka.at[0] - 5.702418) < 1e-5
    assert abs(net.res_bus_sc.ip_ka.at[1] - 5.702418) < 1e-5
    assert abs(net.res_bus_sc.ip_ka.at[2] - 32.628291607) < 1e-5

    assert abs(net.res_bus_sc.ith_ka.at[0] - 2.348476) < 1e-5
    assert abs(net.res_bus_sc.ith_ka.at[1] - 2.348476) < 1e-5
    assert abs(net.res_bus_sc.ith_ka.at[2] - 13.253631311) < 1e-5


def test_min_10_trafo_2ph(net_transformer):
    net = net_transformer
    calc_sc(net, fault="2ph", case="min", ip=True, ith=True, lv_tol_percent=10.0)
    assert abs(net.res_bus_sc.ikss_ka.at[0] - 2.0000000702) < 1e-5
    assert abs(net.res_bus_sc.ikss_ka.at[2] - 10.667139901) < 1e-5

    assert abs(net.res_bus_sc.ip_ka.at[0] - 4.9384391739) < 1e-5
    assert abs(net.res_bus_sc.ip_ka.at[2] - 26.769722603) < 1e-5


#    assert (abs(net.res_bus_sc.ith_ka.at[0] - 2.0000000702) <1e-5)
#    assert (abs(net.res_bus_sc.ith_ka.at[2] - 11.182525915) <1e-5)


def _tap_table_sc_net(use_table: bool) -> pandapowerNet:
    net = pandapowerNet(name="test_tap_table_shared_characteristic")
    b1 = create_buses(net, 1, vn_kv=20.0)[0]
    create_ext_grid(net, b1, s_sc_max_mva=500.0, s_sc_min_mva=400.0, rx_min=0.1, rx_max=0.1)
    for tap_pos, vk_percent in ((1, 6.0), (2, 12.0)):
        b2 = create_buses(net, 1, vn_kv=0.4)[0]
        tap_kwargs = (
            {"tap_changer_type": "Tabular", "tap_dependency_table": True, "id_characteristic_table": 0}
            if use_table
            else {}
        )
        create_transformer_from_parameters(
            net,
            b1,
            b2,
            sn_mva=1.0,
            vn_hv_kv=20.0,
            vn_lv_kv=0.4,
            vk_percent=8.0 if use_table else vk_percent,
            vkr_percent=0.5,
            pfe_kw=0.0,
            i0_percent=0.0,
            tap_side="hv",
            tap_neutral=0,
            tap_min=-2,
            tap_max=2,
            tap_pos=tap_pos,
            **tap_kwargs,
        )
    create_trafo_characteristic(
        net,
        {
            "step": [-2, -1, 0, 1, 2],
            "voltage_ratio": [1.0] * 5,
            "angle_deg": [0.0] * 5,
            "vk_percent": [4.0, 5.0, 8.0, 6.0, 12.0],
            "vkr_percent": [0.5] * 5,
        },
        index=0,
    )
    return net


@pytest.mark.parametrize("descending", [False, True])
def test_tap_table_shared_characteristic(descending):
    # transformers that share an id_characteristic_table take vk_percent and vkr_percent from the row of their own
    # tap position, whatever the order of the table rows (#3368)
    net = _tap_table_sc_net(use_table=True)
    if descending:
        net.trafo_characteristic_table = net.trafo_characteristic_table.iloc[::-1]
    net_direct = _tap_table_sc_net(use_table=False)
    calc_sc(net, case="min")
    calc_sc(net_direct, case="min")
    assert np.allclose(net.res_bus_sc.ikss_ka.values, net_direct.res_bus_sc.ikss_ka.values, rtol=1e-12, atol=0)


@pytest.mark.parametrize("tap_pos", [3, 2.5])
def test_tap_table_missing_step(tap_pos):
    # a tap position without a row in trafo_characteristic_table raises an error (#3368), also a fractional one,
    # whose error must come before any warning of the table lookup
    net = _tap_table_sc_net(use_table=True)
    net.trafo.at[1, "tap_pos"] = tap_pos
    step = re.escape(str(tap_pos)) if isinstance(tap_pos, float) else rf"{tap_pos}(\.0)?"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match=rf"no row in trafo_characteristic_table .*\(0(\.0)?, {step}\)"):
            calc_sc(net, case="min")


def _tap_table_sc_net_trafo3w(shared: bool) -> pandapowerNet:
    net = pandapowerNet(name="test_tap_table_shared_characteristic_trafo3w")
    b1 = create_buses(net, 1, vn_kv=110.0)[0]
    create_ext_grid(net, b1, s_sc_max_mva=3000.0, s_sc_min_mva=2000.0, rx_min=0.1, rx_max=0.1)
    taps = (("mv", False, -2), ("lv", False, 1), ("hv", True, 2), ("lv", True, -1))
    for i, (tap_side, tap_at_star_point, tap_pos) in enumerate(taps):
        b2, b3 = create_buses(net, 2, vn_kv=[20.0, 10.0])
        create_transformer3w_from_parameters(
            net,
            b1,
            b2,
            b3,
            vn_hv_kv=110.0,
            vn_mv_kv=20.0,
            vn_lv_kv=10.0,
            sn_hv_mva=40.0,
            sn_mv_mva=40.0,
            sn_lv_mva=20.0,
            vk_hv_percent=12.0,
            vk_mv_percent=5.0,
            vk_lv_percent=18.0,
            vkr_hv_percent=0.4,
            vkr_mv_percent=0.3,
            vkr_lv_percent=0.5,
            pfe_kw=0.0,
            i0_percent=0.0,
            tap_side=tap_side,
            tap_neutral=0,
            tap_min=-2,
            tap_max=2,
            tap_pos=tap_pos,
            tap_at_star_point=tap_at_star_point,
            tap_changer_type="Tabular",
            tap_dependency_table=True,
            id_characteristic_table=0 if shared else i,
        )
        create_load(net, b2, p_mw=3.0, q_mvar=1.0)
        create_load(net, b3, p_mw=2.0, q_mvar=0.5)
    for id_characteristic in [0] if shared else range(len(taps)):
        create_trafo_characteristic(
            net,
            {
                "step": [-2, -1, 0, 1, 2],
                "voltage_ratio": [0.96, 0.98, 1.0, 1.02, 1.04],
                "angle_deg": [-1.0, -0.5, 0.0, 0.5, 1.0],
                "vk_hv_percent": [11.0, 11.5, 12.0, 12.5, 13.0],
                "vkr_hv_percent": [0.4] * 5,
                "vk_mv_percent": [4.6, 4.8, 5.0, 5.2, 5.4],
                "vkr_mv_percent": [0.3] * 5,
                "vk_lv_percent": [19.0, 18.5, 18.0, 17.5, 17.0],
                "vkr_lv_percent": [0.5] * 5,
            },
            index=id_characteristic,
        )
    # the order of the transformer rows does not matter
    net.trafo3w = net.trafo3w.iloc[[2, 0, 3, 1]]
    return net


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("mode", ["max", "min", "pre_fault_voltage"])
def test_tap_table_shared_characteristic_trafo3w(mode, descending):
    # three-winding transformers that share an id_characteristic_table take their values from the row of their own
    # tap position, whatever the order of the table rows (#3368)
    net = _tap_table_sc_net_trafo3w(shared=True)
    if descending:
        net.trafo_characteristic_table = net.trafo_characteristic_table.iloc[::-1]
    net_separate = _tap_table_sc_net_trafo3w(shared=False)
    for n in (net, net_separate):
        if mode == "pre_fault_voltage":
            runpp(n)
            calc_sc(n, case="max", use_pre_fault_voltage=True)
        else:
            calc_sc(n, case=mode)
    ikss_ka = net.res_bus_sc.ikss_ka.to_numpy()
    assert np.allclose(ikss_ka, net_separate.res_bus_sc.ikss_ka.to_numpy(), rtol=1e-12, atol=0)
    # the transformers are at different tap positions, so the currents at their mv buses differ
    assert len(np.unique(ikss_ka[[1, 3, 5, 7]].round(6))) == 4


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
