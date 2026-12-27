# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import copy
import os

import numpy as np
import pytest

from pandapower.auxiliary import get_free_id
from pandapower.create import (
    create_buses,
    create_ext_grid,
    create_gen,
    create_impedance,
    create_line_from_parameters,
    create_lines,
    create_sgen,
    create_switch,
    create_transformer,
    create_transformer3w_from_parameters,
    create_transformer_from_parameters,
    create_xward,
)
from pandapower.file_io import from_json
from pandapower.network import pandapowerNet
from pandapower.networks.tutorial_networks import vde_232
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.std_types import add_zero_impedance_parameters, create_std_type
from test import test_path


def check_results(net: pandapowerNet, vc, result):
    res_ika = net.res_bus_sc[(net.bus.zone == vc) & net.bus.in_service].ikss_ka.values
    if not np.allclose(result, res_ika, rtol=0, atol=1e-6):
        raise ValueError(f"Incorrect results for vector group {vc}", res_ika, result)


def add_network(net: pandapowerNet, vector_group):
    (b1,) = create_buses(net, 1, 110, zone=vector_group, index=get_free_id(net.bus))
    (b2,) = create_buses(net, 1, 20, zone=vector_group)
    create_buses(net, 1, 20, in_service=False)
    b3, b4 = create_buses(net, 2, 20, zone=vector_group)
    create_buses(net, 1, 20)

    create_ext_grid(net, b1, s_sc_max_mva=100, s_sc_min_mva=100, rx_min=0.35, rx_max=0.35)
    net.ext_grid["r0x0_max"] = 0.4
    net.ext_grid["x0x_max"] = 1.0

    net.ext_grid["r0x0_min"] = 0.4
    net.ext_grid["x0x_min"] = 1.0

    create_std_type(
        net,
        {
            "r_ohm_per_km": 0.122,
            "x_ohm_per_km": 0.112,
            "c_nf_per_km": 304,
            "max_i_ka": 0.421,
            "endtemp_degree": 70.0,
            "r0_ohm_per_km": 0.244,
            "x0_ohm_per_km": 0.336,
            "c0_nf_per_km": 2000,
            "g0_us_per_km": 0,
        },
        "unsymmetric_line_type",
    )
    (l1,) = create_lines(
        net, b2, b3, length_km=10, line_params="unsymmetric_line_type", index=get_free_id(net.line) + 1
    )
    l2, _ = create_lines(
        net, [b3, b3], [b4, b4], length_km=15, line_params="unsymmetric_line_type", in_service=[True, False]
    )

    transformer_type = {
        "i0_percent": 0.071,
        "pfe_kw": 29,
        "vkr_percent": 0.282,
        "sn_mva": 25,
        "vn_lv_kv": 20.0,
        "vn_hv_kv": 110.0,
        "vk_percent": 11.2,
        "shift_degree": 150,
        "vector_group": vector_group,
        "tap_side": "hv",
        "tap_neutral": 0,
        "tap_min": -9,
        "tap_max": 9,
        "tap_step_degree": 0,
        "tap_step_percent": 1.5,
        "tap_phase_shifter": "Ratio",
        "vk0_percent": 5,
        "vkr0_percent": 0.4,
        "mag0_percent": 1000,
        "mag0_rx": 0.4,
        "si0_hv_partial": 0.9,
    }
    create_std_type(net, transformer_type, vector_group, "trafo")
    t1 = create_transformer(net, b1, b2, std_type=vector_group, parallel=2, index=get_free_id(net.trafo) + 1)
    create_transformer(net, b1, b2, std_type=vector_group, in_service=False)
    add_zero_impedance_parameters(net)
    return l1, l2, t1


def test_1ph_shortcircuit():
    # vector groups without "N" have no impact on the 1ph
    results = {
        "Yy": [0.52209347337, 0.74400073149, 0.74563682772, 0.81607276962],
        "Yyn": [0.52209347337, 2.5145986133, 1.6737892808, 1.1117955913],
        "Yd": [0.52209347337, 0.74400073149, 0.74563682772, 0.81607276962],
        "YNy": [0.6291931171, 0.74400073149, 0.74563682772, 0.81607276962],
        "YNyn": [0.62623661918, 2.9829679356, 1.8895041867, 1.2075537026],
        "YNd": [0.75701600162, 0.74400073149, 0.74563682772, 0.81607276962],
        "Dy": [0.52209347337, 0.74400073149, 0.74563682772, 0.81607276962],
        "Dyn": [0.52209347337, 3.5054043285, 2.1086590382, 1.2980120038],
        "Dd": [0.52209347337, 0.74400073149, 0.74563682772, 0.81607276962],
    }

    for vc, result in results.items():
        net = pandapowerNet(name=f"test_1ph_shortcircuit {vc}", sn_mva=17)
        add_network(net, vc)
        try:
            calc_sc(net, fault="1ph", case="max")
        except Exception as e:  # noqa: BLE001
            raise UserWarning(f"{e!s}: Did not converge after adding transformer with vector group {vc}")
        check_results(net, vc, result)


def test_1ph_shortcircuit_3w():
    # vector groups without "N" have no impact on the 1ph
    # here we check both functions, with Y invertion and with LU factorization for individual buses
    # The currents are taken from the calculation with commercial software for reference
    results = {
        "ddd": [1.5193429, 0, 0],
        "ddy": [1.5193429, 0, 0],
        "dyd": [1.5193429, 0, 0],
        "dyy": [1.5193429, 0, 0],
        "ydd": [1.5193429, 0, 0],
        "ydy": [1.5193429, 0, 0],
        "yyd": [1.5193429, 0, 0],
        "yyy": [1.5193429, 0, 0],
        "ynyd": [1.783257, 0, 0],
        "yndy": [1.79376470, 0, 0],  # ok
        "yynd": [1.5193429, 3.339398, 0],
        "ydyn": [1.5193429, 0, 8.836452],  # ok
        "ynynd": [1.783257, 3.499335, 0],
        "yndyn": [1.79376470, 0, 9.04238714],  # ok
        "yndd": [1.843545, 0, 0],
        "ynyy": [1.5193429, 0, 0],  # ok but why?
        "dynyn": [
            1.51934281,
            3.4130868,
            8.86290334,
        ],  # Please verify with your commercial software -> results from sc calculations
    }

    for vg, result in results.items():
        net = single_3w_trafo_grid(vg)
        calc_sc(net, fault="1ph", case="max")
        assert np.allclose(net.res_bus_sc.ikss_ka.values, result, rtol=0, atol=1e-6)

        net2 = single_3w_trafo_grid(vg)
        for bus in net2.bus.index.values:
            calc_sc(net2, fault="1ph", case="max", inverse_y=False, bus=bus)
            assert np.allclose(net.res_bus_sc.ikss_ka.at[bus], net2.res_bus_sc.ikss_ka.at[bus], rtol=0, atol=1e-9)


def test_1ph_shortcircuit_min():
    results = {
        "Yy": [0.52209345151, 0.66680074537, 0.66803609106, 0.72571559085],
        "Yyn": [0.52209345151, 2.40601861813, 1.54211362172, 0.99258179645],
        "Yd": [0.52209345151, 0.66680074537, 0.66803609106, 0.72571559085],
        "YNy": [0.62305132639, 0.66680074537, 0.66803609106, 0.72571559085],
        "YNyn": [0.62019004941, 2.90615348290, 1.75300032937, 1.07961489722],
        "YNd": [0.75372631070, 0.66680074537, 0.66803609106, 0.72571559085],
        "Dy": [0.52209345151, 0.66680074537, 0.66803609106, 0.72571559085],
        "Dyn": [0.52209345151, 3.42429321754, 1.94906060941, 1.15434123431],
        "Dd": [0.52209345151, 0.66680074537, 0.66803609106, 0.72571559085],
    }
    #        "Yy": [0.52209346201, 0.66632662571, 0.66756160176, 0.72517293174],
    #        "Yyn": [0.52209346201, 2.4135757259, 1.545054139, 0.99373917957],
    #        "Yd": [0.52209346201, 0.66632662571, 0.66756160176, 0.72517293174],
    #        "YNy": [0.62316686505, 0.66632662571, 0.66756160176, 0.72517293174],
    #        "YNyn": [0.620287259, 2.9155736491, 1.7561556936, 1.0807305212],
    #        "YNd": [0.75434229157, 0.66632662571, 0.66756160176, 0.72517293174],
    #        "Dy": [0.52209346201, 0.66632662571, 0.66756160176, 0.72517293174],
    #        "Dyn": [0.52209346201, 3.4393798093, 1.9535982949, 1.1558364456],
    #        "Dd": [0.52209346201, 0.66632662571, 0.66756160176, 0.72517293174]
    #    }

    for inv_y in (False, True):
        for vc, result in results.items():
            net = pandapowerNet(name=f"test_1ph_shortcircuit_min {inv_y} {vc}", sn_mva=16)
            add_network(net, vc)
            try:
                calc_sc(net, fault="1ph", case="min", inverse_y=inv_y)
            except Exception as e:  # noqa: BLE001
                raise UserWarning(f"{e!s}: Did not converge after adding transformer with vector group {vc}")
            check_results(net, vc, result)


def test_1ph_shortcircuit_with_xward():
    """An xward has no zero sequence parameters, so it must not change the zero sequence impedance."""
    net = pandapowerNet(name="test_1ph_shortcircuit_with_xward")
    b1, b2 = create_buses(net, 2, vn_kv=20.0)
    create_ext_grid(net, b1, s_sc_max_mva=1000, rx_max=0.1, x0x_max=1.0, r0x0_max=0.1)
    create_line_from_parameters(
        net,
        b1,
        b2,
        length_km=1,
        r_ohm_per_km=1,
        x_ohm_per_km=1,
        c_nf_per_km=1,
        r0_ohm_per_km=1,
        x0_ohm_per_km=1,
        c0_nf_per_km=1,
        max_i_ka=1,
    )
    calc_sc(net, fault="1ph", case="max")
    z0 = net.res_bus_sc[["rk0_ohm", "xk0_ohm"]].values

    create_xward(net, b2, ps_mw=1, qs_mvar=1, pz_mw=1, qz_mvar=1, r_ohm=1, x_ohm=10, vm_pu=1.0)
    calc_sc(net, fault="1ph", case="max")

    assert np.allclose(net.res_bus_sc[["rk0_ohm", "xk0_ohm"]].values, z0)


def test_iec60909_example_4():
    file = os.path.join(test_path, "test_files", "IEC60909-4_example.json")
    net = from_json(file)
    for inv_y in (False, True):
        calc_sc(net, fault="1ph", inverse_y=inv_y)
        assert np.isclose(net.res_bus_sc[net.bus.name == "Q"].ikss_ka.values[0], 10.05957231)
        assert np.isclose(net.res_bus_sc[net.bus.name == "T2LV"].ikss_ka.values[0], 34.467353142)
        assert np.isclose(net.res_bus_sc[net.bus.name == "F1"].ikss_ka.values[0], 35.53066312)
        assert np.isclose(net.res_bus_sc[net.bus.name == "F2"].ikss_ka.values[0], 34.89135137)
        assert np.isclose(net.res_bus_sc[net.bus.name == "F3"].ikss_ka.values[0], 5.0321033105)
        assert np.isclose(net.res_bus_sc[net.bus.name == "Cable/Line IC"].ikss_ka.values[0], 16.362586813)


def test_iec60909_example_4_bus_selection():
    file = os.path.join(test_path, "test_files", "IEC60909-4_example.json")
    net = from_json(file)
    for inv_y in (False, True):
        calc_sc(net, fault="1ph", inverse_y=inv_y, bus=net.bus[net.bus.name.isin(("F1", "F2"))].index)
        assert np.isclose(net.res_bus_sc.at[net.bus[net.bus.name == "F1"].index[0], "ikss_ka"], 35.53066312)
        assert np.isclose(net.res_bus_sc.at[net.bus[net.bus.name == "F2"].index[0], "ikss_ka"], 34.89135137)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_iec60909_example_4_bus_selection_br_res(inverse_y):
    file = os.path.join(test_path, "test_files", "IEC60909-4_example.json")
    net = from_json(file)
    calc_sc(
        net, fault="1ph", inverse_y=inverse_y, bus=net.bus[net.bus.name.isin(("F1", "F2"))].index, branch_results=True
    )
    calc_sc(
        net,
        fault="1ph",
        inverse_y=inverse_y,
        bus=net.bus[net.bus.name.isin(("F1", "F2"))].index,
        branch_results=True,
        return_all_currents=True,
    )
    assert np.isclose(net.res_bus_sc.at[net.bus[net.bus.name == "F1"].index[0], "ikss_ka"], 35.53066312)
    assert np.isclose(net.res_bus_sc.at[net.bus[net.bus.name == "F2"].index[0], "ikss_ka"], 34.89135137)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_1ph_with_switches(inverse_y):
    net = pandapowerNet(name="test_1ph_with_switches", sn_mva=67)
    vc = "Yy"
    l1, l2, _ = add_network(net, vc)
    calc_sc(net, fault="1ph", case="max", inverse_y=inverse_y)
    create_lines(
        net,
        net.line.to_bus.at[l2],
        net.line.from_bus.at[l1],
        length_km=15,
        line_params="unsymmetric_line_type",
        parallel=2,
    )
    add_zero_impedance_parameters(net)
    create_switch(net, bus=net.line.to_bus.at[l2], element=l2, et="l", closed=False)
    calc_sc(net, fault="1ph", case="max")
    check_results(net, vc, [0.52209347338, 2.0620266652, 2.3255761263, 2.3066467489])


def single_3w_trafo_grid(vector_group, sn_mva=123):
    net = pandapowerNet(name="single_3w_trafo_grid", sn_mva=sn_mva)
    b1, b2, b3 = create_buses(net, 3, vn_kv=[380.0, 110.0, 30.0], geodata=[(1, 1), (0, 1), (1, 0)])
    create_ext_grid(
        net,
        b1,
        s_sc_max_mva=1000,
        s_sc_min_mva=800,
        rx_max=0.1,
        x0x_max=1,
        r0x0_max=0.1,
        rx_min=0.1,
        x0x_min=1,
        r0x0_min=0.1,
    )

    create_transformer3w_from_parameters(
        net,
        hv_bus=b1,
        mv_bus=b2,
        lv_bus=b3,
        vn_hv_kv=400,
        vn_mv_kv=120,
        vn_lv_kv=30,
        sn_hv_mva=350,
        sn_mv_mva=350,
        sn_lv_mva=50,
        pfe_kw=0,
        i0_percent=0,
        vk_hv_percent=21,
        vkr_hv_percent=0.26,
        vk_mv_percent=7,
        vkr_mv_percent=0.16,
        vk_lv_percent=10.0,
        vkr_lv_percent=0.16,
        vk0_hv_percent=44.1,
        vkr0_hv_percent=0.26,
        vk0_mv_percent=6.2996,
        vkr0_mv_percent=0.03714,
        vk0_lv_percent=6.2996,
        vkr0_lv_percent=0.03714,
        vector_group=vector_group,
    )
    return net


def iec_60909_4_small(n_t3=1, num_earth=1, with_gen=False):
    net = pandapowerNet(name="iec_60909_4_small", sn_mva=3)

    b1, b2, b3, b5, b8, hg2 = create_buses(net, 6, vn_kv=[380.0, 110.0, 110.0, 110.0, 30.0, 10.0])

    create_ext_grid(
        net,
        b1,
        s_sc_max_mva=38 * 380 * np.sqrt(3),
        rx_max=0.1,
        x0x_max=3,
        r0x0_max=0.15,
        s_sc_min_mva=38 * 380 * np.sqrt(3) / 10,
        rx_min=0.1,
        x0x_min=3,
        r0x0_min=0.15,
    )
    create_ext_grid(
        net,
        b5,
        s_sc_max_mva=16 * 110 * np.sqrt(3),
        rx_max=0.1,
        x0x_max=3.3,
        r0x0_max=0.2,
        s_sc_min_mva=16 * 110 * np.sqrt(3) / 10,
        rx_min=0.1,
        x0x_min=3.3,
        r0x0_min=0.2,
    )

    if num_earth == 1:
        vector_group = ("YYNd", "YNYd")
    else:
        vector_group = ("YNYNd", "YNYNd")

    if n_t3 == 2:
        create_transformer3w_from_parameters(
            net,
            hv_bus=b1,
            mv_bus=b2,
            lv_bus=b8,
            vn_hv_kv=400,
            vn_mv_kv=120,
            vn_lv_kv=30,
            sn_hv_mva=350,
            sn_mv_mva=350,
            sn_lv_mva=50,
            pfe_kw=0,
            i0_percent=0,
            vk_hv_percent=21,
            vkr_hv_percent=0.26,
            vk_mv_percent=7,
            vkr_mv_percent=0.16,
            vk_lv_percent=10.0,
            vkr_lv_percent=0.16,
            vk0_hv_percent=44.1,
            vkr0_hv_percent=0.26,
            vk0_mv_percent=6.2996,
            vkr0_mv_percent=0.03714,
            vk0_lv_percent=6.2996,
            vkr0_lv_percent=0.03714,
            vector_group=vector_group[0],
        )
    create_transformer3w_from_parameters(
        net,
        hv_bus=b1,
        mv_bus=b2,
        lv_bus=b8,
        vn_hv_kv=400,
        vn_mv_kv=120,
        vn_lv_kv=30,
        sn_hv_mva=350,
        sn_mv_mva=350,
        sn_lv_mva=50,
        pfe_kw=0,
        i0_percent=0,
        vk_hv_percent=21,
        vkr_hv_percent=0.26,
        vk_mv_percent=7,
        vkr_mv_percent=0.16,
        vk_lv_percent=10.0,
        vkr_lv_percent=0.16,
        vk0_hv_percent=44.1,
        vkr0_hv_percent=0.26,
        vk0_mv_percent=6.2996,
        vkr0_mv_percent=0.03714,
        vk0_lv_percent=6.2996,
        vkr0_lv_percent=0.03714,
        vector_group=vector_group[1],
    )

    create_lines(
        net,
        b2,
        b3,
        name="L1",
        length_km=20,
        line_params={
            "r_ohm_per_km": 0.12,
            "x_ohm_per_km": 0.39,
            "c_nf_per_km": 0,
            "max_i_ka": 0,  # FIXME: Optional for SC
            "r0_ohm_per_km": 0.32,
            "x0_ohm_per_km": 1.26,
            "c0_nf_per_km": 0,
            "g0_us_per_km": 0,
        },
        endtemp_degree=80,
    )
    create_lines(
        net,
        [b2, b5],
        [b5, b2],
        name=["L3a", "L3b"],
        length_km=5,
        line_params={
            "r_ohm_per_km": 0.12,
            "x_ohm_per_km": 0.39,
            "c_nf_per_km": 0,
            "max_i_ka": 0,
            "r0_ohm_per_km": 0.52,
            "x0_ohm_per_km": 1.86,
            "c0_nf_per_km": 0,
            "g0_us_per_km": 0,
        },
        endtemp_degree=80,
    )
    create_lines(
        net,
        b5,
        b3,
        name="L4",
        length_km=10,
        c_nf_per_km=0,
        max_i_ka=0,
        line_params={
            "r_ohm_per_km": 0.096,
            "x_ohm_per_km": 0.388,
            "r0_ohm_per_km": 0.22,
            "x0_ohm_per_km": 1.1,
            "c0_nf_per_km": 0,
            "g0_us_per_km": 0,
        },
        endtemp_degree=80,
    )

    if with_gen:
        t1 = create_transformer_from_parameters(
            net,
            b3,
            hg2,
            sn_mva=100,
            pfe_kw=0,
            i0_percent=0,
            vn_hv_kv=120.0,
            vn_lv_kv=10.5,
            vk_percent=12,
            vkr_percent=0.5,
            vk0_percent=12,
            vkr0_percent=0.5,
            mag0_percent=10000,
            mag0_rx=0,
            si0_hv_partial=0.5,
            shift_degree=5,
            vector_group="Yd",
            power_station_unit=True,
        )
        create_gen(
            net,
            hg2,
            p_mw=0.9 * 100,
            vn_kv=10.5,
            xdss_pu=0.16,
            rdss_ohm=0.005,
            cos_phi=0.9,
            sn_mva=100,
            pg_percent=7.5,
            slack=True,
            power_station_trafo=t1,
        )

    return net


def iec_60909_4_t1():
    net = pandapowerNet(name="iec_60909_4_t1", sn_mva=26)
    create_buses(net, 2, vn_kv=[110.0, 20.0])

    t1 = create_transformer_from_parameters(
        net,
        0,
        1,
        sn_mva=150,
        pfe_kw=0,
        i0_percent=0,
        vn_hv_kv=115.0,
        vn_lv_kv=21,
        vk_percent=16,
        vkr_percent=0.5,
        pt_percent=12,
        oltc=True,
        vk0_percent=15.2,
        vkr0_percent=0.5,
        xn_ohm=22,
        vector_group="YNd",
        mag0_percent=10000,
        mag0_rx=0,
        si0_hv_partial=0.5,
        power_station_unit=True,
    )
    create_gen(
        net,
        1,
        p_mw=0.85 * 150,
        vn_kv=21,
        xdss_pu=0.14,
        rdss_ohm=0.002,
        cos_phi=0.85,
        sn_mva=150,
        pg_percent=0,
        power_station_trafo=t1,
    )
    return net


def test_iec60909_example_4_one_trafo3w():
    net = iec_60909_4_small(n_t3=1)

    # r0 = 2.378330877
    # x0 = 17.335578502
    # r = 0.59621204768
    # x = 6.0598429694
    ikss_pf = [24.4009, 8.2481, 6.1728, 10.1851]

    calc_sc(net, fault="1ph")
    assert np.allclose(net.res_bus_sc.ikss_ka.values[:4], np.array(ikss_pf), atol=1e-4)


def test_iec60909_example_4_two_trafo3w():
    net = iec_60909_4_small(n_t3=2)

    ikss_pf_2t3 = [24.5772, 14.7247, 8.1060, 15.2749]

    calc_sc(net, fault="1ph")
    assert np.allclose(net.res_bus_sc.ikss_ka.values[:4], np.array(ikss_pf_2t3), atol=1e-4)


def test_iec60909_example_4_two_trafo3w_two_earth():
    net = iec_60909_4_small(n_t3=2, num_earth=2)

    # r0 = 2.378330877
    # x0 = 17.335578502
    # r = 0.59621204768
    # x = 6.0598429694
    ikss_pf_max = [26.0499, 20.9472, 9.1722, 18.7457]
    ikss_pf_min = [3.9447, 8.2164, 4.9642, 6.8273]

    calc_sc(net, fault="1ph", case="max")
    assert np.allclose(net.res_bus_sc.ikss_ka.values[:4], np.array(ikss_pf_max), atol=1e-4)

    calc_sc(net, fault="1ph", case="min")
    assert np.allclose(net.res_bus_sc.ikss_ka.values[:4], np.array(ikss_pf_min), atol=1e-4)


@pytest.mark.skip("1ph gen-close sc calculation still under develop")
def test_iec_60909_4_small_with_t2_1ph():
    net = iec_60909_4_small(n_t3=2, num_earth=1, with_gen=True)
    net.gen = net.gen.iloc[0:0, :]
    calc_sc(net, fault="1ph", case="max", ip=True, tk_s=0.1, kappa_method="C")

    ikss_max = [24.57717, 16.96235, 11.6109, 18.07836]
    # ikss_min = [3.5001, 8.4362, 7.4743, 7.7707]
    assert np.allclose(net.res_bus_ikss_ka.values[:4], np.array(ikss_max), atol=1e-4)


@pytest.mark.skip("1ph gen-close sc calculation still under develop")
def test_iec_60909_4_small_with_gen_1ph_no_ps_detection():
    net = iec_60909_4_small(n_t3=2, num_earth=1, with_gen=True)
    net.gen.power_station_trafo = np.nan
    net.trafo.power_station_unit = np.nan
    calc_sc(net, fault="1ph", case="max", ip=True, tk_s=0.1, kappa_method="C")

    ikss_max = [24.60896, 17.2703, 12.3771, 18.4723]
    # ikss_min = [3.5001, 8.4362, 7.4743, 7.7707]
    # ip_min = [8.6843, 21.6173, 18.0242, 19.4261]
    assert np.allclose(net.res_bus_ikss_ka.values[:4], np.array(ikss_max), atol=1e-4)


def test_vde_232_with_gen_ps_unit_1ph():
    # IEC 60909-4:2021, example from section 4.4.2
    # from test.shortcircuit.test_1ph import *
    # from pandapower.pypower.idx_bus import *
    net = vde_232()

    calc_sc(net, fault="1ph", case="max", ip=True, tk_s=0.1, kappa_method="C")
    assert np.isclose(net.res_bus_sc.at[0, "ikss_ka"], 9.04979, rtol=0, atol=1e-4)
    assert np.isclose(net.res_bus_sc.at[0, "rk0_ohm"], 2.09392, rtol=0, atol=1e-4)
    assert np.isclose(net.res_bus_sc.at[0, "xk0_ohm"], 14.3989, rtol=0, atol=1e-4)


def test_t1_iec60909_4():
    net = iec_60909_4_t1()
    calc_sc(net, fault="1ph", case="max", ip=True, tk_s=0.1, kappa_method="C")
    assert np.isclose(net.res_bus_sc.at[0, "ikss_ka"], 1.587457, rtol=0, atol=1e-4)
    assert np.isclose(net.res_bus_sc.at[0, "rk0_ohm"], 0.439059, rtol=0, atol=1e-4)
    assert np.isclose(net.res_bus_sc.at[0, "xk0_ohm"], 79.340169, rtol=0, atol=1e-4)
    assert np.isclose(net.res_bus_sc.at[0, "rk_ohm"], 0.498795, rtol=0, atol=1e-4)
    assert np.isclose(net.res_bus_sc.at[0, "xk_ohm"], 26.336676, rtol=0, atol=1e-4)


def test_1ph_sn_mva_ext_grid():
    net1 = pandapowerNet(name="test_1ph_sn_mva_ext_grid 0", sn_mva=1)
    (b1,) = create_buses(net1, 1, 110)
    create_ext_grid(
        net1,
        b1,
        s_sc_max_mva=1000,
        s_sc_min_mva=800,
        rx_max=0.1,
        x0x_max=1,
        r0x0_max=0.1,
        rx_min=0.1,
        x0x_min=1,
        r0x0_min=0.1,
    )

    net2 = pandapowerNet(name="test_1ph_sn_mva_ext_grid 1", sn_mva=17)
    (b1,) = create_buses(net2, 1, 110)
    create_ext_grid(
        net2,
        b1,
        s_sc_max_mva=1000,
        s_sc_min_mva=800,
        rx_max=0.1,
        x0x_max=1,
        r0x0_max=0.1,
        rx_min=0.1,
        x0x_min=1,
        r0x0_min=0.1,
    )

    calc_sc(net1, fault="1ph", case="max")
    calc_sc(net2, fault="1ph", case="max")

    res = {
        "ikss_ka": 5.2486388108147795,
        "rk0_ohm": 1.3243945001694957,
        "xk0_ohm": 13.243945001694957,
        "rk_ohm": 1.3243945001694957,
        "xk_ohm": 13.243945001694957,
    }

    for var, val in res.items():
        assert np.allclose(net1.res_bus_sc[var], net2.res_bus_sc[var], atol=1e-6, rtol=0)
        assert np.allclose(net1.res_bus_sc[var], val, atol=1e-6, rtol=0)


def test_line():
    net = pandapowerNet(name="test_line", sn_mva=17)
    b1, b2 = create_buses(net, 2, 110)
    create_ext_grid(
        net,
        b1,
        s_sc_max_mva=1000,
        s_sc_min_mva=800,
        rx_max=0.1,
        x0x_max=1,
        r0x0_max=0.1,
        rx_min=0.1,
        x0x_min=1,
        r0x0_min=0.1,
    )

    create_lines(
        net,
        b1,
        b2,
        1,
        line_params={
            "r_ohm_per_km": 1,
            "x_ohm_per_km": 0.5,
            "c_nf_per_km": 0.0,
            "max_i_ka": 10,
            "r0_ohm_per_km": 4,
            "x0_ohm_per_km": 0.25,
            "c0_nf_per_km": 0.0,
        },
    )
    calc_sc(net, fault="1ph", case="max")

    assert np.allclose(net.res_bus_sc.ikss_ka, [5.248639, 4.968909], rtol=0, atol=1e-6)

    res = net.res_bus_sc.copy()
    calc_sc(net, fault="1ph", case="max")
    assert np.allclose(net.res_bus_sc, res, rtol=0, atol=1e-6, equal_nan=True)


def test_trafo():
    results = {
        "Yy": [5.248639, 0],
        "Yyn": [5.248639, 0.812581],
        "Yd": [5.248639, 0],
        "Dy": [5.248639, 0],
        "Dd": [5.248639, 0],
        "Dyn": [5.248639, 17.245191],
        "YNd": [6.324033, 0],
        "YNy": [5.265657, 0],
        "YNyn": [5.265737, 14.413729],
    }

    for vc, value in results.items():
        net = pandapowerNet(name=f"test_trafo {vc}", sn_mva=1)
        create_buses(net, 2, vn_kv=[110.0, 20.0])

        create_ext_grid(
            net,
            0,
            s_sc_max_mva=1000,
            s_sc_min_mva=800,
            rx_max=0.1,
            x0x_max=1,
            r0x0_max=0.1,
            rx_min=0.1,
            x0x_min=1,
            r0x0_min=0.1,
        )

        create_transformer_from_parameters(
            net,
            0,
            1,
            sn_mva=150,
            pfe_kw=10,
            i0_percent=0.1,
            vn_hv_kv=115.0,
            vn_lv_kv=21,
            vk_percent=16,
            vkr_percent=0.5,
            pt_percent=12,
            vk0_percent=15.2,
            vkr0_percent=0.5,
            vector_group=vc,
            mag0_percent=10000,
            mag0_rx=0,
            si0_hv_partial=0.5,
        )
        calc_sc(net, fault="1ph", case="max")
        res = net.res_bus_sc.copy()

        net.sn_mva = 123
        calc_sc(net, fault="1ph", case="max")
        assert np.allclose(net.res_bus_sc, res, rtol=0, atol=1e-6, equal_nan=True), f"failed for vector group {vc}"
        assert np.allclose(net.res_bus_sc.ikss_ka, value, rtol=0, atol=1e-6), f"{vc}: inconsistent results"


def test_sc_1ph_impedance():
    net = pandapowerNet(name="test_sc_1ph_impedance")
    create_buses(net, 2, 110)
    create_ext_grid(
        net,
        0,
        s_sc_max_mva=1000,
        s_sc_min_mva=800,
        rx_max=0.1,
        x0x_max=1,
        r0x0_max=0.1,
        rx_min=0.1,
        x0x_min=1,
        r0x0_min=0.1,
    )
    create_impedance(
        net,
        0,
        1,
        rft_pu=0.2,
        xft_pu=0.4,
        sn_mva=50,
        rtf_pu=0.25,
        xtf_pu=0.5,
        rft0_pu=0.1,
        xft0_pu=0.2,
        rtf0_pu=0.05,
        xtf0_pu=0.1,
        gf0_pu=0,
        bf0_pu=0,
    )

    calc_sc(net, fault="1ph")

    assert np.allclose(net.res_bus_sc.ikss_ka, [5.248639, 0.625166], rtol=0, atol=1e-6)
    assert np.allclose(net.res_bus_sc.rk0_ohm, [1.324394, 12.762198], rtol=0, atol=1e-6)
    assert np.allclose(net.res_bus_sc.xk0_ohm, [13.243945, 30.821973], rtol=0, atol=1e-6)
    assert np.allclose(net.res_bus_sc.rk_ohm, [1.3243945, 62.1554916], rtol=0, atol=1e-5)
    assert np.allclose(net.res_bus_sc.xk_ohm, [13.2439445, 137.5549268], rtol=0, atol=1e-5)


@pytest.mark.parametrize("inverse_y", (True, False))
def test_trafo_neutral_earthing_impedance(inverse_y):
    # A neutral earthing impedance (e.g. a neutral earthing resistor/reactor on
    # the star point of an earthed-wye / earthing transformer) must add 3*Z_N in
    # series to the zero-sequence impedance for the single-phase-to-ground fault
    # (IEC 60909). rn_ohm carries the resistance, xn_ohm the reactance of Z_N.
    # Verified directly on the zero-sequence Thevenin impedance reported at the
    # earthed LV bus (res_bus_sc.rk0_ohm / xk0_ohm).
    def build(rn_ohm=0.0, xn_ohm=0.0):
        net = pandapowerNet(name="test_trafo_neutral_earthing_impedance", sn_mva=1.0)
        b_hv, b_lv = create_buses(net, 2, vn_kv=[20.0, 0.4])
        create_ext_grid(
            net,
            b_hv,
            s_sc_max_mva=1000.0,
            s_sc_min_mva=1000.0,
            rx_max=0.1,
            rx_min=0.1,
            x0x_max=1.0,
            x0x_min=1.0,
            r0x0_max=0.1,
            r0x0_min=0.1,
        )
        create_transformer_from_parameters(
            net,
            b_hv,
            b_lv,
            sn_mva=0.63,
            vn_hv_kv=20.0,
            vn_lv_kv=0.4,
            vk_percent=6.0,
            vkr_percent=1.0,
            pfe_kw=0.0,
            i0_percent=0.0,
            vector_group="Dyn",
            shift_degree=330.0,
            vk0_percent=6.0,
            vkr0_percent=1.0,
            mag0_percent=100.0,
            mag0_rx=0.0,
            si0_hv_partial=0.9,
            rn_ohm=rn_ohm,
            xn_ohm=xn_ohm,
        )
        calc_sc(net, fault="1ph", case="max", inverse_y=inverse_y)
        return net.res_bus_sc.loc[b_lv]

    base = build()
    with_rn = build(rn_ohm=0.01)
    with_xn = build(xn_ohm=0.02)

    # the neutral earthing impedance adds exactly 3*Z_N to the zero sequence
    assert np.isclose(with_rn.rk0_ohm - base.rk0_ohm, 3 * 0.01, rtol=0, atol=1e-6)
    assert np.isclose(with_rn.xk0_ohm, base.xk0_ohm, rtol=0, atol=1e-6)
    assert np.isclose(with_xn.xk0_ohm - base.xk0_ohm, 3 * 0.02, rtol=0, atol=1e-6)
    assert np.isclose(with_xn.rk0_ohm, base.rk0_ohm, rtol=0, atol=1e-6)
    # the positive sequence impedance is unaffected by neutral earthing
    assert np.isclose(with_rn.rk_ohm, base.rk_ohm, rtol=0, atol=1e-6)
    assert np.isclose(with_rn.xk_ohm, base.xk_ohm, rtol=0, atol=1e-6)
    # and the earth-fault current is correspondingly reduced
    assert with_rn.ikss_ka < base.ikss_ka


@pytest.mark.parametrize("inverse_y", (True, False))
def test_zigzag_earthing_transformer(inverse_y):
    # A zigzag earthing transformer (ZNyn / ZNd) provides the earth reference on
    # an otherwise delta-fed (un-earthed) system. In the zero sequence it is a
    # shunt-to-ground at its zigzag (ZN, HV-side) terminal. Modelling it as the
    # equivalent wye-delta grounding bank (YNd, HV earthed star) must give the
    # same single-phase earth-fault current, and a neutral earthing resistor
    # (rn_ohm) must limit that current.
    def build(eat_vg, rn_ohm=0.0):
        net = pandapowerNet(name="test_zigzag_earthing_transformer", sn_mva=1.0)
        b_src, b_mv, b_aux = create_buses(net, 3, vn_kv=[110.0, 20.0, 0.4])
        create_ext_grid(
            net,
            b_src,
            s_sc_max_mva=5000.0,
            s_sc_min_mva=5000.0,
            rx_max=0.1,
            rx_min=0.1,
            x0x_max=1.0,
            x0x_min=1.0,
            r0x0_max=0.1,
            r0x0_min=0.1,
        )
        # main transformer: delta on the MV side, so the MV system has no earth
        create_transformer_from_parameters(
            net,
            b_src,
            b_mv,
            sn_mva=40.0,
            vn_hv_kv=110.0,
            vn_lv_kv=20.0,
            vk_percent=12.0,
            vkr_percent=0.4,
            pfe_kw=0.0,
            i0_percent=0.0,
            vector_group="YNd",
            shift_degree=330.0,
            vk0_percent=12.0,
            vkr0_percent=0.4,
            mag0_percent=100.0,
            mag0_rx=0.0,
            si0_hv_partial=0.9,
        )
        # earthing transformer on the MV bus
        create_transformer_from_parameters(
            net,
            b_mv,
            b_aux,
            sn_mva=0.4,
            vn_hv_kv=20.0,
            vn_lv_kv=0.4,
            vk_percent=4.0,
            vkr_percent=1.0,
            pfe_kw=0.0,
            i0_percent=0.0,
            vector_group=eat_vg,
            shift_degree=330.0,
            vk0_percent=4.0,
            vkr0_percent=1.0,
            mag0_percent=100.0,
            mag0_rx=0.0,
            si0_hv_partial=0.9,
            rn_ohm=rn_ohm,
        )
        calc_sc(net, fault="1ph", case="max", inverse_y=inverse_y)
        return net.res_bus_sc.at[b_mv, "ikss_ka"], net.res_bus_sc.at[b_aux, "ikss_ka"]

    znyn_mv, znyn_lv = build("ZNyn")
    znd_mv, znd_lv = build("ZNd")
    ynd_mv, _ = build("YNd")

    # The zigzag earths the delta-fed MV system (finite MV earth-fault current),
    # of the same order as the equivalent wye-delta grounding bank (YNd) -- but
    # not identical, since the zigzag presents only its own HV-winding leakage
    # portion to earth (si0), per the YNzn zero-sequence model.
    assert znyn_mv > 0.0
    assert 0.5 < znyn_mv / ynd_mv < 2.0
    # ZNyn and ZNd share the same zigzag (HV) earth -> same MV earth-fault current.
    assert np.isclose(znyn_mv, znd_mv, rtol=0, atol=1e-6)
    # The zigzag decouples the two zero-sequence sides: an earthed-wye secondary
    # (ZNyn) has its own LV earth-fault path, whereas a delta secondary (ZNd)
    # gives no LV zero-sequence path.
    assert znyn_lv > 0.0
    assert np.isclose(znd_lv, 0.0, rtol=0, atol=1e-6)
    # and a neutral earthing resistor limits the (HV) earth-fault current
    assert build("ZNyn", rn_ohm=5.0)[0] < znyn_mv


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("return_all_currents", (False, True))
@pytest.mark.parametrize(
    "vector_group, shift_degree, hv_factor",
    [
        ("Dyn", 150.0, 1.0 / np.sqrt(3)),
        ("Dyn", 330.0, 1.0 / np.sqrt(3)),
        ("Dyn", 0.0, 2.0 / 3.0),
        ("Yyn", 0.0, 2.0 / 3.0),
    ],
)
def test_1ph_branch_currents_trafo_zero_seq_blocking(
    inverse_y, return_all_currents, vector_group, shift_degree, hv_factor
):
    # Regression test for #3382: for 1ph faults on the LV side of a Dyn / Yyn transformer,
    # zero-sequence current is blocked on the HV side and positive/negative-sequence currents
    # experience opposite transformer phase shifts.
    net = pandapowerNet(name="test_1ph_branch_trafo_blocking")
    b0, b1 = create_buses(net, 2, 110.0)
    b2, b3 = create_buses(net, 2, 20.0)
    create_ext_grid(net, b0, s_sc_max_mva=3000.0, rx_max=0.1, x0x_max=1.0, r0x0_max=0.1)
    create_lines(
        net,
        [b0, b2],
        [b1, b3],
        length_km=[10.0, 5.0],
        line_params={
            "r_ohm_per_km": 0.1,
            "x_ohm_per_km": 0.4,
            "c_nf_per_km": 0.0,
            "max_i_ka": 1.0,
            "r0_ohm_per_km": 0.3,
            "x0_ohm_per_km": 1.2,
            "c0_nf_per_km": 0.0,
        },
    )
    create_transformer_from_parameters(
        net,
        b1,
        b2,
        sn_mva=40.0,
        vn_hv_kv=110.0,
        vn_lv_kv=20.0,
        vkr_percent=0.5,
        vk_percent=12.0,
        pfe_kw=0.0,
        i0_percent=0.0,
        vector_group=vector_group,
        shift_degree=shift_degree,
        vk0_percent=12.0,
        vkr0_percent=0.5,
        mag0_percent=100.0,
        mag0_rx=0.0,
        si0_hv_partial=0.9,
    )

    calc_sc(
        net,
        fault="1ph",
        case="max",
        bus=b3,
        branch_results=True,
        return_all_currents=return_all_currents,
        inverse_y=inverse_y,
    )
    ik_lv = net.res_bus_sc.at[b3, "ikss_ka"]
    expected_hv = ik_lv * hv_factor * (20.0 / 110.0)

    if return_all_currents:
        assert np.isclose(net.res_line_sc.at[(0, b3), "ikss_ka"], expected_hv, rtol=0, atol=1e-6)
        assert np.isclose(net.res_line_sc.at[(1, b3), "ikss_ka"], ik_lv, rtol=0, atol=1e-6)
        assert np.isclose(net.res_trafo_sc.at[(0, b3), "ikss_hv_ka"], expected_hv, rtol=0, atol=1e-6)
        assert np.isclose(net.res_trafo_sc.at[(0, b3), "ikss_lv_ka"], ik_lv, rtol=0, atol=1e-6)
    else:
        assert np.isclose(net.res_line_sc.at[0, "ikss_ka"], expected_hv, rtol=0, atol=1e-6)
        assert np.isclose(net.res_line_sc.at[1, "ikss_ka"], ik_lv, rtol=0, atol=1e-6)
        assert np.isclose(net.res_trafo_sc.at[0, "ikss_hv_ka"], expected_hv, rtol=0, atol=1e-6)
        assert np.isclose(net.res_trafo_sc.at[0, "ikss_lv_ka"], ik_lv, rtol=0, atol=1e-6)


@pytest.mark.parametrize("inverse_y", (True, False))
def test_1ph_branch_currents_parallel_lines_asymmetric_zero_seq(inverse_y):
    # Two parallel lines with identical positive-sequence impedances (50/50 split of I1 and I2)
    # and unequal zero-sequence impedances (5/6 vs 1/6 split of I0).
    net = pandapowerNet(name="test_1ph_parallel_zero_seq")
    b0, b1 = create_buses(net, 2, 110.0)
    create_ext_grid(net, b0, s_sc_max_mva=1000.0, rx_max=0.0, x0x_max=1.0, r0x0_max=0.0)
    create_lines(
        net,
        b0,
        b1,
        length_km=10.0,
        line_params={
            "r_ohm_per_km": 0.0,
            "x_ohm_per_km": 0.4,
            "c_nf_per_km": 0.0,
            "max_i_ka": 1.0,
            "r0_ohm_per_km": 0.0,
            "x0_ohm_per_km": 0.4,
            "c0_nf_per_km": 0.0,
        },
    )
    create_lines(
        net,
        b0,
        b1,
        length_km=10.0,
        line_params={
            "r_ohm_per_km": 0.0,
            "x_ohm_per_km": 0.4,
            "c_nf_per_km": 0.0,
            "max_i_ka": 1.0,
            "r0_ohm_per_km": 0.0,
            "x0_ohm_per_km": 2.0,
            "c0_nf_per_km": 0.0,
        },
    )

    calc_sc(net, fault="1ph", case="max", bus=b1, branch_results=True, inverse_y=inverse_y)
    ik = net.res_bus_sc.at[b1, "ikss_ka"]
    # I1 = I2 = Ik/3 split 1/2 each => 1/6 * Ik per line; I0 = Ik/3 split 5/6 and 1/6 => 5/18 and 1/18 * Ik
    assert np.isclose(net.res_line_sc.at[0, "ikss_ka"], (11.0 / 18.0) * ik, rtol=0, atol=1e-6)
    assert np.isclose(net.res_line_sc.at[1, "ikss_ka"], (7.0 / 18.0) * ik, rtol=0, atol=1e-6)


@pytest.mark.parametrize("inverse_y", (True, False))
def test_1ph_branch_currents_dyn_with_sgen_shift(inverse_y):
    # With an sgen on the HV side of a Dyn5 transformer (shift_degree=150), the sgen positive-sequence
    # contribution must align with the transformer shift on both HV and LV sides.
    net = pandapowerNet(name="test_1ph_dyn_sgen_shift")
    b0, b1 = create_buses(net, 2, 20.0)
    (b2,) = create_buses(net, 1, 0.4)
    create_ext_grid(net, b0, s_sc_max_mva=100.0, rx_max=0.0, x0x_max=1.0, r0x0_max=0.0)
    create_lines(
        net,
        b0,
        b1,
        2.0,
        {
            "r_ohm_per_km": 0.0,
            "x_ohm_per_km": 0.2,
            "c_nf_per_km": 0.0,
            "max_i_ka": 1.0,
            "r0_ohm_per_km": 0.0,
            "x0_ohm_per_km": 0.6,
            "c0_nf_per_km": 0.0,
        },
    )
    create_transformer_from_parameters(
        net,
        b1,
        b2,
        sn_mva=0.63,
        vn_hv_kv=20.0,
        vn_lv_kv=0.4,
        vk_percent=6.0,
        vkr_percent=0.0,
        pfe_kw=0.0,
        i0_percent=0.0,
        vk0_percent=6.0,
        vkr0_percent=0.0,
        mag0_percent=100.0,
        mag0_rx=0.0,
        si0_hv_partial=0.9,
        vector_group="Dyn",
        shift_degree=150.0,
    )
    create_sgen(net, b1, p_mw=0.0, sn_mva=2.0, k=1.2)

    calc_sc(net, fault="1ph", case="max", bus=b2, branch_results=True, inverse_y=inverse_y)
    ik_lv = net.res_bus_sc.at[b2, "ikss_ka"]
    assert np.isclose(net.res_trafo_sc.at[0, "ikss_lv_ka"], ik_lv, rtol=0, atol=1e-5)

    # Compare against the same grid without sgen to verify sgen increases HV trafo current and reduces HV line current
    net_no_sgen = copy.deepcopy(net)
    net_no_sgen.sgen["in_service"] = False
    calc_sc(net_no_sgen, fault="1ph", case="max", bus=b2, branch_results=True, inverse_y=inverse_y)
    ik_lv_vs = net_no_sgen.res_bus_sc.at[b2, "ikss_ka"]
    ik_hv_vs = ik_lv_vs / np.sqrt(3) * (0.4 / 20.0)
    assert np.isclose(net_no_sgen.res_trafo_sc.at[0, "ikss_hv_ka"], ik_hv_vs, rtol=0, atol=1e-6)

    # With sgen at b1, I_kss2 increases I1 on trafo HV (shifted +150 deg relative to LV) and opposes ext_grid on l0
    i_sgen_hv = net.sgen.sn_mva.at[0] / (np.sqrt(3) * 20.0) * net.sgen.k.at[0]
    i_kss2_hv = (ik_lv - ik_lv_vs) * (0.4 / 20.0)
    i1_vs_hv = (ik_lv_vs / 3.0) * (0.4 / 20.0)
    # At Dyn5 HV side, I1 has angle +150 deg and I2 has angle -150 deg relative to LV;
    # max phase magnitude is |I1_total * exp(j*150) + I2_vs * exp(-j*150)| = sqrt(I1_total^2 + I2_vs^2 + I1_total*I2_vs)
    expected_trafo_hv = np.sqrt((i1_vs_hv + i_kss2_hv) ** 2 + i1_vs_hv**2 + (i1_vs_hv + i_kss2_hv) * i1_vs_hv)
    i1_l0 = i1_vs_hv + i_kss2_hv - i_sgen_hv
    expected_line_hv = np.sqrt(i1_l0**2 + i1_vs_hv**2 + i1_l0 * i1_vs_hv)
    assert np.isclose(net.res_trafo_sc.at[0, "ikss_hv_ka"], expected_trafo_hv, rtol=0, atol=1e-5)
    assert np.isclose(net.res_line_sc.at[0, "ikss_ka"], expected_line_hv, rtol=0, atol=1e-5)


@pytest.mark.parametrize("angle_val", [-90.0, 0.0, np.nan])
@pytest.mark.parametrize("inverse_y", (True, False))
def test_1ph_branch_currents_sgen_current_angle_column_ignored(angle_val, inverse_y):
    # Having a current_angle_degree column in net.sgen must not affect 1ph branch currents
    # (current_angle_degree only applies to fault="3ph").
    # 1) Transformer-free grid
    net_lines = pandapowerNet(name="test_1ph_sgen_angle_col_lines")
    b0, b1, b2 = create_buses(net_lines, 3, 110.0)
    create_ext_grid(net_lines, b0, s_sc_max_mva=100.0, rx_max=0.4, x0x_max=0.1, r0x0_max=0.1)
    create_lines(
        net_lines,
        [b0, b1],
        [b1, b2],
        [20.0, 15.0],
        {
            "r_ohm_per_km": 0.122,
            "x_ohm_per_km": 0.112,
            "c_nf_per_km": 0.0,
            "max_i_ka": 1.0,
            "r0_ohm_per_km": 0.1,
            "x0_ohm_per_km": 0.1,
            "c0_nf_per_km": 0.0,
        },
    )
    create_sgen(net_lines, b1, p_mw=0.0, sn_mva=2.0, k=1.2)
    calc_sc(net_lines, fault="1ph", case="max", bus=b2, branch_results=True, inverse_y=inverse_y)
    ref_line_lines = net_lines.res_line_sc.ikss_ka.copy()

    net_lines["sgen"]["current_angle_degree"] = angle_val
    calc_sc(net_lines, fault="1ph", case="max", bus=b2, branch_results=True, inverse_y=inverse_y)
    assert np.allclose(net_lines.res_line_sc.ikss_ka, ref_line_lines, rtol=0, atol=1e-9)
    assert np.isclose(net_lines.res_line_sc.at[1, "ikss_ka"], net_lines.res_bus_sc.at[b2, "ikss_ka"], rtol=0, atol=1e-6)

    # 2) Dyn5 transformer + HV sgen grid
    net_dyn = pandapowerNet(name="test_1ph_sgen_angle_col_dyn5")
    b0, b1 = create_buses(net_dyn, 2, 20.0)
    (b2,) = create_buses(net_dyn, 1, 0.4)
    create_ext_grid(net_dyn, b0, s_sc_max_mva=100.0, rx_max=0.0, x0x_max=1.0, r0x0_max=0.0)
    create_lines(
        net_dyn,
        b0,
        b1,
        2.0,
        {
            "r_ohm_per_km": 0.0,
            "x_ohm_per_km": 0.2,
            "c_nf_per_km": 0.0,
            "max_i_ka": 1.0,
            "r0_ohm_per_km": 0.0,
            "x0_ohm_per_km": 0.6,
            "c0_nf_per_km": 0.0,
        },
    )
    create_transformer_from_parameters(
        net_dyn,
        b1,
        b2,
        sn_mva=0.63,
        vn_hv_kv=20.0,
        vn_lv_kv=0.4,
        vk_percent=6.0,
        vkr_percent=0.0,
        pfe_kw=0.0,
        i0_percent=0.0,
        vk0_percent=6.0,
        vkr0_percent=0.0,
        mag0_percent=100.0,
        mag0_rx=0.0,
        si0_hv_partial=0.9,
        vector_group="Dyn",
        shift_degree=150.0,
    )
    create_sgen(net_dyn, b1, p_mw=0.0, sn_mva=2.0, k=1.2)
    calc_sc(net_dyn, fault="1ph", case="max", bus=b2, branch_results=True, inverse_y=inverse_y)
    ref_line_dyn = net_dyn.res_line_sc.ikss_ka.copy()
    ref_trafo_dyn = net_dyn.res_trafo_sc[["ikss_hv_ka", "ikss_lv_ka"]].copy()

    net_dyn["sgen"]["current_angle_degree"] = angle_val
    calc_sc(net_dyn, fault="1ph", case="max", bus=b2, branch_results=True, inverse_y=inverse_y)
    assert np.allclose(net_dyn.res_line_sc.ikss_ka, ref_line_dyn, rtol=0, atol=1e-9)
    assert np.allclose(net_dyn.res_trafo_sc[["ikss_hv_ka", "ikss_lv_ka"]], ref_trafo_dyn, rtol=0, atol=1e-9)


@pytest.mark.parametrize("inverse_y", [True, False])
@pytest.mark.parametrize("return_all_currents", [True, False])
def test_1ph_peak_and_thermal_currents(inverse_y, return_all_currents):
    net = pandapowerNet(name="test_1ph_peak_and_thermal_currents")
    b0, b1 = create_buses(net, 2, 20.0)
    create_ext_grid(net, b0, s_sc_max_mva=100.0, rx_max=0.35, x0x_max=1.0, r0x0_max=0.35)
    create_lines(
        net,
        [b0],
        [b1],
        5.0,
        {
            "r_ohm_per_km": 0.122,
            "x_ohm_per_km": 0.112,
            "c_nf_per_km": 0.0,
            "max_i_ka": 1.0,
            "r0_ohm_per_km": 0.244,
            "x0_ohm_per_km": 0.336,
            "c0_nf_per_km": 0.0,
        },
    )
    tk_s = 1.0
    calc_sc(
        net,
        fault="1ph",
        case="max",
        bus=b1,
        ip=True,
        ith=True,
        tk_s=tk_s,
        branch_results=True,
        return_all_currents=return_all_currents,
        inverse_y=inverse_y,
    )

    # IEC 60909-0: kappa from R/X of the positive sequence system, m from kappa, n = 1 far from generators
    bus = net.res_bus_sc.loc[b1]
    kappa = 1.02 + 0.98 * np.exp(-3 * bus.rk_ohm / bus.xk_ohm)
    m = (np.exp(4 * 50 * tk_s * np.log(kappa - 1)) - 1) / (2 * 50 * tk_s * np.log(kappa - 1))
    for result in (bus, net.res_line_sc.iloc[0]):
        assert np.isclose(result.ikss_ka, bus.ikss_ka)
        assert np.isclose(result.ip_ka, np.sqrt(2) * kappa * bus.ikss_ka)
        assert np.isclose(result.ith_ka, np.sqrt(m + 1) * bus.ikss_ka)


if __name__ == "__main__":
    pytest.main([__file__])
