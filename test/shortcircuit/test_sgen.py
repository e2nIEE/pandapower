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
    create_sgen,
    create_sgens,
    create_transformer_from_parameters,
)
from pandapower.network import pandapowerNet
from pandapower.networks.tutorial_networks import simplest_test_grid
from pandapower.pypower.idx_brch import BR_R, BR_X
from pandapower.run import runpp
from pandapower.shortcircuit.calc_sc import _init_ppc, calc_sc
from pandapower.shortcircuit.currents import _current_source_current


def wind_park_grid(case):
    net = pandapowerNet(name="wind_park_grid", sn_mva=7)
    create_buses(net, 1, 110, index=1)
    create_buses(net, 13, 20)

    create_ext_grid(net, 1, 1, s_sc_max_mva=10.5 * 110 * np.sqrt(3), rx_max=0.1)

    create_transformer_from_parameters(net, 1, 2, 31.5, 110, 20, 0.6, 12, 0, 0)

    create_lines(
        net,
        from_buses=2,
        to_buses=3,
        length_km=13.1,
        line_params={"r_ohm_per_km": 0.0681, "x_ohm_per_km": 0.102, "c_nf_per_km": 0, "max_i_ka": 1e3},
        names="L1",
        parallel=2,
    )

    from_buses = np.array([3, 4, 3, 6, 7, 7, 3, 10, 11, 11, 12])
    to_buses = np.array([4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 13])
    length_km = [1.1, 0.55, 0.79, 0.17, 0.4, 0.55, 0.95, 0.24, 0.29, 0.15, 0.495]
    names = [f"L{i}" for i in range(2, 13)]
    create_lines(
        net,
        from_buses,
        to_buses,
        length_km,
        line_params={"r_ohm_per_km": 0.211, "x_ohm_per_km": 0.122, "c_nf_per_km": 0, "max_i_ka": 1e3},
        names=names,
    )

    sgen_buses = np.array([4, 5, 6, 8, 9, 10, 12, 13, 3, 14])
    if case == "all_async_doubly_fed":
        create_sgens(
            net,
            sgen_buses,
            0,
            0,
            2.5,
            rx=0.1,
            current_source=False,
            generator_type="async_doubly_fed",
            max_ik_ka=0.388,
            kappa=1.7,
        )
    elif case == "all_full_size_converter":
        create_sgens(net, sgen_buses, 0, 0, 2.5, rx=0.1, k=1.3, current_source=True, generator_type="current_source")
    elif case == "mixed":
        create_sgens(
            net,
            sgen_buses[:5],
            0,
            0,
            2.5,
            rx=0.1,
            current_source=False,
            generator_type="async_doubly_fed",
            max_ik_ka=0.388,
            kappa=1.7,
        )
        create_sgens(
            net, sgen_buses[5:], 0, 0, 2.5, rx=0.1, k=1.3, current_source=True, generator_type="current_source"
        )
    else:
        raise NotImplementedError(f"case {case} not implemented")

    if len(net.sgen) > 0:
        net.sgen["current_angle_degree"] = -90
    return net


def wind_park_example():
    net = pandapowerNet(name="wind_park_example", sn_mva=8)
    b1, b2, b3, b4 = create_buses(net, 4, vn_kv=110.0, index=[1, 2, 3, 4])
    create_ext_grid(net, b1, s_sc_max_mva=20 * 110 * np.sqrt(3), rx_max=0.1)

    create_lines(
        net,
        from_buses=[b1, b1, b2, b3],
        to_buses=[b2, b3, b3, b4],
        length_km=[100, 50, 50, 25],
        line_params={"r_ohm_per_km": 0.120, "x_ohm_per_km": 0.393, "c_nf_per_km": 0, "max_i_ka": 10},
    )

    create_sgen(net, b2, p_mw=0.1e3, sn_mva=100)
    create_sgen(net, b3, p_mw=0.050e3, sn_mva=50)
    create_sgen(net, b4, p_mw=0.050e3, sn_mva=50)
    net.sgen["k"] = 1.2
    return net


def three_bus_example():
    net = pandapowerNet(name="three_bus_example", sn_mva=9)
    b1, b2, b3 = create_buses(net, 3, 110)

    create_ext_grid(
        net,
        b1,
        s_sc_max_mva=100.0,
        s_sc_min_mva=80.0,
        rx_min=0.4,
        rx_max=0.4,
        x0x_max=0.2,
        x0x_min=0.1,
        r0x0_max=0.3,
        r0x0_min=0.2,
    )
    net.ext_grid["x0x_min"] = 0.1
    net.ext_grid["r0x0_min"] = 0.1
    create_lines(
        net,
        [b1, b2],
        [b2, b3],
        line_params=["305-AL1/39-ST1A 110.0", "N2XS(FL)2Y 1x185 RM/35 64/110 kV"],
        length_km=[20.0, 15.0],
    )
    net.line["r0_ohm_per_km"] = 0.1
    net.line["x0_ohm_per_km"] = 0.1
    net.line["c0_nf_per_km"] = 0.1
    net.line["endtemp_degree"] = 80

    create_sgen(net, b2, sn_mva=2, p_mw=0, k=1.2)
    return net


def big_sgen_three_bus_example():
    # ext_grid-bus1--line0--bus2--line1--bus3
    #                        |
    #                       sgen0
    net = pandapowerNet(name="big_sgen_three_bus_example", sn_mva=2)
    b1, b2, b3 = create_buses(net, 3, 110)

    create_ext_grid(net, b1, s_sc_max_mva=100.0, s_sc_min_mva=80.0, rx_min=0.4, rx_max=0.4)
    net.ext_grid["x0x_min"] = 0.1
    net.ext_grid["r0x0_min"] = 0.1
    net.ext_grid["x0x_max"] = 0.1
    net.ext_grid["r0x0_max"] = 0.1

    create_lines(
        net,
        [b1, b2],
        [b2, b3],
        line_params=["305-AL1/39-ST1A 110.0", "N2XS(FL)2Y 1x185 RM/35 64/110 kV"],
        length_km=[20.0, 15.0],
    )
    net.line["r0_ohm_per_km"] = 0.1
    net.line["x0_ohm_per_km"] = 0.1
    net.line["c0_nf_per_km"] = 0.1
    net.line["endtemp_degree"] = 80

    create_sgen(net, b2, sn_mva=200.0, p_mw=0, k=1.2)
    return net


def test_max_3ph_branch_small_sgen():
    net = three_bus_example()
    calc_sc(net, case="max", ip=True, ith=True, branch_results=True)
    assert np.allclose(net.res_bus_sc.ikss_ka.values, np.array([0.53746061, 0.50852707, 0.4988896]))
    assert np.allclose(net.res_line_sc.ikss_ka.values, np.array([0.49593034, 0.4988896]))
    assert np.allclose(net.res_line_sc.ip_ka.values, np.array([0.92787443, 0.9251165]))
    assert np.allclose(net.res_line_sc.ith_ka.values, np.array([0.49811957, 0.50106881]))


def test_max_3ph_branch_big_sgen():
    net = big_sgen_three_bus_example()
    calc_sc(net, case="max", ip=True, ith=True, branch_results=True)
    assert np.allclose(net.res_bus_sc.ikss_ka.values, np.array([1.78453722, 1.75560368, 1.72233192]))
    assert np.allclose(net.res_line_sc.ikss_ka.values, np.array([1.25967331, 1.72233192]))
    assert np.allclose(net.res_line_sc.ip_ka.values, np.array([1.78144709, 2.65532524]))
    assert np.allclose(net.res_line_sc.ith_ka.values, np.array([1.26511638, 1.7298553]))


def test_min_3ph_branch_results_small_sgen():
    net = three_bus_example()
    calc_sc(net, case="min", ip=True, ith=True, branch_results=True)
    assert np.allclose(net.res_bus_sc.ikss_ka.values, np.array([0.419891, 0.398969, 0.391938]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ikss_ka.values, np.array([0.391938, 0.391938]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ip_ka.values, np.array([0.744387, 0.728265]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ith_ka.values, np.array([0.400712, 0.393625]), atol=1e-6, rtol=0)


def test_min_3ph_branch_results_big_sgen():
    net = big_sgen_three_bus_example()
    # net.sn_mva = 110 * np.sqrt(3)
    # because in case "min" sgen is ignored, it doesn't matter if sgen is big or small -
    # the results here are the same as in the test test_min_3ph_branch_results_small_sgen
    calc_sc(net, case="min", ip=True, ith=True, branch_results=True)
    assert np.allclose(net.res_bus_sc.ikss_ka.values, np.array([0.419891, 0.398969, 0.391938]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ikss_ka.values, np.array([0.391938, 0.391938]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ip_ka.values, np.array([0.744387, 0.728265]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ith_ka.values, np.array([0.400712, 0.393625]), atol=1e-6, rtol=0)


def test_max_1ph_branch_small_sgen():
    # This test just check coherence between branch ikss_ka results and bus ikss_ka results

    # With generator
    net = three_bus_example()
    calc_sc(net, case="max", fault="1ph", branch_results=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_gen = net.res_line_sc.copy()

    # Without generator
    net = three_bus_example()
    net.sgen.in_service = False
    calc_sc(net, case="max", fault="1ph", branch_results=True)
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Check coherence between bus result and branch results
    assert np.isclose(i_line_with_gen.ikss_ka.at[0], i_bus_without_sgen.ikss_ka.at[1], atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.at[1], i_bus_with_sgen.ikss_ka.at[2], atol=1e-4)


def test_max_1ph_branch_big_sgen():
    # This test just check coherence between branch ikss_ka results and bus ikss_ka results

    # With generator
    net = big_sgen_three_bus_example()
    calc_sc(net, case="max", fault="1ph", branch_results=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_gen = net.res_line_sc.copy()

    # Without generator
    net = big_sgen_three_bus_example()
    net.sgen.in_service = False
    calc_sc(net, case="max", fault="1ph", branch_results=True)
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Isolate sgen contribution
    i_bus_only_sgen = i_bus_with_sgen - i_bus_without_sgen

    # Check coherence between bus result and branch results
    # Since here sgen ikss_ka > ext_grid ikss_ka
    assert np.isclose(i_line_with_gen.ikss_ka.at[0], i_bus_only_sgen.ikss_ka.at[0], atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.at[1], i_bus_with_sgen.ikss_ka.at[2], atol=1e-4)


def test_min_1ph_branch_small_sgen():
    # This test just check coherence between branch ikss_ka results and bus ikss_ka results

    # With generator
    net = three_bus_example()
    calc_sc(net, case="min", fault="1ph", branch_results=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_gen = net.res_line_sc.copy()

    # Without generator
    net = three_bus_example()
    net.sgen.in_service = False
    calc_sc(net, case="min", fault="1ph", branch_results=True)
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Isolate sgen contribution
    i_bus_only_sgen = i_bus_with_sgen - i_bus_without_sgen

    # Check coherence between bus result and branch results
    # in case 'min' sgen does not contribute so this check does not apply:
    # assert np.isclose(i_line_with_gen.ikss_ka.at[0], i_bus_only_sgen.ikss_ka.at[0], atol=1e-4)
    assert np.isclose(0, i_bus_only_sgen.ikss_ka.at[0], atol=1e-6)
    assert np.isclose(i_line_with_gen.ikss_ka.at[1], i_bus_with_sgen.ikss_ka.at[2], atol=1e-6)


def test_min_1ph_branch_big_sgen():
    # This test just check coherence between branch ikss_ka results and bus ikss_ka results

    # With generator
    net = big_sgen_three_bus_example()
    calc_sc(net, case="min", fault="1ph", branch_results=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_sgen = net.res_line_sc.copy()

    # Without generator
    net = big_sgen_three_bus_example()
    net.sgen.in_service = False
    calc_sc(net, case="min", fault="1ph", branch_results=True)
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Isolate sgen contribution
    i_bus_only_sgen = i_bus_with_sgen - i_bus_without_sgen

    # Applying current divider: when sc is on bus 2 a small portion sgen ikss_ka flows along line_0 in the opposite
    # direction with respect of ext_grid ikss_ka
    i_line_1 = i_bus_without_sgen.ikss_ka.at[2] - (i_bus_only_sgen.ikss_ka.at[1] - i_bus_only_sgen.ikss_ka.at[2])

    # Check coherence between bus result and branch results
    assert np.isclose(i_line_with_sgen.ikss_ka.at[0], i_line_1, atol=1e-4)
    assert np.isclose(i_line_with_sgen.ikss_ka.at[1], i_bus_with_sgen.ikss_ka.at[2], atol=1e-4)


def test_wind_park():
    net = wind_park_example()
    calc_sc(net, ip=True)
    assert np.isclose(net.res_bus_sc.ikss_ka.at[2], 3.9034, rtol=1e-4)
    assert np.isclose(net.res_bus_sc.ip_ka.at[2], 7.3746, rtol=1e-4)


def test_wind_park_1():
    # example from IEC 60909-4 section 8.5
    net = wind_park_grid("all_async_doubly_fed")
    calc_sc(net)
    ikss_ka = [10.745, 9.045, 6.978, 6.385, 6.095, 6.568, 6.478, 6.262, 6.184, 6.513, 6.394, 6.247, 5.993, 6.313]
    assert np.allclose(net.res_bus_sc.ikss_ka, ikss_ka, atol=1e-3, rtol=0)


def test_wind_park_2():
    # example from IEC 60909-4 section 8.6
    net = wind_park_grid("all_full_size_converter")
    calc_sc(net)
    ikss_ka = [10.671, 8.387, 6.161, 5.728, 5.522, 5.852, 5.787, 5.633, 5.577, 5.797, 5.708, 5.600, 5.419, 5.651]
    assert np.allclose(net.res_bus_sc.ikss_ka, ikss_ka, atol=1.5e-3, rtol=0)


def test_wind_park_3():
    # example from IEC 60909-4 section 8.7
    net = wind_park_grid("mixed")
    calc_sc(net)
    ikss_ka = [10.713, 8.734, 6.570, 6.078, 5.834, 6.232, 6.157, 5.976, 5.910, 6.124, 6.015, 5.884, 5.666, 5.946]
    assert np.allclose(net.res_bus_sc.ikss_ka, ikss_ka, atol=1e-3, rtol=0)


def test_wind_power_station_unit():
    # full size converter (current source)
    net = simplest_test_grid("current_source")
    calc_sc(net, ip=True)

    vn_kv = net.bus.vn_kv.at[0]
    sn_mva = net.sgen.sn_mva.at[0]
    k = net.sgen.k.at[0]
    ikss_ka = k * sn_mva / (np.sqrt(3) * vn_kv)
    skss_mw = ikss_ka * vn_kv * np.sqrt(3)
    assert np.isclose(net.res_bus_sc.at[0, "ikss_ka"], ikss_ka, rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, "ip_ka"], ikss_ka * np.sqrt(2), rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, "skss_mw"], skss_mw, rtol=0, atol=1e-9)

    # doubly fed asynchronous generator (DFIG), kappa not calculated but provided by manufacturer
    net = simplest_test_grid("async_doubly_fed")
    calc_sc(net, ip=True)

    kappa = net.sgen.kappa.at[0]
    vn_kv = net.bus.vn_kv.at[0]
    max_ik_ka = net.sgen.max_ik_ka.at[0]
    z_wd = np.sqrt(2) * kappa * vn_kv / (np.sqrt(3) * max_ik_ka)
    c = 1.1
    ikss_ka = c * net.bus.vn_kv.at[0] / (np.sqrt(3) * z_wd)
    skss_mw = ikss_ka * vn_kv * np.sqrt(3)
    assert np.isclose(net.res_bus_sc.at[0, "ikss_ka"], ikss_ka, rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, "ip_ka"], ikss_ka * kappa * np.sqrt(2), rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, "skss_mw"], skss_mw, rtol=0, atol=1e-9)

    # asynchronous generator (also with a step-up trafo)
    net = simplest_test_grid("async")
    calc_sc(net, ip=True)

    vn_kv = net.bus.vn_kv.at[0]
    sn_mva = net.sgen.sn_mva.at[0]
    lrc_pu = net.sgen.lrc_pu.at[0]
    rx = net.sgen.rx.at[0]
    z_g = 1 / lrc_pu * vn_kv**2 / sn_mva
    c = 1.1
    ikss_ka = c * vn_kv / (np.sqrt(3) * z_g)
    kappa = 1.02 + 0.98 * np.exp(-3 * 0.1)
    skss_mw = ikss_ka * vn_kv * np.sqrt(3)
    assert np.isclose(net.res_bus_sc.at[0, "ikss_ka"], ikss_ka, rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, "ip_ka"], ikss_ka * kappa * np.sqrt(2), rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, "skss_mw"], skss_mw, rtol=0, atol=1e-9)

    # now async with a step-up trafo
    net = simplest_test_grid("async", True)
    calc_sc(net, ip=True)

    vn_kv = net.bus.vn_kv.at[1]
    sn_mva = net.sgen.sn_mva.at[0]
    lrc_pu = net.sgen.lrc_pu.at[0]
    rx = net.sgen.rx.at[0]
    z_g = 1 / lrc_pu * vn_kv**2 / sn_mva
    z_g_complex = (rx + 1j) * z_g / (np.sqrt(1 + rx**2))
    c = 1.1
    ikss_ka = c * vn_kv / (np.sqrt(3) * z_g)
    kappa = 1.02 + 0.98 * np.exp(-3 * rx)
    skss_mw = ikss_ka * 0.4 * np.sqrt(3)
    assert np.isclose(net.res_bus_sc.at[1, "ikss_ka"], ikss_ka, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[1, "ip_ka"], ikss_ka * kappa * np.sqrt(2), rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[1, "skss_mw"], skss_mw, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[1, "rk_ohm"], z_g_complex.real, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[1, "xk_ohm"], z_g_complex.imag, rtol=0, atol=1e-9)

    base_z_ohm = 20**2 / net.sn_mva
    z_thv = (net._ppc["branch"][0, BR_R] + 1j * net._ppc["branch"][0, BR_X]) * base_z_ohm
    t_r = 20 / 0.4
    z_block = t_r**2 * z_g_complex + z_thv
    ikss_block_ka = c * 20 / (np.sqrt(3) * abs(z_block))
    skss_block_mw = ikss_block_ka * 20 * np.sqrt(3)
    kappa_block = 1.02 + 0.98 * np.exp(-3 * z_block.real / z_block.imag)
    assert np.isclose(net.res_bus_sc.at[0, "ikss_ka"], ikss_block_ka, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[0, "ip_ka"], ikss_block_ka * kappa_block * np.sqrt(2), rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[0, "skss_mw"], skss_block_mw, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[0, "rk_ohm"], z_block.real, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[0, "xk_ohm"], z_block.imag, rtol=0, atol=1e-9)


def _type_c_sgen_test_grid(sgen_buses, sgen_specs=None, bus_indices=None, sn_mva=17.0):
    net = pandapowerNet(name="type_c_sgen_test_grid", sn_mva=sn_mva)
    b0, b1, b2 = create_buses(net, 3, vn_kv=20.0, index=bus_indices)
    create_ext_grid(net, b0, s_sc_max_mva=500.0, rx_max=0.1)
    create_lines(
        net,
        [b0, b1],
        [b1, b2],
        [10.0, 10.0],
        line_params={"r_ohm_per_km": 0.1, "x_ohm_per_km": 0.4, "c_nf_per_km": 0.0, "max_i_ka": 1.0},
    )
    create_load(net, b1, p_mw=15.0, q_mvar=5.0)
    create_load(net, b2, p_mw=5.0, q_mvar=2.0)
    bus_map = {0: b0, 1: b1, 2: b2}
    if sgen_specs is None:
        sgen_specs = [{"sn_mva": 5.0, "k": 1.2, "kappa": 1.0} for _ in sgen_buses]
    for bus_key, spec in zip(sgen_buses, sgen_specs, strict=True):
        create_sgen(net, bus_map[bus_key], p_mw=0.0, **spec)
    runpp(net)
    return net, (b0, b1, b2)


def _expected_type_c_ikss_ka(net, bus_ids, sgen_angles_deg=None):
    # Analytical 3-bus IEC 60909 Type C nodal reference built directly from circuit parameters.
    vn_kv, sn_mva = 20.0, net.sn_mva
    base_z = vn_kv**2 / sn_mva
    base_i = vn_kv * np.sqrt(3) / sn_mva
    z_ext = (0.1 + 1j) / np.sqrt(1 + 0.1**2) * (1.1 * vn_kv**2 / 500.0) / base_z
    y_line = base_z / (1.0 + 4.0j)
    vm = net.res_bus.loc[list(bus_ids), "vm_pu"].to_numpy()
    va = np.deg2rad(net.res_bus.loc[list(bus_ids), "va_degree"].to_numpy())
    v0 = vm * np.exp(1j * va)
    y_load = np.array([0.0, (15.0 - 5.0j) / sn_mva / vm[1] ** 2, (5.0 - 2.0j) / sn_mva / vm[2] ** 2])
    ybus = np.array(
        [[1.0 / z_ext + y_line, -y_line, 0.0], [-y_line, 2.0 * y_line, -y_line], [0.0, -y_line, y_line]],
        dtype=np.complex128,
    ) + np.diag(y_load)
    zbus = np.linalg.inv(ybus)
    ikss1_pu = v0[0] / zbus[0, 0]
    v_rot = v0 - ikss1_pu * zbus[:, 0]
    i_inj = np.zeros(3, dtype=np.complex128)
    for idx in (1, 2):
        dv = vm[idx] - abs(v_rot[idx])
        mag = min(1.2 * dv, 1.0) * (5.0 / sn_mva)
        ang = -np.angle(zbus[idx, idx]) + va[idx] if sgen_angles_deg is None else np.deg2rad(sgen_angles_deg[idx])
        i_inj[idx] = mag * np.exp(1j * ang)
    return (abs(ikss1_pu) + abs((zbus[0, :] @ i_inj) / zbus[0, 0])) / base_i


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_type_c_sgen_angle_pairing_and_same_bus_aggregation(inverse_y):
    # Reversing sgen row order must not change Type C short-circuit results,
    # even with non-monotonic bus indices and distinct pre-fault bus angles.
    net_12, (b0_12, _, _) = _type_c_sgen_test_grid([1, 2], bus_indices=[10, 5, 20])
    calc_sc(
        net_12, bus=b0_12, fault="3ph", case="max", use_pre_fault_voltage=True, inverse_y=inverse_y, branch_results=True
    )

    net_21, buses_21 = _type_c_sgen_test_grid([2, 1], bus_indices=[10, 5, 20])
    b0_21 = buses_21[0]
    calc_sc(
        net_21, bus=b0_21, fault="3ph", case="max", use_pre_fault_voltage=True, inverse_y=inverse_y, branch_results=True
    )

    assert np.isclose(
        net_12.res_bus_sc.at[b0_12, "ikss_ka"], net_21.res_bus_sc.at[b0_21, "ikss_ka"], rtol=0, atol=1e-12
    )
    assert np.allclose(net_12.res_line_sc.ikss_ka.values, net_21.res_line_sc.ikss_ka.values, rtol=0, atol=1e-12)

    # Verify against independent 3-bus analytical nodal superposition for both solver paths.
    ikss_expected = _expected_type_c_ikss_ka(net_21, buses_21)
    assert np.isclose(net_21.res_bus_sc.at[b0_21, "ikss_ka"], ikss_expected, rtol=0, atol=1e-12)

    # Multiple converters at the same bus must aggregate without shape mismatch
    # and match an equivalent single converter of combined sn_mva.
    net_two, (b0_two, _, _) = _type_c_sgen_test_grid(
        [1, 1],
        [{"sn_mva": 2.0, "k": 1.2, "kappa": 1.0}, {"sn_mva": 3.0, "k": 1.2, "kappa": 1.0}],
    )
    calc_sc(net_two, bus=b0_two, fault="3ph", case="max", use_pre_fault_voltage=True, inverse_y=inverse_y)

    net_one, (b0_one, _, _) = _type_c_sgen_test_grid([1], [{"sn_mva": 5.0, "k": 1.2, "kappa": 1.0}])
    calc_sc(net_one, bus=b0_one, fault="3ph", case="max", use_pre_fault_voltage=True, inverse_y=inverse_y)

    assert np.isclose(
        net_two.res_bus_sc.at[b0_two, "ikss_ka"], net_one.res_bus_sc.at[b0_one, "ikss_ka"], rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_type_c_sgen_explicit_current_angle_multiple_converters(inverse_y):
    # Multiple converters with explicit current_angle_degree under Type C must combine
    # elementwise (1D) rather than broadcasting into an (n, n) matrix.
    net_12, buses_12 = _type_c_sgen_test_grid([1, 2])
    b0_12 = buses_12[0]
    net_12.sgen["current_angle_degree"] = [-80.0, -70.0]
    calc_sc(net_12, bus=b0_12, fault="3ph", case="max", use_pre_fault_voltage=True, inverse_y=inverse_y)

    net_21, (b0_21, _, _) = _type_c_sgen_test_grid([2, 1])
    net_21.sgen["current_angle_degree"] = [-70.0, -80.0]
    calc_sc(net_21, bus=b0_21, fault="3ph", case="max", use_pre_fault_voltage=True, inverse_y=inverse_y)

    assert np.isclose(
        net_12.res_bus_sc.at[b0_12, "ikss_ka"], net_21.res_bus_sc.at[b0_21, "ikss_ka"], rtol=0, atol=1e-12
    )
    ikss_expected = _expected_type_c_ikss_ka(net_12, buses_12, sgen_angles_deg={1: -80.0, 2: -70.0})
    assert np.isclose(net_12.res_bus_sc.at[b0_12, "ikss_ka"], ikss_expected, rtol=0, atol=1e-12)

    # Opposite angles of equal magnitude at the same bus cancel to zero converter contribution.
    net_cancel, (b0_c, _, _) = _type_c_sgen_test_grid(
        [1, 1],
        [{"sn_mva": 5.0, "k": 1.2, "kappa": 1.0}, {"sn_mva": 5.0, "k": 1.2, "kappa": 1.0}],
    )
    net_cancel.sgen["current_angle_degree"] = [-90.0, 90.0]
    calc_sc(net_cancel, bus=b0_c, fault="3ph", case="max", use_pre_fault_voltage=True, inverse_y=inverse_y)

    net_nosgen, (b0_n, _, _) = _type_c_sgen_test_grid([])
    calc_sc(net_nosgen, bus=b0_n, fault="3ph", case="max", use_pre_fault_voltage=True, inverse_y=inverse_y)

    assert not np.isclose(
        net_12.res_bus_sc.at[b0_12, "ikss_ka"], net_nosgen.res_bus_sc.at[b0_n, "ikss_ka"], rtol=0, atol=1e-4
    )
    assert np.isclose(
        net_cancel.res_bus_sc.at[b0_c, "ikss_ka"], net_nosgen.res_bus_sc.at[b0_n, "ikss_ka"], rtol=0, atol=1e-12
    )


def test_type_c_sgen_multi_column_v_ikss_raises():
    # Multi-column Type C V_ikss must raise rather than silently flattening into corrupted currents.
    net, (b0, _, _) = _type_c_sgen_test_grid([1, 2])
    calc_sc(net, bus=b0, fault="3ph", case="max", use_pre_fault_voltage=True)
    _, ppci = _init_ppc(net)
    ppci["internal"]["baseI"] = np.ones(len(ppci["bus"]))
    ppci["internal"]["V_ikss"] = np.zeros((len(ppci["bus"]), 2), dtype=np.complex128)
    with pytest.raises(ValueError, match="cannot select an axis to squeeze out"):
        _current_source_current(net, ppci, np.array([0, 1]))


@pytest.mark.parametrize("branch_results", (False, True), ids=("bus results", "branch results"))
@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_type_c_sgen_empty_general_fault_pass(inverse_y, branch_results):
    # Faulting an out-of-service bus with an in-service converter should return NaN, not raise.
    net_oos = pandapowerNet(name="type_c_oos_bus")
    b0, b1 = create_buses(net_oos, 2, vn_kv=20.0)
    net_oos.bus.loc[b1, "in_service"] = False
    create_ext_grid(net_oos, b0, s_sc_max_mva=500.0, rx_max=0.1)
    create_sgen(net_oos, b0, p_mw=0.0, sn_mva=5.0, k=1.2, kappa=1.0)
    runpp(net_oos)
    calc_sc(
        net_oos,
        bus=b1,
        fault="3ph",
        case="max",
        use_pre_fault_voltage=True,
        inverse_y=inverse_y,
        branch_results=branch_results,
    )
    assert np.isnan(net_oos.res_bus_sc.at[b1, "ikss_ka"])

    # Faulting only a power-station unit generator bus leaves the general fault pass empty.
    net_psu = pandapowerNet(name="type_c_psu_gen_bus")
    bhv, blv = create_buses(net_psu, 2, vn_kv=[110.0, 10.5])
    create_ext_grid(net_psu, bhv, s_sc_max_mva=2000.0, rx_max=0.1)
    t = create_transformer_from_parameters(
        net_psu,
        bhv,
        blv,
        sn_mva=100.0,
        vn_hv_kv=110.0,
        vn_lv_kv=10.5,
        vk_percent=12.0,
        vkr_percent=0.5,
        pfe_kw=0.0,
        i0_percent=0.0,
        power_station_unit=True,
        oltc=True,
    )
    create_gen(
        net_psu,
        blv,
        p_mw=50.0,
        vm_pu=1.0,
        vn_kv=10.5,
        sn_mva=100.0,
        xdss_pu=0.18,
        rdss_ohm=0.005,
        cos_phi=0.85,
        power_station_trafo=t,
    )
    create_sgen(net_psu, bhv, p_mw=0.0, sn_mva=10.0, k=1.2, kappa=1.0)
    runpp(net_psu)
    calc_sc(
        net_psu,
        bus=blv,
        fault="3ph",
        case="max",
        use_pre_fault_voltage=True,
        inverse_y=inverse_y,
        branch_results=branch_results,
    )
    assert np.isfinite(net_psu.res_bus_sc.at[blv, "ikss_ka"])
    assert net_psu.res_bus_sc.at[blv, "ikss_ka"] > 0.0
    if branch_results:
        # The empty general pass must not overwrite the power-station-unit pass branch results.
        ikss_hv = net_psu.res_trafo_sc.at[t, "ikss_hv_ka"]
        ikss_lv = net_psu.res_trafo_sc.at[t, "ikss_lv_ka"]
        assert np.isfinite(ikss_hv) and ikss_hv > 0.0
        assert np.isclose(ikss_lv, ikss_hv * 110.0 / 10.5, rtol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
