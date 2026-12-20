# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


from functools import partial

import numpy as np
import pandas as pd
import pytest

from pandapower.create import (
    create_buses,
    create_ext_grid,
    create_line_from_parameters,
    create_lines,
    create_load,
    create_sgen,
    create_shunt,
    create_switch,
    create_transformer,
    create_transformer3w,
    create_transformer_from_parameters,
    create_transformers_from_parameters,
    create_ward,
    create_xward,
)
from pandapower.network import pandapowerNet
from pandapower.protection.protection_devices.ocrelay import OCRelay
from pandapower.results import BRANCH_RESULTS_KEYS
from pandapower.run import runpp
from pandapower.shortcircuit.calc_sc import calc_sc
from test.protection.test_oc_relay import oc_relay_net
from test.shortcircuit.test_iec60909_4 import iec_60909_4_small_gen_only


def three_bus_example():
    net = pandapowerNet(name="three_bus_example", sn_mva=56)
    b1, b2, b3 = create_buses(net, 3, 110)

    create_ext_grid(net, b1, s_sc_max_mva=100.0, s_sc_min_mva=80.0, rx_min=0.4, rx_max=0.4)
    create_lines(net, [b1, b2], [b2, b3], [20.0, 15.0], ["305-AL1/39-ST1A 110.0", "N2XS(FL)2Y 1x185 RM/35 64/110 kV"])
    net.line["endtemp_degree"] = 80

    create_sgen(net, b2, sn_mva=2, p_mw=0, k=1.2)

    net.ext_grid["x0x_min"] = 0.1
    net.ext_grid["r0x0_min"] = 0.1
    net.ext_grid["x0x_max"] = 0.1
    net.ext_grid["r0x0_max"] = 0.1

    net.line["r0_ohm_per_km"] = 0.1
    net.line["x0_ohm_per_km"] = 0.1
    net.line["c0_nf_per_km"] = 0.1
    net.line["endtemp_degree"] = 80
    return net


def three_bus_permuted_index():
    net = pandapowerNet(name="three_bus_permuted_index", sn_mva=67)
    b1, b2, b3 = create_buses(net, 3, 110, index=[4, 3, 0])

    create_ext_grid(net, b1, s_sc_max_mva=100.0, s_sc_min_mva=80.0, rx_min=0.4, rx_max=0.4)
    create_lines(
        net,
        [b1, b2],
        [b2, b3],
        line_params=["305-AL1/39-ST1A 110.0", "N2XS(FL)2Y 1x185 RM/35 64/110 kV"],
        length_km=[20.0, 15],
        index=[1, 0],
    )
    net.line["endtemp_degree"] = 80

    create_sgen(net, b2, sn_mva=2, p_mw=0, k=1.2)
    return net


def net_transformer_simple():
    net = pandapowerNet(name="net_transformer_simple", sn_mva=2)
    b1, b2 = create_buses(net, 2, vn_kv=[10.0, 0.4])
    create_ext_grid(net, b1, s_sc_max_mva=100.0, s_sc_min_mva=40.0, rx_min=0.1, rx_max=0.1)
    create_transformer_from_parameters(
        net,
        b1,
        b2,
        vn_hv_kv=10.0,
        vn_lv_kv=0.4,
        vk_percent=6.0,
        vkr_percent=0.5,
        pfe_kw=14,
        shift_degree=0.0,
        tap_side="hv",
        tap_neutral=0,
        tap_min=-2,
        tap_max=2,
        tap_pos=0,
        tap_step_percent=2.5,
        parallel=1,
        sn_mva=0.4,
        i0_percent=0.5,
        tap_changer_type="Ratio",
    )
    return net


def net_transformer_simple_2():
    net = pandapowerNet(name="net_transformer_simple_2", sn_mva=2)
    b1, b1a, b2, b3, b4 = create_buses(net, 5, vn_kv=[10.0, 10.0, 0.4, 0.4, 0.4])
    create_ext_grid(net, b1, s_sc_max_mva=100.0, s_sc_min_mva=40.0, rx_min=0.1, rx_max=0.1)
    create_transformers_from_parameters(
        net,
        [b1, b1a],
        [b2, b3],
        vn_hv_kv=10.0,
        vn_lv_kv=0.4,
        vk_percent=6.0,
        vkr_percent=0.5,
        pfe_kw=14,
        shift_degree=0.0,
        tap_side="hv",
        tap_neutral=0,
        tap_min=-2,
        tap_max=2,
        tap_pos=0,
        tap_step_percent=2.5,
        parallel=1,
        sn_mva=0.4,
        i0_percent=0.5,
    )
    create_lines(
        net,
        [b1, b3],
        [b1a, b4],
        1,
        {"r_ohm_per_km": 0.099, "x_ohm_per_km": 0.156, "c_nf_per_km": 125, "max_i_ka": 0.457},
    )
    return net


def net_transformer_simple_3():
    net = pandapowerNet(name="net_transformer_simple_3", sn_mva=100)
    create_buses(net, 2, 30)
    create_buses(net, 3, 10)
    create_buses(net, 2, 0.4)

    create_ext_grid(net, 0, s_sc_max_mva=100.0, s_sc_min_mva=40.0, rx_min=0.1, rx_max=0.1)
    # 30/10
    create_transformers_from_parameters(
        net,
        [0, 1],
        [2, 3],
        sn_mva=10,
        vn_hv_kv=30.0,
        vn_lv_kv=10,
        vk_percent=6.0,
        vkr_percent=0.5,
        i0_percent=0.1,
        pfe_kw=10,
        shift_degree=0.0,
        tap_side="hv",
        tap_neutral=0,
        tap_min=-2,
        tap_max=2,
        tap_pos=0,
        tap_step_percent=2.5,
        parallel=1,
    )
    # 10/0.4
    create_transformer_from_parameters(
        net,
        4,
        5,
        sn_mva=0.4,
        vn_hv_kv=10.0,
        vn_lv_kv=0.4,
        vk_percent=6.0,
        vkr_percent=0.5,
        pfe_kw=14,
        i0_percent=0.5,
        shift_degree=0.0,
        tap_side="hv",
        tap_neutral=0,
        tap_min=-2,
        tap_max=2,
        tap_pos=0,
        tap_step_percent=2.5,
        parallel=1,
        tap_changer_type="Ratio",
    )
    create_lines(
        net,
        [0, 3, 5],
        [1, 4, 6],
        1,
        {"r_ohm_per_km": 0.099, "x_ohm_per_km": 0.156, "c_nf_per_km": 400, "max_i_ka": 0.457},
    )
    return net


def net_transformer_simple_4():
    net = net_transformer_simple_3()

    create_buses(net, 2, [10, 0.4])
    create_lines(
        net, [2, 8], [7, 6], 1, {"r_ohm_per_km": 0.099, "x_ohm_per_km": 0.156, "c_nf_per_km": 400, "max_i_ka": 0.457}
    )
    create_transformer_from_parameters(
        net,
        7,
        8,
        sn_mva=0.4,
        vn_hv_kv=10.0,
        vn_lv_kv=0.4,
        vk_percent=6.0,
        vkr_percent=0.5,
        pfe_kw=14,
        i0_percent=0.5,
        shift_degree=0.0,
        tap_side="hv",
        tap_neutral=0,
        tap_min=-2,
        tap_max=2,
        tap_pos=0,
        tap_step_percent=2.5,
        parallel=1,
        tap_changer_type="Ratio",
    )
    create_switch(net, 6, 4, "l", closed=True)
    create_sgen(net, 3, 0, 0, 20, k=1.2, kappa=1)
    create_load(net, 6, 0.1)
    return net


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
        tap_changer_type="Ratio",
        tap_side="hv",
        tap_neutral=0,
        tap_min=-2,
        tap_max=2,
        tap_pos=2,
        tap_step_percent=2.5,
        parallel=2,
        sn_mva=0.4,
        i0_percent=0.5,
    )
    create_shunt(net, b2, q_mvar=0.050, p_mw=0.0500)  # adding a shunt shouldn't change the result
    return net


def test_all_currents_sgen():
    #
    # eg--0---l0---1---l1---2
    #              |
    #              g
    #
    net = three_bus_example()
    calc_sc(net, case="max", ip=True, ith=True, branch_results=True, return_all_currents=True)
    assert np.allclose(
        net.res_line_sc.ikss_ka.values, np.array([0.01259673, 0.49593036, 0.48628848, 0.0, 0.0, 0.49888962]), atol=1e-5
    )
    assert np.allclose(
        net.res_line_sc.ip_ka.values, np.array([0.01781447, 0.92787447, 0.90729584, 0.0, 0.0, 0.92511655]), atol=1e-5
    )
    assert np.allclose(
        net.res_line_sc.ith_ka.values, np.array([0.01265116, 0.4981196, 0.48841266, 0.0, 0.0, 0.50106884]), atol=1e-5
    )

    calc_sc(net, case="min", ip=True, ith=True, branch_results=True, return_all_currents=True)
    assert np.allclose(
        net.res_line_sc.ikss_ka.values, np.array([0.0, 0.3989686, 0.3919381, 0.0, 0.0, 0.3919381]), atol=1e-5
    )
    assert np.allclose(
        net.res_line_sc.ip_ka.values, np.array([0.0, 0.74438751, 0.728265, 0.0, 0.0, 0.728265]), atol=1e-5
    )
    assert np.allclose(
        net.res_line_sc.ith_ka.values, np.array([0.0, 0.40071219, 0.393626, 0.0, 0.0, 0.393626]), atol=1e-5
    )


def test_all_currents_1ph_max():
    # Only check coherence between branch currents and bus currents
    #
    # eg--0---l0---1---l1---2
    #              |
    #              g
    #
    # With generator
    net = three_bus_example()
    calc_sc(net, case="max", fault="1ph", branch_results=True, return_all_currents=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_gen = net.res_line_sc.copy()

    # Without generator
    net = three_bus_example()
    net.sgen.in_service = False
    calc_sc(net, case="max", fault="1ph")
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Isolate sgen contrib
    i_bus_only_sgen = i_bus_with_sgen - i_bus_without_sgen

    assert np.isclose(i_line_with_gen.ikss_ka.loc[(0, 0)], i_bus_only_sgen.ikss_ka.at[0], atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(0, 1)], i_bus_without_sgen.ikss_ka.at[1], atol=1e-4)
    assert np.isclose(
        i_line_with_gen.ikss_ka.loc[(0, 2)],
        i_bus_without_sgen.ikss_ka.at[2] - (i_bus_only_sgen.ikss_ka.at[1] - i_bus_only_sgen.ikss_ka.at[2]),
        atol=1e-4,
    )
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 0)], 0.0, atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 1)], 0.0, atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 2)], i_bus_with_sgen.ikss_ka.at[2], atol=1e-4)


def test_all_currents_1ph_min():
    # Only check coherence between branch currents and bus currents
    #
    # eg--0---l0---1---l1---2
    #              |
    #              g
    #
    # With generator
    net = three_bus_example()
    calc_sc(net, case="min", fault="1ph", branch_results=True, return_all_currents=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_gen = net.res_line_sc.copy()

    # Without generator
    net.sgen.in_service = False
    calc_sc(net, case="min", fault="1ph", branch_results=True)
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Isolate sgen contrib
    i_bus_only_sgen = i_bus_with_sgen - i_bus_without_sgen

    assert np.isclose(i_line_with_gen.ikss_ka.loc[(0, 0)], i_bus_only_sgen.ikss_ka.at[0], atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(0, 1)], i_bus_without_sgen.ikss_ka.at[1], atol=1e-4)
    assert np.isclose(
        i_line_with_gen.ikss_ka.loc[(0, 2)],
        i_bus_without_sgen.ikss_ka.at[2] - (i_bus_only_sgen.ikss_ka.at[1] - i_bus_only_sgen.ikss_ka.at[2]),
        atol=1e-4,
    )
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 0)], 0.0, atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 1)], 0.0, atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 2)], i_bus_with_sgen.ikss_ka.at[2], atol=1e-4)


def net_sgen_other_voltage_level():
    #
    # eg--0---l0---1---t0---2
    #   20 kV      |      0.4 kV
    #              g
    #
    net = pandapowerNet(name="net_sgen_other_voltage_level", sn_mva=1)
    b0, b1, b2 = create_buses(net, 3, vn_kv=[20.0, 20.0, 0.4])
    create_ext_grid(
        net,
        b0,
        s_sc_max_mva=100.0,
        s_sc_min_mva=80.0,
        rx_max=0.1,
        rx_min=0.1,
        x0x_max=1.0,
        r0x0_max=0.1,
        x0x_min=1.0,
        r0x0_min=0.1,
    )
    create_lines(
        net,
        b0,
        b1,
        2.0,
        {
            "r_ohm_per_km": 0.16,
            "x_ohm_per_km": 0.12,
            "c_nf_per_km": 250,
            "max_i_ka": 0.3,
            "r0_ohm_per_km": 0.64,
            "x0_ohm_per_km": 0.36,
            "c0_nf_per_km": 125,
            "endtemp_degree": 80,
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
        vkr_percent=1.0,
        pfe_kw=0,
        i0_percent=0,
        vk0_percent=6.0,
        vkr0_percent=1.0,
        mag0_percent=100,
        mag0_rx=0,
        si0_hv_partial=0.9,
        vector_group="Dyn",
    )
    create_sgen(net, b1, p_mw=0, sn_mva=2.0, k=1.2)
    return net


@pytest.mark.parametrize("fault, i_l0_fault_b2_ka", [("1ph", 0.24382), ("2ph", 0.19331)])
@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_branch_currents_sgen_other_voltage_level(fault, i_l0_fault_b2_ka, inverse_y):
    # The sgen current source (20 kV) and the faulted bus 2 (0.4 kV) are at different voltage levels.
    # The current source contribution must be scaled with the base current of the sgen bus, also for
    # the LU factorization (inverse_y=False).
    net = net_sgen_other_voltage_level()
    calc_sc(net, fault=fault, case="max", branch_results=True, return_all_currents=True, inverse_y=inverse_y)

    # fault at bus 0: l0 only carries the sgen contribution
    i_sgen = net.res_line_sc.ikss_ka.at[(0, 0)]
    # fault at bus 2: t0 carries the total fault current, l0 the part that is not supplied by the sgen
    i_t0_hv = net.res_trafo_sc.ikss_hv_ka.at[(0, 2)]
    assert np.isclose(net.res_line_sc.ikss_ka.at[(0, 2)], i_t0_hv - i_sgen, atol=1e-5)
    assert np.isclose(net.res_line_sc.ikss_ka.at[(0, 2)], i_l0_fault_b2_ka, atol=1e-5)

    # same branch result when only bus 2 is faulted (no return_all_currents)
    calc_sc(net, fault=fault, case="max", branch_results=True, bus=2, inverse_y=inverse_y)
    assert np.isclose(net.res_line_sc.ikss_ka.at[0], i_l0_fault_b2_ka, atol=1e-5)


def test_with_permuted_index():
    # Check that if element's index are permuted the results are still consistent
    #
    # eg--4---l1---3---l0---1
    #              |
    #              g
    #
    net = three_bus_permuted_index()
    calc_sc(net, case="max", ip=True, ith=True, branch_results=True, return_all_currents=True)
    assert np.allclose(
        net.res_line_sc.ikss_ka.loc[[(1, 4), (1, 3), (1, 0), (0, 4), (0, 3), (0, 0)]].values,
        np.array([0.01259673, 0.49593036, 0.48628848, 0.0, 0.0, 0.49888962]),
        atol=1e-5,
    )
    calc_sc(net, case="min", ip=True, ith=True, branch_results=True, return_all_currents=True)
    assert np.allclose(
        net.res_line_sc.ikss_ka.loc[[(1, 4), (1, 3), (1, 0), (0, 4), (0, 3), (0, 0)]].values,
        np.array([0.0, 0.3989686, 0.3919381, 0.0, 0.0, 0.3919381]),
        atol=1e-5,
    )


def test_all_currents_with_oos_elements():
    net = three_bus_example()
    net.bus.loc[2, "in_service"] = False
    net.line.loc[1, "in_service"] = False
    calc_sc(net, case="max", branch_results=True, return_all_currents=True)

    assert np.allclose(
        net.res_line_sc.ikss_ka.loc[[(0, 0), (0, 1)]].values, np.array([0.01259673, 0.49593036]), atol=1e-5
    )
    assert np.allclose(net.res_line_sc.ikss_ka.loc[[(0, 2), (1, 0), (1, 1), (1, 2)]].values, 0, atol=1e-10)

    calc_sc(net, case="min", branch_results=True, return_all_currents=True)
    assert np.allclose(
        net.res_line_sc.ikss_ka.loc[[(0, 0), (0, 1)]].values, np.array([0, 0.3989686]), atol=1e-5
    )  # sgen does not contribute in case == "min"
    assert np.allclose(net.res_line_sc.ikss_ka.loc[[(0, 2), (1, 0), (1, 1), (1, 2)]].values, 0, atol=1e-10)


@pytest.mark.parametrize("branch_key", BRANCH_RESULTS_KEYS)
@pytest.mark.parametrize("bus_labels", [None, np.array([17, 4])], ids=["default-bus-labels", "custom-bus-labels"])
def test_short_circuit_branch_result_padding_is_zero(monkeypatch, branch_key, bus_labels):
    import pandapower.results as pp_results

    active_values = np.array([[1.25, -2.5], [3.75, -4.5]])
    internal = {"branch_is": np.array([True, False, True]), branch_key: active_values}
    if bus_labels is not None:
        internal["br_res_ks_ppci_bus"] = bus_labels
    result = {"internal": internal}
    ppc = {"branch": np.zeros((3, 1)), "internal": {}}

    real_numpy = pp_results.np

    class PoisonedNumpy:
        def __getattr__(self, name):
            return getattr(real_numpy, name)

        def empty(self, shape, *args, **kwargs):
            dtype = kwargs.get("dtype", args[0] if args else float)
            return real_numpy.full(shape, np.nan, dtype=dtype)

    monkeypatch.setattr(pp_results, "np", PoisonedNumpy())
    pp_results._ppci_internal_to_ppc(result, ppc)

    frame = ppc["internal"][branch_key]
    expected_labels = [0, 1, -1] if bus_labels is None else [17, 4, -1]
    assert frame.columns.tolist() == expected_labels
    np.testing.assert_array_equal(frame.loc[[0, 2], [expected_labels[0], expected_labels[1]]].to_numpy(), active_values)
    np.testing.assert_array_equal(frame.loc[1].to_numpy(), np.zeros(3))
    np.testing.assert_array_equal(frame[-1].to_numpy(), np.zeros(3))


# TODO: This example should not work anymore
# def test_branch_all_currents_gen():
#     net = gen_three_bus_example()
#     calc_sc(net, case="max", branch_results=True, return_all_currents=True)
#     assert np.allclose(net.res_line_sc.ikss_ka.values,
#                        np.array([0.76204252, 0.57040645, 0.55786693, 0., 0., 1.28698045]))

#     calc_sc(net, case="min", branch_results=True, return_all_currents=True)
#     assert np.allclose(net.res_line_sc.ikss_ka.values,
#                        np.array([0.69255026, 0.45574755, 0.44487882, 0., 0., 1.10747517]))


def test_branch_all_currents_trafo_simple():
    net = net_transformer_simple()
    calc_sc(net, case="max", ip=True, ith=True, lv_tol_percent=6.0, branch_results=True, bus=1)

    assert np.isclose(net.res_bus_sc.ikss_ka, 9.749917, atol=1e-6, rtol=0)
    assert np.isclose(net.res_bus_sc.skss_mw, 6.75494, atol=1e-6, rtol=0)

    assert np.isclose(net.res_trafo_sc.ikss_hv_ka, 0.389997, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.ikss_lv_ka, 9.749916, atol=1e-6, rtol=0)

    assert np.isclose(net.res_trafo_sc.p_hv_mw, 0.549236, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.q_hv_mvar, 6.567902, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.p_lv_mw, 0, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.q_lv_mvar, 0, atol=1e-6, rtol=0)

    assert np.isclose(net.res_trafo_sc.vm_hv_pu, 0.975705, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.va_hv_degree, 0.065838, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.vm_lv_pu, 0, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.va_lv_degree, 0, atol=1e-6, rtol=0)

    calc_sc(net, case="max", ip=True, ith=True, lv_tol_percent=6.0, branch_results=False, bus=0)

    assert np.isclose(net.res_bus_sc.ikss_ka, 5.773503, atol=1e-6, rtol=0)
    assert np.isclose(net.res_bus_sc.skss_mw, 100, atol=1e-6, rtol=0)


def add_aux_trafo(net: pandapowerNet, trafo_idx):
    hv_bus = net.trafo.at[trafo_idx, "hv_bus"]
    (aux_bus,) = create_buses(net, 1, net.trafo.at[trafo_idx, "vn_hv_kv"])
    net.trafo.at[trafo_idx, "hv_bus"] = aux_bus
    create_transformer_from_parameters(
        net,
        hv_bus,
        aux_bus,
        net.trafo.at[trafo_idx, "sn_mva"],
        net.bus.at[hv_bus, "vn_kv"],
        net.bus.at[aux_bus, "vn_kv"],
        1e-6,
        1e-5,
        0,
        0,
    )


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_branch_all_currents_trafo_simple_other_voltage3(inverse_y):
    net = net_transformer_simple_3()
    net.trafo.at[1, "vn_hv_kv"] = 31
    net.trafo.at[2, "vn_hv_kv"] = 11

    calc_sc(net, case="max", lv_tol_percent=6.0, branch_results=True, bus=6, inverse_y=inverse_y)

    assert np.allclose(
        net.res_bus_sc.loc[6, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]].values,
        [1.16712302, 0.80860656, 0.10127268, 0.18141131],
        rtol=0,
        atol=1e-6,
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.013691,
                0.013691,
                -60.827605,
                0.013691,
                119.172395,
                0.4132998,
                0.7358034,
                -0.413244,
                -0.735716,
                1.186326,
                -0.150470,
                1.186180,
                -0.150091,
            ],
            [
                0.042441,
                0.042441,
                -60.827605,
                0.042441,
                119.172395,
                0.412972,
                0.732456,
                -0.4124366,
                -0.7316133,
                1.143870,
                -0.242663,
                1.142514,
                -0.239117,
            ],
            [
                1.167123,
                1.167123,
                -60.827605,
                1.167123,
                119.172395,
                0.404566,
                0.637498,
                0,
                0,
                0.933749,
                -3.227445,
                0.000000,
                0.000000,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    relevant = [
        c for c in net.res_line_sc.columns if not np.all(np.isnan(net.res_line_sc[c])) and c in res_line_sc.columns
    ]
    assert np.allclose(net.res_line_sc.loc[:, relevant], res_line_sc.loc[:, relevant], rtol=0, atol=1e-6)
    res_trafo_sc = pd.DataFrame(
        data=[
            [
                0.000000,
                0.000000,
                0.000000,
                0.000000,
                0.000000,
                0.000000,
                0.000000,
                0.000000,
                1.186326,
                -0.150470,
                1.186326,
                -0.150470,
            ],
            [
                0.013691,
                -60.827605,
                0.042441,
                119.172395,
                0.413244,
                0.735716,
                -0.412972,
                -0.732456,
                1.186180,
                -0.150091,
                1.143870,
                -0.242663,
            ],
            [
                0.042441,
                -60.827605,
                1.167123,
                119.172395,
                0.412437,
                0.731613,
                -0.404566,
                -0.637498,
                1.142514,
                -0.239117,
                0.933749,
                -3.227445,
            ],
        ],
        columns=[
            "ikss_hv_ka",
            "ikss_hv_degree",
            "ikss_lv_ka",
            "ikss_lv_degree",
            "p_hv_mw",
            "q_hv_mvar",
            "p_lv_mw",
            "q_lv_mvar",
            "vm_hv_pu",
            "va_hv_degree",
            "vm_lv_pu",
            "va_lv_degree",
        ],
    )
    relevant = [c for c in net.res_trafo_sc.columns if not np.all(np.isnan(net.res_trafo_sc[c])) and c in res_trafo_sc]
    assert np.allclose(net.res_trafo_sc.loc[:, relevant], res_trafo_sc.loc[:, relevant], rtol=0, atol=1e-6)

    net.trafo.at[1, "vn_hv_kv"] = 29
    net.trafo.at[2, "vn_hv_kv"] = 9

    calc_sc(net, case="max", lv_tol_percent=6.0, branch_results=True, bus=6, inverse_y=inverse_y)

    assert np.allclose(
        net.res_bus_sc.loc[6, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]].values,
        [1.15940813, 0.80326152, 0.10147573, 0.18288051],
        rtol=0,
        atol=1e-6,
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.017769,
                0.017769,
                -60.975224,
                0.017769,
                119.024776,
                0.408286,
                0.728168,
                -0.4081925,
                -0.7280205,
                0.904182,
                -0.254709,
                0.903993,
                -0.254055,
            ],
            [
                0.051529,
                0.051529,
                -60.975224,
                0.051529,
                119.024776,
                0.407791,
                0.723216,
                -0.4070021,
                -0.7219731,
                0.930252,
                -0.392031,
                0.928605,
                -0.386736,
            ],
            [1.159408, 1.159408, -60.975224, 1.159408, 119.024776, 0.399235, 0.629098, 0, 0, 0.927576, -3.375064, 0, 0],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    relevant = [c for c in net.res_line_sc.columns if not np.all(np.isnan(net.res_line_sc[c])) and c in res_line_sc]
    assert np.allclose(net.res_line_sc.loc[:, relevant], res_line_sc.loc[:, relevant], rtol=0, atol=1e-6)
    res_trafo_sc = pd.DataFrame(
        data=[
            [
                0.000000,
                0.000000,
                0.000000,
                0.000000,
                0.000000,
                0.000000,
                0.000000,
                0.000000,
                0.904182,
                -0.254709,
                0.904182,
                -0.254709,
            ],
            [
                0.017769,
                -60.975224,
                0.051529,
                119.024776,
                0.408192,
                0.728021,
                -0.407791,
                -0.723216,
                0.903993,
                -0.254055,
                0.930252,
                -0.392031,
            ],
            [
                0.051529,
                -60.975224,
                1.159408,
                119.024776,
                0.407002,
                0.721973,
                -0.399235,
                -0.629098,
                0.928605,
                -0.386736,
                0.927576,
                -3.375064,
            ],
        ],
        columns=[
            "ikss_hv_ka",
            "ikss_hv_degree",
            "ikss_lv_ka",
            "ikss_lv_degree",
            "p_hv_mw",
            "q_hv_mvar",
            "p_lv_mw",
            "q_lv_mvar",
            "vm_hv_pu",
            "va_hv_degree",
            "vm_lv_pu",
            "va_lv_degree",
        ],
    )
    relevant = [c for c in net.res_trafo_sc.columns if not np.all(np.isnan(net.res_trafo_sc[c])) and c in res_trafo_sc]
    assert np.allclose(net.res_trafo_sc.loc[:, relevant], res_trafo_sc.loc[:, relevant], rtol=0, atol=1e-6)

    net.trafo.at[1, "vn_hv_kv"] = 31
    net.trafo.at[2, "vn_hv_kv"] = 11

    calc_sc(net, case="max", lv_tol_percent=6.0, branch_results=True, bus=4, inverse_y=inverse_y)
    assert np.allclose(
        net.res_bus_sc.loc[4, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]].values,
        [3.490484425, 60.45696064, 0.26224866, 1.80047754],
        rtol=0,
        atol=3e-6,
    )
    res_line_sc = pd.DataFrame(
        data=[
            [
                1.125963,
                1.125963,
                -81.712857,
                1.125963,
                98.287143,
                5.838649,
                28.341696,
                -5.462115,
                -27.748369,
                0.494590,
                -3.353461,
                0.483378,
                -2.848843,
            ],
            [3.490484, 3.490484, -81.712857, 3.490484, 98.287143, 3.618494, 5.701869, 0, 0, 0.111701, -24.112697, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    relevant = [c for c in net.res_line_sc.columns if not np.all(np.isnan(net.res_line_sc[c])) and c in res_line_sc]
    assert np.allclose(net.res_line_sc.loc[:, relevant], res_line_sc.loc[:, relevant], rtol=0, atol=1e-6)
    res_trafo_sc = pd.DataFrame(
        data=[
            [0, 0, 0, 0, 0, 0, 0, 0, 0.494590, -3.353461, 0.494590, -3.353461],
            [
                1.125963,
                -81.712857,
                3.490484,
                98.287143,
                5.462115,
                27.748369,
                -3.618494,
                -5.701869,
                0.483378,
                -2.848843,
                0.111701,
                -24.112697,
            ],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        columns=[
            "ikss_hv_ka",
            "ikss_hv_degree",
            "ikss_lv_ka",
            "ikss_lv_degree",
            "p_hv_mw",
            "q_hv_mvar",
            "p_lv_mw",
            "q_lv_mvar",
            "vm_hv_pu",
            "va_hv_degree",
            "vm_lv_pu",
            "va_lv_degree",
        ],
    )
    relevant = [c for c in net.res_trafo_sc.columns if not np.all(np.isnan(net.res_trafo_sc[c])) and c in res_trafo_sc]
    assert np.allclose(net.res_trafo_sc.loc[:, relevant], res_trafo_sc.loc[:, relevant], rtol=0, atol=1e-6)

    net.trafo.at[1, "vn_hv_kv"] = 30
    net.trafo.at[2, "vn_hv_kv"] = 10
    net.trafo.at[1, "vn_lv_kv"] = 9
    net.trafo.at[2, "vn_lv_kv"] = 0.42

    calc_sc(net, case="max", lv_tol_percent=6.0, branch_results=True, bus=6, inverse_y=inverse_y)

    assert np.allclose(
        net.res_bus_sc.loc[6, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]].values,
        [1.153265, 0.799006, 0.101542, 0.184117],
        rtol=0,
        atol=1e-6,
    )
    res_line_sc = pd.DataFrame(
        data=[
            [
                0.014531,
                0.014531,
                -61.122864,
                0.014531,
                118.877136,
                0.404535,
                0.728398,
                -0.404473,
                -0.728299,
                1.103480,
                -0.169658,
                1.103325,
                -0.169187,
            ],
            [
                0.048437,
                0.048437,
                -61.122864,
                0.048437,
                118.877136,
                0.404185,
                0.724860,
                -0.403488,
                -0.723762,
                0.989244,
                -0.267095,
                0.987697,
                -0.261989,
            ],
            [1.153265, 1.153265, -61.122864, 1.153265, 118.877136, 0.395016, 0.622450, 0, 0, 0.922662, -3.522703, 0, 0],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    relevant = [c for c in net.res_line_sc.columns if not np.all(np.isnan(net.res_line_sc[c])) and c in res_line_sc]
    assert np.allclose(net.res_line_sc.loc[:, relevant], res_line_sc.loc[:, relevant], rtol=0, atol=1e-6)
    res_trafo_sc = pd.DataFrame(
        data=[
            [0, 0, 0, 0, 0, 0, 0, 0, 1.103480, -0.169658, 1.103480, -0.169658],
            [
                0.014531,
                -61.122864,
                0.048437,
                118.877136,
                0.404473,
                0.728299,
                -0.404185,
                -0.72486,
                1.103325,
                -0.169187,
                0.989244,
                -0.267095,
            ],
            [
                0.048437,
                -61.122864,
                1.153265,
                118.877136,
                0.403488,
                0.723762,
                -0.395016,
                -0.62245,
                0.987697,
                -0.261989,
                0.922662,
                -3.522703,
            ],
        ],
        columns=[
            "ikss_hv_ka",
            "ikss_hv_degree",
            "ikss_lv_ka",
            "ikss_lv_degree",
            "p_hv_mw",
            "q_hv_mvar",
            "p_lv_mw",
            "q_lv_mvar",
            "vm_hv_pu",
            "va_hv_degree",
            "vm_lv_pu",
            "va_lv_degree",
        ],
    )
    relevant = [c for c in net.res_trafo_sc.columns if not np.all(np.isnan(net.res_trafo_sc[c])) and c in res_trafo_sc]
    assert np.allclose(net.res_trafo_sc.loc[:, relevant].values, res_trafo_sc.loc[:, relevant], rtol=0, atol=1e-6)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_type_c_trafo_simple_other_voltage4(inverse_y):
    # this tests with options for different transformer nominal voltages
    net = net_transformer_simple_4()
    net.sgen.in_service = False

    # net.trafo.at[1, "vn_hv_kv"] = 31
    net.trafo.at[2, "vn_hv_kv"] = 11

    runpp(net)
    calc_sc(
        net, case="max", lv_tol_percent=6.0, branch_results=True, bus=6, use_pre_fault_voltage=True, inverse_y=inverse_y
    )

    assert np.allclose(
        net.res_bus_sc.loc[6, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]].values,
        [2.096122, 1.452236, 0.054549, 0.085178],
        rtol=0,
        atol=1e-6,
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.012104,
                0.010331,
                -52.747518,
                0.012104,
                121.050735,
                0.322524,
                0.419803,
                -0.322487,
                -0.529717,
                0.986152,
                -0.281725,
                0.986032,
                -0.281941,
            ],
            [
                0.036634,
                0.036019,
                -59.720977,
                0.036634,
                119.710805,
                0.312602,
                0.527369,
                -0.312210,
                -0.538872,
                0.982660,
                -0.378583,
                0.981499,
                -0.376180,
            ],
            [0.998604, 0.998594, -61.123876, 0.998604, 118.875767, 0.296171, 0.466687, 0, 0, 0.798926, -3.524072, 0, 0],
            [
                0.044289,
                0.043675,
                -59.839870,
                0.044289,
                119.691851,
                0.377698,
                0.639716,
                -0.377123,
                -0.650913,
                0.982060,
                -0.398116,
                0.980654,
                -0.395135,
            ],
            [1.097518, 1.097507, -61.142831, 1.097518, 118.856813, 0.357750, 0.563720, 0, 0, 0.878062, -3.543027, 0, 0],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    non_i_degree = [
        c for c in net.res_line_sc.columns if c not in ["ikss_from_degree", "ikss_to_degree"] and c in res_line_sc
    ]
    i_degree = [c for c in net.res_line_sc.columns if c in ["ikss_from_degree", "ikss_to_degree"] and c in res_line_sc]
    assert np.allclose(net.res_line_sc.loc[:, non_i_degree], res_line_sc.loc[:, non_i_degree], rtol=0, atol=2e-6)
    assert np.allclose(net.res_line_sc.loc[:, i_degree], res_line_sc.loc[:, i_degree], rtol=0, atol=2e-4)

    res_trafo_sc = pd.DataFrame(
        data=[
            [
                0.014655,
                -59.201943,
                0.043675,
                120.160131,
                0.387670,
                0.643162,
                -0.377698,
                -0.639716,
                0.986152,
                -0.281725,
                0.982060,
                -0.398116,
            ],
            [
                0.012104,
                -58.949266,
                0.036019,
                120.279024,
                0.322487,
                0.529717,
                -0.312602,
                -0.527369,
                0.986032,
                -0.281941,
                0.982660,
                -0.378583,
            ],
            [
                0.036634,
                -60.289196,
                0.998594,
                118.876124,
                0.312210,
                0.538872,
                -0.296171,
                -0.466687,
                0.981499,
                -0.376180,
                0.798926,
                -3.524072,
            ],
            [
                0.044289,
                -60.308150,
                1.097507,
                118.857170,
                0.377123,
                0.650913,
                -0.357750,
                -0.563720,
                0.980654,
                -0.395135,
                0.878062,
                -3.543027,
            ],
        ],
        columns=[
            "ikss_hv_ka",
            "ikss_hv_degree",
            "ikss_lv_ka",
            "ikss_lv_degree",
            "p_hv_mw",
            "q_hv_mvar",
            "p_lv_mw",
            "q_lv_mvar",
            "vm_hv_pu",
            "va_hv_degree",
            "vm_lv_pu",
            "va_lv_degree",
        ],
    )
    non_i_degree = [
        c for c in net.res_trafo_sc.columns if c not in ["ikss_hv_degree", "ikss_lv_degree"] and c in res_trafo_sc
    ]
    i_degree = [c for c in net.res_trafo_sc.columns if c in ["ikss_lv_degree", "ikss_lv_degree"] and c in res_trafo_sc]
    assert np.allclose(net.res_trafo_sc.loc[:, non_i_degree], res_trafo_sc.loc[:, non_i_degree], rtol=0, atol=2e-6)
    assert np.allclose(net.res_trafo_sc.loc[:, i_degree], res_trafo_sc.loc[:, i_degree], rtol=0, atol=1e-5)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_type_c_trafo_simple_other_voltage4_sgen(inverse_y):
    # this tests for 2 different topology configurations: ring and open ring,
    # with options for different transformer nominal voltages, with load and sgen
    # topology tests: open switch, out of service bus (important to test internal indexing)
    net = net_transformer_simple_4()
    net.sgen.p_mw = 20
    net.sgen.q_mvar = 0
    net.sgen.kappa = 1
    net.sgen.k = 1.2
    create_load(net, 7, 10, 3)
    create_switch(net, 6, 4, "l", False)

    net.trafo.at[1, "vn_hv_kv"] = 31
    net.trafo.at[2, "vn_lv_kv"] = 0.42

    runpp(net)
    calc_sc(
        net, case="max", lv_tol_percent=6.0, branch_results=True, bus=6, use_pre_fault_voltage=True, inverse_y=inverse_y
    )

    assert np.allclose(
        net.res_bus_sc.loc[6, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]].values,
        [1.12072796, 0.77646312, 0.11355049, 0.15946966],
        rtol=0,
        atol=1e-6,
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.37233817,
                0.37202159,
                -171.92326236,
                0.37233817,
                8.4072921,
                -19.05762949,
                2.78907414,
                19.09876936,
                -2.83670764,
                0.99637,
                -0.24936231,
                0.99798561,
                -0.04098874,
            ],
            [
                0.04744828,
                0.04684176,
                -52.75384134,
                0.04744828,
                126.82145161,
                0.39363348,
                0.67731344,
                -0.39297336,
                -0.68797096,
                0.9655717,
                7.08233793,
                0.96406436,
                7.08617078,
            ],
            [
                1.12072796,
                1.12071697,
                -53.94177232,
                1.12072796,
                126.05787127,
                0.37304125,
                0.58781451,
                0.0,
                0.0,
                0.89663052,
                3.65803177,
                0.0,
                0.0,
            ],
            [
                0.6275538,
                0.62734921,
                -21.12040944,
                0.6275538,
                158.81863754,
                10.05721887,
                3.15086826,
                -9.94029022,
                -2.97825453,
                0.96992777,
                -3.72493869,
                0.95467304,
                -4.50238709,
            ],
            [
                0.0,
                0.0000277,
                85.40612729,
                0.0,
                0.0,
                0.0,
                -0.00001832,
                0.0,
                0.0,
                0.95459186,
                -4.56234781,
                0.95460121,
                -4.56270483,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )

    non_degree = [c for c in net.res_line_sc.columns if "degree" not in c and c in res_line_sc]
    degree = [c for c in net.res_line_sc.columns if "degree" in c and c in res_line_sc]
    assert np.allclose(net.res_line_sc.loc[:, non_degree], res_line_sc.loc[:, non_degree], rtol=0, atol=6e-5)
    assert np.allclose(net.res_line_sc.loc[:, degree], res_line_sc.loc[:, degree], rtol=0, atol=0.05)

    res_trafo_sc = pd.DataFrame(
        data=[
            [
                0.20929507,
                -21.10342929,
                0.62734921,
                158.87959058,
                10.1259613,
                3.85742992,
                -10.05721888,
                -3.15086826,
                0.99637,
                -0.24936231,
                0.96992777,
                -3.72493869,
            ],
            [
                0.37233817,
                -171.5927079,
                1.15480275,
                8.40493491,
                -19.09876937,
                2.83670764,
                19.30799817,
                -0.44577867,
                0.99798561,
                -0.04098874,
                0.9655717,
                7.08233793,
            ],
            [
                0.04744828,
                -53.17854903,
                1.12071698,
                126.05822829,
                0.39297335,
                0.68797096,
                -0.37304126,
                -0.58781451,
                0.96406436,
                7.08617078,
                0.89663052,
                3.65803177,
            ],
            [
                0.00077159,
                -4.48005446,
                0.0000277,
                -94.62521878,
                0.01275854,
                -0.00000497,
                0.0,
                0.00001832,
                0.95467304,
                -4.50238709,
                0.95459186,
                -4.56234781,
            ],
        ],
        columns=[
            "ikss_hv_ka",
            "ikss_hv_degree",
            "ikss_lv_ka",
            "ikss_lv_degree",
            "p_hv_mw",
            "q_hv_mvar",
            "p_lv_mw",
            "q_lv_mvar",
            "vm_hv_pu",
            "va_hv_degree",
            "vm_lv_pu",
            "va_lv_degree",
        ],
    )
    non_degree = [c for c in net.res_trafo_sc.columns if "degree" not in c and c in res_trafo_sc]
    degree = [c for c in net.res_trafo_sc.columns if "degree" in c and c in res_trafo_sc]
    assert np.allclose(net.res_trafo_sc.loc[:, non_degree], res_trafo_sc.loc[:, non_degree], rtol=0, atol=1e-5)
    assert np.allclose(net.res_trafo_sc.loc[:, degree], res_trafo_sc.loc[:, degree], rtol=0, atol=0.07)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_type_c_sgen_trafo4(inverse_y):
    net = pandapowerNet(name="test_type_c_sgen_trafo4", sn_mva=100)
    create_buses(net, 2, 110)
    create_ext_grid(net, 0, s_sc_max_mva=100, s_sc_min_mva=80, rx_max=0.4, rx_min=0.4)
    create_line_from_parameters(net, 0, 1, 20, 0.0949, 0.38, 9.2, 0.74)
    create_sgen(net, 1, 30, 0, 50, k=1, kappa=1)
    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=1, inverse_y=inverse_y)

    assert np.allclose(
        net.res_bus_sc.loc[:, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]].values,
        [0.680859, 129.720994, 3.049814, 152.46668],
        rtol=0,
        atol=1e-5,
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.4184267,
                0.41833479,
                -87.77946741,
                0.4184267,
                92.21738882,
                0.99691065,
                3.99091307,
                0.0,
                0.0,
                0.05161055,
                -11.80466263,
                0.0,
                0.0,
            ]
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )

    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1e-6)

    net.sgen.at[0, "kappa"] = 1.2
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=1, inverse_y=inverse_y)

    assert np.allclose(
        net.res_bus_sc.loc[:, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]],
        [0.6821, 129.95747, 3.049814, 152.46668],
        rtol=0,
        atol=1e-5,
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.4184267,
                0.41833479,
                -87.77946741,
                0.4184267,
                92.21738882,
                0.99691065,
                3.99091307,
                0.0,
                0.0,
                0.05161055,
                -11.80466263,
                0.0,
                0.0,
            ]
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1e-6)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_load_type_c(inverse_y):
    net = pandapowerNet(name="test_load_type_c", sn_mva=100)
    create_buses(net, 3, 110)
    create_ext_grid(net, 0, s_sc_max_mva=100, rx_max=0.1)
    create_line_from_parameters(net, 0, 1, 20, 0.0949, 0.38, 9.2, 0.74)
    create_line_from_parameters(net, 1, 2, 20, 0.099, 0.156, 400, 0.74)
    create_load(net, 1, 10, 3)

    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.31443438, 59.9077952, 66.64954063, 194.98202182])
    assert np.allclose(net.res_bus_sc.loc[2, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]], res_bus_sc, rtol=0, atol=1e-5)

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.31393855,
                0.31381306,
                -71.61339493,
                0.31393855,
                108.37684429,
                1.15160782,
                3.16677295,
                -0.59052299,
                -0.92129652,
                0.05635891,
                -1.59736465,
                0.01829535,
                -14.28178926,
            ],
            [
                0.31443438,
                0.31320255,
                -71.73882892,
                0.31443438,
                108.11805023,
                0.58728173,
                0.92032414,
                0.0,
                0.0,
                0.01829535,
                -14.28178926,
                0.0,
                0.0,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1e-6)

    # now test for fault at the load bus
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=1, inverse_y=inverse_y)
    res_bus_sc = np.array([0.32128852, 61.21368488, 63.19657030, 190.67254950])
    assert np.allclose(
        net.res_bus_sc.loc[1, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]].values, res_bus_sc, rtol=0, atol=1e-5
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.32128852,
                0.32121795,
                -72.27006831,
                0.32128852,
                107.72678791,
                0.58777062,
                2.35301071,
                -0.0000001,
                -0.0000001,
                0.03962911,
                3.70473647,
                0.0,
                0.0,
            ],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1e-6)

    # now try with positive p_mw, negative q_mvar
    net.load.q_mvar = -2
    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.29176418, 55.58854147, 77.40936019, 208.87369732])
    assert np.allclose(
        net.res_bus_sc.loc[2, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]].values, res_bus_sc, rtol=0, atol=1e-5
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.29093901,
                0.29082267,
                -70.14924675,
                0.29093901,
                109.84097608,
                0.9903086,
                2.72035994,
                -0.50842396,
                -0.79184572,
                0.05224782,
                -0.1525674,
                0.01697628,
                -12.86251045,
            ],
            [
                0.29176418,
                0.29062116,
                -70.31955011,
                0.29176418,
                109.53732905,
                0.50565042,
                0.79240043,
                0,
                0,
                0.01697628,
                -12.86251045,
                0.0,
                0.0,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1e-6)

    # now try with negative p_mw, negative q_mvar
    net.load.p_mw = -5
    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.27677319, 52.73237570, 22.92942615, 234.25805144])
    assert np.allclose(
        net.res_bus_sc.loc[2, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]], res_bus_sc, rtol=0, atol=1.1e-5
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.27533477,
                0.27522443,
                -84.57867986,
                0.27533477,
                95.41156578,
                0.88536175,
                2.43975772,
                -0.45378216,
                -0.71256769,
                0.04949597,
                -14.52396818,
                0.01610403,
                -27.07850858,
            ],
            [
                0.27677319,
                0.27568891,
                -84.53554824,
                0.27677319,
                95.32133091,
                0.4550242,
                0.7130645,
                0,
                0,
                0.01610403,
                -27.07850858,
                0.0,
                0.0,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1.1e-6)

    # now try with zero p_mw and q_mvar, but the load still present
    net.load.p_mw = 0
    net.load.q_mvar = 0

    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.28905271, 55.07193832, 40.36906664, 221.27455269])
    assert np.allclose(net.res_bus_sc.loc[2, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]], res_bus_sc, rtol=0, atol=1e-5)

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.28792032,
                0.28780504,
                -79.93483554,
                0.28792032,
                100.05540903,
                0.96823224,
                2.66644109,
                -0.49629573,
                -0.77774077,
                0.05173395,
                -9.8916964,
                0.01681852,
                -22.48755131,
            ],
            [
                0.28905271,
                0.28792032,
                -79.94459097,
                0.28905271,
                99.91228819,
                0.49629573,
                0.77774077,
                0,
                0,
                0.01681852,
                -22.48755131,
                0.0,
                0.0,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1e-6)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_sgen_type_c(inverse_y):
    net = pandapowerNet(name="test_sgen_type_c", sn_mva=100)
    create_buses(net, 3, 110)
    create_ext_grid(net, 0, s_sc_max_mva=100, rx_max=0.1, s_sc_min_mva=80, rx_min=0.4)
    create_line_from_parameters(net, 0, 1, 20, 0.0949, 0.38, 9.2, 0.74)
    create_line_from_parameters(net, 1, 2, 20, 0.099, 0.156, 400, 0.74)
    create_sgen(net, 1, 10, 3, 20, k=0, kappa=0)

    # first we test the contribution of the shunt impedance component only
    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.27140996, 51.71054206, 1.86837663, 240.35204316])
    assert np.allclose(
        net.res_bus_sc.loc[2, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]].values, res_bus_sc, rtol=0, atol=1.1e-5
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.26972109,
                0.26961292,
                -89.61895148,
                0.26972109,
                90.37129854,
                0.84933852,
                2.34245931,
                -0.43517822,
                -0.68498246,
                0.0485064,
                -19.54879135,
                0.01579197,
                -32.05702438,
            ],
            [
                0.27140996,
                0.27034668,
                -89.51406404,
                0.27140996,
                90.34281512,
                0.43756039,
                0.68569712,
                0,
                0,
                0.01579197,
                -32.05702438,
                0.0,
                0.0,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1.5e-6)

    net.sgen.k = 1.0
    net.sgen.kappa = 1.0

    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.37460791, 71.37239201, 1.86837663, 240.35204316])
    assert np.allclose(
        net.res_bus_sc.loc[2, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]], res_bus_sc, rtol=0, atol=1.1e-5
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.26731345,
                0.26718739,
                -89.36194328,
                0.26731345,
                90.6256479,
                1.00620834,
                2.56195025,
                -0.59943766,
                -0.93434154,
                0.05406945,
                -20.80440736,
                0.02179654,
                -32.05702438,
            ],
            [
                0.37460791,
                0.37314034,
                -89.51406404,
                0.37460791,
                90.34281512,
                0.83356663,
                1.30627509,
                0,
                0,
                0.02179654,
                -32.05702438,
                0.0,
                0.0,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )

    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1.5e-6)

    net.sgen.p_mw = 5
    net.sgen.kappa = 1.2
    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.3757975, 71.59903955, 23.71256985, 238.47843258])
    assert np.allclose(
        net.res_bus_sc.loc[2, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]], res_bus_sc, rtol=0, atol=1.1e-5
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.26809978,
                0.26797339,
                -84.23219467,
                0.26809978,
                95.75537616,
                1.01346202,
                2.57650331,
                -0.60429464,
                -0.93930479,
                0.05422812,
                -15.70428288,
                0.02186576,
                -26.99952079,
            ],
            [
                0.3757975,
                0.37432527,
                -84.45656046,
                0.3757975,
                95.4003187,
                0.83886913,
                1.31458458,
                0,
                0,
                0.02186576,
                -26.99952079,
                0.0,
                0.0,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )

    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1.1e-6)

    runpp(net)
    calc_sc(net, case="min", use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.33334, 63.509772, 152.076986, 240.321483])
    assert np.allclose(net.res_bus_sc.loc[2, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]], res_bus_sc, rtol=0, atol=4e-5)

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.22549428,
                0.22549428,
                -57.7247817,
                0.2256038,
                122.26232395,
                0.73906755,
                1.86147343,
                -0.44933665,
                -0.70222018,
                0.04661803,
                10.62047628,
                0.01939536,
                -0.35204102,
            ],
            [
                0.33203396,
                0.33203396,
                -57.80908069,
                0.33333986,
                122.04779847,
                0.66002583,
                1.03432079,
                0.0,
                0.0,
                0.01939536,
                -0.35204102,
                0.0,
                0.0,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )

    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=4e-6)

    # test with fault impedance
    runpp(net)
    calc_sc(
        net,
        case="max",
        use_pre_fault_voltage=True,
        branch_results=True,
        bus=2,
        inverse_y=inverse_y,
        r_fault_ohm=10,
        x_fault_ohm=5,
    )

    res_bus_sc = np.array([0.36193148, 68.95720876, 33.71256985, 243.47843258])
    assert np.allclose(
        net.res_bus_sc.loc[2, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]], res_bus_sc, rtol=0, atol=1.1e-5
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                0.25310399,
                0.25289333,
                -79.00626669,
                0.25310399,
                100.93191475,
                3.76673885,
                3.49235098,
                -3.4021955,
                -2.03898166,
                0.1066072,
                -36.17097137,
                0.08225171,
                -48.13325967,
            ],
            [
                0.36193148,
                0.35610158,
                -80.79001608,
                0.36193148,
                97.60508469,
                4.69831427,
                3.01125907,
                -3.92983193,
                -1.96491597,
                0.08225171,
                -48.13325967,
                0.06371612,
                -55.82986413,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )

    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1e-6)


def test_trafo_3w():
    pass


@pytest.mark.parametrize("trafo_impedance_case", ["max", "min"])
def test_trafo_impedance(trafo_impedance_case):
    case = trafo_impedance_case

    net = pandapowerNet(name="test_trafo_impedance", sn_mva=0.16)
    create_buses(net, 1, 20)
    create_buses(net, 2, 0.4)
    create_ext_grid(net, 0, s_sc_max_mva=100, s_sc_min_mva=80, rx_max=0.1, rx_min=0.1)
    create_transformer_from_parameters(
        net=net,
        hv_bus=0,
        lv_bus=1,
        sn_mva=1,
        vn_hv_kv=20,
        vn_lv_kv=0.4,
        vkr_percent=0.96,
        vk_percent=6,
        pfe_kw=0,
        i0_percent=0,
    )
    create_line_from_parameters(
        net=net,
        from_bus=1,
        to_bus=2,
        length_km=0.5,
        r_ohm_per_km=0.208,
        x_ohm_per_km=0.068,
        c_nf_per_km=1,
        max_i_ka=1,
        parallel=1,
        endtemp_degree=20,
    )

    calc_sc(net, case=case, lv_tol_percent=6.0, bus=2, branch_results=True, use_pre_fault_voltage=False)

    # min test case
    if trafo_impedance_case == "min":
        assert np.allclose(net.res_bus_sc.ikss_ka, 1.906175, rtol=0, atol=1e-3)
        assert np.allclose(net.res_bus_sc.skss_mw, 1.320637, rtol=0, atol=1e-5)
        assert np.allclose(net.res_bus_sc.rk_ohm, 0.106, rtol=0, atol=1e-3)
        assert np.allclose(net.res_bus_sc.xk_ohm, 0.045, rtol=0, atol=1e-3)

    # max test case
    else:
        assert np.allclose(net.res_bus_sc.ikss_ka, 2.112413, rtol=0, atol=1e-3)
        assert np.allclose(net.res_bus_sc.skss_mw, 1.463523, rtol=0, atol=1e-5)
        assert np.allclose(net.res_bus_sc.rk_ohm, 0.106, rtol=0, atol=1e-3)
        assert np.allclose(net.res_bus_sc.xk_ohm, 0.045, rtol=0, atol=1e-3)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_one_line(inverse_y):
    net = pandapowerNet(name="test_one_line", sn_mva=1)
    b1, b2 = create_buses(net, 2, vn_kv=10.0)
    create_ext_grid(net, b1, s_sc_max_mva=100.0, s_sc_min_mva=40.0, rx_min=0.1, rx_max=0.1)
    create_lines(net, b1, b2, 1, {"r_ohm_per_km": 0.099, "x_ohm_per_km": 0.156, "c_nf_per_km": 400, "max_i_ka": 0.457})
    create_load(net, b2, 20)
    runpp(net)

    bus_idx = 1
    calc_sc(net, case="max", branch_results=True, bus=bus_idx, use_pre_fault_voltage=True, inverse_y=inverse_y)

    assert np.allclose(
        net.res_bus_sc.loc[1, ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]].values,
        [4.79606369, 83.07025981, 0.47005260, 1.08109377],
        rtol=0,
        atol=1e-5,
    )

    res_line_sc = pd.DataFrame(
        data=[
            [
                4.79606369,
                4.79601668,
                -68.32665507,
                4.79606369,
                111.67298852,
                6.83166135,
                10.76489439,
                0.0,
                0.0,
                0.15348228,
                -10.72685098,
                0.0,
                0.0,
            ]
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1e-6)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_return_all_currents(inverse_y):
    net = pandapowerNet(name="test_return_all_currents", sn_mva=1)
    b1, b2 = create_buses(net, 2, vn_kv=10.0)
    create_ext_grid(net, b1, s_sc_max_mva=100.0, s_sc_min_mva=40.0, rx_min=0.1, rx_max=0.1)
    create_lines(net, b1, b2, 1, {"r_ohm_per_km": 0.099, "x_ohm_per_km": 0.156, "c_nf_per_km": 400, "max_i_ka": 0.457})
    create_load(net, b2, 20)
    runpp(net)

    bus_idx = [0, 1]

    # first test Type C:
    calc_sc(
        net,
        case="max",
        branch_results=True,
        bus=bus_idx,
        return_all_currents=True,
        use_pre_fault_voltage=True,
        inverse_y=inverse_y,
    )
    res_line_sc = pd.DataFrame(
        data=[
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [
                4.79606369,
                4.79601668,
                -68.32665507,
                4.79606369,
                111.67298852,
                6.83166135,
                10.76489439,
                0,
                0,
                0.15348228,
                -10.72685098,
                0.0,
                0.0,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1e-6)

    # test Type A:
    calc_sc(
        net,
        case="max",
        branch_results=True,
        return_all_currents=True,
        bus=bus_idx,
        use_pre_fault_voltage=False,
        inverse_y=inverse_y,
    )
    res_line_sc = pd.DataFrame(
        data=[
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [
                5.00936688,
                5.00936688,
                -80.53631328,
                5.00936688,
                99.46368672,
                7.45284566,
                11.74387832,
                0,
                0,
                0.16030835,
                -22.93615278,
                0.0,
                0.0,
            ],
        ],
        columns=[
            "ikss_ka",
            "ikss_from_ka",
            "ikss_from_degree",
            "ikss_to_ka",
            "ikss_to_degree",
            "p_from_mw",
            "q_from_mvar",
            "p_to_mw",
            "q_to_mvar",
            "vm_from_pu",
            "va_from_degree",
            "vm_to_pu",
            "va_to_degree",
        ],
    )
    assert np.allclose(net.res_line_sc.loc[:, res_line_sc.columns], res_line_sc, rtol=0, atol=1.5e-6)

    # several buses not implemented for Type C
    create_sgen(net, 1, 0)
    with pytest.raises(NotImplementedError):
        calc_sc(net, case="max", branch_results=True, bus=bus_idx, use_pre_fault_voltage=True, inverse_y=inverse_y)


def test_branch_all_currents_trafo():
    net = net_transformer()
    calc_sc(net, case="max", ip=True, ith=True, lv_tol_percent=10.0, branch_results=True, return_all_currents=True)

    assert abs(net.res_trafo_sc.ikss_lv_ka.loc[(0, 0)] - 0.0) < 1e-5
    assert abs(net.res_trafo_sc.ikss_lv_ka.loc[(0, 1)] - 0.0) < 1e-5
    assert abs(net.res_trafo_sc.ikss_lv_ka.loc[(0, 2)] - 16.992258758) < 1e-5

    assert abs(net.res_trafo_sc.ikss_hv_ka.loc[(0, 0)] - 0.0) < 1e-5
    assert abs(net.res_trafo_sc.ikss_hv_ka.loc[(0, 1)] - 0.0) < 1e-5
    assert abs(net.res_trafo_sc.ikss_hv_ka.loc[(0, 2)] - 0.648795) < 1e-5


def test_against_single_sc_results_line():
    net = three_bus_permuted_index()

    calc_sc(net, case="max", branch_results=True, return_all_currents=True)
    multi_results = net.res_line_sc.copy()

    for bus in net.bus.index:
        calc_sc(net, bus=bus, case="max", branch_results=True, return_all_currents=True)
        line_bus_indices = [(line, bus) for line in net.line.index]
        single_result = net.res_line_sc.ikss_ka.values
        multi_result = multi_results.ikss_ka.loc[line_bus_indices].values
        assert np.allclose(single_result, multi_result)


def test_against_single_sc_results_trafo():
    net = net_transformer()
    calc_sc(net, case="max", branch_results=True, return_all_currents=True, inverse_y=False)
    multi_results = net.res_trafo_sc.copy()

    for bus in net.bus.index[net.bus.in_service]:
        calc_sc(net, bus=bus, case="max", branch_results=True, return_all_currents=True, inverse_y=False)
        trafo_bus_indices = [(trafo, bus) for trafo in net.trafo.index]
        single_result_lv = net.res_trafo_sc.ikss_lv_ka.values
        multi_result_lv = multi_results.ikss_lv_ka.loc[trafo_bus_indices].values
        assert np.allclose(single_result_lv, multi_result_lv)

        single_result_hv = net.res_trafo_sc.ikss_hv_ka.values
        multi_result_hv = multi_results.ikss_hv_ka.loc[trafo_bus_indices].values
        assert np.allclose(single_result_hv, multi_result_hv)


def test_ward():
    net = pandapowerNet(name="test_ward", sn_mva=9)
    create_buses(net, 2, 110)
    create_ext_grid(net, 0, s_sc_max_mva=100, rx_max=0.1)
    create_lines(net, 0, 1, 1, {"r_ohm_per_km": 0.5, "x_ohm_per_km": 0.5, "c_nf_pre_km": 0, "max_i_ka": 1000})
    create_ward(net, 1, 10, 5, 200, 100)
    calc_sc(net)
    ikss_ka = [1.209707, 1.209818]
    rk_ohm = [57.719840, 57.678686]
    xk_ohm = [-1.834709, -2.740132]
    assert np.allclose(net.res_bus_sc.ikss_ka, ikss_ka, atol=1e-6, rtol=0)
    assert np.allclose(net.res_bus_sc.rk_ohm, rk_ohm, atol=1e-6, rtol=0)
    assert np.allclose(net.res_bus_sc.xk_ohm, xk_ohm, atol=1e-6, rtol=0)


def test_xward():
    net = pandapowerNet(name="test_xward", sn_mva=4)
    create_buses(net, 2, 110)
    create_ext_grid(net, 0, s_sc_max_mva=100, rx_max=0.1)
    create_lines(net, 0, 1, 1, {"r_ohm_per_km": 0.5, "x_ohm_per_km": 0.5, "c_nf_pre_km": 0, "max_i_ka": 1000})
    create_xward(net, 1, 10, 5, 200, 100, 3, 1, vm_pu=1.02)
    calc_sc(net)
    ikss_ka = [1.209707, 1.209818]
    rk_ohm = [57.719840, 57.678686]
    xk_ohm = [-1.834709, -2.740132]
    assert np.allclose(net.res_bus_sc.ikss_ka, ikss_ka, atol=1e-6, rtol=0)
    assert np.allclose(net.res_bus_sc.rk_ohm, rk_ohm, atol=1e-6, rtol=0)
    assert np.allclose(net.res_bus_sc.xk_ohm, xk_ohm, atol=1e-6, rtol=0)


@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph"])
@pytest.mark.parametrize("all_currents", [False, True])
@pytest.mark.parametrize("ip_ith", [False, True])
@pytest.mark.parametrize("case", ["max", "min"])
def test_branch_results_with_only_out_of_service_fault_bus(fault, all_currents, ip_ith, case):
    net = three_bus_example()
    b4, b5, b6, b7 = create_buses(net, 4, 20)
    create_transformer(net, 1, b4, "25 MVA 110/20 kV")
    create_transformer3w(net, 1, b5, b6, "63/25/38 MVA 110/20/10 kV")
    zero_seq = {"vk0_percent": 12, "vkr0_percent": 0.4, "mag0_percent": 100, "mag0_rx": 0, "si0_hv_partial": 0.9}
    zero_seq |= {f"{k}0_{w}_percent": v for k, v in (("vk", 12), ("vkr", 0.4)) for w in ("hv", "mv", "lv")}
    net.trafo = net.trafo.assign(vector_group="YNyn", **zero_seq)
    net.trafo3w = net.trafo3w.assign(vector_group="YNynd", **zero_seq)
    create_switch(net, b4, b7, "b", z_ohm=0.1)
    net.bus.loc[2, "in_service"] = False
    kw = {"branch_results": True, "return_all_currents": all_currents, "ip": ip_ith, "ith": ip_ith}
    calc_sc(net, fault=fault, case=case, bus=[2], **kw)
    assert np.isnan(net.res_bus_sc.at[2, "ikss_ka"])
    cols = {"line": "ikss_ka", "trafo": "ikss_hv_ka", "trafo3w": "ikss_hv_ka", "switch": "ikss_ka"}
    for table, column in cols.items():
        ikss = net[f"res_{table}_sc"][column].to_numpy(dtype=float)
        assert len(ikss) > 0 and np.all(np.nan_to_num(ikss) == 0.0), table
    if ip_ith:  # zero, not NaN: case="min" turns NaN into 1e10 kA when merging fault passes
        assert np.all(net.res_line_sc[["ip_ka", "ith_ka"]].to_numpy() == 0.0)


def _type_c_sgen_fault(sgen_buses, inverse_y, *, sgen_sn=None, angles=None):
    net = pandapowerNet(name="type_c_sgen_test_grid", sn_mva=17.0)
    b0, b1, b2 = create_buses(net, 3, vn_kv=20.0, index=[10, 5, 20])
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
    for bus_key, sn in zip(sgen_buses, sgen_sn or [5.0] * len(sgen_buses), strict=True):
        create_sgen(net, (b0, b1, b2)[bus_key], p_mw=0.0, sn_mva=sn, k=1.2, kappa=1.0)
    runpp(net)
    if angles is not None:
        net.sgen["current_angle_degree"] = angles
    calc_sc(net, bus=b0, use_pre_fault_voltage=True, inverse_y=inverse_y, branch_results=True)
    return net, (b0, b1, b2), net.res_bus_sc.at[b0, "ikss_ka"]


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
@pytest.mark.parametrize("angles", [None, [-80.0, -70.0]], ids=["automatic", "explicit"])
def test_type_c_sgen_angle_pairing(inverse_y, angles):
    # Reversing the converter rows must preserve the current on each bus and line.
    net, buses, current = _type_c_sgen_fault([1, 2], inverse_y, angles=angles)
    other, _, reversed_current = _type_c_sgen_fault([2, 1], inverse_y, angles=None if angles is None else angles[::-1])
    assert np.isclose(current, reversed_current, rtol=0, atol=1e-12)
    assert np.allclose(net.res_line_sc.ikss_ka, other.res_line_sc.ikss_ka, rtol=0, atol=1e-12)

    by_bus = None if angles is None else {1: angles[0], 2: angles[1]}
    expected = _expected_type_c_ikss_ka(net, buses, sgen_angles_deg=by_bus)
    assert np.isclose(current, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_type_c_sgen_same_bus_aggregation(inverse_y):
    _, _, pair = _type_c_sgen_fault([1, 1], inverse_y, sgen_sn=[2.0, 3.0])
    _, _, single = _type_c_sgen_fault([1], inverse_y, sgen_sn=[5.0])
    assert np.isclose(pair, single, rtol=0, atol=1e-12)

    # Equal injections with opposite explicit angles cancel.
    _, _, cancelled = _type_c_sgen_fault([1, 1], inverse_y, angles=[-90.0, 90.0])
    _, _, active = _type_c_sgen_fault([1, 2], inverse_y, angles=[-80.0, -70.0])
    _, _, no_converters = _type_c_sgen_fault([], inverse_y)
    assert not np.isclose(active, no_converters, rtol=0, atol=1e-4)
    assert np.isclose(cancelled, no_converters, rtol=0, atol=1e-12)


@pytest.mark.parametrize("branch_results", (False, True), ids=("bus results", "branch results"))
@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_type_c_sgen_empty_general_fault_pass(inverse_y, branch_results):
    # Faulting an out-of-service bus with an in-service converter should return NaN, not raise.
    sc = partial(calc_sc, fault="3ph", case="max", use_pre_fault_voltage=True, inverse_y=inverse_y)
    net_oos = pandapowerNet(name="type_c_oos_bus")
    b0, b1 = create_buses(net_oos, 2, vn_kv=20.0)
    net_oos.bus.loc[b1, "in_service"] = False
    create_ext_grid(net_oos, b0, s_sc_max_mva=500.0, rx_max=0.1)
    create_sgen(net_oos, b0, p_mw=0.0, sn_mva=5.0, k=1.2, kappa=1.0)
    runpp(net_oos)
    sc(net_oos, bus=b1, branch_results=branch_results)
    assert np.isnan(net_oos.res_bus_sc.at[b1, "ikss_ka"])

    # Faulting only a power-station unit generator bus leaves the general fault pass empty.
    net_psu = iec_60909_4_small_gen_only()
    bhv, blv = net_psu.bus.index
    net_psu.gen["slack"] = False
    create_ext_grid(net_psu, bhv, s_sc_max_mva=2000.0, rx_max=0.1)
    create_sgen(net_psu, bhv, p_mw=0.0, sn_mva=10.0, k=1.2, kappa=1.0)
    runpp(net_psu)
    sc(net_psu, bus=blv, branch_results=branch_results)
    assert net_psu.res_bus_sc.at[blv, "ikss_ka"] > 0.0
    if branch_results:
        # The empty general pass must not overwrite the power-station-unit pass branch results.
        ikss_hv, ikss_lv = net_psu.res_trafo_sc.loc[0, ["ikss_hv_ka", "ikss_lv_ka"]]
        assert np.isfinite(ikss_hv) and ikss_hv > 0.0
        assert np.isclose(ikss_lv, ikss_hv * 120.0 / 10.5, rtol=1e-6)


@pytest.mark.parametrize("relay_type", ["DTOC", "IDTOC"])
def test_oc_relay_excluded_fault(relay_type):
    net = oc_relay_net()
    net.switch.at[0, "closed"] = False  # Leave the protected line on an unsupplied island.
    times = pd.DataFrame({"switch_id": [1], "t_gg": [0.07], "t_g": [0.5]}, index=[1])
    if relay_type == "IDTOC":
        times = [0.07, 0.5, 0.3, 1, 0.5]
    with pytest.raises(ValueError, match="instantaneous pickup"):
        OCRelay(net, switch_index=1, oc_relay_type=relay_type, time_settings=times)
    assert len(net.get("protection", ())) == 0

    net.switch.at[0, "closed"] = True
    relay = OCRelay(net, switch_index=1, oc_relay_type=relay_type, time_settings=times)
    assert np.isfinite(relay.I_gg) and relay.I_gg > 0


@pytest.mark.parametrize("relay_type", ["DTOC", "IDTOC"])
@pytest.mark.parametrize("et", ["t", "b"])
def test_oc_relay_non_line_switch(et, relay_type, monkeypatch):
    net = oc_relay_net()
    bus = create_buses(net, 1, vn_kv=0.4 if et == "t" else 20.0)[0]
    element = create_transformer(net, 0, bus, "0.4 MVA 20/0.4 kV") if et == "t" else 0
    switch = create_switch(net, bus, element, et)
    times = [0.07, 0.5, 0.3, 1, 0.5] if relay_type == "IDTOC" else [0.07, 0.5, 0.3]
    with pytest.raises(ValueError, match="instantaneous pickup"):
        OCRelay(net, switch, relay_type, times)
    assert len(net.get("protection", ())) == 0

    # Isolate manual pickup from line-specific time grading.
    grading = pd.DataFrame({"t_g": [0.5], "t_gg": [0.07]}, index=[switch])
    monkeypatch.setattr("pandapower.protection.protection_devices.ocrelay.time_grading", lambda *_: grading)
    manual = pd.DataFrame({"I_g": 1.0, "I_gg": 2.0, "I_s": 0.5}, index=net.switch.index)
    relay = OCRelay(net, switch, relay_type, times, pickup_current_manual=manual)
    assert relay.I_g == 1.0 and len(net.protection) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
