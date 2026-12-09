# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import copy
import logging

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from pandapower.contingency import contingency, contingency_parallel
from pandapower.contingency.contingency import (
    _convert_trafo_phase_shifter,
    check_elements_within_limits,
    get_element_limits,
    pp_to_ls2g,
    report_contingency_results,
    run_contingency,
    run_contingency_ls2g,
)
from pandapower.contingency.contingency_parallel import run_contingency_parallel
from pandapower.control import ConstControl
from pandapower.create import (
    create_buses,
    create_ext_grid,
    create_gen,
    create_lines,
    create_lines_from_parameters,
    create_load,
    create_transformer_from_parameters,
    create_transformers_from_parameters,
)
from pandapower.network import pandapowerNet
from pandapower.networks.power_system_test_cases import case9, case14, case118
from pandapower.run import runpp, set_user_pf_options
from pandapower.timeseries.data_sources.frame_data import DFData
from pandapower.timeseries.output_writer import OutputWriter
from pandapower.timeseries.run_time_series import run_timeseries
from pandapower.toolbox.data_modification import create_continuous_bus_index, reindex_elements
from pandapower.toolbox.grid_modification import replace_ext_grid_by_gen

# use the backend's runtime compatibility flag (lightsim2grid >= 1.3.1), not mere package presence,
# so tests skip when the installed version is disabled by the contingency module
lightsim2grid_installed = contingency.lightsim2grid_installed

logger = logging.getLogger(__name__)


def test_contingency():
    net = case9()

    element_limits = get_element_limits(net)
    nminus1_cases = {"line": {"index": net.line.index.values}}
    res = run_contingency(net, nminus1_cases)
    report_contingency_results(element_limits, res)

    check_elements_within_limits(element_limits, res, True)

    net.line["max_loading_percent"] = np.nan
    net.line.loc[0:5, "max_loading_percent"] = 70

    element_limits = get_element_limits(net)
    nminus1_cases = {"line": {"index": net.line.index.values}}
    res = run_contingency(net, nminus1_cases)
    report_contingency_results(element_limits, res)


def test_contingency_reports_the_outage_that_caused_peak_loading():
    net = case14()
    monitored_line, other_line = net.line.index[:2]
    net.line.at[other_line, "in_service"] = False
    runpp(net)
    expected_loading = net.res_line.at[monitored_line, "loading_percent"]
    net.line.at[other_line, "in_service"] = True

    results = run_contingency(net, {"line": {"index": [monitored_line, other_line]}}, raise_errors=True)["line"]
    monitored = results["index"] == monitored_line

    np.testing.assert_allclose(results["max_loading_percent"][monitored], [expected_loading])
    assert results["cause_element"][monitored].item() == "line"
    assert results["cause_index"][monitored].item() == other_line


def test_contingency_reports_missing_cause_when_a_line_has_no_observation():
    net = case14()
    outage = net.line.index[0]
    results = run_contingency(net, {"line": {"index": [outage]}}, raise_errors=True)["line"]
    monitored = results["index"] == outage

    assert np.isnan(results["max_loading_percent"][monitored].item())
    assert results["cause_element"][monitored].item() is None
    assert results["cause_index"][monitored].item() == -1


@pytest.mark.parametrize("nminus1_limit", [None, 1.0])
def test_contingency_without_base_loading_limit(nminus1_limit):
    net = case9()
    outage = net.line.index[1]
    nminus1_cases = {"line": {"index": [outage]}}
    net.line["max_loading_percent"] = np.nan
    if nminus1_limit is not None:
        net.line["max_loading_percent_nminus1"] = nminus1_limit

    expected = run_contingency(net, nminus1_cases, numba=False, write_to_net=False, raise_errors=True)["line"]
    net.line.drop(columns="max_loading_percent", inplace=True)
    actual = run_contingency(net, nminus1_cases, numba=False, write_to_net=False, raise_errors=True)["line"]

    for key in ("min_loading_percent", "max_loading_percent", "causes_overloading"):
        np.testing.assert_array_equal(actual[key], expected[key])
    observed = np.isfinite(actual["max_loading_percent"])
    assert observed.any()
    for key in ("cause_element", "cause_index"):
        np.testing.assert_array_equal(actual[key][observed], expected[key][observed])
    outaged_line = actual["index"] == outage
    assert actual["causes_overloading"][outaged_line].item() == (nminus1_limit is not None)
    assert np.isnan(actual["max_loading_percent"][outaged_line]).item()
    assert actual["cause_index"][outaged_line].item() == -1
    assert actual["cause_element"][outaged_line].item() is None


def test_contingency_parallel(get_net):
    net = copy.deepcopy(get_net)
    nminus1_cases = {"line": {"index": net.line.index.values}}

    res = run_contingency_parallel(net, nminus1_cases, n_procs=4)

    element_limits = get_element_limits(net)
    check_elements_within_limits(element_limits, res, True)
    report_contingency_results(element_limits, res)


@pytest.mark.parametrize("contingency_function", [run_contingency, run_contingency_ls2g])
def test_contingency_timeseries(get_net, contingency_function):
    if not lightsim2grid_installed and contingency_function == run_contingency_ls2g:
        pytest.skip("lightsim2grid is not installed or too old (>= 1.3.1 required)")

    nminus1_cases = {
        element: {"index": get_net[element].index.values} for element in ("line", "trafo") if len(get_net[element]) > 0
    }

    net0 = copy.deepcopy(get_net)
    setup_timeseries(net0)
    ow = net0.output_writer.object.at[0]

    run_timeseries(
        net0,
        time_steps=range(2),
        run_control_fct=contingency_function,
        nminus1_cases=nminus1_cases,
        contingency_evaluation_function=run_for_from_bus_loading,
    )

    # check for the last time step:
    res1 = run_contingency(net0, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)
    net1 = copy.deepcopy(net0)

    # check for the first time step:
    for c in net0.controller.object.values:
        c.time_step(net0, 0)
        c.control_step(net0)
    res0 = run_contingency(net0, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)

    for var in ("vm_pu", "max_vm_pu", "min_vm_pu"):
        assert np.allclose(res1["bus"][var], net1.res_bus[var].values, atol=1e-9, rtol=0), var
        assert np.allclose(res0["bus"][var], net0.res_bus[var].values, atol=1e-9, rtol=0), var
        assert np.allclose(res1["bus"][var], ow.output[f"res_bus.{var}"].iloc[-1, :].values, atol=1e-9, rtol=0), var
        assert np.allclose(res0["bus"][var], ow.output[f"res_bus.{var}"].iloc[0, :].values, atol=1e-9, rtol=0), var
    for var in ("loading_percent", "max_loading_percent", "min_loading_percent"):
        for element in ("line", "trafo"):
            if len(net0.trafo) == 0:
                continue
            assert np.allclose(res1[element][var], net1[f"res_{element}"][var].values, atol=1e-6, rtol=0), var
            assert np.allclose(res0[element][var], net0[f"res_{element}"][var].values, atol=1e-6, rtol=0), var
            assert np.allclose(
                res1[element][var], ow.output[f"res_{element}.{var}"].iloc[-1, :].values, atol=1e-6, rtol=0
            ), var
            assert np.allclose(
                res0[element][var], ow.output[f"res_{element}.{var}"].iloc[0, :].values, atol=1e-6, rtol=0
            ), var


@pytest.mark.skipif(not lightsim2grid_installed, reason="lightsim2grid is not installed or too old (>= 1.3.1 required)")
@pytest.mark.parametrize("case", [0, 1, 2])
def test_with_lightsim2grid(get_net, case):
    net = get_net
    rng = np.random.default_rng(seed=1)

    if case == 0:
        nminus1_cases = {"line": {"index": net.line.index.values}}
    elif case == 1 and len(net.trafo) > 0:
        nminus1_cases = {"trafo": {"index": net.trafo.index.values}}
    else:
        nminus1_cases = {
            element: {"index": rng.choice(net[element].index.values, rng.integers(1, len(net[element])), replace=False)}
            for element in ("line", "trafo")
            if len(net[element]) > 0
        }

    net.line.max_loading_percent = 50
    res = run_contingency(net, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)

    run_contingency_ls2g(net, nminus1_cases)

    assert np.array_equal(res["line"]["causes_overloading"], net.res_line.causes_overloading.values)
    if len(net.trafo) > 0:
        assert np.array_equal(res["trafo"]["causes_overloading"], net.res_trafo.causes_overloading.values)

    for s in ("min", "max"):
        assert np.allclose(res["bus"][f"{s}_vm_pu"], net.res_bus[f"{s}_vm_pu"].values, atol=1e-9, rtol=0), s
        assert np.allclose(
            np.nan_to_num(res["line"][f"{s}_loading_percent"]),
            net.res_line[f"{s}_loading_percent"].values,
            atol=1e-6,
            rtol=0,
        ), s
        if len(net.trafo) > 0:
            assert np.allclose(
                np.nan_to_num(res["trafo"][f"{s}_loading_percent"]),
                net.res_trafo[f"{s}_loading_percent"].values,
                atol=1e-6,
                rtol=0,
            ), s


@pytest.mark.xfail(reason="remove this xfail when new version of lightsim2grid available")
@pytest.mark.skipif(not lightsim2grid_installed, reason="lightsim2grid is not installed or too old (>= 1.3.1 required)")
def test_case118():
    net = case118()
    net2 = copy.deepcopy(net)
    nminus1_cases = {"line": {"index": net.line.index.values}, "trafo": {"index": net.trafo.index.values}}

    res = run_contingency(net2, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)

    run_contingency_ls2g(net, nminus1_cases)

    for s in ("min", "max"):
        assert np.allclose(res["bus"][f"{s}_vm_pu"], net.res_bus[f"{s}_vm_pu"].values, atol=1e-9, rtol=0), s
        assert np.allclose(
            np.nan_to_num(res["line"][f"{s}_loading_percent"]),
            net.res_line[f"{s}_loading_percent"].values,
            atol=1e-6,
            rtol=0,
        ), s
        if len(net.trafo) > 0:
            assert np.allclose(
                np.nan_to_num(res["trafo"][f"{s}_loading_percent"]),
                net.res_trafo[f"{s}_loading_percent"].values,
                atol=1e-6,
                rtol=0,
            ), s


# @pytest.mark.xfail(reason="remove this xfail when new version of lightsim2grid available")
@pytest.mark.skipif(not lightsim2grid_installed, reason="lightsim2grid is not installed or too old (>= 1.3.1 required)")
def test_unequal_trafo_hv_lv_impedances():
    net = pandapowerNet(name="test_unequal_trafo_hv_lv_impedances")
    create_buses(net, 4, 110)
    create_ext_grid(net, 0)

    create_lines(net, [0, 0], [1, 1], 40, "243-AL1/39-ST1A 110.0", max_loading_percent=100)
    create_transformer_from_parameters(
        net,
        1,
        2,
        150,
        110,
        110,
        0.5,
        10,
        15,
        0.1,
        150,
        "hv",
        0,
        10,
        -10,
        0,
        1,
        5,
        max_loading_percent=100,
        tap_changer_type="Ideal",
        leakage_resistance_ratio_hv=0.2,
        leakage_reactance_ratio_hv=0.4,
    )
    create_lines(net, [2, 2], [3, 3], 25, "243-AL1/39-ST1A 110.0", max_loading_percent=100)

    create_load(net, 3, 110)

    nminus1_cases = {"line": {"index": net.line.index.values}}
    res = run_contingency(net, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)

    run_contingency_ls2g(net, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)

    for s in ("min", "max"):
        assert np.allclose(res["bus"][f"{s}_vm_pu"], net.res_bus[f"{s}_vm_pu"].values, atol=1e-3, rtol=0), s
        assert np.allclose(
            np.nan_to_num(res["line"][f"{s}_loading_percent"]),
            net.res_line[f"{s}_loading_percent"].values,
            atol=1e-2,
            rtol=0,
        ), s
        if len(net.trafo) > 0:
            assert np.allclose(
                np.nan_to_num(res["trafo"][f"{s}_loading_percent"]),
                net.res_trafo[f"{s}_loading_percent"].values,
                atol=1e-3,
                rtol=0,
            ), s


@pytest.mark.skipif(not lightsim2grid_installed, reason="lightsim2grid is not installed or too old (>= 1.3.1 required)")
@pytest.mark.parametrize("net_name", ["case9", "case14"])
def test_pp_to_ls2g_with_extension_dtypes(net_name):
    # lightsim2grid's converter can not handle the nullable extension dtypes that pandapower uses
    # by default (case14 fails with "boolean value of NA is ambiguous"), so pp_to_ls2g has to
    # convert a copy of the net without touching the dtypes of the original net
    net = globals()[net_name]()
    dtypes_before = {table: df.dtypes.copy() for table, df in net.items() if isinstance(df, pd.DataFrame)}

    pp_to_ls2g(net)

    for table, dtypes in dtypes_before.items():
        assert dtypes.equals(net[table].dtypes), table


@pytest.mark.skipif(not lightsim2grid_installed, reason="lightsim2grid is not installed or too old (>= 1.3.1 required)")
def test_lightsim2grid_distributed_slack():
    net = case9()
    net.gen["slack_weight"] = 1
    replace_ext_grid_by_gen(net, slack=True, cols_to_keep=["slack_weight"])
    nminus1_cases = {"line": {"index": np.array([1, 2, 4, 5, 7, 8])}}

    net1 = copy.deepcopy(net)
    net1.gen.loc[~net1.gen.slack, "slack_weight"] = 0

    res = run_contingency(
        net, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading, distributed_slack=True
    )
    res1 = run_contingency(net1, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)

    run_contingency_ls2g(
        net, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading, distributed_slack=True
    )
    run_contingency_ls2g(net1, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)

    assert np.array_equal(res["line"]["causes_overloading"], net.res_line.causes_overloading.values)
    if len(net.trafo) > 0:
        assert np.array_equal(res["trafo"]["causes_overloading"], net.res_trafo.causes_overloading.values)

    for var in ("loading_percent", "max_loading_percent", "min_loading_percent"):
        assert np.allclose(res1["line"][var], net1.res_line[var].values, atol=1e-6, rtol=0)
        assert np.allclose(res["line"][var], net.res_line[var].values, atol=1e-6, rtol=0)
    for var in ("vm_pu", "max_vm_pu", "min_vm_pu"):
        assert np.allclose(res1["bus"][var], net1.res_bus[var].values, atol=1e-9, rtol=0)
        assert np.allclose(res["bus"][var], net.res_bus[var].values, atol=1e-9, rtol=0)


@pytest.mark.skipif(not lightsim2grid_installed, reason="lightsim2grid is not installed or too old (>= 1.3.1 required)")
def test_lightsim2grid_phase_shifters():
    net = pandapowerNet(name="test_lightsim2grid_phase_shifters")
    set_user_pf_options(net, calculate_voltage_angles=True)
    create_buses(net, 4, 110)
    create_gen(net, 0, 0, slack=True, slack_weight=1)

    create_lines(net, [0, 0], [1, 1], 40, "243-AL1/39-ST1A 110.0", max_loading_percent=100)
    create_transformer_from_parameters(
        net, 1, 2, 150, 110, 110, 0.5, 10, 15, 0.1, 150, "hv", 0, 10, -10, 0, 1, 5, "Ideal", max_loading_percent=100
    )
    create_lines(net, [2, 2], [3, 3], 25, "243-AL1/39-ST1A 110.0", max_loading_percent=100)

    create_load(net, 3, 110)

    nminus1_cases = {"line": {"index": net.line.index.values}}
    res = run_contingency(net, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)

    run_contingency_ls2g(
        net, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading, distributed_slack=True
    )

    assert net.trafo.shift_degree.values[0] == 150
    assert net.trafo.tap_pos.values[0] == 5
    assert net.trafo.tap_changer_type.values[0] == "Ideal"

    assert np.array_equal(res["line"]["causes_overloading"], net.res_line.causes_overloading.values)
    if len(net.trafo) > 0:
        assert np.array_equal(res["trafo"]["causes_overloading"], net.res_trafo.causes_overloading.values)

    for var in ("loading_percent", "max_loading_percent", "min_loading_percent"):
        assert np.allclose(res["line"][var], net.res_line[var].values, atol=1e-6, rtol=0)
    for var in ("vm_pu", "max_vm_pu", "min_vm_pu"):
        assert np.allclose(res["bus"][var], net.res_bus[var].values, atol=1e-9, rtol=0)

    runpp(net)
    bus_res = net.res_bus.copy()
    if "tap_changer_type" in net.trafo.columns and np.any(net.trafo.tap_changer_type == "Ideal"):
        _convert_trafo_phase_shifter(net, "trafo")
    if "tap_changer_type" in net.trafo3w.columns and np.any(net.trafo3w.tap_changer_type == "Ideal"):
        _convert_trafo_phase_shifter(net, "trafo3w")
    runpp(net)
    assert_frame_equal(bus_res, net.res_bus)


@pytest.mark.skipif(not lightsim2grid_installed, reason="lightsim2grid is not installed or too old (>= 1.3.1 required)")
def test_cause_congestion():
    net = case14()
    for c in ("tap_neutral", "tap_step_percent", "tap_pos", "tap_step_degree"):
        net.trafo[c] = 0
    net.trafo.sn_mva /= 200
    net.trafo.vk_percent /= 200
    net.line.max_i_ka /= 100
    net.gen["slack_weight"] = 1
    replace_ext_grid_by_gen(net, slack=True, cols_to_keep=["slack_weight"])

    _randomize_indices(net)

    nminus1_cases = {
        "line": {"index": net.line.iloc[[4, 2, 1, 5, 7, 8]].index.values},
        "trafo": {"index": net.trafo.iloc[[2, 1, 0, 4]].index.values},
    }
    # trafo with iloc index 3 causes 2 disconnected grid areas, which is handled differently by
    # lightsim2grid and pandapower, so the results do not match for the contingency defined by net.trafo.iloc[3]

    run_contingency_ls2g(net, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)
    res = {"trafo": net.res_trafo.copy(), "line": net.res_line.copy()}
    for element, val in nminus1_cases.items():
        for i in val["index"]:
            net[element].at[i, "in_service"] = False
            run_for_from_bus_loading(net)
            net[element].at[i, "in_service"] = True
            idx_overloaded_tr = net.res_trafo.loc[net.res_trafo.loading_percent > net.trafo.max_loading_percent].index
            congestion_tr = (
                (
                    net.res_trafo.loc[idx_overloaded_tr, "loading_percent"].values
                    - net.trafo.loc[idx_overloaded_tr, "max_loading_percent"].values
                )
                * net.trafo.loc[idx_overloaded_tr, "sn_mva"].values
                / 100
            )
            idx_overloaded_ln = net.res_line.loc[net.res_line.loading_percent > net.line.max_loading_percent].index
            congestion_ln = (
                (
                    net.res_line.loc[idx_overloaded_ln, "loading_percent"].values
                    - net.line.loc[idx_overloaded_ln, "max_loading_percent"].values
                )
                * net.line.loc[idx_overloaded_ln, "max_i_ka"].values
                * net.bus.loc[net.line.loc[idx_overloaded_ln, "from_bus"].values, "vn_kv"].values
                * np.sqrt(3)
                / 100
            )
            if res[element].at[i, "congestion_caused_mva"] == 0:
                assert len(congestion_tr) == 0  # just to be sure...
                assert len(congestion_ln) == 0
            else:
                assert np.allclose(
                    res[element].at[i, "congestion_caused_mva"],
                    congestion_tr.sum() + congestion_ln.sum(),
                    rtol=0,
                    atol=1e-6,
                )


def test_cause_element_index():
    net = case14()
    for c in ("tap_neutral", "tap_step_percent", "tap_pos", "tap_step_degree"):
        net.trafo[c] = 0
    net.gen["slack_weight"] = 1
    replace_ext_grid_by_gen(net, slack=True, cols_to_keep=["slack_weight"])

    _randomize_indices(net)

    nminus1_cases = {
        "line": {"index": net.line.iloc[[4, 2, 1, 5, 7, 8]].index.values},
        "trafo": {"index": net.trafo.iloc[[2, 1, 0, 4]].index.values},
    }

    run_contingency(net, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)

    cause_res_copy_line = net.res_line.copy()
    cause_res_copy_trafo = net.res_trafo.copy()

    check_cause_index(net, nminus1_cases)

    if lightsim2grid_installed:
        run_contingency_ls2g(net, nminus1_cases, contingency_evaluation_function=run_for_from_bus_loading)

        columns = [
            "loading_percent",
            "max_loading_percent",
            "min_loading_percent",
            "causes_overloading",
            "cause_element",
            "cause_index",
        ]
        assert_frame_equal(net.res_line[columns], cause_res_copy_line[columns], rtol=0, atol=1e-6, check_dtype=False)
        assert_frame_equal(net.res_trafo[columns], cause_res_copy_trafo[columns], rtol=0, atol=1e-6, check_dtype=False)

        check_cause_index(net, nminus1_cases)


def check_cause_index(net: pandapowerNet, nminus1_cases):
    """
    This is a not so efficient but very easy to understand auxiliary function to test the "cause element" feature
    that is otherwise complicated to test properly.
    """
    net_copy = copy.deepcopy(net)
    elements_to_check = [e for e in ("line", "trafo") if len(net[e]) > 0]
    for check_element in elements_to_check:
        result_table = net_copy[f"res_{check_element}"]
        # here we iterate over the "to check" elements
        for check_element_index in net[check_element].index.values:
            element_max_loading = 0
            element_cause_index = -1
            cause_element = None
            # here we run the n-1 calculation
            for nminus1_element, nminus1_element_index in nminus1_cases.items():
                for nminus1_idx in nminus1_element_index["index"]:
                    net[nminus1_element].at[nminus1_idx, "in_service"] = False
                    run_for_from_bus_loading(net)
                    net[nminus1_element].at[nminus1_idx, "in_service"] = True
                    if net[f"res_{check_element}"].at[check_element_index, "loading_percent"] > element_max_loading:
                        element_max_loading = net[f"res_{check_element}"].at[check_element_index, "loading_percent"]
                        element_cause_index = nminus1_idx
                        cause_element = nminus1_element

            assert result_table.at[check_element_index, "cause_index"] == element_cause_index
            assert result_table.at[check_element_index, "cause_element"] == cause_element
            assert np.isclose(
                result_table.at[check_element_index, "max_loading_percent"], element_max_loading, rtol=0, atol=1e-6
            )


def run_for_from_bus_loading(net: pandapowerNet, **kwargs):
    runpp(net, **kwargs)
    net.res_line["loading_percent"] = net.res_line.i_from_ka / net.line.max_i_ka * 100
    if len(net.trafo) > 0:
        max_i_ka_limit = net.trafo.sn_mva.values / (net.trafo.vn_hv_kv.values * np.sqrt(3))
        net.res_trafo["loading_percent"] = net.res_trafo.i_hv_ka / max_i_ka_limit * 100


def setup_timeseries(net: pandapowerNet):
    load_profiles = pd.DataFrame(
        net.load.p_mw.values * (np.random.random((4, len(net.load))) * 0.4 + 0.8),
        index=np.arange(4),
        columns=net.load.index.values,
    )
    dsl = DFData(load_profiles)
    ConstControl(
        net,
        element="load",
        variable="p_mw",
        element_index=net.load.index.values,
        profile_name=net.load.index.values,
        data_source=dsl,
    )

    gen_profiles = pd.DataFrame(
        net.gen.p_mw.values * (np.random.random((4, len(net.gen))) * 0.4 + 0.8),
        index=np.arange(4),
        columns=net.gen.index.values,
    )
    dsg = DFData(gen_profiles)
    ConstControl(
        net,
        element="gen",
        variable="p_mw",
        element_index=net.gen.index.values,
        profile_name=net.gen.index.values,
        data_source=dsg,
    )

    ow = OutputWriter(net)
    ow.log_variable("res_bus", "max_vm_pu")
    ow.log_variable("res_bus", "min_vm_pu")
    ow.log_variable("res_line", "max_loading_percent")
    ow.log_variable("res_line", "min_loading_percent")
    if len(net.trafo) > 0:
        ow.log_variable("res_trafo", "loading_percent")
        ow.log_variable("res_trafo", "max_loading_percent")
        ow.log_variable("res_trafo", "min_loading_percent")


def _randomize_indices(net: pandapowerNet):
    rng = np.random.default_rng()
    for element in ("line", "trafo", "trafo3w"):
        if len(net[element]) == 0:
            continue
        new_index = net[element].index.values + rng.integers(1, 10)
        rng.shuffle(new_index)
        reindex_elements(net, element, new_index)


# todo: bring back case118 and remove xfail from test_unequal_trafo_hv_lv_impedances and test_case118 pytests
#  when lightsim2grid new version is released - see https://github.com/Grid2op/lightsim2grid/issues/88
# @pytest.fixture(params=["case9", "case14", "case118"])
@pytest.fixture(params=["case9", "case14"])
def get_net(request):
    # pandapower and lightsim2grid behave differently when the grid becomes isolated from the ext_grid:
    # pandapower selects next gen and uses it as ext_grid, and lightsim2grid does not and therefore has nan for results
    # to circumvent this issue in this test, we add parallel lines to the grid

    net = globals()[request.param]()
    replace_ext_grid_by_gen(net, slack=True, cols_to_keep=["slack_weight"])

    add_parallel = True

    if add_parallel:
        create_lines_from_parameters(
            net,
            net.line.from_bus.values,
            net.line.to_bus.values,
            net.line.length_km.values,
            net.line.r_ohm_per_km.values,
            net.line.x_ohm_per_km.values,
            net.line.c_nf_per_km.values,
            net.line.max_i_ka.values,
            max_loading_percent=net.line.max_loading_percent.values,
        )

        if len(net.trafo) > 0:
            create_transformers_from_parameters(
                net,
                net.trafo.hv_bus.values,
                net.trafo.lv_bus.values,
                net.trafo.sn_mva.values,
                net.trafo.vn_hv_kv.values,
                net.trafo.vn_lv_kv.values,
                net.trafo.vkr_percent.values,
                net.trafo.vk_percent.values,
                net.trafo.pfe_kw.values,
                net.trafo.i0_percent.values,
                max_loading_percent=net.trafo.max_loading_percent.values,
            )
    if len(net.trafo) > 0:
        for col in ("tap_neutral", "tap_step_percent", "tap_pos", "tap_step_degree"):
            net.trafo[col] = net.trafo[col].fillna(0)

    _randomize_indices(net)

    create_continuous_bus_index(net)

    if np.any(net.line.max_i_ka > 10):
        net.line.max_i_ka = 1

    return net


@pytest.mark.parametrize("column", ["max_loading_percent_nminus1", "max_loading_nminus1_percent"])
def test_get_element_limits_nminus1_column(column):
    net = case9()
    net.line["max_loading_percent"] = 100.0
    assert np.all(get_element_limits(net)["line"]["max_limit_nminus1"] == 100.0)
    net.line[column] = 80.0
    limits = get_element_limits(net)["line"]
    assert np.all(limits["max_limit_nminus1"] == 80.0)
    assert np.all(limits["min_limit_nminus1"] == -80.0)
    assert np.all(limits["max_limit"] == 100.0)


def _transformer_bank_net(n_trafo=3):
    """A net with several parallel transformers and no lines, used for the thermal N-1 tests."""
    net = pandapowerNet(name="trafo_bank")
    hv_bus, lv_bus = create_buses(net, nr_buses=2, vn_kv=[110.0, 10.0])
    create_ext_grid(net, hv_bus)
    create_transformers_from_parameters(
        net,
        hv_buses=[hv_bus] * n_trafo,
        lv_buses=[lv_bus] * n_trafo,
        sn_mva=40.0,
        vn_hv_kv=110.0,
        vn_lv_kv=10.0,
        vk_percent=10.0,
        vkr_percent=0.5,
        pfe_kw=20.0,
        i0_percent=0.1,
        index=list(range(n_trafo)),
    )
    create_load(net, lv_bus, p_mw=10.0)
    net.trafo["max_loading_percent"] = 500.0
    return net


@pytest.mark.parametrize("n_procs", [1, 2])
def test_contingency_parallel_collects_trafo_temperature(n_procs):
    """Transformer temperatures must be collected even if the input net has no prior result column.

    The thermal calculation runs inside every power flow, so the parent process cannot rely on the
    ``res_trafo`` columns of the input network -- a freshly built net has none. If the variable were
    only registered when the column already exists, the N-1 temperatures would silently never reach
    the aggregated results.
    """
    pytest.importorskip("transformer_thermal_model")
    net = _transformer_bank_net()
    assert net.get("res_trafo") is None

    res = run_contingency_parallel(
        net,
        {"trafo": {"index": [0, 1]}},
        pf_options={"tdpf": True},
        pf_options_nminus1={"tdpf": True},
        n_procs=n_procs,
        write_to_net=False,
    )

    assert "temperature_degree_celsius" in res["trafo"]
    assert "max_temperature_degree_celsius" in res["trafo"]
    assert "min_temperature_degree_celsius" in res["trafo"]
    assert np.all(np.isfinite(res["trafo"]["max_temperature_degree_celsius"]))
    # the N-0 temperature of every transformer is available
    assert np.all(np.isfinite(res["trafo"]["temperature_degree_celsius"]))
    # the contingency removes a parallel transformer, so it must be hotter than the base case
    assert np.all(res["trafo"]["max_temperature_degree_celsius"] > res["trafo"]["temperature_degree_celsius"])


@pytest.mark.parametrize("n_procs", [1, 2])
def test_contingency_parallel_trafo_temperature_needs_tdpf(n_procs):
    """Without TDPF no transformer temperature is collected."""
    pytest.importorskip("transformer_thermal_model")
    net = _transformer_bank_net()

    res = run_contingency_parallel(net, {"trafo": {"index": [0]}}, n_procs=n_procs, write_to_net=False)

    assert "temperature_degree_celsius" not in res["trafo"]
    assert "max_temperature_degree_celsius" not in res["trafo"]


def test_contingency_parallel_trafo_temperature_without_library(monkeypatch):
    """Without the optional package the contingency run must work exactly as before."""
    monkeypatch.setattr(contingency_parallel, "TRANSFORMER_THERMAL_AVAILABLE", False)
    net = _transformer_bank_net()

    res = run_contingency_parallel(
        net,
        {"trafo": {"index": [0]}},
        pf_options={"tdpf": True},
        pf_options_nminus1={"tdpf": True},
        n_procs=1,
        write_to_net=False,
    )

    assert "temperature_degree_celsius" not in res["trafo"]
    # the outaged transformer itself has no N-1 result, the remaining ones do
    assert np.count_nonzero(np.isfinite(res["trafo"]["max_loading_percent"])) == len(net.trafo) - 1


def test_contingency_collects_trafo_temperature():
    """The sequential run must also collect transformer temperatures on a fresh network."""
    pytest.importorskip("transformer_thermal_model")
    net = _transformer_bank_net()
    assert net.get("res_trafo") is None

    res = run_contingency(
        net,
        {"trafo": {"index": [0, 1]}},
        pf_options={"tdpf": True},
        pf_options_nminus1={"tdpf": True},
        write_to_net=False,
    )

    assert "temperature_degree_celsius" in res["trafo"]
    assert "max_temperature_degree_celsius" in res["trafo"]
    assert "min_temperature_degree_celsius" in res["trafo"]
    assert np.all(np.isfinite(res["trafo"]["max_temperature_degree_celsius"]))
    assert np.all(np.isfinite(res["trafo"]["temperature_degree_celsius"]))
    # the contingency removes a parallel transformer, so it must be hotter than the base case
    assert np.all(res["trafo"]["max_temperature_degree_celsius"] > res["trafo"]["temperature_degree_celsius"])


def test_contingency_trafo_temperature_needs_tdpf():
    """Without TDPF no transformer temperature is collected."""
    pytest.importorskip("transformer_thermal_model")
    net = _transformer_bank_net()

    res = run_contingency(net, {"trafo": {"index": [0]}}, write_to_net=False)

    assert "temperature_degree_celsius" not in res["trafo"]
    assert "max_temperature_degree_celsius" not in res["trafo"]


def test_contingency_trafo_temperature_without_library(monkeypatch):
    """Without the optional package the sequential contingency run must work exactly as before."""
    monkeypatch.setattr(contingency, "TRANSFORMER_THERMAL_AVAILABLE", False)
    net = _transformer_bank_net()

    res = run_contingency(
        net,
        {"trafo": {"index": [0]}},
        pf_options={"tdpf": True},
        pf_options_nminus1={"tdpf": True},
        write_to_net=False,
    )

    assert "temperature_degree_celsius" not in res["trafo"]
    assert np.count_nonzero(np.isfinite(res["trafo"]["max_loading_percent"])) == len(net.trafo) - 1


if __name__ == "__main__":
    pytest.main(["-xs", __file__])
