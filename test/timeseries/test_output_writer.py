# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


import copy
import logging
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from pandapower.control import ConstControl
from pandapower.create import create_pwl_cost
from pandapower.file_io import from_json, to_json
from pandapower.networks import simple_four_bus_system
from pandapower.networks.power_system_test_cases import case5
from pandapower.run import runpp
from pandapower.timeseries.data_sources.frame_data import DFData
from pandapower.timeseries.output_writer import OutputWriter
from pandapower.timeseries.run_time_series import run_timeseries
from test.timeseries.test_timeseries import (
    create_data_source,
    simple_test_net,  # noqa: F401
)

logger = logging.getLogger(__name__)
ow_logger = logging.getLogger("hp.control.output_writer")
logger.setLevel(logging.ERROR)
ow_logger.setLevel(logging.CRITICAL)


def test_output_writer_log(simple_test_net):
    net = simple_test_net

    # timeseries data
    df = pd.DataFrame([[15, 30, 2], [12, 27, 1.5], [7, 29, 2.1]])
    ds = DFData(df)

    # Create gen controller with datasource
    ConstControl(net, element="load", variable="p_mw", element_index=[0, 2], data_source=ds, profile_name=[0, 2])

    # Create, add output and set outputwriter
    ow = OutputWriter(net, output_path=tempfile.gettempdir())
    ow.remove_log_variable("res_bus")
    orig_index = [0, 1]
    ow.log_variable("res_bus", "vm_pu", orig_index)
    ow.log_variable("res_sgen", "p_mw")
    ow.log_variable("res_sgen", "q_mvar")

    # Run timeseries
    run_timeseries(net, time_steps=range(2), verbose=False)

    # --- double logged variables handling
    ow2 = copy.deepcopy(ow)
    new_idx = 2
    ow2.log_variable("res_bus", "vm_pu", new_idx, eval_name="test")
    run_timeseries(net, time_steps=range(2), output_writer=ow2, verbose=False)
    assert all(ow2.output["res_bus.vm_pu"].columns == orig_index + [new_idx])

    # Todo: This test makes no sense if res_bus is logged by default
    # ow3 = copy.deepcopy(ow)
    # new_idx = [2, 3]
    # ow3.log_variable("res_bus", "vm_pu", new_idx)
    # run_timeseries(net, time_steps=range(2), output_writer=ow3)
    # assert all(ow3.output["res_bus.vm_pu"].columns == orig_index + new_idx)

    ow4 = copy.deepcopy(ow)
    new_idx = [2, 4]
    ow4.log_variable("res_bus", "vm_pu", new_idx, eval_name=["test1", "test2"])
    run_timeseries(net, time_steps=range(2), output_writer=ow4, verbose=False)
    assert all(ow4.output["res_bus.vm_pu"].columns == orig_index + new_idx)


def test_output_writer_with_timesteps_set(simple_test_net):
    net = simple_test_net

    n_timesteps = 10
    _, ds = create_data_source(n_timesteps)
    # 1load
    ConstControl(
        net,
        element="load",
        variable="p_mw",
        element_index=[0, 1, 2],
        data_source=ds,
        profile_name=["load1", "load2_mv_p", "load3_hv_p"],
    )

    time_steps = range(n_timesteps)
    ow = OutputWriter(net, time_steps, output_path=tempfile.gettempdir(), output_file_type=".json")
    ow.log_variable("res_bus", "vm_pu")
    ow.log_variable("res_line", "i_ka")
    run_timeseries(net, time_steps, verbose=False)
    assert len(ow.output["res_bus.vm_pu"]) == n_timesteps
    assert len(ow.output["res_line.i_ka"]) == n_timesteps


def test_output_writer_without_timesteps_set(simple_test_net):
    net = simple_test_net
    n_timesteps = 5
    _, ds = create_data_source(n_timesteps)
    # 1load
    ConstControl(
        net,
        element="load",
        variable="p_mw",
        element_index=[0, 1, 2],
        data_source=ds,
        profile_name=["load1", "load2_mv_p", "load3_hv_p"],
    )

    time_steps = range(n_timesteps)
    ow = OutputWriter(net, output_path=tempfile.gettempdir(), output_file_type=".json")
    ow.log_variable("res_bus", "vm_pu")
    ow.log_variable("res_line", "i_ka")
    run_timeseries(net, time_steps, verbose=False)
    assert len(ow.output["res_bus.vm_pu"]) == n_timesteps
    assert len(ow.output["res_line.i_ka"]) == n_timesteps


def test_output_writer_without_timesteps_set_repeat(simple_test_net):
    net = simple_test_net
    # the same outputwriter should be able to run repeated time series

    time_steps_to_check = [8, 5, 10]
    _, ds = create_data_source(max(time_steps_to_check))
    # 1load
    ConstControl(
        net,
        element="load",
        variable="p_mw",
        element_index=[0, 1, 2],
        data_source=ds,
        profile_name=["load1", "load2_mv_p", "load3_hv_p"],
    )

    ow = OutputWriter(net, output_path=tempfile.gettempdir(), output_file_type=".json")
    ow.log_variable("res_bus", "vm_pu")
    ow.log_variable("res_line", "i_ka")

    for n_timesteps in time_steps_to_check:
        time_steps = range(n_timesteps)
        run_timeseries(net, time_steps, verbose=False)
        assert len(ow.output["res_bus.vm_pu"].index) == n_timesteps


def test_output_writer_short_data_source(simple_test_net):
    net = simple_test_net
    # outputwriter should fail if data source is shorter than time steps

    n_timesteps = 10
    _, ds = create_data_source(5)
    # 1load
    ConstControl(
        net,
        element="load",
        variable="p_mw",
        element_index=[0, 1, 2],
        data_source=ds,
        profile_name=["load1", "load2_mv_p", "load3_hv_p"],
    )

    time_steps = range(n_timesteps)
    ow = OutputWriter(net, output_path=tempfile.gettempdir(), output_file_type=".json")
    ow.log_variable("res_bus", "vm_pu")
    ow.log_variable("res_line", "i_ka")

    with pytest.raises(KeyError):
        run_timeseries(net, time_steps, verbose=False)


def test_default_output_writer(simple_test_net):
    net = simple_test_net

    n_timesteps = 5
    _, ds = create_data_source(n_timesteps)
    ConstControl(
        net,
        element="load",
        variable="p_mw",
        element_index=[0, 1, 2],
        data_source=ds,
        profile_name=["load1", "load2_mv_p", "load3_hv_p"],
    )

    time_steps = range(n_timesteps)
    run_timeseries(net, time_steps, verbose=False)
    ow = net.output_writer.iloc[0, 0]
    loading_percent = ow.output["res_line.loading_percent"]
    vm_pu = ow.output["res_bus.vm_pu"]
    assert loading_percent.shape[0] == n_timesteps and loading_percent.shape[1] == len(net.line)
    assert vm_pu.shape[0] == n_timesteps and vm_pu.shape[1] == len(net.bus)


def test_output_writer_eval_simple(simple_test_net):
    net = simple_test_net

    n_timesteps = 1
    _, ds = create_data_source(n_timesteps)
    # 1load
    ConstControl(
        net,
        element="load",
        variable="p_mw",
        element_index=[0, 1, 2],
        data_source=ds,
        profile_name=["load1", "load2_mv_p", "load3_hv_p"],
    )
    time_steps = range(n_timesteps)
    ow = OutputWriter(net, time_steps, output_path=tempfile.gettempdir(), output_file_type=".json")
    ow.log_variable("res_bus", "vm_pu", eval_function=max, eval_name="max")
    run_timeseries(net, time_steps, verbose=False)
    assert len(ow.output["res_bus.vm_pu"]["max"]) == n_timesteps


def test_output_writer_multiple_index_definition(simple_test_net):
    net = simple_test_net

    n_timesteps = 1
    _, ds = create_data_source(n_timesteps)
    ConstControl(
        net,
        element="load",
        variable="p_mw",
        element_index=[0, 1, 2],
        data_source=ds,
        profile_name=["load1", "load2_mv_p", "load3_hv_p"],
    )
    time_steps = range(n_timesteps)

    ow = OutputWriter(net, time_steps, output_path=tempfile.gettempdir(), output_file_type=".json")
    ow.log_variable("res_bus", "vm_pu", net.load.bus[[0, 1]])
    ow.log_variable("res_bus", "vm_pu", index=[1, 2])
    ow.log_variable("res_bus", "vm_pu", index=[3, 2, 1])
    ow.log_variable("res_bus", "vm_pu", net.load.bus)
    ow.log_variable("res_bus", "vm_pu", index=[3, 4])
    ow.log_variable("res_bus", "vm_pu", net.bus.index)
    ow.log_variable("res_bus", "vm_pu", 0)
    run_timeseries(net, time_steps, verbose=False)
    backup_result = copy.deepcopy(ow.output["res_bus.vm_pu"].loc[:, net.bus.index])
    del ow

    ow = OutputWriter(net, time_steps, output_path=tempfile.gettempdir(), output_file_type=".json")
    ow.log_variable("res_bus", "vm_pu", net.bus.index)

    run_timeseries(net, time_steps, verbose=False)
    # assert all are considered
    assert len(ow.output["res_bus.vm_pu"].columns) == len(net.bus.index)
    # assert correct order of values
    assert np.allclose(backup_result, ow.output["res_bus.vm_pu"].loc[:, net.bus.index])


def test_remove_variable(simple_test_net):
    net = simple_test_net

    ow = OutputWriter(net)
    # test printing
    logger.info(ow)
    assert len(ow.log_variables) == 2
    assert ow.log_variables[0][0] == "res_bus" and ow.log_variables[0][1] == "vm_pu"
    assert ow.log_variables[1][0] == "res_line" and ow.log_variables[1][1] == "loading_percent"
    ow.remove_log_variable("res_bus")
    assert ow.log_variables[0][0] == "res_line" and ow.log_variables[0][1] == "loading_percent"
    ow.remove_log_variable("res_line", "loading_percent")
    assert len(ow.log_variables) == 0


def test_store_and_load(simple_test_net):
    net = simple_test_net

    n_timesteps = 2
    _, ds = create_data_source(n_timesteps)
    ConstControl(
        net,
        element="load",
        variable="p_mw",
        element_index=[0, 1, 2],
        data_source=ds,
        profile_name=["load1", "load2_mv_p", "load3_hv_p"],
    )
    dirname = tempfile.gettempdir()
    ow = OutputWriter(net, output_path=dirname, output_file_type=".json")
    ow.remove_log_variable("res_bus")
    tmp_file = os.path.join(dirname, "net.json")
    to_json(net, tmp_file)
    del net
    del ow
    res_line_file = os.path.join(dirname, "res_line", "loading_percent.json")
    # del result file is one is present
    if os.path.isfile(res_line_file):
        os.remove(res_line_file)
    net = from_json(tmp_file)
    ow = net.output_writer.iat[0, 0]
    assert len(ow.log_variables) == 1
    assert ow.output_path == dirname
    time_steps = range(n_timesteps)
    run_timeseries(net, time_steps=time_steps, verbose=False)
    # check if results were written
    assert os.path.isfile(res_line_file)


def test_ppc_log(simple_test_net):
    net = simple_test_net
    n_timesteps = 5
    _, ds = create_data_source(n_timesteps)
    # 1load
    ConstControl(
        net,
        element="load",
        variable="p_mw",
        element_index=[0, 1, 2],
        data_source=ds,
        profile_name=["load1", "load2_mv_p", "load3_hv_p"],
        recycle=True,
    )

    time_steps = range(n_timesteps)
    ow = OutputWriter(net, output_path=tempfile.gettempdir(), output_file_type=".json", log_variables=[])
    ow.log_variable("ppc_bus", "vm")
    ow.log_variable("ppc_bus", "va")
    runpp(net, only_v_results=True, recycle={"bus_pq": True, "gen": False, "trafo": False})
    run_timeseries(
        net, time_steps, recycle={"bus_pq": True, "gen": False, "trafo": False}, only_v_results=True, verbose=False
    )
    assert len(ow.output["ppc_bus.vm"]) == n_timesteps
    assert len(ow.output["ppc_bus.va"]) == n_timesteps


def test_ow_index():
    net = simple_four_bus_system()
    steps = [3, 5, 7]
    p_data = pd.DataFrame(
        index=steps,
        columns=["0", "1"],
        data=[
            [0.01, 0.02],
            [0.03, 0.04],
            [0.05, 0.06],
        ],
    )
    v_data = pd.DataFrame(index=steps, columns=["0"], data=[1.01, 1.03, 1.02])

    ds_p = DFData(p_data)
    ds_v = DFData(v_data)

    ConstControl(
        net,
        element="load",
        variable="p_mw",
        element_index=net.load.index.tolist(),
        data_source=ds_p,
        profile_name=p_data.columns,
    )
    ConstControl(net, element="ext_grid", variable="vm_pu", element_index=0, data_source=ds_v, profile_name="0")

    ow = OutputWriter(net)
    ow.log_variable("res_bus", "vm_pu")
    ow.log_variable("res_line", "loading_percent")

    run_timeseries(net, time_steps=p_data.index, verbose=False)

    assert np.all(ow.output["res_line.loading_percent"].index == p_data.index)


def test_equal_eval_name_warning_and_costs():
    net = case5()
    net.poly_cost = net.poly_cost.iloc[0:0]
    create_pwl_cost(net, 0, "sgen", [[0, 20, 1], [20, 30, 2]])
    create_pwl_cost(net, 0, "gen", [[0, 20, 1], [20, 30, 2]])
    create_pwl_cost(net, 1, "gen", [[0, 20, 1], [20, 30, 2]])
    create_pwl_cost(net, 2, "gen", [[0, 20, 1], [20, 30, 2]])
    df = pd.DataFrame({0: [200, 300, 400, 500], 1: [400, 300, 100, 50], 2: [100, 300, 200, 100]})
    ds = DFData(df.astype(np.float64))
    _ = ConstControl(net, "load", "p_mw", net.load.index, profile_name=net.load.index, data_source=ds)
    ow = OutputWriter(net, output_path=None)
    ow.log_variable("res_sgen", "p_mw", None, np.max, "warnme")
    ow.log_variable("res_load", "p_mw", None, np.max, "warnme")
    ow.log_variable("pwl_cost", "points", eval_function=cost_logging)

    ow.remove_log_variable("res_bus", "vm_pu")
    ow.remove_log_variable("res_line", "loading_percent")
    run_timeseries(net, verbose=False)

    p_sgen = ow.output["res_sgen.p_mw"]
    p_load = ow.output["res_load.p_mw"]
    cost = ow.output["pwl_cost.points"]
    assert not np.all(p_sgen.values == p_load.values)
    assert cost.shape == (4, 4)
    assert len(ow.np_results) == 3


def cost_logging(result, n_columns=4):
    return np.array([result[i][0][2] for i in range(len(result))])


@pytest.mark.parametrize("recycle", [False, None, {"trafo": False, "gen": False, "bus_pq": True}])
@pytest.mark.parametrize("failed_step", [10, 20, 30])
@pytest.mark.parametrize(
    "log_variables",
    [
        [("res_bus", "vm_pu"), ("res_line", "loading_percent")],  # only batch results
        [("res_bus", "vm_pu"), ("res_line", "loading_percent"), ("res_load", "p_mw")],
    ],
)
def test_failed_power_flow(simple_test_net, recycle, failed_step, log_variables):
    net = simple_test_net
    time_steps = [10, 20, 30, 40][: 3 if failed_step == 30 else 4]  # first, middle and last time step
    df = pd.DataFrame({"p": [1.0, 2.0, 3.0, 4.0]}, index=[10, 20, 30, 40])
    df.loc[failed_step] = 1e6  # no solution
    ConstControl(
        net, element="load", variable="p_mw", element_index=net.load.index[:1], profile_name="p", data_source=DFData(df)
    )
    ow = OutputWriter(net, time_steps, log_variables=log_variables)
    run_timeseries(net, time_steps, continue_on_divergence=True, verbose=False, recycle=recycle)

    parameters = ow.output["Parameters"]
    assert parameters.columns.tolist() == ["time_step", "controller_unstable", "powerflow_failed"]
    assert parameters.index.tolist() == time_steps
    assert parameters.powerflow_failed.tolist() == [t == failed_step for t in time_steps]
    for t in time_steps:
        if t == failed_step:
            assert ow.output["res_bus.vm_pu"].loc[t].isna().all()
            assert ow.output["res_line.loading_percent"].loc[t].isna().all()
        else:
            net.load.loc[net.load.index[0], "p_mw"] = df.at[t, "p"]
            runpp(net)
            np.testing.assert_allclose(ow.output["res_bus.vm_pu"].loc[t], net.res_bus.vm_pu, atol=1e-6)
            np.testing.assert_allclose(
                ow.output["res_line.loading_percent"].loc[t], net.res_line.loading_percent, atol=1e-4
            )


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
