# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


import logging
from copy import deepcopy

import numpy as np
import pytest
from pandas.testing import assert_frame_equal

import pandapower.pypower.pipsopf_solver as pipsopf_solver_module
from pandapower.auxiliary import LoadflowNotConverged, OPFNotConverged
from pandapower.convert_format import convert_format
from pandapower.create import (
    create_buses,
    create_ext_grid,
    create_gen,
    create_line_from_parameters,
    create_lines,
    create_load,
    create_poly_cost,
    create_pwl_cost,
    create_sgen,
    create_storage,
    create_transformer3w,
    create_transformer3w_from_parameters,
    create_transformer_from_parameters,
)
from pandapower.create._utils import add_column_to_df
from pandapower.network import pandapowerNet
from pandapower.networks import simple_four_bus_system
from pandapower.pypower.opf_model import opf_model
from pandapower.pypower.pipsopf_solver import _no_load_angles
from pandapower.run import rundcopp, runopp, runpp
from test.helper_functions import add_grid_connection

logger = logging.getLogger(__name__)


def simplest_grid():
    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="simplest_grid")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_gen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.005, min_q_mvar=-0.005)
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
        max_loading_percent=100,
    )
    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=0.1)

    return net


def test_runopp_init_results_preserves_model_v0(monkeypatch):
    net = simplest_grid()
    runpp(net, calculate_voltage_angles=False)

    captured = {}
    original_getv = opf_model.getv

    def recording_getv(self):
        v0, vl, vu = original_getv(self)
        captured["model_v0"] = v0.copy()
        return v0, vl, vu

    class StopAfterCapturingX0(RuntimeError):
        pass

    def recording_pips(___, x0, *_, **__):
        captured["solver_x0"] = x0.copy()
        raise StopAfterCapturingX0

    monkeypatch.setattr(opf_model, "getv", recording_getv)
    monkeypatch.setattr(pipsopf_solver_module, "pips", recording_pips)

    with pytest.raises(StopAfterCapturingX0):
        runopp(net, init="results", calculate_voltage_angles=False)

    assert "model_v0" in captured
    assert "solver_x0" in captured
    assert np.allclose(captured["solver_x0"], captured["model_v0"])


@pytest.fixture(scope="session")
def net_3w_trafo_opf():
    net = pandapowerNet(name="net_3w_trafo_opf")

    # create buses
    (bus1,) = create_buses(net, 1, vn_kv=220.0)
    bus2, bus3, bus4, bus5 = create_buses(net, 4, vn_kv=110.0)

    create_buses(net, 1, vn_kv=110.0, in_service=False)

    # create 220/110 kV transformer
    create_transformer3w_from_parameters(
        net,
        bus1,
        bus2,
        bus5,
        vn_hv_kv=220,
        vn_mv_kv=110,
        vn_lv_kv=110,
        vk_hv_percent=10.0,
        vk_mv_percent=10.0,
        vk_lv_percent=10.0,
        vkr_hv_percent=0.5,
        vkr_mv_percent=0.5,
        vkr_lv_percent=0.5,
        pfe_kw=100,
        i0_percent=0.1,
        shift_mv_degree=0,
        shift_lv_degree=0,
        sn_hv_mva=100,
        sn_mv_mva=50,
        sn_lv_mva=50,
    )

    # create 110 kV lines
    create_lines(
        net,
        [bus2, bus3, bus4, bus4],
        [bus3, bus4, bus2, bus5],
        length_km=[70.0, 50.0, 40.0, 30.0],
        std_type="149-AL1/24-ST1A 110.0",
    )

    # create loads
    create_load(net, bus2, p_mw=60, controllable=False)
    create_load(net, bus3, p_mw=70, controllable=False)
    create_sgen(net, bus3, p_mw=10, controllable=False)

    # create generators
    create_ext_grid(net, bus1, min_p_mw=0, max_p_mw=1000, max_q_mvar=0.01, min_q_mvar=0)
    create_gen(net, bus3, p_mw=80, min_p_mw=0, max_p_mw=80, vm_pu=1.01)
    create_gen(net, bus4, p_mw=80, min_p_mw=0, max_p_mw=80, vm_pu=1.01)
    net.gen["controllable"] = False
    return net


@pytest.fixture(scope="module")
def simple_opf_test_net():
    net = pandapowerNet(name="simple_opf_test_net")
    create_buses(net, 2, vn_kv=[10.0, 0.4])
    create_gen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.005)
    create_ext_grid(net, 0)
    create_load(net, 1, p_mw=0.020, controllable=False)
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
        max_loading_percent=100,
    )
    return net


def test_convert_format():
    """Testing a very simple network without transformer for voltage
    constraints with OPF"""

    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_convert_format")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_gen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.05, min_q_mvar=-0.005)
    net.gen["cost_per_mw"] = 100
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
    # run OPF
    convert_format(net)

    for init in ["pf", "flat"]:
        runopp(net, init=init)
        assert net["OPF_converged"]

    # check and assert result
    logger.debug("test_simplest_voltage")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_ext_grid:\n{net.res_ext_grid}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert max(net.res_bus.vm_pu) < vm_max
    assert min(net.res_bus.vm_pu) > vm_min


def test_simplest_voltage():
    """Testing a very simple network without transformer for voltage
    constraints with OPF"""

    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    net = simplest_grid()
    # run OPF
    for init in ["pf", "flat"]:
        runopp(net, init=init)
        assert net["OPF_converged"]

    # check and assert result
    logger.debug("test_simplest_voltage")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_ext_grid:\n{net.res_ext_grid}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert max(net.res_bus.vm_pu) < vm_max
    assert min(net.res_bus.vm_pu) > vm_min

    runopp(net, check_connectivity=True)
    assert net["OPF_converged"]

    # check and assert result
    logger.debug("test_simplest_voltage")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_ext_grid:\n{net.res_ext_grid}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert max(net.res_bus.vm_pu) < vm_max
    assert min(net.res_bus.vm_pu) > vm_min


def test_simplest_dispatch():
    """Testing a very simple network without transformer for voltage
    constraints with OPF"""

    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_simplest_dispatch")
    create_buses(net, 2, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4])
    create_gen(net, 1, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.150, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=100)
    create_ext_grid(net, 0)
    create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=101)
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
    # run OPF
    for init in ["pf", "flat"]:
        runopp(net, cost_function="linear", init=init)
        assert net["OPF_converged"]

    # check and assert result
    logger.debug("test_simplest_voltage")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_est_grid:\n{net.res_ext_grid}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert max(net.res_bus.vm_pu) < vm_max
    assert min(net.res_bus.vm_pu) > vm_min


def test_opf_gen_voltage():
    """Testing a  simple network with transformer for voltage
    constraints with OPF using a generator"""

    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # ceate net
    net = pandapowerNet(name="test_opf_gen_voltage")
    create_buses(net, 4, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4, 0.4, 0.4])
    create_transformer_from_parameters(
        net,
        0,
        1,
        vk_percent=3.75,
        tap_max=2,
        vn_lv_kv=0.4,
        shift_degree=150,
        tap_neutral=0,
        vn_hv_kv=10.0,
        vkr_percent=2.8125,
        tap_pos=0,
        tap_side="hv",
        tap_min=-2,
        tap_step_percent=2.5,
        i0_percent=0.68751,
        sn_mva=0.016,
        pfe_kw=0.11,
        name=None,
        tap_changer_type="Ratio",
        in_service=True,
        index=None,
        max_loading_percent=200,
    )
    create_gen(net, 3, p_mw=0.01, controllable=True, min_p_mw=0, max_p_mw=0.025, max_q_mvar=0.5, min_q_mvar=-0.5)
    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=10)
    create_ext_grid(net, 0)
    create_lines(
        net,
        [1, 2],
        [2, 3],
        1,
        name="line2",
        line_params={
            "r_ohm_per_km": 0.876,
            "c_nf_per_km": 260.0,
            "max_i_ka": 0.123,
            "x_ohm_per_km": 0.1159876,
        },
        max_loading_percent=100000,
    )

    # run OPF
    for init in ["pf", "flat"]:
        runopp(net, init=init, calculate_voltage_angles=False)
        assert net["OPF_converged"]

    # check and assert result
    logger.debug("test_opf_gen_voltage")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert max(net.res_bus.vm_pu) < vm_max
    assert min(net.res_bus.vm_pu) > vm_min


def test_opf_sgen_voltage():
    """Testing a  simple network with transformer for voltage
    constraints with OPF using a static generator"""

    # boundaries
    vm_max = 1.04
    vm_min = 0.96

    # create net
    net = pandapowerNet(name="test_opf_sgen_voltage")
    create_buses(net, 4, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4, 0.4, 0.4])
    create_transformer_from_parameters(
        net,
        0,
        1,
        vk_percent=3.75,
        tap_max=2,
        vn_lv_kv=0.4,
        shift_degree=150,
        tap_neutral=0,
        vn_hv_kv=10.0,
        vkr_percent=2.8125,
        tap_pos=0,
        tap_side="hv",
        tap_min=-2,
        tap_step_percent=2.5,
        i0_percent=0.68751,
        sn_mva=0.016,
        pfe_kw=0.11,
        name=None,
        tap_changer_type="Ratio",
        in_service=True,
        index=None,
        max_loading_percent=1000000,
    )
    create_sgen(
        net, 3, p_mw=0.01, controllable=True, min_p_mw=-0.005, max_p_mw=0.015, max_q_mvar=0.025, min_q_mvar=-0.025
    )
    create_poly_cost(net, 0, "sgen", cp1_eur_per_mw=0.1)
    create_ext_grid(net, 0)
    create_lines(
        net,
        [1, 2],
        [2, 3],
        1,
        name="line2",
        line_params={
            "r_ohm_per_km": 0.876,
            "c_nf_per_km": 260.0,
            "max_i_ka": 0.123,
            "x_ohm_per_km": 0.1159876,
        },
        max_loading_percent=1000000,
    )

    # run OPF
    for init in ["pf", "flat"]:
        runopp(net, init=init, calculate_voltage_angles=False)
        assert net["OPF_converged"]

    # assert and check result
    logger.debug("test_opf_sgen_voltage")
    logger.debug(f"res_sgen:\n{net.res_sgen}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert max(net.res_bus.vm_pu) < vm_max
    assert min(net.res_bus.vm_pu) > vm_min


def test_opf_gen_loading():
    """Testing a  simple network with transformer for loading
    constraints with OPF using a generator"""

    # wide open voltage boundaries to make sure they don't interfere with loading constraints
    vm_max = 1.5
    vm_min = 0.5
    max_line_loading = 11

    # create net
    net = pandapowerNet(name="test_opf_gen_loading")
    create_buses(net, 4, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4, 0.4, 0.4])
    create_transformer_from_parameters(
        net,
        0,
        1,
        vk_percent=3.75,
        tap_max=2,
        vn_lv_kv=0.4,
        shift_degree=150,
        tap_neutral=0,
        vn_hv_kv=10.0,
        vkr_percent=2.8125,
        tap_pos=0,
        tap_side="hv",
        tap_min=-2,
        tap_step_percent=2.5,
        i0_percent=0.68751,
        sn_mva=0.016,
        pfe_kw=0.11,
        name=None,
        tap_changer_type="Ratio",
        in_service=True,
        index=None,
        max_loading_percent=145,
    )
    create_gen(net, 3, p_mw=0.01, controllable=True, min_p_mw=0.005, max_p_mw=0.015, max_q_mvar=0.05, min_q_mvar=-0.05)
    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=-10)
    create_ext_grid(net, 0)
    create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=0.1)
    create_lines(
        net,
        [1, 2],
        [2, 3],
        1,
        name="line2",
        line_params={
            "r_ohm_per_km": 0.876,
            "c_nf_per_km": 260.0,
            "max_i_ka": 0.123,
            "x_ohm_per_km": 0.1159876,
        },
        max_loading_percent=max_line_loading,
    )

    # run OPF

    runopp(
        net,
        OPF_VIOLATION=1e-1,
        OUT_LIM_LINE=2,
        PDIPM_GRADTOL=1e-10,
        PDIPM_COMPTOL=1e-10,
        PDIPM_COSTTOL=1e-10,
        calculate_voltage_angles=False,
    )
    assert net["OPF_converged"]

    # assert and check result
    logger.debug("test_opf_gen_loading")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_line.loading_percent:\n{net.res_line.loading_percent}")
    assert max(net.res_line.loading_percent) < max_line_loading
    logger.debug(f"res_trafo.loading_percent:\n{net.res_trafo.loading_percent}")
    assert max(net.res_trafo.loading_percent) < 145
    assert max(net.res_bus.vm_pu) < vm_max
    assert min(net.res_bus.vm_pu) > vm_min


def test_opf_sgen_loading():
    """Testing a  simple network with transformer for loading
    constraints with OPF using a generator"""

    # boundaries
    vm_max = 1.5
    vm_min = 0.5
    max_trafo_loading = 800
    max_line_loading = 13

    # create net
    net = pandapowerNet(name="test_opf_sgen_loading")
    create_buses(net, 4, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4, 0.4, 0.4])
    create_transformer_from_parameters(
        net,
        0,
        1,
        vk_percent=3.75,
        tap_max=2,
        vn_lv_kv=0.4,
        shift_degree=150,
        tap_neutral=0,
        vn_hv_kv=10.0,
        vkr_percent=2.8125,
        tap_pos=0,
        tap_side="hv",
        tap_min=-2,
        tap_step_percent=2.5,
        i0_percent=0.68751,
        sn_mva=0.016,
        pfe_kw=0.11,
        name=None,
        in_service=True,
        index=None,
        max_loading_percent=max_trafo_loading,
        tap_changer_type="Ratio",
    )
    create_sgen(
        net, 3, p_mw=0.01, controllable=True, min_p_mw=0.005, max_p_mw=0.015, max_q_mvar=0.025, min_q_mvar=-0.025
    )
    create_poly_cost(net, 0, "sgen", cp1_eur_per_mw=-10)
    create_ext_grid(net, 0)
    create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=0.1)
    create_lines(
        net,
        [1, 2],
        [2, 3],
        1,
        name="line2",
        line_params={
            "r_ohm_per_km": 0.876,
            "c_nf_per_km": 260.0,
            "max_i_ka": 0.123,
            "x_ohm_per_km": 0.1159876,
        },
        max_loading_percent=max_line_loading,
    )

    # run OPF
    for init in ["pf", "flat"]:
        runopp(net, init=init, calculate_voltage_angles=False)
        assert net["OPF_converged"]

    # assert and check result
    logger.debug("test_opf_sgen_loading")
    logger.debug(f"res_sgen:\n{net.res_sgen}")
    logger.debug(f"res_line.loading_percent:\n{net.res_line.loading_percent}")
    assert max(net.res_line.loading_percent) - max_line_loading < 0.15
    logger.debug(f"res_trafo.loading_percent:\n{net.res_trafo.loading_percent}")
    assert max(net.res_trafo.loading_percent) < max_trafo_loading
    assert max(net.res_bus.vm_pu) < vm_max
    assert min(net.res_bus.vm_pu) > vm_min
    # check connectivity check
    runopp(net, check_connectivity=True, calculate_voltage_angles=False)


def test_unconstrained_line():
    """Testing a very simple network without transformer for voltage
    constraints with OPF"""

    # boundaries:
    vm_max = 1.05
    vm_min = 0.95

    # create net
    net = pandapowerNet(name="test_unconstrained_line")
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
        line_params={"r_ohm_per_km": 0.876, "c_nf_per_km": 260.0, "max_i_ka": 0.123, "x_ohm_per_km": 0.1159876},
    )
    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=1)
    # run OPF
    for init in ["pf", "flat"]:
        runopp(net, init=init, calculate_voltage_angles=False)
        assert net["OPF_converged"]

    # check and assert result
    logger.debug("test_simplest_voltage")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_ext_grid:\n{net.res_ext_grid}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert max(net.res_bus.vm_pu) < vm_max
    assert min(net.res_bus.vm_pu) > vm_min


def test_trafo3w_loading():
    net = pandapowerNet(name="test_trafo3w_loading")
    _, b2, _ = add_grid_connection(net, vn_kv=110.0)
    b3, b4 = create_buses(net, 2, vn_kv=[20.0, 10.0])
    tidx = create_transformer3w(net, b2, b3, b4, std_type="63/25/38 MVA 110/20/10 kV", max_loading_percent=120)
    create_load(net, b3, p_mw=5, controllable=False)
    load_id = create_load(net, b4, p_mw=5, controllable=True, max_p_mw=50, min_p_mw=0, min_q_mvar=-1e6, max_q_mvar=1e6)
    create_poly_cost(net, load_id, "load", cp1_eur_per_mw=-1000)
    # create_xward(net, b4, 1000, 1000, 1000, 1000, 0.1, 0.1, 1.0)
    net.trafo3w.at[tidx, "shift_lv_degree"] = 120
    net.trafo3w.at[tidx, "shift_mv_degree"] = 80

    for calculate_voltage_angles in [True, False]:
        for init in ["pf", "flat"]:
            runopp(net, calculate_voltage_angles=calculate_voltage_angles, init=init)
            assert net["OPF_converged"]
            assert abs(net.res_trafo3w.loading_percent.values - 120) < 1e-3


def _phase_shift_net(*shift_degrees):
    """Transformers in series from 110 kV to 20 kV and 0.4 kV, with a load and a controllable sgen behind each of them."""
    net = pandapowerNet(name="_phase_shift_net")
    vn_kv = [110.0, 20.0, 0.4][: len(shift_degrees) + 1]
    buses = create_buses(net, len(vn_kv), vn_kv=vn_kv, min_vm_pu=0.9, max_vm_pu=1.1)
    create_ext_grid(net, buses[0], min_p_mw=-100, max_p_mw=100, min_q_mvar=-100, max_q_mvar=100)
    create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=2)
    for hv_bus, lv_bus, shift, sn_mva in zip(buses, buses[1:], shift_degrees, [25.0, 0.63]):
        create_transformer_from_parameters(
            net,
            hv_bus,
            lv_bus,
            sn_mva=sn_mva,
            vn_hv_kv=net.bus.vn_kv.at[hv_bus],
            vn_lv_kv=net.bus.vn_kv.at[lv_bus],
            vk_percent=10,
            vkr_percent=0.5,
            pfe_kw=0.5,
            i0_percent=0.05,
            shift_degree=shift,
        )
        create_load(net, lv_bus, p_mw=0.5 * sn_mva, q_mvar=0.1 * sn_mva)
        sgen = create_sgen(
            net,
            lv_bus,
            p_mw=0,
            controllable=True,
            min_p_mw=0,
            max_p_mw=0.3 * sn_mva,
            min_q_mvar=-0.1 * sn_mva,
            max_q_mvar=0.1 * sn_mva,
        )
        create_poly_cost(net, sgen, "sgen", cp1_eur_per_mw=1)
    return net


def _assert_same_voltages_as_runpp(net):
    vm_pu, va_degree = net.res_bus.vm_pu.copy(), net.res_bus.va_degree.copy()
    net.sgen[["p_mw", "q_mvar"]] = net.res_sgen[["p_mw", "q_mvar"]]
    net.ext_grid["vm_pu"] = vm_pu[net.ext_grid.bus].values
    runpp(net, calculate_voltage_angles=True, trafo_model="t")
    assert np.allclose(net.res_bus.vm_pu, vm_pu, atol=1e-4)
    assert np.allclose(net.res_bus.va_degree, va_degree, atol=1e-2)


@pytest.mark.parametrize("init", ["flat", "pf"])
@pytest.mark.parametrize("shift_degrees", [(30,), (150,), (180,), (330,), (150, 150), (150, 330)])
def test_opf_trafo_phase_shift(shift_degrees, init):
    # see #1016, #1101, #1377 and #2609
    net = _phase_shift_net(*shift_degrees)
    runopp(net, init=init, calculate_voltage_angles=False)
    cost, vm_pu = net.res_cost, net.res_bus.vm_pu.copy()

    runopp(net, init=init)
    assert np.isclose(net.res_cost, cost, rtol=1e-3)
    assert np.allclose(net.res_bus.vm_pu, vm_pu, atol=1e-2)
    _assert_same_voltages_as_runpp(net)


@pytest.mark.parametrize("init", ["flat", "pf"])
def test_opf_trafo_phase_shift_with_angle_limits(init):
    # the voltage angle at the last bus is about -300 degrees, the power flow returns 60 degrees
    net = _phase_shift_net(150, 150)
    net.trafo["min_angle_degree"], net.trafo["max_angle_degree"] = 145.0, 155.0
    runopp(net, init=init)
    assert abs(net.res_bus.va_degree.iloc[-1] - 60) < 5
    _assert_same_voltages_as_runpp(net)


@pytest.mark.parametrize("init", ["flat", "pf"])
def test_opf_phase_shifter_in_ring(init):
    # the phase shifts of a ring do not add up to zero: the start is a compromise between its branches
    net = _phase_shift_net(150)
    ring_bus = create_buses(net, 1, vn_kv=20.0, min_vm_pu=0.9, max_vm_pu=1.1)[0]
    create_lines(net, [1], [ring_bus], 2.0, std_type="NA2XS2Y 1x240 RM/25 12/20 kV")
    create_transformer_from_parameters(
        net, 1, ring_bus, 10.0, 20.0, 20.0, vk_percent=8, vkr_percent=0.4, pfe_kw=0, i0_percent=0, shift_degree=5
    )
    create_load(net, ring_bus, p_mw=2)
    runopp(net, init=init)
    _assert_same_voltages_as_runpp(net)


@pytest.mark.parametrize("shift_degree", [0, 150])
def test_opf_init_pf_with_line_without_reactance(shift_degree):
    # a DC power flow cannot represent a branch without reactance, so the start of the power flow must not need one
    net = _phase_shift_net(shift_degree)
    end = create_buses(net, 1, vn_kv=20.0, min_vm_pu=0.9, max_vm_pu=1.1)[0]
    create_line_from_parameters(net, 1, end, 2.0, r_ohm_per_km=0.2, x_ohm_per_km=0.0, c_nf_per_km=0.0, max_i_ka=0.5)
    create_load(net, end, p_mw=2)
    runopp(net)
    cost = net.res_cost
    runopp(net, init="pf")
    assert np.isclose(net.res_cost, cost, rtol=1e-3)


def test_opf_init_pf_keeps_reference_angles_of_separate_grids():
    # two grids that are not connected, with reference angles of 0 and 30 degrees, and lines without reactance
    net = pandapowerNet(name="two_grids")
    buses = create_buses(net, 4, vn_kv=20.0, min_vm_pu=0.9, max_vm_pu=1.1)
    for first, va_degree in ((0, 0.0), (2, 30.0)):
        eg = create_ext_grid(
            net, buses[first], va_degree=va_degree, min_p_mw=-10, max_p_mw=10, min_q_mvar=-10, max_q_mvar=10
        )
        create_poly_cost(net, eg, "ext_grid", cp1_eur_per_mw=1)
        create_line_from_parameters(
            net, buses[first], buses[first + 1], 1.0, r_ohm_per_km=0.5, x_ohm_per_km=0.0, c_nf_per_km=0.0, max_i_ka=1.0
        )
        create_load(net, buses[first + 1], p_mw=1, q_mvar=0.2)
    runopp(net, calculate_voltage_angles=True)
    flat = net.res_bus.va_degree.copy()
    assert np.allclose(flat.loc[[buses[0], buses[2]]], [0, 30])
    runopp(net, calculate_voltage_angles=True, init="pf")
    assert np.allclose(net.res_bus.va_degree, flat, atol=1e-4)


def test_opf_init_pf_without_power_flow_solution():
    net = _phase_shift_net(150)
    end = create_buses(net, 1, vn_kv=20.0, min_vm_pu=0.9, max_vm_pu=1.1)[0]
    create_lines(net, [1], [end], 40.0, std_type="NA2XS2Y 1x95 RM/25 12/20 kV")
    create_load(net, end, p_mw=16, q_mvar=6)
    create_sgen(net, end, p_mw=0, controllable=True, min_p_mw=0, max_p_mw=16, min_q_mvar=-8, max_q_mvar=8)
    with pytest.raises(LoadflowNotConverged):
        runpp(net)

    runopp(net, init="flat")
    flat = net.res_bus.copy()
    runopp(net, init="pf")
    assert_frame_equal(net.res_bus, flat)


@pytest.mark.parametrize("init", ["pf", "results"])
def test_opf_starts_with_voltages_of_power_flow(init, monkeypatch):
    # controllable loads, sgens and storages have no voltage setpoint: their buses start with the power flow result, too
    net = _phase_shift_net(150, 150)
    runpp(net)
    vm_pu = net.res_bus.vm_pu.copy()
    assert not np.allclose(vm_pu, 1, atol=1e-2)
    captured = {}

    class StopAfterCapturingX0(RuntimeError):
        pass

    def recording_pips(___, x0, *_, **__):
        captured["solver_x0"] = x0.copy()
        raise StopAfterCapturingX0

    monkeypatch.setattr(pipsopf_solver_module, "pips", recording_pips)
    with pytest.raises(StopAfterCapturingX0):
        runopp(net, init=init)

    nb = len(net.bus)
    assert np.allclose(captured["solver_x0"][nb : 2 * nb], vm_pu)


def test_opf_start_angles():
    net = _phase_shift_net(0)
    net.ext_grid["va_degree"] = 10.0
    runopp(net)
    ppci = net._ppc_opf
    assert np.array_equal(_no_load_angles(ppci["bus"], ppci["branch"]), np.full(2, 10.0 * (np.pi / 180)))

    net = _phase_shift_net(150, 150)
    runopp(net)
    ppci = net._ppc_opf
    assert np.allclose(np.degrees(_no_load_angles(ppci["bus"], ppci["branch"])), [0, -150, -300])


def test_dcopf_poly(simple_opf_test_net):
    net = deepcopy(simple_opf_test_net)
    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=100)
    # run OPF
    rundcopp(net, verbose=False)

    # check and assert result
    logger.debug("test_simplest_voltage")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_ext_grid:\n{net.res_ext_grid}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert abs(100 * net.res_gen.p_mw.values - net.res_cost) < 1e-3


def test_dcopf_poly_verbose_true(simple_opf_test_net):
    net = deepcopy(simple_opf_test_net)
    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=100)
    # run OPF
    rundcopp(net, verbose=True)

    # check and assert result
    logger.debug("test_simplest_voltage")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_ext_grid:\n{net.res_ext_grid}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert abs(100 * net.res_gen.p_mw.values - net.res_cost) < 1e-3


def test_opf_poly(simple_opf_test_net):
    net = deepcopy(simple_opf_test_net)
    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=100)
    # run OPF
    for init in ["pf", "flat"]:
        runopp(net, init=init)
        assert net["OPF_converged"]
    # check and assert result
    logger.debug("test_simplest_voltage")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_ext_grid:\n{net.res_ext_grid}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert abs(100 * net.res_gen.p_mw.values - net.res_cost) < 1e-3


def test_opf_pwl(simple_opf_test_net):
    # create net
    net = deepcopy(simple_opf_test_net)
    create_pwl_cost(net, 0, "gen", [[0, 100, 100], [100, 200, 100]])
    # run OPF
    for init in ["pf", "flat"]:
        runopp(net, init=init)
        assert net["OPF_converged"]

    # check and assert result
    logger.debug("test_simplest_voltage")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_ext_grid:\n{net.res_ext_grid}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert abs(100 * net.res_gen.p_mw.values - net.res_cost) < 1e-3


def test_dcopf_pwl(simple_opf_test_net):
    # create net
    net = deepcopy(simple_opf_test_net)
    create_pwl_cost(net, 0, "gen", [[0, 100, 100], [100, 200, 100]])
    create_pwl_cost(net, 0, "ext_grid", [[0, 100, 0], [100, 200, 0]])
    # run OPF
    rundcopp(net)
    assert net["OPF_converged"]

    # check and assert result
    logger.debug("test_simplest_voltage")
    logger.debug(f"res_gen:\n{net.res_gen}")
    logger.debug(f"res_ext_grid:\n{net.res_ext_grid}")
    logger.debug(f"res_bus.vm_pu: \n{net.res_bus.vm_pu}")
    assert abs(100 * net.res_gen.p_mw.values - net.res_cost) < 1e-3


def test_opf_varying_max_line_loading():
    """Testing a  simple network with transformer for loading
    constraints with OPF using a generator"""

    # boundaries
    vm_max = 1.5
    vm_min = 0.5
    max_trafo_loading = 800

    # create net
    net = pandapowerNet(name="test_opf_varying_max_line_loading")
    create_buses(net, 4, max_vm_pu=vm_max, min_vm_pu=vm_min, vn_kv=[10.0, 0.4, 0.4, 0.4])
    create_transformer_from_parameters(
        net,
        0,
        1,
        vk_percent=3.75,
        tap_max=2,
        vn_lv_kv=0.4,
        shift_degree=150,
        tap_neutral=0,
        vn_hv_kv=10.0,
        vkr_percent=2.8125,
        tap_pos=0,
        tap_side="hv",
        tap_min=-2,
        tap_step_percent=2.5,
        i0_percent=0.68751,
        sn_mva=0.016,
        pfe_kw=0.11,
        name=None,
        in_service=True,
        index=None,
        max_loading_percent=max_trafo_loading,
        tap_changer_type="Ratio",
    )

    create_sgen(net, 3, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.025, min_q_mvar=-0.025)
    create_sgen(net, 2, p_mw=0.1, controllable=True, min_p_mw=0.005, max_p_mw=0.15, max_q_mvar=0.025, min_q_mvar=-0.025)
    create_poly_cost(net, 0, "sgen", cp1_eur_per_mw=10)
    create_poly_cost(net, 1, "sgen", cp1_eur_per_mw=10)
    create_ext_grid(net, 0)
    create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=0.1)
    create_lines(
        net,
        1,
        2,
        1,
        name="line1",
        line_params={
            "r_ohm_per_km": 0.876,
            "c_nf_per_km": 260.0,
            "max_i_ka": 0.200,
            "x_ohm_per_km": 0.1159876,
        },
        max_loading_percent=20,
    )
    create_lines(
        net,
        1,
        3,
        1,
        name="line2",
        line_params={
            "r_ohm_per_km": 0.876,
            "c_nf_per_km": 260.0,
            "max_i_ka": 0.100,
            "x_ohm_per_km": 0.1159876,
        },
        max_loading_percent=10,
    )

    # run OPF
    runopp(net, init="flat", calculate_voltage_angles=False)
    assert net["OPF_converged"]

    assert np.allclose(net["_ppc"]["branch"][:, 5], np.array([0.02771281 + 0.0j, 0.00692820 + 0.0j, 0.12800000 + 0.0j]))

    # assert and check result
    logger.debug("test_opf_sgen_loading")
    logger.debug(f"res_sgen:\n{net.res_sgen}")
    logger.debug(f"res_line.loading_percent:\n{net.res_line.loading_percent}")
    assert net.res_line.loading_percent.at[0] - 20 < 1e-2
    logger.debug(f"res_line.loading_percent:\n{net.res_line.loading_percent}")
    assert net.res_line.loading_percent.at[1] - 10 < 1e-2


def test_storage_opf():
    """Testing a simple network with storage to ensure the correct behaviour
    of the storage OPF-Functions"""

    # boundaries
    vm_max = 1.1
    vm_min = 0.9
    max_line_loading_percent = 100

    # create network
    net = pandapowerNet(name="test_storage_opf")

    b1, b2 = create_buses(net, 2, vn_kv=0.4, max_vm_pu=vm_max, min_vm_pu=vm_min)

    create_lines(net, b1, b2, length_km=5, line_params="NAYY 4x50 SE", max_loading_percent=max_line_loading_percent)

    # test elements static
    create_ext_grid(net, b2)
    create_load(net, b1, p_mw=0.0075, controllable=False)
    create_sgen(
        net, b1, p_mw=0.025, controllable=True, min_p_mw=0.01, max_p_mw=0.025, max_q_mvar=0.025, min_q_mvar=-0.025
    )

    # test elements
    create_storage(
        net,
        b1,
        p_mw=-0.0025,
        max_e_mwh=50,
        controllable=True,
        max_p_mw=0,
        min_p_mw=-0.025,
        max_q_mvar=0.025,
        min_q_mvar=-0.025,
    )
    create_sgen(net, b1, p_mw=0.025, controllable=True, min_p_mw=0, max_p_mw=0.025, max_q_mvar=0.025, min_q_mvar=-0.025)
    create_load(net, b1, p_mw=0.025, controllable=True, max_p_mw=0.025, min_p_mw=0, max_q_mvar=0.025, min_q_mvar=-0.025)

    # costs
    create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=3)
    create_poly_cost(net, 0, "sgen", cp1_eur_per_mw=2)
    create_poly_cost(net, 0, "storage", cp1_eur_per_mw=-1)
    create_poly_cost(net, 1, "sgen", cp1_eur_per_mw=1)

    create_poly_cost(net, 1, "load", cp1_eur_per_mw=-3)

    # test storage generator behaviour
    net["storage"].loc[0, "in_service"] = True
    net["storage"].loc[0, "p_mw"] = -0.025
    net["sgen"].loc[1, "in_service"] = False
    net["load"].loc[1, "in_service"] = False

    runopp(net)
    assert net["OPF_converged"]

    res_stor_p_mw = net["res_storage"].p_mw.iloc[0]
    res_stor_q_mvar = net["res_storage"].q_mvar.iloc[0]
    res_cost_stor = net["res_cost"]

    net["storage"].loc[0, "in_service"] = False
    net["storage"].loc[0, "p_mw"] = -0.025
    net["sgen"].loc[1, "in_service"] = True
    net["load"].loc[1, "in_service"] = False

    runopp(net)
    assert net["OPF_converged"]

    res_sgen_p_mw = net["res_sgen"].p_mw.iloc[1]
    res_sgen_q_mvar = net["res_sgen"].q_mvar.iloc[1]
    res_cost_sgen = net["res_cost"]

    # assert storage generator behaviour
    assert np.isclose(res_stor_p_mw, -res_sgen_p_mw)
    assert np.isclose(res_stor_q_mvar, -res_sgen_q_mvar)
    assert np.isclose(res_cost_stor, res_cost_sgen)

    # test storage load behaviour
    net["storage"].loc[0, "in_service"] = True
    net["storage"].loc[0, "p_mw"] = 0.025
    net["storage"].loc[0, "max_p_mw"] = 0.025
    net["storage"].loc[0, "min_p_mw"] = 0
    net["storage"].loc[0, "max_q_mvar"] = 0.025
    net["storage"].loc[0, "min_q_mvar"] = -0.025
    # gencost for storages: positive costs in pandapower per definition
    # --> storage gencosts are similar to sgen gencosts (make_objective.py, l.128ff. and l.185ff.)
    net["poly_cost"].loc[2, "cp1_eur_per_mw"] = net.poly_cost.cp1_eur_per_mw.iloc[4]
    net["sgen"].loc[1, "in_service"] = False
    net["load"].loc[1, "in_service"] = False

    runopp(net)
    assert net["OPF_converged"]

    res_stor_p_mw = net["res_storage"].p_mw.iloc[0]
    res_stor_q_mvar = net["res_storage"].q_mvar.iloc[0]
    res_cost_stor = net["res_cost"]

    net["storage"].loc[0, "in_service"] = False
    net["storage"].loc[0, "p_mw"] = 0.025
    net["sgen"].loc[1, "in_service"] = False
    net["load"].loc[1, "in_service"] = True

    runopp(net)
    assert net["OPF_converged"]

    res_load_p_mw = net["res_load"].p_mw.iloc[1]
    res_load_q_mvar = net["res_load"].q_mvar.iloc[1]
    res_cost_load = net["res_cost"]

    # assert storage load behaviour
    assert np.isclose(res_stor_p_mw, res_load_p_mw)
    assert np.isclose(res_stor_q_mvar, res_load_q_mvar)
    assert np.isclose(res_cost_stor, res_cost_load)


def test_in_service_controllables():
    """Testing controllable but out of service elements behaviour"""
    # boundaries
    vm_max = 1.1
    vm_min = 0.9
    max_line_loading_percent = 100

    # create network
    net = pandapowerNet(name="test_in_service_controllables")
    b1, b2 = create_buses(net, 2, vn_kv=0.4, max_vm_pu=vm_max, min_vm_pu=vm_min)

    create_lines(net, b1, b2, length_km=5, line_params="NAYY 4x50 SE", max_loading_percent=max_line_loading_percent)

    # test elements static
    create_ext_grid(net, b2)
    create_load(net, b1, p_mw=7.5, controllable=True, max_p_mw=0.010, min_p_mw=0, max_q_mvar=2.5, min_q_mvar=-2.5)
    create_sgen(
        net, b1, p_mw=0.025, controllable=True, min_p_mw=0.01, max_p_mw=0.025, max_q_mvar=0.025, min_q_mvar=-0.025
    )

    # test elements
    create_sgen(net, b1, p_mw=0.025, controllable=True, min_p_mw=0, max_p_mw=0.025, max_q_mvar=0.025, min_q_mvar=-0.025)
    create_load(net, b1, p_mw=0.025, controllable=True, max_p_mw=0.0025, min_p_mw=0, max_q_mvar=2.5, min_q_mvar=-2.5)

    # costs
    create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=3)
    create_poly_cost(net, 0, "load", cp1_eur_per_mw=-1)
    create_poly_cost(net, 0, "sgen", cp1_eur_per_mw=2)
    create_poly_cost(net, 1, "sgen", cp1_eur_per_mw=1)
    create_poly_cost(net, 1, "load", cp1_eur_per_mw=-1)

    net["sgen"].loc[1, "in_service"] = False
    net["load"].loc[1, "in_service"] = False

    runopp(net)
    assert net["OPF_converged"]


def test_no_controllables(simple_opf_test_net):
    # was ist das problwem an diesem fall und wie fange ich es ab?
    net = deepcopy(simple_opf_test_net)
    net.gen.controllable = False
    create_poly_cost(net, 0, "gen", cp1_eur_per_mw=-2)
    create_poly_cost(net, 0, "load", cp1_eur_per_mw=1)
    try:
        runopp(net)
    except OPFNotConverged:
        # opf will fail if not bus limits are set and vm_pu is the default value of 1.0 (
        # it is enforced)
        assert True
    net.gen.loc[:, "vm_pu"] = 1.062  # vm_pu setpoint is mandatory if controllable=False
    net.gen.loc[:, "p_mw"] = 0.149
    runopp(net)
    assert np.allclose(net.res_gen.at[0, "vm_pu"], 1.062)
    assert np.allclose(net.res_gen.at[0, "p_mw"], 0.149)


def test_opf_no_controllables_vs_pf():
    """Comparing the calculation results of PF and OPF in a simple network with non-controllable
    elements"""

    # boundaries
    vm_max = 1.3
    vm_min = 0.9
    max_line_loading_percent = 100

    # create network
    net = pandapowerNet(name="test_opf_no_controllables_vs_pf")

    b1, b2 = create_buses(net, 2, vn_kv=0.4, max_vm_pu=vm_max, min_vm_pu=vm_min)

    create_lines(net, b1, b2, length_km=5, line_params="NAYY 4x50 SE", max_loading_percent=max_line_loading_percent)

    # test elements static
    create_ext_grid(net, b2)
    create_load(net, b1, p_mw=0.0075, controllable=False)
    create_sgen(
        net, b1, p_mw=0.025, controllable=False, min_p_mw=0.01, max_p_mw=0.025, max_q_mvar=0.025, min_q_mvar=-0.025
    )

    # testing cost assignment (for non-controllable elements - see Gitlab Issue #27)
    create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=3)
    create_poly_cost(net, 0, "load", cp1_eur_per_mw=-3)
    create_poly_cost(net, 0, "sgen", cp1_eur_per_mw=2)

    # do calculations
    runopp(net)
    assert net["OPF_converged"]

    res_opf_line_loading = net.res_line.loading_percent
    res_opf_bus_voltages = net.res_bus.vm_pu

    runpp(net)
    assert net["converged"]

    res_pf_line_loading = net.res_line.loading_percent
    res_pf_bus_voltages = net.res_bus.vm_pu

    # assert calculation behaviour
    assert np.isclose(res_opf_line_loading, res_pf_line_loading).all()
    assert np.isclose(res_opf_bus_voltages, res_pf_bus_voltages).all()


def test_line_temperature():
    net = simplest_grid()
    r_init = net.line.r_ohm_per_km.copy()

    # run OPF
    runopp(net, verbose=False)
    va_init = net.res_bus.va_degree
    assert "r_ohm_per_km" not in net.res_line.columns

    # check results of r adjustment, check that user_pf_options works, alpha
    net.line["temperature_degree_celsius"] = 80
    alpha = 4.03e-3
    net.line["alpha"] = alpha
    runopp(net, verbose=False, consider_line_temperature=True)
    r_temp = r_init * (1 + alpha * (80 - 20))
    assert np.allclose(net.res_line.r_ohm_per_km, r_temp, rtol=0, atol=1e-16)
    assert not np.allclose(net.res_bus.va_degree, va_init, rtol=0, atol=1e-2)

    runopp(net, verbose=False, consider_line_temperature=False)
    assert np.allclose(net.res_bus.va_degree, va_init, rtol=0, atol=1e-16)
    assert "r_ohm_per_km" not in net.res_line.columns


@pytest.fixture(scope="module")
def four_bus_net():
    net = simple_four_bus_system()
    net.sgen = net.sgen.drop(index=1)
    net.load = net.load.drop(index=1)
    return net


def test_three_slacks_vm_setpoint(four_bus_net):
    # tests a net with three slacks in one area. Two of them will be converted to gens, since
    # only one is allowed per area. The others should have vmin / vmax set as their vm_pu setpoint
    net = deepcopy(four_bus_net)
    # create two additional slacks with different voltage setpoints
    create_ext_grid(net, 1, vm_pu=1.01, max_p_mw=1.0, min_p_mw=-1.0, min_q_mvar=-1, max_q_mvar=1.0)
    create_ext_grid(net, 3, vm_pu=1.02, max_p_mw=1.0, min_p_mw=-1.0, min_q_mvar=-1, max_q_mvar=1.0)
    runpp(net)
    # assert if voltage limits are correct in result in pf an opf
    assert np.allclose(net.res_bus.loc[[0, 1, 3], "vm_pu"], [1.0, 1.01, 1.02])
    runopp(net, calculate_voltage_angles=False)
    assert np.allclose(net.res_bus.loc[[0, 1, 3], "vm_pu"], [1.0, 1.01, 1.02])


def test_only_gen_slack_vm_setpoint(four_bus_net):
    # tests a net with only gens of which one of them is a a slack
    # The  vmin / vmax vm_pu setpoint should be correct
    net = deepcopy(four_bus_net)
    net.ext_grid = net.ext_grid.drop(index=net.ext_grid.index)
    net.bus.loc[:, "min_vm_pu"] = 0.9
    net.bus.loc[:, "max_vm_pu"] = 1.1
    # create two additional slacks with different voltage setpoints
    create_gen(
        net,
        0,
        p_mw=0.0,
        vm_pu=1.0,
        max_p_mw=1.0,
        min_p_mw=-1.0,
        min_q_mvar=-1,
        max_q_mvar=1.0,
        slack=True,
        controllable=True,
    )
    create_gen(
        net, 1, p_mw=0.02, vm_pu=1.01, max_p_mw=1.0, min_p_mw=-1.0, min_q_mvar=-1, max_q_mvar=1.0, controllable=False
    )  # controllable == False -> vm_pu enforced
    create_gen(
        net, 3, p_mw=0.01, vm_pu=1.02, max_p_mw=1.0, min_p_mw=-1.0, min_q_mvar=-1, max_q_mvar=1.0, controllable=True
    )  # controllable == True -> vm_pu between

    # bus voltages
    runpp(net)
    # assert if voltage limits are correct in result in pf an opf
    assert np.allclose(net.res_bus.loc[[0, 1, 3], "vm_pu"], [1.0, 1.01, 1.02])
    runopp(net, calculate_voltage_angles=False)

    # controllable == True is more important than  slack == True -> vm_pu is between bus limits
    assert not np.allclose(net.res_bus.at[0, "vm_pu"], 1.0)
    # controllable == True is less important than  slack == True -> see
    # https://github.com/e2nIEE/pandapower/issues/511#issuecomment-536593128

    # assert value of controllable == False gen
    assert np.allclose(net.res_bus.at[1, "vm_pu"], 1.01)
    assert np.allclose(net.res_bus.at[1, "p_mw"], -0.02)
    # assert limit of controllable == True gen
    assert 0.9 < net.res_bus.at[3, "vm_pu"] < 1.1
    assert net.res_bus.at[3, "vm_pu"] != 1.02


def test_gen_p_vm_fixed(four_bus_net):
    # tests if gen max_vm_pu and min_vm_pu are correctly enforced
    net = deepcopy(four_bus_net)
    min_vm_pu, max_vm_pu = 0.95, 1.05
    min_p_mw, max_p_mw = 0.0, 1.0
    p_mw, vm_pu = 0.02, 1.01
    bus = 1

    # controllable == False -> limits are ignored and p_mw / vm_pu values are enforced
    create_gen(
        net,
        bus,
        p_mw=p_mw,
        vm_pu=vm_pu,
        controllable=False,
        min_vm_pu=min_vm_pu,
        max_vm_pu=max_vm_pu,
        min_p_mw=min_p_mw,
        max_p_mw=max_p_mw,
    )
    runopp(net, calculate_voltage_angles=False)
    assert np.allclose(net.res_bus.at[bus, "vm_pu"], vm_pu)
    assert np.allclose(net.res_bus.at[bus, "p_mw"], -p_mw)


def test_gen_p_vm_limits(four_bus_net):
    # tests if gen max_vm_pu and min_vm_pu are correctly enforced
    net = deepcopy(four_bus_net)
    net.bus.loc[:, "min_vm_pu"] = 0.9
    net.bus.loc[:, "max_vm_pu"] = 1.1
    min_vm_pu, max_vm_pu = 0.99, 1.005
    min_p_mw, max_p_mw = 0.0, 1.0
    bus = 1
    # controllable == False -> limits are ignored and p_mw / vm_pu values are enforced
    create_gen(
        net,
        bus,
        p_mw=0.02,
        vm_pu=1.01,
        controllable=True,
        min_vm_pu=min_vm_pu,
        max_vm_pu=max_vm_pu,
        min_p_mw=min_p_mw,
        max_p_mw=max_p_mw,
    )

    add_column_to_df(net, "gen", "min_q_mvar")
    add_column_to_df(net, "gen", "max_q_mvar")

    runopp(net, calculate_voltage_angles=False)
    assert not np.allclose(net.res_bus.at[bus, "vm_pu"], 1.01)
    assert not np.allclose(net.res_bus.at[bus, "p_mw"], 0.02)
    assert min_vm_pu < net.res_bus.at[bus, "vm_pu"] < max_vm_pu
    assert min_p_mw <= -net.res_bus.at[bus, "p_mw"] < max_p_mw


def test_gen_violated_p_vm_limits(four_bus_net):
    # tests if gen max_vm_pu and min_vm_pu are correctly enforced
    net = deepcopy(four_bus_net)
    min_vm_pu, max_vm_pu = 0.98, 1.007  # gen limits are out of bus limits
    net.bus.loc[:, "min_vm_pu"] = min_vm_pu
    net.bus.loc[:, "max_vm_pu"] = max_vm_pu

    min_p_mw, max_p_mw = 0.0, 1.0
    bus = 1
    # controllable == False -> limits are ignored and p_mw / vm_pu values are enforced
    g = create_gen(
        net,
        bus,
        p_mw=0.02,
        vm_pu=1.01,
        controllable=True,
        min_vm_pu=0.9,
        max_vm_pu=1.1,
        min_p_mw=min_p_mw,
        max_p_mw=max_p_mw,
    )

    add_column_to_df(net, "gen", "min_q_mvar")
    add_column_to_df(net, "gen", "max_q_mvar")

    runopp(net, calculate_voltage_angles=False)
    assert not np.allclose(net.res_bus.at[bus, "vm_pu"], 1.01)
    assert not np.allclose(net.res_bus.at[bus, "p_mw"], 0.02)
    assert min_vm_pu < net.res_bus.at[bus, "vm_pu"] < max_vm_pu
    assert min_p_mw <= -net.res_bus.at[bus, "p_mw"] < max_p_mw
    net.gen.at[g, "vm_pu"] = 0.9  # lower bus vm_pu limit violation
    runopp(net, calculate_voltage_angles=False)
    assert min_vm_pu < net.res_bus.at[bus, "vm_pu"] < max_vm_pu


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
