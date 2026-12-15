# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import copy
from collections.abc import Callable
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest
from packaging.version import Version

from pandapower.create import create_buses, create_ext_grid, create_switch, create_transformer_from_parameters
from pandapower.diagnostic.diagnostic import Diagnostic
from pandapower.diagnostic.diagnostic_functions import (
    CheckDCPowerflow,
    DeviationFromStdType,
    DifferentVoltageLevelsConnected,
    DisableVoltageDependentLoads,
    DisconnectedElements,
    ImplausibleImpedanceValues,
    InvalidValues,
    MissingBusIndices,
    MultipleVoltageControllingElementsPerBus,
    NegativeI0Percent,
    NoExtGrid,
    NominalVoltagesMismatch,
    NumbaComparison,
    Overload,
    ParallelSwitches,
    SchemaValidation,
    SubNetProblemTest,
    TapPosWithoutTapChangerType,
    WrongLineCapacitance,
    WrongLineReactance,
    WrongLineResistance,
    WrongReferenceSystem,
    WrongSwitchConfiguration,
)
from pandapower.diagnostic.diagnostic_helpers import DiagnosticFunction
from pandapower.network import pandapowerNet
from pandapower.networks import example_multivoltage, example_simple
from pandapower.toolbox.grid_modification import change_std_type, drop_trafos

numba_installed = find_spec("numba")

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="function")
def diag_errors():
    return {}


@pytest.fixture(scope="function")
def diag_params():
    return {
        "overload_scaling_factor": 0.001,
        "min_r_ohm": 0.001,
        "min_x_ohm": 0.001,
        "min_r_pu": 1e-05,
        "min_x_pu": 1e-05,
        "nom_voltage_tolerance": 0.3,
        "numba_tolerance": 1e-8,
    }


@pytest.fixture(scope="module")
def test_net():
    return example_multivoltage()


diag_functions: list[Callable] = [
    SchemaValidation,
    MissingBusIndices,
    DisconnectedElements,
    DifferentVoltageLevelsConnected,
    ImplausibleImpedanceValues,
    NominalVoltagesMismatch,
    InvalidValues,
    NegativeI0Percent,
    TapPosWithoutTapChangerType,
    Overload,
    MultipleVoltageControllingElementsPerBus,
    WrongSwitchConfiguration,
    NoExtGrid,
    WrongReferenceSystem,
    DeviationFromStdType,
    NumbaComparison,
    ParallelSwitches,
    CheckDCPowerflow,
    DisableVoltageDependentLoads,
    WrongLineCapacitance,
    WrongLineReactance,
    WrongLineResistance,
    SubNetProblemTest,
]


def check_report_function(func: DiagnosticFunction, error, result):
    try:
        func.report(error, result)
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"Report function '{func.__class__.__name__}' failed: {e}")


@pytest.mark.parametrize("diag_function", diag_functions)
def test_no_issues(diag_params, diag_errors, diag_function):
    net = example_simple()
    diag = Diagnostic()
    diag_results = diag.diagnose_network(net, report_style=None)
    assert diag_results == {}
    check_report_function(diag_function(), None, None)


@pytest.mark.skipif(Version(pd.__version__) > Version("3"), reason="Pandas3 does not allow setting invalid values")
class TestInvalidValues:
    def test_greater_zero(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        net.bus.loc[42, "vn_kv"] = "-1"
        net.line.loc[7, "length_km"] = -1
        net.line.loc[8, "max_i_ka"] = 0
        net.trafo.loc[0, "vk_percent"] = 0.0
        net.trafo.loc[0, "sn_mva"] = None
        net.trafo.loc[0, "vn_hv_kv"] = -1.5
        net.trafo.loc[0, "vn_lv_kv"] = False
        net.trafo3w.loc[0, "vk_hv_percent"] = 2.3
        net.trafo3w.loc[0, "vk_mv_percent"] = np.nan
        net.trafo3w.loc[0, "vk_lv_percent"] = 0.0
        net.trafo3w.loc[0, "vkr_lv_percent"] = 1.0
        net.trafo3w.loc[0, "sn_hv_mva"] = 11
        net.trafo3w.loc[0, "sn_mv_mva"] = "a"
        net.trafo3w.loc[0, "vn_hv_kv"] = -1.5
        net.trafo3w.loc[0, "vn_mv_kv"] = -1.5
        net.trafo3w.loc[0, "vn_lv_kv"] = False
        net.ext_grid.loc[0, "vm_pu"] = True

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}

        assert diag_results[check_function] == {
            "bus": [(42, "vn_kv", "-1", ">0")],
            "ext_grid": [(0, "vm_pu", True, ">0")],
            "line": [(7, "length_km", -1.0, ">0"), (8, "max_i_ka", 0.0, ">0")],
            "trafo": [
                (0, "sn_mva", "nan", ">0"),
                (0, "vn_hv_kv", -1.5, ">0"),
                (0, "vn_lv_kv", False, ">0"),
                (0, "vk_percent", 0.0, ">0"),
                (0, "vkr_percent", 0.06, "vkr_percent_larger"),
            ],
            "trafo3w": [
                (0, "sn_mv_mva", "a", ">0"),
                (0, "vn_hv_kv", -1.5, ">0"),
                (0, "vn_mv_kv", -1.5, ">0"),
                (0, "vn_lv_kv", False, ">0"),
                (0, "vkr_lv_percent", 1.0, "vkr_percent_larger"),
                (0, "vk_mv_percent", "nan", ">0"),
                (0, "vk_lv_percent", 0.0, ">0"),
                (0, "vk_mv_percent", "nan", "<20"),
            ],
        }

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_greater_equal_zero(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        net.line.loc[7, "r_ohm_per_km"] = -1
        net.line.loc[8, "x_ohm_per_km"] = None
        net.line.loc[8, "c_nf_per_km"] = "0"
        net.trafo.loc[0, "vkr_percent"] = "-1"
        net.trafo.loc[0, "pfe_kw"] = -1.5
        net.trafo.loc[0, "i0_percent"] = -0.001
        net.trafo3w.loc[0, "vkr_hv_percent"] = True
        net.trafo3w.loc[0, "vkr_mv_percent"] = False
        net.trafo3w.loc[0, "vkr_lv_percent"] = 1
        net.trafo3w.loc[0, "pfe_kw"] = "2"
        net.trafo3w.loc[0, "i0_percent"] = 10
        net.load.loc[0, "scaling"] = -0.1
        net.load.loc[1, "scaling"] = 0
        net.load.loc[2, "scaling"] = 1
        net.load.loc[3, "scaling"] = "1"
        net.gen.loc[0, "scaling"] = None
        net.sgen.loc[0, "scaling"] = False

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert diag_results[check_function] == {
            "gen": [(0, "scaling", "nan", ">=0")],
            "line": [
                (7, "r_ohm_per_km", -1.0, ">=0"),
                (8, "x_ohm_per_km", "nan", ">=0"),
                (8, "c_nf_per_km", "0", ">=0"),
            ],
            "load": [(0, "scaling", -0.1, ">=0"), (3, "scaling", "1", ">=0")],
            "sgen": [(0, "scaling", False, ">=0")],
            "trafo": [
                (0, "vkr_percent", "-1", ">=0"),
                (0, "vkr_percent", "-1", "<15"),
                (0, "vkr_percent", "-1", "vkr_percent_larger"),
                (0, "pfe_kw", -1.5, ">=0"),
            ],
            "trafo3w": [
                (0, "vkr_hv_percent", True, ">=0"),
                (0, "vkr_mv_percent", False, ">=0"),
                (0, "vkr_hv_percent", True, "<15"),
                (0, "vkr_mv_percent", False, "<15"),
                (0, "pfe_kw", "2", ">=0"),
            ],
        }

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_boolean(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        net.sgen.loc[0, "in_service"] = 0
        net.sgen.loc[1, "in_service"] = 0.0
        net.sgen.loc[2, "in_service"] = "0"
        net.sgen.loc[3, "in_service"] = "0.0"
        net.sgen.loc[4, "in_service"] = 1
        net.gen.loc[0, "in_service"] = "1"
        net.load.loc[0, "in_service"] = "10"
        net.line.loc[0, "in_service"] = "-1"
        net.bus.loc[0, "in_service"] = "no"
        net.trafo.loc[0, "in_service"] = "True"
        net.trafo3w.loc[0, "in_service"] = None
        net.switch.loc[0, "closed"] = 0
        net.switch.loc[1, "closed"] = "False"
        net.switch.loc[2, "closed"] = False
        net.switch.loc[3, "closed"] = "False"
        net.switch.loc[4, "closed"] = None
        net.switch.loc[5, "closed"] = "10"

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert diag_results[check_function] == {
            "bus": [(0, "in_service", "no", "boolean")],
            "gen": [(0, "in_service", "1", "boolean")],
            "line": [(0, "in_service", "-1", "boolean")],
            "load": [(0, "in_service", "10", "boolean")],
            "sgen": [(2, "in_service", "0", "boolean"), (3, "in_service", "0.0", "boolean")],
            "switch": [
                (1, "closed", "False", "boolean"),
                (3, "closed", "False", "boolean"),
                (4, "closed", "None", "boolean"),
                (5, "closed", "10", "boolean"),
            ],
            "trafo": [(0, "in_service", "True", "boolean")],
            "trafo3w": [(0, "in_service", "nan", "boolean")],
        }

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_pos_int(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        diag_params = copy.deepcopy(diag_params)
        net.line.loc[7, "from_bus"] = 1
        net.line.loc[8, "to_bus"] = "2"
        net.trafo.loc[0, "hv_bus"] = False
        net.trafo.loc[0, "lv_bus"] = None
        net.trafo3w.loc[0, "hv_bus"] = False
        net.trafo3w.loc[0, "mv_bus"] = 0.5
        net.trafo3w.loc[0, "lv_bus"] = 2
        net.load.loc[0, "bus"] = True
        net.sgen.loc[0, "bus"] = 1.5
        net.gen.loc[0, "bus"] = np.nan
        net.ext_grid.loc[0, "bus"] = -2.5
        net.switch.loc[0, "bus"] = None
        net.switch.loc[0, "element"] = -1.5

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert diag_results[check_function] == {
            "ext_grid": [(0, "bus", -2.5, "positive_integer")],
            "gen": [(0, "bus", "nan", "positive_integer")],
            "line": [(8, "to_bus", "2", "positive_integer")],
            "load": [(0, "bus", True, "positive_integer")],
            "sgen": [(0, "bus", 1.5, "positive_integer")],
            "switch": [(0, "bus", "nan", "positive_integer"), (0, "element", -1.5, "positive_integer")],
            "trafo": [(0, "hv_bus", False, "positive_integer"), (0, "lv_bus", "nan", "positive_integer")],
            "trafo3w": [(0, "hv_bus", False, "positive_integer"), (0, "mv_bus", 0.5, "positive_integer")],
        }

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_number(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        diag_params = copy.deepcopy(diag_params)
        net.load.loc[0, "p_mw"] = "1000"
        net.load.loc[1, "q_mvar"] = None
        net.gen.loc[0, "p_mw"] = False
        net.sgen.loc[0, "p_mw"] = -1.5
        net.sgen.loc[1, "q_mvar"] = np.nan
        net.ext_grid.loc[0, "va_degree"] = 13.55

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert diag_results[check_function] == {
            "gen": [(0, "p_mw", False, "number")],
            "load": [(0, "p_mw", "1000", "number"), (1, "q_mvar", "nan", "number")],
            "sgen": [(1, "q_mvar", "nan", "number")],
        }

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_between_zero_and_one(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        diag_params = copy.deepcopy(diag_params)
        net.line.loc[0, "df"] = 1.5

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert diag_results[check_function] == {"line": [(0, "df", 1.5, "0<x<=1")]}

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_switch_type(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        diag_params = copy.deepcopy(diag_params)
        net.switch.loc[0, "et"] = "bus"
        net.switch.loc[1, "et"] = 1
        net.switch.loc[2, "et"] = None
        net.switch.loc[3, "et"] = True
        net.switch.loc[4, "et"] = "t"

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert diag_results[check_function] == {
            "switch": [
                (0, "et", "bus", "switch_type"),
                (1, "et", 1, "switch_type"),
                (2, "et", "None", "switch_type"),
                (3, "et", True, "switch_type"),
            ]
        }

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )


class TestInvalidValuesPandas3:
    def test_greater_zero(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        net.bus.at[42, "vn_kv"] = -1
        net.line.at[7, "length_km"] = -1
        net.line.at[8, "max_i_ka"] = 0
        net.trafo.at[0, "vk_percent"] = 0.0
        net.trafo.at[0, "sn_mva"] = None
        net.trafo.at[0, "vn_hv_kv"] = -1.5
        net.trafo3w.at[0, "vk_hv_percent"] = 2.3
        net.trafo3w.at[0, "vk_mv_percent"] = np.nan
        net.trafo3w.at[0, "vk_lv_percent"] = 0.0
        net.trafo3w.at[0, "vkr_lv_percent"] = 1.0
        net.trafo3w.at[0, "sn_hv_mva"] = 11
        net.trafo3w.at[0, "vn_hv_kv"] = -1.5
        net.trafo3w.at[0, "vn_mv_kv"] = -1.5

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}

        assert diag_results[check_function] == {
            "bus": [(42, "vn_kv", -1, ">0")],
            "line": [(7, "length_km", -1.0, ">0"), (8, "max_i_ka", 0.0, ">0")],
            "trafo": [
                (0, "sn_mva", "nan", ">0"),
                (0, "vn_hv_kv", -1.5, ">0"),
                (0, "vk_percent", 0.0, ">0"),
                (0, "vkr_percent", 0.06, "vkr_percent_larger"),
            ],
            "trafo3w": [
                (0, "vn_hv_kv", -1.5, ">0"),
                (0, "vn_mv_kv", -1.5, ">0"),
                (0, "vkr_lv_percent", 1.0, "vkr_percent_larger"),
                (0, "vk_mv_percent", "nan", ">0"),
                (0, "vk_lv_percent", 0.0, ">0"),
                (0, "vk_mv_percent", "nan", "<20"),
            ],
        }

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_greater_equal_zero(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        net.line.loc[7, "r_ohm_per_km"] = -1
        net.line.loc[8, "x_ohm_per_km"] = None
        net.trafo.loc[0, "vkr_percent"] = -1
        net.trafo.loc[0, "pfe_kw"] = -1.5
        net.trafo.loc[0, "i0_percent"] = -0.001
        net.trafo3w.loc[0, "vkr_hv_percent"] = 16
        net.trafo3w.loc[0, "vkr_mv_percent"] = -1
        net.trafo3w.loc[0, "vkr_lv_percent"] = 1
        net.trafo3w.loc[0, "pfe_kw"] = 2
        net.trafo3w.loc[0, "i0_percent"] = 10
        net.load.loc[0, "scaling"] = -0.1
        net.load.loc[1, "scaling"] = 0
        net.load.loc[2, "scaling"] = 1
        net.gen.loc[0, "scaling"] = None
        net.sgen.loc[0, "scaling"] = pd.NA

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert diag_results[check_function] == {
            "gen": [(0, "scaling", "nan", ">=0")],
            "line": [
                (7, "r_ohm_per_km", -1.0, ">=0"),
                (8, "x_ohm_per_km", "nan", ">=0"),
            ],
            "load": [(0, "scaling", -0.1, ">=0")],
            "sgen": [(0, "scaling", "nan", ">=0")],
            "trafo": [
                (0, "vkr_percent", -1, ">=0"),
                (0, "pfe_kw", -1.5, ">=0"),
            ],
            "trafo3w": [
                (0, "vkr_hv_percent", 16.0, "vkr_percent_larger"),
                (0, "vkr_mv_percent", -1.0, ">=0"),
                (0, "vkr_hv_percent", 16.0, "<15"),
            ],
        }

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_boolean(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        net.switch.loc[2, "closed"] = False

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert check_function not in diag_results

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_pos_int(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        diag_params = copy.deepcopy(diag_params)
        net.line.at[7, "from_bus"] = 1
        net.trafo.at[0, "lv_bus"] = None
        net.trafo3w.at[0, "lv_bus"] = 2
        net.gen.at[0, "bus"] = np.nan
        net.switch.at[0, "bus"] = None

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert diag_results[check_function] == {
            "trafo": [(0, "lv_bus", "nan", "positive_integer")],
            "gen": [(0, "bus", "nan", "positive_integer")],
            "switch": [(0, "bus", "nan", "positive_integer")],
        }

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_number(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        diag_params = copy.deepcopy(diag_params)
        net.load.loc[0, "p_mw"] = 1000
        net.load.loc[1, "q_mvar"] = None
        net.sgen.loc[0, "p_mw"] = -1
        net.sgen.loc[1, "q_mvar"] = np.nan
        net.ext_grid.loc[0, "va_degree"] = 13.55

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert diag_results[check_function] == {
            "load": [(1, "q_mvar", "nan", "number")],
            "sgen": [(1, "q_mvar", "nan", "number")],
        }

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_between_zero_and_one(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        diag_params = copy.deepcopy(diag_params)
        net.line.loc[0, "df"] = 1.5

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert diag_results[check_function] == {"line": [(0, "df", 1.5, "0<x<=1")]}

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    def test_switch_type(self, test_net, diag_params, diag_errors):
        net = copy.deepcopy(test_net)
        check_function = "invalid_values"
        diag_params = copy.deepcopy(diag_params)
        net.switch.loc[0, "et"] = "bus"
        net.switch.loc[1, "et"] = 1
        net.switch.loc[2, "et"] = None
        net.switch.loc[3, "et"] = True
        net.switch.loc[4, "et"] = "t"

        diag_function = InvalidValues()
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert diag_results[check_function] == {
            "switch": [
                (0, "et", "bus", "switch_type"),
                (1, "et", 1, "switch_type"),
                (2, "et", "None", "switch_type"),
                (3, "et", True, "switch_type"),
            ]
        }

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )


def test_no_ext_grid(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    net.ext_grid = net.ext_grid.drop(0)
    assert NoExtGrid().diagnostic(net)


def test_negative_i0_percent(test_net, diag_params, diag_errors, caplog):
    net = copy.deepcopy(test_net)
    check_function = "negative_i0_percent"
    diag_function = NegativeI0Percent()
    assert diag_function.diagnostic(net, **diag_params) is None

    net.trafo.loc[0, "i0_percent"] = -0.1
    net.trafo3w.loc[0, "i0_percent"] = -0.2
    check_result = diag_function.diagnostic(net, **diag_params)
    assert check_result == {"trafo": [0], "trafo3w": [0]}
    check_report_function(diag_function, diag_errors.get(check_function, None), check_result)

    # the default diagnostic prints a warning for the transformers with negative i0_percent
    diag = Diagnostic()
    with caplog.at_level("WARNING"):
        diag_results = diag.diagnose_network(net, report_style="compact", warnings_only=True)
    assert diag_results[check_function] == {"trafo": [0], "trafo3w": [0]}
    assert "invalid_values" not in diag_results
    assert any(rec.levelname == "WARNING" and "negative i0_percent" in rec.getMessage() for rec in caplog.records)


def test_tap_pos_without_tap_changer_type(test_net, diag_params, diag_errors, caplog):
    net = copy.deepcopy(test_net)
    check_function = "tap_pos_without_tap_changer_type"
    diag_function = TapPosWithoutTapChangerType()
    assert diag_function.diagnostic(net, **diag_params) is None

    for element in ["trafo", "trafo3w"]:
        net[element]["tap_changer_type"] = net[element]["tap_changer_type"].astype(object)
        net[element].loc[0, "tap_changer_type"] = None
        net[element].loc[0, "tap_neutral"] = 0
        net[element].loc[0, "tap_pos"] = 2
    check_result = diag_function.diagnostic(net, **diag_params)
    assert check_result == {"trafo": [0], "trafo3w": [0]}
    check_report_function(diag_function, diag_errors.get(check_function, None), check_result)

    # a tap position at the neutral position is not reported, as it has no effect with a tap changer either
    net.trafo3w.loc[0, "tap_pos"] = 0
    assert diag_function.diagnostic(net, **diag_params) == {"trafo": [0]}

    # transformers with a characteristic table are not reported, as the table defines the tap dependency
    net.trafo["tap_dependency_table"] = False
    net.trafo.loc[0, "tap_dependency_table"] = True
    assert diag_function.diagnostic(net, **diag_params) is None
    net.trafo.loc[0, "tap_dependency_table"] = False

    # a missing (NA) flag in a nullable tap_dependency_table column counts as False instead of failing the check
    net.trafo["tap_dependency_table"] = pd.Series([pd.NA] * len(net.trafo), index=net.trafo.index, dtype="boolean")
    assert diag_function.diagnostic(net, **diag_params) == {"trafo": [0]}
    net.trafo["tap_dependency_table"] = False

    # the default diagnostic prints a warning for the transformers whose tap position is ignored
    diag = Diagnostic()
    with caplog.at_level("WARNING"):
        diag_results = diag.diagnose_network(net, report_style="compact", warnings_only=True)
    assert diag_results[check_function] == {"trafo": [0]}
    assert any(
        rec.levelname == "WARNING" and "matching tap changer type is not set" in rec.getMessage()
        for rec in caplog.records
    )


def test_tap_pos_without_tap_changer_type_missing_column():
    # tables without a tap_changer_type column, as created without any tap changer, are checked as well
    net = pandapowerNet(name="test_tap_pos_without_tap_changer_type_missing_column")
    hv, lv = create_buses(net, 2, vn_kv=[110.0, 20.0])
    create_ext_grid(net, hv)
    create_transformer_from_parameters(
        net,
        hv,
        lv,
        sn_mva=40.0,
        vn_hv_kv=110.0,
        vn_lv_kv=20.0,
        vkr_percent=0.3,
        vk_percent=12.0,
        pfe_kw=0.0,
        i0_percent=0.0,
        tap_side="hv",
        tap_neutral=0,
        tap_min=-9,
        tap_max=9,
        tap_step_percent=1.5,
        tap_pos=6,
    )
    assert TapPosWithoutTapChangerType().diagnostic(net) == {"trafo": [0]}
    net.trafo["tap_changer_type"] = "Ratio"
    assert TapPosWithoutTapChangerType().diagnostic(net) is None


def test_multiple_voltage_controlling_elements_per_bus(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "multiple_voltage_controlling_elements_per_bus"
    diag_params = copy.deepcopy(diag_params)
    net.gen.at[0, "bus"] = 0
    create_ext_grid(net, 1)
    net.ext_grid.at[1, "bus"] = 0

    diag_function = MultipleVoltageControllingElementsPerBus()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"buses_with_gens_and_ext_grids": [0], "buses_with_mult_ext_grids": [0]}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


def test_overload(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "overload"
    diag_params = copy.deepcopy(diag_params)
    net.load.at[4, "p_mw"] *= 1000

    diag_function = Overload()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"generation": False, "load": True}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net = copy.deepcopy(test_net)
    net.gen.p_mw *= 1000
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"generation": True, "load": False}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net = copy.deepcopy(test_net)
    net.load.p_mw *= 1000
    net.gen.p_mw *= 1000
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"generation": True, "load": True}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


def test_switch_configuration(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "wrong_switch_configuration"
    diag_function = WrongSwitchConfiguration()
    check_result = diag_function.diagnostic(net, **diag_params)
    diag_results = {check_function: check_result}
    assert diag_results[check_function] is None

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net = copy.deepcopy(test_net)
    net.switch.closed = 1
    net.load.p_mw.at[4] *= 1000
    check_result = diag_function.diagnostic(net, **diag_params)
    diag_results = {check_function: check_result}
    assert not diag_results[check_function]

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


def test_different_voltage_levels_connected(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "different_voltage_levels_connected"
    diag_params = copy.deepcopy(diag_params)
    create_switch(net, 41, 45, et="b")
    net.bus.loc[38, "vn_kv"] = 30
    diag_function = DifferentVoltageLevelsConnected()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"lines": [6, 7], "switches": [88]}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


def test_impedance_values_close_to_zero(test_net, diag_params, diag_errors):
    # line test
    net = copy.deepcopy(test_net)
    check_function = "impedance_values_close_to_zero"
    net.line.at[0, "length_km"] = 0
    net.line.at[1, "r_ohm_per_km"] = 0
    net.line.at[1, "x_ohm_per_km"] = 0
    net.line.at[2, "r_ohm_per_km"] = 0
    net.line.at[3, "x_ohm_per_km"] = 0
    net.line.at[4, "length_km"] = 0
    net.line.at[4, "r_ohm_per_km"] = 0
    net.line.at[4, "x_ohm_per_km"] = 0
    net.xward = net.xward.drop(net.xward.index)
    diag_function = ImplausibleImpedanceValues()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == [
        {"line": [0, 1, 2, 3, 4]},
        {"loadflow_converges_with_switch_replacement": True},
    ]

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    # xward test
    net = copy.deepcopy(test_net)
    check_function = "impedance_values_close_to_zero"
    net.xward.x_ohm = 0
    diag_function = ImplausibleImpedanceValues()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == [{"xward": [0, 1]}, {"loadflow_converges_with_switch_replacement": True}]

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net = copy.deepcopy(test_net)
    net.xward.r_ohm = 1

    def check_implausible_impedance_values(
        check_function: str, diag_errors: dict, diag_params: dict[str, float], net: pandapowerNet
    ):
        check_result = diag_function.diagnostic(net, **diag_params)
        if check_result:
            diag_results = {check_function: check_result}
        else:
            diag_results = {}
        assert check_function not in diag_results

        check_report_function(
            diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None)
        )

    check_implausible_impedance_values(check_function, diag_errors, diag_params, net)

    # impedance test
    net = copy.deepcopy(test_net)
    net.xward = net.xward.drop(net.xward.index)
    net.impedance.rft_pu = 0
    net.impedance.xft_pu = 0
    net.impedance.rtf_pu = 0
    net.impedance.xtf_pu = 0
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == [{"impedance": [0]}, {"loadflow_converges_with_switch_replacement": True}]

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net = copy.deepcopy(test_net)
    net.xward = net.xward.drop(net.xward.index)
    net.impedance.rft_pu = 0.1
    net.impedance.xft_pu = 0.1
    net.impedance.rtf_pu = 0.1
    net.impedance.xtf_pu = 0.1
    check_implausible_impedance_values(check_function, diag_errors, diag_params, net)


def test_nominal_voltages_dont_match(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "nominal_voltages_dont_match"
    diag_params = copy.deepcopy(diag_params)
    trafo_copy = copy.deepcopy(net.trafo)
    trafo3w_copy = copy.deepcopy(net.trafo3w)
    net.trafo.at[0, "hv_bus"] = trafo_copy.lv_bus.at[0]
    net.trafo.at[0, "lv_bus"] = trafo_copy.hv_bus.at[0]
    diag_function = NominalVoltagesMismatch()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"trafo": {"hv_lv_swapped": [0]}}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net.trafo = copy.deepcopy(trafo_copy)
    net.trafo.at[0, "vn_hv_kv"] *= 1.31
    net.trafo.at[0, "vn_lv_kv"] *= 1.31
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"trafo": {"hv_bus": [0], "lv_bus": [0]}}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net.trafo = copy.deepcopy(trafo_copy)
    net.trafo.at[0, "vn_hv_kv"] *= 0.69
    net.trafo.at[0, "vn_lv_kv"] *= 0.69
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"trafo": {"hv_bus": [0], "lv_bus": [0]}}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net.trafo = copy.deepcopy(trafo_copy)
    net.trafo.at[0, "vn_hv_kv"] *= 1.29
    net.trafo.at[0, "vn_lv_kv"] *= 1.29
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert check_function not in diag_results

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net.trafo = copy.deepcopy(trafo_copy)
    net.trafo.at[0, "vn_hv_kv"] *= 0.71
    net.trafo.at[0, "vn_lv_kv"] *= 0.71
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert check_function not in diag_results

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net.trafo = copy.deepcopy(trafo_copy)

    net.trafo3w.at[0, "hv_bus"] = trafo3w_copy.mv_bus.at[0]
    net.trafo3w.at[0, "mv_bus"] = trafo3w_copy.lv_bus.at[0]
    net.trafo3w.at[0, "lv_bus"] = trafo3w_copy.hv_bus.at[0]
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"trafo3w": {"connectors_swapped_3w": [0]}}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net.trafo3w = copy.deepcopy(trafo3w_copy)
    net.trafo3w.at[0, "vn_hv_kv"] *= 1.31
    net.trafo3w.at[0, "vn_mv_kv"] *= 1.31
    net.trafo3w.at[0, "vn_lv_kv"] *= 1.31
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"trafo3w": {"hv_bus": [0], "lv_bus": [0], "mv_bus": [0]}}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net.trafo3w = copy.deepcopy(trafo3w_copy)
    net.trafo3w.at[0, "vn_hv_kv"] *= 0.69
    net.trafo3w.at[0, "vn_mv_kv"] *= 0.69
    net.trafo3w.at[0, "vn_lv_kv"] *= 0.69
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"trafo3w": {"hv_bus": [0], "lv_bus": [0], "mv_bus": [0]}}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net.trafo3w = copy.deepcopy(trafo3w_copy)
    net.trafo3w.at[0, "vn_hv_kv"] *= 1.29
    net.trafo3w.at[0, "vn_mv_kv"] *= 1.29
    net.trafo3w.at[0, "vn_lv_kv"] *= 1.29
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert check_function not in diag_results

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))

    net.trafo3w = copy.deepcopy(trafo3w_copy)
    net.trafo3w.at[0, "vn_hv_kv"] *= 0.71
    net.trafo3w.at[0, "vn_mv_kv"] *= 0.71
    net.trafo3w.at[0, "vn_lv_kv"] *= 0.71
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert check_function not in diag_results

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


def test_wrong_reference_system(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "wrong_reference_system"
    diag_params = copy.deepcopy(diag_params)
    net.load.at[0, "p_mw"] = -1
    net.gen.at[0, "p_mw"] = -1
    net.sgen.at[0, "p_mw"] = -1
    diag_function = WrongReferenceSystem()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {"gens": [0], "loads": [0], "sgens": [0]}

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


def test_disconnected_elements(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "disconnected_elements"
    diag_params = copy.deepcopy(diag_params)
    net.switch.loc[[37, 38], "closed"] = False
    drop_trafos(net, [1])
    diag_function = DisconnectedElements()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    expected_disconnect = [
        {
            "buses": [33, 36, 37, 38, 39, 40, 41, 42, 43, 44],
            "lines": [6, 7, 8, 9, 11, 12, 13],
            "loads": [2, 5, 6, 7, 8, 9, 10, 11, 12],
            "sgens": [1, 2, 3, 4],
            "switches": [37, 38, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61],
            "trafos3w": [0],
        },
        {
            "buses": [45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56],
            "lines": [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
            "loads": [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
            "sgens": [5, 6, 7, 8, 9, 10],
            "switches": [62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83],
        },
    ]
    for area, expected_area in zip(diag_results[check_function], expected_disconnect):
        assert area == expected_area

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


@pytest.mark.skipif(Version(pd.__version__) > Version("3"), reason="Pandas3 does not allow setting invalid values")
def test_deviation_from_std_type(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "deviation_from_std_type"
    diag_params = copy.deepcopy(diag_params)
    net.line.r_ohm_per_km.loc[0] += 1
    net.line.x_ohm_per_km.loc[6] -= 1
    net.line.c_nf_per_km.loc[14] *= -1
    net.line.loc[21, "max_i_ka"] = "5"
    change_std_type(net, 0, element="trafo", name="160 MVA 380/110 kV")
    net.trafo.vk_percent.loc[0] *= 2
    diag_function = DeviationFromStdType()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {
        "line": {
            0: {"e_value": 1.1571, "param": "r_ohm_per_km", "std_type_in_lib": True, "std_type_value": 0.1571},
            6: {"e_value": -0.883, "param": "x_ohm_per_km", "std_type_in_lib": True, "std_type_value": 0.117},
            14: {"e_value": -264.0, "param": "c_nf_per_km", "std_type_in_lib": True, "std_type_value": 264},
            21: {"e_value": "5", "param": "max_i_ka", "std_type_in_lib": True, "std_type_value": 0.105},
        },
        "trafo": {0: {"e_value": 24.4, "param": "vk_percent", "std_type_in_lib": True, "std_type_value": 12.2}},
    }

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


def test_deviation_from_std_type_pandas3(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "deviation_from_std_type"
    diag_params = copy.deepcopy(diag_params)

    net.line.loc[0, "r_ohm_per_km"] += 1
    net.line.loc[6, "x_ohm_per_km"] -= 1
    net.line.loc[14, "c_nf_per_km"] *= -1

    change_std_type(net, 0, element="trafo", name="160 MVA 380/110 kV")

    diag_function = DeviationFromStdType()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == {
        "line": {
            0: {"e_value": 1.1571, "param": "r_ohm_per_km", "std_type_in_lib": True, "std_type_value": 0.1571},
            6: {"e_value": -0.883, "param": "x_ohm_per_km", "std_type_in_lib": True, "std_type_value": 0.117},
            14: {"e_value": -264.0, "param": "c_nf_per_km", "std_type_in_lib": True, "std_type_value": 264},
        }
    }

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


@pytest.mark.skipif(not numba_installed, reason="requires numba")
def test_numba_comparison(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "numba_comparison"
    diag_params["numba_tolerance"] = 1e-13
    diag_function = NumbaComparison()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {check_function: {}}
    for element_type in diag_results[check_function]:
        check_results = diag_results[check_function]
        for result_type in check_results[element_type]:
            for result in check_results[element_type][result_type]:
                assert result > diag_params["numba_tolerance"]

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


def test_parallel_switches(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "parallel_switches"
    diag_params = copy.deepcopy(diag_params)
    create_switch(net, 1, 2, et="b")
    create_switch(net, 13, 0, et="t", closed=False)
    create_switch(net, 13, 0, et="t")
    create_switch(net, 47, 16, et="l")
    create_switch(net, 13, 0, et="b")

    diag_function = ParallelSwitches()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}
    assert diag_results[check_function] == [[0, 88], [84, 89, 90], [66, 91]]

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


def test_missing_bus_indices(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    check_function = "missing_bus_indices"
    diag_params = copy.deepcopy(diag_params)

    net.line.at[net.line.index[0], "from_bus"] = 10000
    net.trafo.at[net.trafo.index[0], "lv_bus"] = 10001
    net.trafo3w.at[net.trafo3w.index[0], "mv_bus"] = 10002
    net.switch.at[net.switch.index[0], "bus"] = 10003
    net.switch.at[net.switch.index[0], "element"] = 10004
    net.ext_grid.at[net.ext_grid.index[0], "bus"] = 10005

    diag_function = MissingBusIndices()
    check_result = diag_function.diagnostic(net, **diag_params)
    if check_result:
        diag_results = {check_function: check_result}
    else:
        diag_results = {}

    assert diag_results[check_function] == {
        "ext_grid": [(0, "bus", 10005)],
        "line": [(0, "from_bus", 10000)],
        "switch": [(0, "bus", 10003), (0, "element", 10004)],
        "trafo": [(0, "lv_bus", 10001)],
        "trafo3w": [(0, "mv_bus", 10002)],
    }

    check_report_function(diag_function, diag_errors.get(check_function, None), diag_results.get(check_function, None))


def test_schema_validation(test_net, diag_params, diag_errors):
    net = example_simple()
    check_function = "schema_validation"
    net.line.at[net.line.index[0], "length_km"] = -1
    net.bus.at[net.bus.index[0], "vn_kv"] = -1

    diag_function = SchemaValidation()
    check_result = diag_function.diagnostic(net, **diag_params)

    assert set(check_result) == {"bus", "line"}
    assert len(check_result["bus"]) == 1
    assert "vn_kv" in str(check_result["bus"][0])
    assert len(check_result["line"]) == 1
    assert "length_km" in str(check_result["line"][0])

    check_report_function(diag_function, diag_errors.get(check_function, None), check_result)


def test_schema_validation_no_issues(diag_params):
    diag_function = SchemaValidation()

    assert diag_function.diagnostic(example_simple(), **diag_params) is None
    diag_function.report(None, None)


def test_schema_validation_groups(diag_params):
    net = example_simple()
    diag_function = SchemaValidation()

    # the sc columns are optional, so the base schema passes
    assert diag_function.diagnostic(net, **diag_params) is None
    # but requesting the sc group makes them required
    check_result = diag_function.diagnostic(net, groups_to_validate="sc", **diag_params)
    assert "ext_grid" in check_result
    assert any("s_sc_max_mva" in str(issue) for issue in check_result["ext_grid"])


def test_schema_validation_in_diagnostic(test_net):
    net = example_simple()
    net.line.at[net.line.index[0], "length_km"] = -1

    diag_results = Diagnostic().diagnose_network(net, report_style=None)

    assert "schema_validation" in diag_results


class TestRegisterFunction:
    """
    Tests for Diagnostic.register_function.

    The three parameters are optional beyond the diagnostic function itself, so that the
    examples in the docstring of Diagnostic.register_function work as written.
    """

    def test_register_with_only_function(self):
        diag = Diagnostic(add_default_functions=False)
        diag.register_function(SchemaValidation())

        assert len(diag._functions) == 1
        name, _, argument_names = diag._functions[0]
        assert name == "SchemaValidation"
        assert argument_names is None

    def test_register_with_argument_names(self):
        diag = Diagnostic(add_default_functions=False)
        diag.register_function(SchemaValidation(), [])

        name, _, argument_names = diag._functions[0]
        assert name == "SchemaValidation"
        assert argument_names == []

    def test_register_with_custom_name(self):
        diag = Diagnostic(add_default_functions=False)
        diag.register_function(SchemaValidation(), None, "my_schema_check")

        name, _, argument_names = diag._functions[0]
        assert name == "my_schema_check"
        assert argument_names is None

    def test_default_name_is_class_name(self):
        diag = Diagnostic(add_default_functions=False)
        diag.register_function(SchemaValidation(), None, None)

        assert diag._functions[0][0] == "SchemaValidation"

    def test_registered_function_runs_and_uses_name(self):
        net = example_simple()
        net.line.at[net.line.index[0], "length_km"] = -1

        diag = Diagnostic(add_default_functions=False)
        diag.register_function(SchemaValidation(), None, "my_schema_check")
        diag_results = diag.diagnose_network(net, report_style=None)

        assert "my_schema_check" in diag_results
        assert "schema_validation" not in diag_results

    def test_argument_names_none_passes_all_kwargs(self):
        net = example_simple()

        diag = Diagnostic(add_default_functions=False)
        diag.register_function(SchemaValidation())
        # groups_to_validate is only reachable because all kwargs are passed through
        diag_results = diag.diagnose_network(net, report_style=None, groups_to_validate="sc")

        assert "SchemaValidation" in diag_results

    def test_argument_names_empty_passes_no_kwargs(self):
        net = example_simple()

        diag = Diagnostic(add_default_functions=False)
        diag.register_function(SchemaValidation(), [])
        diag_results = diag.diagnose_network(net, report_style=None, groups_to_validate="sc")

        # the sc group is not requested, so a clean net reports nothing
        assert diag_results == {}

    def test_missing_required_argument_raises(self):
        diag = Diagnostic(add_default_functions=False)
        diag.register_function(NominalVoltagesMismatch(), ["nominal_voltage_tolerance"])

        with pytest.raises(ValueError, match="nominal_voltage_tolerance"):
            diag.diagnose_network(example_simple(), report_style=None)

    def test_docstring_examples_work(self):
        diag = Diagnostic(add_default_functions=False)
        diag.register_function(DeviationFromStdType(), None)
        diag.register_function(DeviationFromStdType(), None, "dev_from_std_twice")

        names = [name for name, _, _ in diag._functions]
        assert names == ["DeviationFromStdType", "dev_from_std_twice"]


def test_runpp_errors(test_net, diag_params, diag_errors):
    net = copy.deepcopy(test_net)
    net.load.p_mw *= 100
    Diagnostic().diagnose_network(net, report_style=None)


def test_check_dc_powerflow_report_without_diagnostic():
    net = example_simple()
    check = CheckDCPowerflow()
    check.report(None, None)
    check.report(net, None)


def test_disable_voltage_dependent_loads_report_without_diagnostic():
    net = example_simple()
    check = DisableVoltageDependentLoads()
    check.report(None, None)
    check.report(net, None)


def test_wrong_line_reactance_report():
    net = example_simple()
    check = WrongLineReactance()
    check.report(net, None)


def test_wrong_line_resistance_report():
    net = example_simple()
    check = WrongLineResistance()
    check.report(net, None)


def test_sub_net_problem_test_with_zones():
    net = example_simple()
    net.bus["zone"] = 0
    check = SubNetProblemTest()
    check.diagnostic(net)


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
