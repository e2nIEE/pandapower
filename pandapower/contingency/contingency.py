# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

__all__ = [
    "check_elements_within_limits",
    "get_element_limits",
    "pp_to_ls2g",
    "report_contingency_results",
    "run_contingency",
    "run_contingency_ls2g",
]

import logging
import warnings
from collections.abc import Callable
from importlib.util import find_spec

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from packaging.version import Version

from pandapower.create._utils import add_column_to_df
from pandapower.network import pandapowerNet
from pandapower.pf.transformer_thermal import TRANSFORMER_THERMAL_AVAILABLE
from pandapower.run import runpp

logger = logging.getLogger(__name__)

if find_spec("lightsim2grid"):
    import lightsim2grid

    ls2g_version = Version(lightsim2grid.__version__)
    if ls2g_version < Version("1.3.1"):
        # do not raise, otherwise this module (and with it the ls2g independent functions) becomes
        # unimportable just because an outdated lightsim2grid is installed
        logger.warning(
            f"lightsim2grid {ls2g_version} is too old for contingency analysis, version 1.3.1 or newer is "
            "required - please update lightsim2grid"
        )
        lightsim2grid_installed = False
    else:
        from lightsim2grid.algorithm import AlgorithmType as SolverType
        from lightsim2grid.contingencyAnalysis import ContingencyAnalysisCPP
        from lightsim2grid.network import LSGrid as GridModel
        from lightsim2grid.network import init_from_pandapower as init_ls2g

        lightsim2grid_installed = True
else:
    lightsim2grid_installed = False

try:
    if not lightsim2grid_installed:
        raise ImportError
    from lightsim2grid.algorithm import NR_KLU, NRSing_KLU  # noqa: F401

    KLU_solver_available = True
except ImportError:
    KLU_solver_available = False


def _ls2g_solver_types() -> tuple["SolverType", "SolverType"]:
    """
    Return the lightsim2grid algorithm types for (multiple slack, single slack) grids, preferring KLU.
    """
    suffix = "KLU" if KLU_solver_available else "SparseLU"
    return getattr(SolverType, f"NR_{suffix}"), getattr(SolverType, f"NRSing_{suffix}")


def pp_to_ls2g(net: pandapowerNet) -> "GridModel":
    """
    Try to initialize a lightsim2grid model

    Parameters:
        net: The pandapower network to use in lightsim2grid

    Returns:
        The initialized lightsim2grid model

    Raises:
        Any Exception thrown by lightsim2grid is logged and raised again.
    """
    try:
        ls2g_model = init_ls2g(net)
        return ls2g_model
    except Exception:
        logger.exception(f"Failed to create lightsim2grid model for network: {net.name}")
        raise


def run_contingency(
    net: pandapowerNet,
    nminus1_cases: dict,
    pf_options: dict | None = None,
    pf_options_nminus1: dict | None = None,
    write_to_net: bool = True,
    contingency_evaluation_function: Callable = runpp,
    **kwargs,
) -> dict:
    """
    Obtain either loading (N-0) or max. loading (N-0 and all N-1 cases), and min/max bus voltage magnitude.
    The variable `temperature_degree_celsius` can be used in addition to `loading_percent` to obtain max. temperature.
    In the returned dictionary, the variable `loading_percent` represents the loading in N-0 case,
    `max_loading_percent` and `min_loading_percent` represent highest and lowest observed `loading_percent` among all
    calculated N-1 cases. The same convention applies to `temperature_degree_celsius` when applicable.
    This function can be passed through to :func:`pandapower.timeseries.run_timeseries` as the `run_control_fct`
    argument.

    Parameters:
        net: The pandapower network
        nminus1_cases: describes all N-1 cases, e.g.
            `{"line": {"index": [1, 2, 3]}, "trafo": {"index": [0]}, "trafo3w": {"index": [1]}}`
        pf_options: options for power flow calculation in N-0 case
        pf_options_nminus1: options for power flow calculation in N-1 cases
        write_to_net: whether to write the results of contingency analysis to net (in `res_` tables).
            The results will be written for the following additional variables: table `res_bus` with columns
            `max_vm_pu`, `min_vm_pu`,
            tables `res_line`, `res_trafo`, `res_trafo3w` with columns `max_loading_percent`, `min_loading_percent`,
            `causes_overloading`, `cause_element`, `cause_index`, table `res_line` with columns
            `max_temperature_degree_celsius`, `min_temperature_degree_celsius` (if `tdpf` set to True)
            "causes_overloading": does this element, when defining the N-1 case, cause overloading of other elements?
            the overloading is defined by net.line["max_loading_percent_nminus1"] (if set) or
            net.line["max_loading_percent"]
            "cause_element": element ("line", "trafo", "trafo3w") that causes max. loading of this element
            "cause_index": index of the element ("line", "trafo", "trafo3w") that causes max. loading of this element
            If no N-1 case contributes a loading value, the cause element is ``None`` and the cause index is ``-1``.
        contingency_evaluation_function: function to use for power flow calculation, default runpp

    Returns:
        contingency results dict of arrays per element for index, min/max result
    """
    # set up the dict for results and relevant variables
    # ".get" in case the options have been set in set_user_pf_options:
    raise_errors = kwargs.get("raise_errors", False)
    if "recycle" in kwargs:
        kwargs["recycle"] = False  # so that we can be sure it doesn't happen
    if pf_options is None:
        pf_options = net.user_pf_options.get("pf_options", net.user_pf_options)
    if pf_options_nminus1 is None:
        pf_options_nminus1 = net.user_pf_options.get("pf_options_nminus1", net.user_pf_options)
    if kwargs is not None:
        # avoid duplicate passing keys to contingency_evaluation_function()
        pf_options = {key: val for key, val in pf_options.items() if key not in kwargs}
        pf_options_nminus1 = {key: val for key, val in pf_options_nminus1.items() if key not in kwargs}

    contingency_results = {
        element: {"index": net[element].index.values}
        for element in ("bus", "line", "trafo", "trafo3w")
        if len(net[element]) > 0
    }
    for element, results in contingency_results.items():
        if element == "bus":
            continue
        results.update(
            {
                "causes_overloading": np.zeros_like(net[element].index.values, dtype=bool),
                "cause_element": np.empty_like(net[element].index.values, dtype=object),
                "cause_index": np.full_like(net[element].index.values, -1, dtype=np.int64),
            }
        )
    result_variables = {
        "bus": ["vm_pu"],
        **{key: ["loading_percent"] for key in ("line", "trafo", "trafo3w") if len(net[key]) > 0},
    }
    tdpf_requested = (
        net.get("_options", {}).get("tdpf", False)
        or pf_options.get("tdpf", False)
        or pf_options_nminus1.get("tdpf", False)
    )
    if tdpf_requested:
        if len(net.line) > 0:
            result_variables["line"].append("temperature_degree_celsius")

        # transformer temperatures are post-processing results of the transformer thermal model. They
        # are produced by every solve once tdpf is on, no matter whether the input network already
        # carries the result column -- a fresh network does not, so the column cannot be used to
        # decide this before the first solve.
        if TRANSFORMER_THERMAL_AVAILABLE:
            for element in ("trafo", "trafo3w"):
                if len(net[element]) > 0:
                    result_variables[element].append("temperature_degree_celsius")

    # for n-1
    for element, val in nminus1_cases.items():
        for i in val["index"]:
            if not net[element].at[i, "in_service"]:
                continue
            net[element].at[i, "in_service"] = False
            try:
                contingency_evaluation_function(net, **pf_options_nminus1, **kwargs)
                _update_contingency_results(
                    net, contingency_results, result_variables, nminus1=True, cause_element=element, cause_index=i
                )
            except Exception as err:
                logger.error(f"{element} {i} causes {err}")
                if raise_errors:
                    raise
            finally:
                net[element].at[i, "in_service"] = True

    # for n-0
    contingency_evaluation_function(net, **pf_options, **kwargs)
    _update_contingency_results(net, contingency_results, result_variables, nminus1=False)

    if write_to_net:
        for element, element_results in contingency_results.items():
            index = element_results["index"]
            for var, val in element_results.items():
                if var == "index" or var in net[f"res_{element}"].columns.values:
                    continue
                net[f"res_{element}"].loc[index, var] = val

    return contingency_results


def run_contingency_ls2g(
    net: pandapowerNet, nminus1_cases: dict, contingency_evaluation_function: Callable = runpp, **kwargs
):
    """
    Execute contingency analysis using the lightsim2grid library. This works much faster than using
    pandapower.
    This function can be passed through to pandapower.timeseries.run_timeseries as the
    run_control_fct argument.

    .. admonition:: Limitation

        The results for branch flows are valid only for the "from_bus" of lines and
        "hv_bus" of transformers. This can lead to a small difference to the results using pandapower.
        The results are written in pandapower results tables. Make sure that the N-1 cases do not lead
        to isolated grid, otherwise results with pandapower and this function will
        be different. Reason: pandapower selects a different gen as slack if the grid becomes isolated,
        but lightsim2grid would simply return nan as results for such a contingency situation.

    .. warning:: continuous bus indices, starting from 0, are required!

    The results will written for the
    following additional variables: table res_bus with columns "max_vm_pu", "min_vm_pu",
    tables res_line, res_trafo, res_trafo3w with columns "max_loading_percent", "min_loading_percent",
    "causes_overloading", "cause_element", "cause_index", table res_line with columns "max_temperature_degree_celsius",
    "min_temperature_degree_celsius" (if "tdpf" set to True)
    "causes_overloading": does this element, when defining the N-1 case, cause overloading of other elements? the
    overloading is defined by net.line["max_loading_percent_nminus1"] (if set) or net.line["max_loading_percent"]
    "cause_element": element ("line", "trafo", "trafo3w") that causes max. loading of this element
    "cause_index": index of the element ("line", "trafo", "trafo3w") that causes max. loading of this element
    "congestion_caused_mva": overall congestion in the grid in MVA during the N-1 case due to the failure of the element

    Parameters:
        net: The pandapower network
        nminus1_cases: describes all N-1 cases, e.g. {"line": {"index": [1, 2, 3]}, "trafo": {"index": [0]}}
            Note: trafo3w is not supported
        contingency_evaluation_function: function to use for power flow calculation, default runpp
            (but only relevant for N-0 case)
    """
    if not lightsim2grid_installed:
        raise UserWarning(
            "lightsim2grid package not installed. "
            "Install lightsim2grid e.g. by running 'pip install lightsim2grid' in command prompt."
        )
    add_column_to_df(net, "gen", "min_q_mvar")
    add_column_to_df(net, "gen", "max_q_mvar")
    # check for continuous bus index starting with 0:
    n_bus = len(net.bus)
    last_bus = net.bus.index[-1]
    if net.bus.index[0] != 0 or last_bus != n_bus - 1 or sum(net.bus.index) != last_bus * n_bus / 2:
        raise UserWarning("bus index must be continuous and start with 0 (use pandapower.create_continuous_bus_index)")
    contingency_evaluation_function(net, **kwargs)

    tct2w_flag = False
    tct2w, tct2w_tap_pos, tct2w_shift_degree = None, None, None
    tct3w_flag = False
    tct3w, tct3w_tap_pos, tct3w_shift_degree = None, None, None
    if "tap_changer_type" in net.trafo.columns and np.any(net.trafo.tap_changer_type == "Ideal"):
        tct2w_flag = True
        tct2w, tct2w_tap_pos, tct2w_shift_degree = _convert_trafo_phase_shifter(net, "trafo")
    if "tap_changer_type" in net.trafo3w.columns and np.any(net.trafo3w.tap_changer_type == "Ideal"):
        tct3w_flag = True
        tct3w, tct3w_tap_pos, tct3w_shift_degree = _convert_trafo_phase_shifter(net, "trafo3w")

    # setting "slack" back-and-forth is due to the difference in interpretation of generators as "distributed slack"
    distributed_slack = net._options.get("distributed_slack", False)
    if distributed_slack:
        slack_backup = net.gen.slack.copy()
        net.gen.loc[net.gen.slack_weight != 0, "slack"] = True
        msg = (
            "LightSim cannot handle multiple slack bus at the moment. Only the first "
            "slack bus of pandapower will be used."
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", msg)
            lightsim_grid_model = pp_to_ls2g(net)
        net.gen["slack"] = slack_backup
    else:
        lightsim_grid_model = pp_to_ls2g(net)
    solver_multi_slack, solver_single_slack = _ls2g_solver_types()
    solver_type = solver_multi_slack if distributed_slack else solver_single_slack

    if tct2w_flag:
        net.trafo["tap_changer_type"] = tct2w
        net.trafo["tap_pos"] = tct2w_tap_pos
        net.trafo["shift_degree"] = tct2w_shift_degree
    if tct3w_flag:
        net.trafo3w["tap_changer_type"] = tct3w
        net.trafo3w["tap_pos"] = tct3w_tap_pos
        net.trafo3w["shift_degree"] = tct3w_shift_degree

    n_lines = len(net.line)
    n_lines_cases = len(nminus1_cases.get("line", {}).get("index", []))
    n_trafos = len(net.trafo)
    n_trafos_cases = len(nminus1_cases.get("trafo", {}).get("index", []))

    # todo: add option for DC power flow
    s = ContingencyAnalysisCPP(lightsim_grid_model)
    s.change_solver(solver_type)

    map_index = {}
    for element, values in nminus1_cases.items():
        index = np.array(_get_iloc_index(net[element].index.values, values["index"]), dtype=np.int64)
        map_index[element] = index.copy()  # copy() because += n_lines happens later
        if element == "trafo3w":
            raise NotImplementedError("trafo3w not implemented for lightsim2grid contingency analysis")
        elif element == "trafo":
            index += n_lines
        s.add_multiple_n1(index)

    # s.add_multiple_n1(net.line.index.values.astype(int))
    v_init = net._ppc["internal"]["V"]  # type: ignore[index]
    s.compute(v_init, net._options["max_iteration"], net._options["tolerance"])
    v_res = s.get_voltages()
    s.compute_flows()
    kamps_all = s.get_flows()

    vm_pu = np.abs(v_res)
    net.res_bus["max_vm_pu"] = np.nanmax(vm_pu, axis=0)
    net.res_bus["min_vm_pu"] = np.nanmin(vm_pu, axis=0)

    max_i_ka_limit_all = np.r_[
        net.line.max_i_ka.values, net.trafo.sn_mva.values / (net.trafo.vn_hv_kv.values * np.sqrt(3))
    ]
    max_loading_limit_all = np.r_[
        net.line["max_loading_percent_nminus1"]
        if "max_loading_percent_nminus1" in net.line.columns
        else net.line["max_loading_percent"]
        if n_lines > 0
        else [],
        net.trafo["max_loading_percent_nminus1"]
        if "max_loading_percent_nminus1" in net.trafo.columns
        else net.trafo["max_loading_percent"]
        if n_trafos > 0
        else [],
    ]
    voltage_all: NDArray = np.r_[
        net.bus.loc[net.line.from_bus, "vn_kv"].tolist() if n_lines > 0 else [],
        net.trafo.vn_hv_kv if n_trafos > 0 else [],
    ]
    flows_all_mva = np.nan_to_num(kamps_all * voltage_all * np.sqrt(3))
    flows_limit_all = np.nan_to_num(max_loading_limit_all / 100 * max_i_ka_limit_all * voltage_all * np.sqrt(3))

    big_number = 1e6
    for element in ("line", "trafo"):
        if len(net[element]) == 0:
            continue
        if element == "line":
            kamps_element = kamps_all[:, 0:n_lines]
            kamps_element_cause = kamps_all[0:n_lines_cases, :]
            flows_element_mva = flows_all_mva[0:n_lines_cases, :]
            max_i_ka_limit = max_i_ka_limit_all[0:n_lines]
        else:
            kamps_element = kamps_all[:, n_lines : n_lines + n_trafos]
            kamps_element_cause = kamps_all[n_lines_cases : n_lines_cases + n_trafos_cases, :]
            flows_element_mva = flows_all_mva[n_lines_cases : n_lines_cases + n_trafos_cases, :]
            max_i_ka_limit = max_i_ka_limit_all[n_lines : n_lines + n_trafos]
        # max_i_ka = np.nanmax(kamps_line, where=~np.isnan(kamps_line), axis=0, initial=0)
        cause_index = np.nanargmax(kamps_element, axis=0)
        cause_element = np.where(cause_index < n_lines_cases, "line", "trafo")
        max_i_ka = np.nanmax(kamps_element, axis=0)
        net[f"res_{element}"]["max_loading_percent"] = max_i_ka / max_i_ka_limit * 100
        min_i_ka = np.nanmin(
            kamps_element, axis=0, where=kamps_element != 0, initial=big_number
        )  # this is quite daring tbh
        min_i_ka[min_i_ka == big_number] = 0
        # min_i_ka = np.nanmin(kamps_line, axis=0)
        net[f"res_{element}"]["min_loading_percent"] = min_i_ka / max_i_ka_limit * 100
        causes_overloading = np.any(kamps_element_cause > max_loading_limit_all * max_i_ka_limit_all / 100, axis=1)
        net[f"res_{element}"]["causes_overloading"] = False
        if element in nminus1_cases:
            # order of n-1 cases is always sorted, so "vertical" sorting is different than "horizontal"
            net[f"res_{element}"].loc[net[element].index.values[np.sort(map_index[element])], "causes_overloading"] = (
                causes_overloading
            )
        cause_mask = cause_element == "line"
        if "line" in map_index:
            cause_index[cause_mask] = net.line.index.values[np.sort(map_index["line"])[cause_index[cause_mask]]]
        if "trafo" in map_index:
            cause_index[~cause_mask] = net.trafo.index.values[
                np.sort(map_index["trafo"])[cause_index[~cause_mask] - n_lines_cases]
            ]
        net[f"res_{element}"]["cause_index"] = cause_index
        net[f"res_{element}"]["cause_element"] = cause_element

        congestion_mva = flows_element_mva - flows_limit_all
        congestion_mva = np.where(congestion_mva < 0, 0, congestion_mva)
        congestion_caused = congestion_mva.sum(axis=1)
        if element in nminus1_cases:
            # order of n-1 cases is always sorted, so "vertical" sorting is different than "horizontal"
            net[f"res_{element}"].loc[
                net[element].index.values[np.sort(map_index[element])], "congestion_caused_mva"
            ] = congestion_caused


def _convert_trafo_phase_shifter(net: pandapowerNet, trafotable="trafo"):
    """
    Moves tap_step_degree values for ideal phase shifters (tap_changer_type "Ideal") to the shift_degree values.
    """
    tap_changer = net[trafotable]["tap_changer_type"].values.copy()
    shift_degree = net[trafotable].shift_degree.values.copy()

    tap_pos = net[trafotable].tap_pos.values
    tap_neutral = net[trafotable].tap_neutral.values
    tap_diff = tap_pos - tap_neutral
    tap_step_degree = net[trafotable].tap_step_degree.values.copy()
    direction = np.where(net[trafotable].tap_side.values == "lv", -1, 1)

    ideal = tap_changer == "Ideal"
    net.trafo.loc[ideal, "shift_degree"] += direction[ideal] * tap_diff[ideal] * tap_step_degree[ideal]
    net[trafotable]["tap_changer_type"] = None

    net[trafotable]["tap_pos"] = 0

    return tap_changer, tap_pos, shift_degree


def _update_contingency_results(
    net, contingency_results, result_variables, nminus1, cause_element=None, cause_index=None
):
    for element, vars in result_variables.items():
        for var in vars:
            res_table = net[f"res_{element}"]
            if var not in res_table.columns:
                # e.g. the transformer temperature when no transformer took part in this solve
                continue
            val = res_table[var].values
            if nminus1:
                valid = net[element]["in_service"].values & ~np.isnan(val)
                if var == "loading_percent":
                    s = (
                        "max_loading_percent_nminus1"
                        if "max_loading_percent_nminus1" in net[element].columns
                        else "max_loading_percent"
                    )
                    loading_limit = net[element].loc[contingency_results[element]["index"], s].values
                    cause_mask = val > loading_limit
                    if np.any(cause_mask):
                        contingency_results[cause_element]["causes_overloading"][
                            contingency_results[cause_element]["index"] == cause_index
                        ] = True
                    previous_max = contingency_results[element].get("max_loading_percent")
                    max_mask = (
                        valid if previous_max is None else valid & (np.isnan(previous_max) | (val > previous_max))
                    )
                    if np.any(max_mask):
                        contingency_results[element]["cause_index"][max_mask] = cause_index
                        contingency_results[element]["cause_element"][max_mask] = cause_element
                for func, min_max in ((np.fmax, "max"), (np.fmin, "min")):
                    key = f"{min_max}_{var}"
                    func(
                        val,
                        contingency_results[element].setdefault(key, np.full_like(val, np.nan, dtype=np.float64)),
                        out=contingency_results[element][key],
                        where=valid,
                    )
            else:
                contingency_results[element][var] = val


def get_element_limits(net: pandapowerNet) -> dict:
    """
    Construct the dictionary of element limits

    Parameters:
        net: the pandapower network

    Returns:
        element limits
    """
    element_limits = {}
    if "max_vm_pu" in net.bus and "min_vm_pu" in net.bus:
        fill_val = np.full_like(net.bus.index, np.nan, np.float64)
        bus_index = net.bus.loc[
            ~pd.isnull(net.bus.get("max_vm_pu", fill_val)) & ~pd.isnull(net.bus.get("min_vm_pu", fill_val))
        ].index.values
        if len(bus_index) != 0:
            element_limits.update(
                {
                    "bus": {
                        "index": bus_index,
                        "max_limit": net.bus.loc[bus_index, "max_vm_pu"].values,
                        "min_limit": net.bus.loc[bus_index, "min_vm_pu"].values,
                        "max_limit_nminus1": net.bus.loc[bus_index, "max_vm_nminus1_pu"].values
                        if "max_vm_nminus1_pu" in net.bus.columns
                        else net.bus.loc[bus_index, "max_vm_pu"].values,
                        "min_limit_nminus1": net.bus.loc[bus_index, "min_vm_nminus1_pu"].values
                        if "min_vm_nminus1_pu" in net.bus.columns
                        else net.bus.loc[bus_index, "min_vm_pu"].values,
                    }
                }
            )

    for element in ("line", "trafo", "trafo3w"):
        if net[element].empty or (
            "max_loading_percent" not in net[element] and "max_temperature_degree_celsius" not in net[element]
        ):
            continue

        fill_val = np.full_like(net[element].index, np.nan, np.float64)
        element_index = (
            net[element]
            .loc[
                ~pd.isnull(net[element].get("max_loading_percent", fill_val))
                | ~pd.isnull(net[element].get("max_temperature_degree_celsius", fill_val))
            ]
            .index.values
        )
        if len(element_index) == 0:
            continue

        d = {element: {"index": element_index}}

        if "max_loading_percent" in net[element].columns:
            # run_contingency uses "max_loading_percent_nminus1"; the older spelling is kept as a fallback
            nminus1_col = next(
                (
                    c
                    for c in ("max_loading_percent_nminus1", "max_loading_nminus1_percent")
                    if c in net[element].columns
                ),
                "max_loading_percent",
            )
            nminus1_limit = net[element].loc[element_index, nminus1_col].values
            d[element].update(
                {
                    "max_limit": net[element].loc[element_index, "max_loading_percent"].values,
                    "min_limit": -net[element].loc[element_index, "max_loading_percent"].values,
                    "max_limit_nminus1": nminus1_limit,
                    "min_limit_nminus1": -nminus1_limit,
                }
            )

        if element == "line" and "max_temperature_degree_celsius" in net[element].columns:
            col = "max_temperature_degree_celsius"
            d[element].update(
                {
                    "max_temperature_degree_celsius": net.line.loc[element_index, col].values,
                    "min_temperature_degree_celsius": -net.line.loc[element_index, col].values,
                }
            )

        element_limits.update(d)
    return element_limits


def _get_constrained_results(element: str, limit: dict, contingency_results: dict) -> tuple[dict, NDArray[np.intp]]:
    """
    Get the contingency results of an element type and the positions of its constrained elements in these results

    Parameters:
        element: the element type, e.g. "line"
        limit: the extracted limits of the element type, see :func:`get_element_limits`
        contingency_results: the contingency results, see :func:`run_contingency`

    Returns:
        the contingency results of the element type and the position of each index of limit["index"] in them

    Raises:
        ValueError: if the results of the element type or of constrained elements are missing
    """
    if element not in contingency_results:
        raise ValueError(f"Missing contingency results for constrained {element} elements")
    results = contingency_results[element]
    positions = pd.Index(results["index"]).get_indexer(limit["index"])
    missing = positions < 0
    if np.any(missing):
        raise ValueError(
            f"Missing contingency results for constrained {element} elements with index "
            f"{np.asarray(limit['index'])[missing].tolist()}"
        )
    return results, positions


def check_elements_within_limits(
    element_limits: dict,
    contingency_results: dict,
    nminus1: bool = False,
    branch_tol: float = 1e-3,
    bus_tol: float = 1e-6,
):
    """
    Check if the indexed elements with extracted constraints are within limits.

    Elements without extracted constraints are not checked. Missing constrained elements or result groups raise
    ValueError.

    Parameters:
        element_limits:
        contingency_results:
        nminus1:
        branch_tol: tolerance of the limit violation check for branch limits
        bus_tol: tolerance of the limit violation check for bus limits

    Returns:
        bool: True if all within limits (no violations), False if any limits violated

    Raises:
        ValueError: if a constraint is missing
    """
    for element, limit in element_limits.items():
        values, positions = _get_constrained_results(element, limit, contingency_results)
        if "max_temperature_degree_celsius" in limit and "temperature_degree_celsius" in values:
            if np.any(
                values["temperature_degree_celsius"][positions] > limit["max_temperature_degree_celsius"] + branch_tol
            ):
                return False
            if nminus1 and np.any(
                values["max_temperature_degree_celsius"][positions]
                > limit["max_temperature_degree_celsius"] + branch_tol
            ):
                return False
        if "max_limit" not in limit:
            continue
        if element == "bus":
            if np.any(values["vm_pu"][positions] > limit["max_limit"] + bus_tol) or np.any(
                values["vm_pu"][positions] < limit["min_limit"] - bus_tol
            ):
                return False
            if nminus1 and (
                np.any(values["max_vm_pu"][positions] > limit["max_limit_nminus1"] + bus_tol)
                or np.any(values["min_vm_pu"][positions] < limit["min_limit_nminus1"] - bus_tol)
            ):
                return False
            continue
        if np.any(values["loading_percent"][positions] > limit["max_limit"] + branch_tol):
            return False
        if nminus1 and np.any(values["max_loading_percent"][positions] > limit["max_limit_nminus1"] + branch_tol):
            return False
    return True


def _get_sub_index(index, sub_index):
    lookup_index = np.zeros(index.max() + 1, dtype=np.int64)
    lookup_index[index] = np.arange(len(index), dtype=np.int64)
    return lookup_index[sub_index]


def _get_iloc_index(index, sub_index):
    # index_dict = {k: i for i, k in enumerate(index)}
    # return np.array([index_dict[i] for i in sub_index], dtype=np.int64)
    # should be the same:
    continuous_index = np.arange(len(index), dtype=np.int64)
    return continuous_index[_get_sub_index(index, sub_index)]


def _log_violation(element, var, val, limit_index, mask):
    if np.any(mask):
        s = " (N-1)" if "max" in var else ""
        with np.printoptions(precision=3, suppress=True):
            logger.info(f"{element}: {var}{s} violation at index {limit_index[mask]} ({val[mask]})")


def report_contingency_results(
    element_limits: dict, contingency_results: dict, branch_tol: float = 1e-3, bus_tol: float = 1e-6
):
    """
    Print log messages for elements with violations of limits

    The limits are applied as in :func:`check_elements_within_limits`: only elements with extracted constraints are
    reported, matched to the contingency results by their index, and temperatures are compared with the maximum
    temperature limits, not with the loading limits.

    Parameters:
        element_limits:
        contingency_results:
        branch_tol: tolerance for branch results
        bus_tol: tolerance for bus results

    Raises:
        ValueError: if the results of constrained elements are missing
    """
    for element, limit in element_limits.items():
        results, positions = _get_constrained_results(element, limit, contingency_results)
        tol = bus_tol if element == "bus" else branch_tol
        for var, val in results.items():
            if var == "index" or "cause" in var:
                continue
            if "temperature" in var:
                # as in check_elements_within_limits, temperatures only have an upper limit: the
                # min_temperature_degree_celsius of get_element_limits is the negated maximum
                max_key, min_key = "max_temperature_degree_celsius", None
            elif var.startswith(("max_", "min_")):  # extreme values of the N-1 cases
                max_key, min_key = "max_limit_nminus1", "min_limit_nminus1"
            else:
                max_key, min_key = "max_limit", "min_limit"
            constrained_val = val[positions]
            if not var.startswith("min_") and max_key in limit:
                mask = constrained_val > limit[max_key] + tol
                _log_violation(element, var, constrained_val, limit["index"], mask)
            if not var.startswith("max_") and min_key in limit:
                mask = constrained_val < limit[min_key] - tol
                _log_violation(element, var, constrained_val, limit["index"], mask)
