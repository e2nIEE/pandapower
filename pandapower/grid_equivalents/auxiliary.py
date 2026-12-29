# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

__all__ = [
    "adaptation_phase_shifter",
    "add_ext_grids_to_boundaries",
    "build_ppc_and_Ybus",
    "calc_zpbn_parameters",
    "drop_and_edit_cost_functions",
    "drop_assist_elms_by_creating_ext_net",
    "drop_internal_branch_elements",
    "ensure_origin_id",
    "get_boundary_vp",
    "match_cost_functions_and_eq_net",
    "replace_motor_by_load",
]

import logging
import os
import uuid
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from pandapower.auxiliary import (
    LoadflowNotConverged,
    _add_dcline_gens,
    _init_runpp_options,
    pandapowerNet,
)
from pandapower.create import (
    create_buses,
    create_ext_grid,
    create_impedance,
    create_load,
    create_transformer_from_parameters,
)
from pandapower.diagnostic.diagnostic_helpers import diagnostic
from pandapower.file_io import to_json
from pandapower.pd2ppc import _pd2ppc
from pandapower.pf.ppci_variables import _get_pf_variables_from_ppci
from pandapower.pf.run_newton_raphson_pf import _get_numba_functions, _get_Y_bus
from pandapower.run import _passed_runpp_parameters, runpp
from pandapower.toolbox.element_selection import branch_element_bus_dict, get_connected_elements_dict, pp_elements
from pandapower.toolbox.grid_modification import (
    drop_controllers_at_buses,
    drop_lines,
    drop_measurements_at_elements,
    drop_trafos,
)

logger = logging.getLogger(__name__)
home = str(Path.home())
desktop = os.path.join(home, "Desktop")
impedance_columns = ["from_bus", "to_bus", "rft_pu", "xft_pu", "rtf_pu", "xtf_pu", "gf_pu", "bf_pu", "gt_pu", "bt_pu"]


def _runpp_except_voltage_angles(net: pandapowerNet, **kwargs) -> pandapowerNet:
    if "calculate_voltage_angles" not in kwargs or not kwargs["calculate_voltage_angles"]:
        runpp(net, **kwargs)
    else:
        try:
            runpp(net, **kwargs)
        except LoadflowNotConverged:
            kwargs1 = deepcopy(kwargs)
            kwargs1["calculate_voltage_angles"] = False
            runpp(net, **kwargs1)
            logger.warning(
                "In grid equivalent generation, the power flow did converge only without calculate_voltage_angles."
            )
    return net


def add_ext_grids_to_boundaries(
    net: pandapowerNet,
    boundary_buses,
    adapt_va_degree=False,
    runpp_fct=_runpp_except_voltage_angles,
    calc_volt_angles=True,
    allow_net_change_for_convergence=False,
    **kwargs,
):
    """
    adds ext_grids for the given network. If the bus results are
    available, ext_grids are created according to the given bus results;
    otherwise, ext_grids are created with vm_pu=1 and va_degreee=0
    """
    orig_slack_gens = net.gen.index[net.gen.slack]
    buses_to_add_ext_grids: set[int] = (
        set(boundary_buses)
        - set(net.ext_grid.bus[net.ext_grid.in_service])
        - set(net.gen.bus[net.gen.in_service & net.gen.slack])
    )
    res_buses: set[int] = (
        set(net.res_bus.index[~net.res_bus[["vm_pu", "va_degree"]].isnull().any(axis=1)]) if "res_bus" in net else set()
    )
    btaegwr = list(buses_to_add_ext_grids & res_buses)
    add_eg = []
    vms = pd.Series(data=1.0, index=list(buses_to_add_ext_grids))
    vas = pd.Series(data=0.0, index=list(buses_to_add_ext_grids))
    if "res_bus" in net:
        vms.loc[btaegwr] = net.res_bus.vm_pu.loc[btaegwr]
        # different vm_pu setpoints at same buses
        vas.loc[btaegwr] = net.res_bus.va_degree.loc[btaegwr]

    vms.loc[pd.Index(net.gen.bus.loc[net.gen.in_service]).intersection(vms.index)] = net.gen.vm_pu.loc[
        net.gen.in_service & net.gen.bus.isin(vms.index) & ~net.gen.bus.duplicated()
    ].values  # avoid
    for ext_bus, vm, va in zip(buses_to_add_ext_grids, vms, vas):
        add_eg += [create_ext_grid(net, ext_bus, vm, va, name="assist_ext_grid")]
        (new_bus,) = create_buses(net, 1, net.bus.vn_kv[ext_bus], name="assist_bus")
        create_impedance(net, ext_bus, new_bus, 1e6, 1e6, net.sn_mva, name="assist_impedance")

    # works fine if there is only one slack in net:
    if adapt_va_degree and net.gen.slack.any() and net.ext_grid.shape[0]:
        slack_buses = net.gen.bus.loc[net.gen.slack]
        net.gen.slack = False
        try:
            runpp_fct(net, calculate_voltage_angles=calc_volt_angles, max_iteration=100, **kwargs)
        except LoadflowNotConverged as e:
            if allow_net_change_for_convergence:
                # --- various fix trials

                # --- trail 1 -> massive change of data (switch sign of impedances)
                imp_neg = net.impedance.index[(net.impedance.xft_pu < 0)]
                imp_neg = net.impedance[["xft_pu"]].loc[imp_neg].sort_values("xft_pu").index
                for no, idx in enumerate(imp_neg):
                    net.impedance.loc[idx, ["rft_pu", "rtf_pu", "xft_pu", "xtf_pu"]] *= -1
                    try:
                        runpp_fct(net, calculate_voltage_angles=True, max_iteration=100, **kwargs)
                        logger.warning(
                            f"The sign of these impedances were changed to enable a power flow: {imp_neg[:no]}"
                        )
                        break
                    except LoadflowNotConverged:
                        pass

                if not net.converged:
                    net.impedance.loc[imp_neg, ["rft_pu", "rtf_pu", "xft_pu", "xtf_pu"]] *= -1

                    # --- trail 2 -> increase impedance values to avoid close to zero values
                    changes = False
                    for col in ["xtf_pu", "xft_pu"]:
                        is2small = net.impedance[col].abs() < 5e-6
                        changes |= is2small.any()
                        sign = np.sign(net.impedance[col].values[is2small])
                        net.impedance[col].loc[is2small] = sign * 5e-6
                    if changes:
                        try:
                            runpp_fct(net, calculate_voltage_angles=calc_volt_angles, max_iteration=100, **kwargs)
                            logger.warning(
                                f"Reactances of these impedances has been increased to enable a power flow: {is2small}"
                            )
                        except LoadflowNotConverged as e:
                            diag = diagnostic(net)
                            print(net)
                            print(diag.keys())
                            to_json(net, os.path.join(desktop, "diverged_net.json"))
                            raise LoadflowNotConverged(e)
                    else:
                        diag = diagnostic(net)
                        print(net)
                        print(diag.keys())
                        to_json(net, os.path.join(desktop, "diverged_net.json"))
                        raise LoadflowNotConverged(e)
            else:
                raise LoadflowNotConverged(e)

        va = net.res_bus.va_degree.loc[slack_buses]
        va_ave = va.sum() / va.shape[0]
        net.ext_grid.va_degree.loc[add_eg] -= va_ave
        runpp_fct(net, calculate_voltage_angles=calc_volt_angles, max_iteration=100, **kwargs)
    return orig_slack_gens


def drop_internal_branch_elements(net: pandapowerNet, internal_buses, branch_elements=None):
    """
    This function drops all branch elements which have 'internal_buses' connected at all sides of
    the branch element (e.g. for lines at 'from_bus' and 'to_bus').
    """
    bebd = branch_element_bus_dict()
    if branch_elements is not None:
        bebd = {elm: bus_types for elm, bus_types in bebd.items() if elm in branch_elements}
    for elm, bus_types in bebd.items():
        n_elms = net[elm].shape[0]
        if n_elms:
            should_be_dropped = np.ones((n_elms,), dtype=bool)
            for bus_type in bus_types:
                should_be_dropped &= net[elm][bus_type].isin(internal_buses)
            idx_to_drop = net[elm].index[should_be_dropped]
            if elm == "line":
                drop_lines(net, idx_to_drop)
            elif "trafo" in elm:
                drop_trafos(net, idx_to_drop, table=elm)
            else:
                net[elm] = net[elm].drop(idx_to_drop)


def calc_zpbn_parameters(
    net: pandapowerNet,
    boundary_buses: list,
    all_external_buses: list,
    slack_as: str = "gen",
    existing_shift_degree: bool = False,
):
    """
    The function calculates the parameters for zero power balance network

    Parameters:
        net:
        boundary_buses:
        all_external_buses:
        slack_as:
        existing_shift_degree

    Returns:
        Z: impedance between essential buses and new buses
        v: voltage at new buses
    """
    #    runpp_fct(net, calculate_voltage_angles=True)
    be_buses = boundary_buses + all_external_buses
    if ((net.trafo.hv_bus.isin(be_buses)) & (net.trafo.shift_degree != 0)).any() or (
        (net.trafo3w.hv_bus.isin(be_buses)) & ((net.trafo3w.shift_mv_degree != 0) | (net.trafo3w.shift_lv_degree != 0))
    ).any():
        existing_shift_degree = True
        logger.info("Transformers with non-zero shift-degree are existed, they could cause small inaccuracy.")
    # create dataframe to collect the current injections of the external area
    nb_ext_buses = len(all_external_buses)
    S = pd.DataFrame(np.zeros((nb_ext_buses, 15)), dtype=complex)
    S.columns = [
        "ext_bus",
        "v_m",
        "v_cpx",
        "gen_integrated",
        "gen_separate",
        "load_integrated",
        "load_separate",
        "sgen_integrated",
        "sgen_separate",
        "sn_load_separate",
        "sn_load_integrated",
        "sn_sgen_separate",
        "sn_sgen_integrated",
        "sn_gen_separate",
        "sn_gen_integrated",
    ]

    k, ind = 0, 0

    for i in all_external_buses:
        for ele in ["load", "sgen", "gen", "ext_grid"]:
            if i in net[ele].bus.values and net[ele].in_service[net[ele].bus == i].values.any():
                res_ele = f"res_{ele}"
                power = ele if ele != "ext_grid" else slack_as
                sign = -1 if ele == "load" else 1
                ind = list(net[ele].index[net[ele].bus == i].values)
                # act. values --> ref. values:
                S.loc[k, f"{power}_separate"] += (
                    sum(net[res_ele].p_mw[ind].values * sign) / net.sn_mva
                    + sum(net[res_ele].q_mvar[ind].values * sign) / net.sn_mva * 1j
                )
                ele_sn_mva = float("nan") if "sn_mva" not in net[ele].columns else sum(net[ele].loc[ind, "sn_mva"])
                S.loc[k, f"sn_{power}_separate"] = ele_sn_mva + 1j * 0 if ele != "ext_grid" else 1e6 + 1j * 0
                S[f"{power}_integrated"] += S.loc[k, f"{power}_separate"]
                S[f"sn_{power}_integrated"] += S.loc[k, f"sn_{power}_separate"]
        S.loc[k, "ext_bus"] = all_external_buses[k]
        S.loc[k, "v_m"] = net.res_bus.vm_pu[i]
        S.loc[k, "v_cpx"] = S.v_m[k] * np.exp(1j * net.res_bus.va_degree[i] * np.pi / 180)
        k = k + 1

    # create dataframe to calculate the impedance of the ZPBN-network
    Y = pd.DataFrame(np.zeros((nb_ext_buses, 10)), dtype=complex)
    Y.columns = [
        "ext_bus",
        "load_ground",
        "load_integrated_total",
        "load_separate_total",
        "gen_ground",
        "gen_integrated_total",
        "gen_separate_total",
        "sgen_ground",
        "sgen_integrated_total",
        "sgen_separate_total",
    ]
    v = pd.DataFrame(dtype=complex)
    Y.ext_bus, v["ext_bus"] = all_external_buses, all_external_buses  # type: ignore[attr-defined]

    for elm in ["load", "gen", "sgen"]:
        if existing_shift_degree:
            Y[elm + "_ground"] = (S[elm + "_separate"].values / S.v_cpx.values).conjugate() / S.v_cpx.values  # type: ignore[operator]
        else:
            Y[elm + "_ground"] = S[elm + "_separate"].values.conjugate() / np.square(S.v_m)  # type: ignore[union-attr]
        I_elm_integrated_total = sum((S[elm + "_separate"].values / S.v_cpx.values).conjugate())  # type: ignore[operator]
        if I_elm_integrated_total == 0:
            Y[elm + "_integrated_total"] = float("nan")
        else:
            vm_elm_integrated_total = S[elm + "_integrated"][0] / I_elm_integrated_total.conjugate()
            if existing_shift_degree:
                Y[elm + "_integrated_total"] = (
                    -S[elm + "_integrated"][0] / vm_elm_integrated_total
                ).conjugate() / vm_elm_integrated_total
            else:
                Y[elm + "_integrated_total"] = -S[elm + "_integrated"][0].conjugate() / np.square(
                    abs(vm_elm_integrated_total)
                )
        Y[elm + "_separate_total"] = -Y[elm + "_ground"]
        if elm == "gen" and any(S.gen_separate):
            v["gen_integrated_vm_total"] = abs(vm_elm_integrated_total)
            v["gen_separate_vm_total"] = S.v_m

    Z = -1 / Y
    Z.ext_bus = all_external_buses  # type: ignore[attr-defined]

    # determine original external bus limits
    limits = pd.DataFrame([], index=range(nb_ext_buses), columns=["min_vm_pu", "max_vm_pu", "ext_bus"])
    for limit in ["min_vm_pu", "max_vm_pu"]:
        if limit in net.bus.columns:
            limits[limit] = net.bus[limit].loc[all_external_buses].values
    limits["ext_bus"] = all_external_buses

    return Z, S, v, limits


def _ensure_unique_boundary_bus_names(net: pandapowerNet, boundary_buses):
    """This function ad a unique name to each boundary bus. The original
    boundary bus names are retained.
    """
    assert "name_equivalent" not in net.bus.columns.tolist()
    net.bus["name_equivalent"] = "uuid"
    net.bus.loc[boundary_buses, "name_equivalent"] = ["Boundary bus " + str(uuid.uuid1()) for _ in boundary_buses]


def drop_assist_elms_by_creating_ext_net(net: pandapowerNet, elms=None):
    """
    This function drops the assist elements by creating external nets.
    """
    if elms is None:
        elms = ["ext_grid", "bus", "impedance"]
    for elm in elms:
        if "name" in net[elm].columns:
            names = net[elm].name.str.contains("assist_" + elm, na=False, regex=False)
        else:
            names = pd.Series(False, index=net[elm].index)
        target_elm_idx = net[elm].index[names]
        net[elm] = net[elm].drop(target_elm_idx)
        if f"res_{elm}" in net and net["res_" + elm].shape[0]:
            res_target_elm_idx = net["res_" + elm].index.intersection(target_elm_idx)
            net["res_" + elm] = net["res_" + elm].drop(res_target_elm_idx)

    if "name_equivalent" in net.bus.columns.tolist():
        net.bus = net.bus.drop(columns=["name_equivalent"])


def build_ppc_and_Ybus(net: pandapowerNet):
    """This function build ppc and gets the Ybus of given network without
    runing power flow calculation
    """
    loc = locals()
    loc["kwargs"] = {}
    _init_runpp_options(
        net,
        algorithm="nr",
        calculate_voltage_angles="auto",
        init="auto",
        max_iteration="auto",
        tolerance=1e-8,
        trafo_model="t",
        trafo_loading="current",
        enforce_p_lims=False,
        enforce_q_lims=False,
        check_connectivity=True,
        voltage_depend_loads=True,
        consider_line_temperature=False,
        passed_parameters=_passed_runpp_parameters(loc),
    )

    ppc, ppci = _pd2ppc(net)
    net["_ppc"] = ppc
    makeYbus, pfsoln = _get_numba_functions(ppci, net["_options"])
    baseMVA, bus, gen, branch, *_, V0, ref_gens = _get_pf_variables_from_ppci(ppci)
    _, Ybus, _, _ = _get_Y_bus(ppci, net["_options"], makeYbus, baseMVA, bus, branch)

    net._ppc["internal"]["Ybus"] = Ybus


def drop_measurements_and_controllers(net: pandapowerNet, buses):
    """This function drops the measurements of the given buses.
    Also, the related controller parameters will be removed."""
    # --- dropping measurements
    if len(net.measurement):
        drop_measurements_at_elements(net, "bus", idx=buses)
        lines = net.line.index[(net.line.from_bus.isin(buses)) & (net.line.from_bus.isin(buses))]
        drop_measurements_at_elements(net, "line", idx=lines)
        trafos = net.trafo3w.index[
            (net.trafo3w.hv_bus.isin(buses)) & (net.trafo3w.mv_bus.isin(buses)) & (net.trafo3w.lv_bus.isin(buses))
        ]
        drop_measurements_at_elements(net, "trafo", idx=trafos)
        trafo3ws = net.trafo3w.index[
            (net.trafo3w.hv_bus.isin(buses)) & (net.trafo3w.mv_bus.isin(buses)) & (net.trafo3w.lv_bus.isin(buses))
        ]
        drop_measurements_at_elements(net, "trafo3w", idx=trafo3ws)

    # --- dropping controller
    drop_controllers_at_buses(net, buses)


def ensure_origin_id(net: pandapowerNet, elms=None):
    """
    Ensures completely filled column 'origin_id' in every pp element.
    """
    if elms is None:
        elms = pp_elements()

    for elm in elms:
        if "origin_id" not in net[elm].columns:
            net[elm]["origin_id"] = pd.Series([None] * net[elm].shape[0], dtype=object)
        idxs = net[elm].index[net[elm].origin_id.isnull()]
        net[elm].loc[idxs, "origin_id"] = [f"{elm}_{idx}_{uuid.uuid4()!s}" for idx in idxs]


def drop_and_edit_cost_functions(net: pandapowerNet, buses, drop_cost, add_origin_id):
    """
    This function drops the ploy_cost/pwl_cost data
    related to the given buses.
    """
    for cost_elm in ["poly_cost", "pwl_cost"]:
        if len(net[cost_elm]):
            cost_backup = net[cost_elm].copy()
            # drop poly_cost and pwl_cost
            if drop_cost:
                net[cost_elm]["bus"] = None
                for elm in set(net[cost_elm].et.values):
                    idx = net[cost_elm].element.index[
                        (net[cost_elm].et == elm) & (net[cost_elm].element.isin(net[elm].index))
                    ]
                    net[cost_elm].loc[idx, "bus"] = net[elm].bus.loc[net[cost_elm].element.loc[idx]].values
                to_drop = net[cost_elm].index[net[cost_elm].bus.isin(buses) | net[cost_elm].bus.isnull()]
                net[cost_elm] = net[cost_elm].drop(to_drop)

            # add origin_id to cost df and corresponding elms
            if add_origin_id:
                ensure_origin_id(net, elms=set(net[cost_elm].et.values))
                if "et_origin_id" not in net[cost_elm].columns:
                    net[cost_elm]["et_origin_id"] = None
                    net[cost_elm]["origin_idx"] = None
                    net[cost_elm]["origin_seq"] = None
                for elm in set(net[cost_elm].et.values):
                    idx = net[cost_elm].index[net[cost_elm].et == elm]
                    net[cost_elm].loc[idx, "et_origin_id"] = (
                        net[elm].origin_id.loc[net[cost_elm].element.loc[idx]].values
                    )
                    net[cost_elm].loc[idx, "origin_idx"] = idx
                    net[cost_elm].loc[idx, "origin_seq"] = [cost_backup.index.tolist().index(t) for t in idx]


def match_cost_functions_and_eq_net(net: pandapowerNet, boundary_buses, eq_type):
    """
    This function makes the element indices in poly_cost/pwl_cost and the
    new element indices after merging to match.
    """
    for cost_elm in ["poly_cost", "pwl_cost"]:
        if len(net[cost_elm]):
            if "ward" not in eq_type:
                net[cost_elm] = net[cost_elm].sort_values(by=["origin_seq"])
                net[cost_elm].index = net[cost_elm]["origin_idx"].values
                for pc in net[cost_elm].itertuples():
                    new_idx = net[pc.et].index[net[pc.et].origin_id == pc.et_origin_id].values
                    net[cost_elm].loc[pc.Index, "element"] = new_idx[0]
            net[cost_elm] = net[cost_elm].drop(columns=["bus", "et_origin_id", "origin_idx", "origin_seq"])


def _check_network(net: pandapowerNet):
    """
    This function will perform some checks and modifications on the given grid model.

    Check inactive elements
    Check dc lines and replace by gen if exists
    Check controller names
    """
    # --- check inactive elements
    if "res_bus" in net and net.res_bus.vm_pu.isnull().any():
        logger.info(
            "There are some inactive buses. It is suggested to remove them using 'pandapower.drop_inactive_elements()' "
            "before starting the grid equivalent calculation."
        )

    # --- check and replace dclines by gens
    if "dcline" in net and len(net.dcline.query("in_service")) > 0:
        _add_dcline_gens(net)
        dcline_index = net.dcline.index.values
        net.dcline.loc[dcline_index, "in_service"] = False
        logger.info(f"replaced dcline {dcline_index} by gen elements")

    # --- check controller names
    if len(net.controller):
        for i in net.controller.index:
            et = net.controller.object[i].__dict__.get("element")
            if et is not None and len(net[et]) != len(set(net[et].name.values)):
                raise ValueError(
                    "if controllers are used, please give a name for every "
                    "element (" + et + "), and make sure the name is unique."
                )


def get_boundary_vp(net_eq, bus_lookups):
    v_boundary = net_eq.ext_grid
    p_boundary = (
        net_eq.res_ext_grid.values
        + net_eq.res_bus[["p_mw", "q_mvar"]].loc[bus_lookups["bus_lookup_pd"]["b_area_buses"]].values
    )
    p_boundary = pd.DataFrame(
        p_boundary, index=bus_lookups["bus_lookup_pd"]["b_area_buses"], columns=["p_mw", "q_mvar"]
    )
    return v_boundary, p_boundary


def adaptation_phase_shifter(net: pandapowerNet, v_boundary):
    target_buses = list(v_boundary.bus.values)
    phase_errors = v_boundary.va_degree.values - net.res_bus.va_degree[target_buses].values
    vm_errors = v_boundary.vm_pu.values - net.res_bus.vm_pu[target_buses].values
    branch_types = {"l": "line", "t": "trafo", "t3": "trafo3w"}
    excluded_tags = ("eq_", "_integrated_", "_separate_")
    for idx, lb in enumerate(target_buses):
        if abs(vm_errors[idx]) > 1e-6 or abs(phase_errors[idx]) > 1e-6:
            (hb,) = create_buses(
                net, 1, net.bus.vn_kv[lb] * (1 - vm_errors[idx]), name="phase_shifter_adapter_" + str(lb)
            )
            elm_dict = get_connected_elements_dict(net, lb, respect_switches=False)
            switches = elm_dict.pop("switch", [])
            moved = set()
            for e, e_list in elm_dict.items():
                for i in e_list:
                    if "name" in net[e]:
                        name = str(net[e].name[i])
                    else:
                        name = ""
                    if not any(tag in name for tag in excluded_tags):
                        if e in ["impedance", "line", "dcline", "tcsc"]:
                            if net[e].from_bus[i] == lb:
                                net[e].loc[i, "from_bus"] = hb
                            else:
                                net[e].loc[i, "to_bus"] = hb
                        elif e == "trafo":
                            if net[e].hv_bus[i] == lb:
                                net[e].loc[i, "hv_bus"] = hb
                            else:
                                net[e].loc[i, "lv_bus"] = hb
                        elif e == "trafo3w":
                            if net[e].hv_bus[i] == lb:
                                net[e].loc[i, "hv_bus"] = hb
                            elif net[e].mv_bus[i] == lb:
                                net[e].loc[i, "mv_bus"] = hb
                            else:
                                net[e].loc[i, "lv_bus"] = hb
                        elif e in [
                            "bus",
                            "load",
                            "sgen",
                            "gen",
                            "shunt",
                            "ward",
                            "xward",
                            "storage",
                            "motor",
                            "asymmetric_load",
                            "asymmetric_sgen",
                            "svc",
                            "ssc",
                            "measurement",
                        ]:
                            continue
                        else:
                            net[e].loc[i, "bus"] = hb
                        moved.add((e, i))
            for i in switches:
                if net.switch.et[i] == "b":
                    if not any(tag in str(net.switch.name[i]) for tag in excluded_tags):
                        col = "bus" if net.switch.bus[i] == lb else "element"
                        net.switch.loc[i, col] = hb
                elif (branch_types[net.switch.et[i]], net.switch.element[i]) in moved:
                    net.switch.loc[i, "bus"] = hb  # keep the switch at the terminal of its branch
            create_transformer_from_parameters(
                net,
                hb,
                lb,
                1e5,
                net.bus.vn_kv[hb] * (1 - vm_errors[idx]),
                net.bus.vn_kv[lb],
                vkr_percent=0,
                vk_percent=100,
                pfe_kw=0.0,
                i0_percent=0.0,
                shift_degree=-phase_errors[idx],
                name="phase_shifter_adapter_" + str(lb),
            )
    return net


def replace_motor_by_load(net: pandapowerNet, all_external_buses):
    """
    replace the 'external' motors by loads. The name is modified.
    e.g., "equivalent_MotorName_3" ("equivalent"+"original name"+"original index")
    """
    motors = net.motor.index[net.motor.bus.isin(all_external_buses)]
    for mi, m in net.motor.loc[motors].iterrows():
        p_mech = m.pn_mech_mw / (m.efficiency_percent / 100)
        p_mw = p_mech * m.loading_percent / 100 * m.scaling
        s = p_mw / m.cos_phi
        q_mvar = np.sqrt(s**2 - p_mw**2)
        li = create_load(
            net,
            m.bus,
            p_mw,
            q_mvar,
            sn_mva=s,
            scalling=m.scaling,
            in_service=m.in_service,
            name="equivalent_" + str(m["name"]) + "_" + str(mi),
        )
        p = p_mw if not np.isnan(net.res_bus.vm_pu[m.bus]) and m.in_service else 0.0
        q = q_mvar if not np.isnan(net.res_bus.vm_pu[m.bus]) and m.in_service else 0.0
        net.res_load.loc[li] = p, q
    net.motor = net.motor.drop(motors)
    if "res_motor" in net:
        net.res_motor = net.res_motor.drop(motors)
