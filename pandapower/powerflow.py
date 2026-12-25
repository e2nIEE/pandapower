# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

__all__ = []

import logging

from numpy import allclose, array, concatenate, int64, nan_to_num

from pandapower.auxiliary import (
    AlgorithmUnknown,
    LoadflowNotConverged,
    _add_auxiliary_elements,
    _clean_up,
    _remove_vsc_bipolar_aux,
)
from pandapower.build_branch import _calc_trafo3w_parameter, _calc_trafo_parameter
from pandapower.build_gen import _build_gen_ppc
from pandapower.network import pandapowerNet
from pandapower.pd2ppc import _calc_pq_elements_and_add_on_ppc, _pd2ppc, _ppc2ppci
from pandapower.pf.ppci_variables import _get_pf_variables_from_ppci
from pandapower.pf.run_bfswpf import _run_bfswpf
from pandapower.pf.run_dc_pf import _run_dc_pf
from pandapower.pf.run_helmpy_pf import _runpf_helmpy_pf
from pandapower.pf.run_newton_raphson_pf import _run_newton_raphson_pf
from pandapower.pf.runpf_pypower import _runpf_pypower
from pandapower.pf.transformer_thermal import calculate_transformer_temperatures, dt_minutes_from_options
from pandapower.pypower.bustypes import bustypes
from pandapower.pypower.idx_bus import VM
from pandapower.pypower.make_y_bus import makeYbus as makeYbus_pypower
from pandapower.pypower.pfsoln import pfsoln as pfsoln_pypower
from pandapower.results import (
    _copy_results_ppci_to_ppc,
    _extract_results,
    _ppci_bus_to_ppc,
    _ppci_other_to_ppc,
    init_results,
    verify_results,
)

logger = logging.getLogger(__name__)


def _powerflow(net: pandapowerNet, **kwargs):
    """
    Gets called by runpp or rundcpp with different arguments.
    """
    net["converged"] = False
    net["OPF_converged"] = False
    _add_auxiliary_elements(net)  # create gen elements for start and end buses of dcline
    try:
        _powerflow_with_auxiliary_elements(net, **kwargs)
    except Exception:
        # the auxiliary VSC of bipolar VSC must not stay in net.vsc if the power flow fails
        _remove_vsc_bipolar_aux(net)
        raise


def _powerflow_with_auxiliary_elements(net: pandapowerNet, **kwargs):
    """
    Runs the power flow after the auxiliary elements were added to net (see _powerflow).
    """
    # get infos from options
    ac = net["_options"]["ac"]
    algorithm = net["_options"]["algorithm"]

    if not ac or net["_options"]["init_results"]:
        verify_results(net, mode="pf" if ac else "dc")
    else:
        init_results(net)

    if (
        net["_options"]["voltage_depend_loads"]
        and algorithm not in ["nr", "bfsw"]
        and not (
            allclose(concatenate((net.load.const_z_p_percent.values, net.load.const_z_q_percent.values)), 0)
            and allclose(concatenate((net.load.const_z_p_percent.values, net.load.const_z_q_percent.values)), 0)
        )
    ):
        logger.error(f"pandapower powerflow does not support voltage depend loads for algorithm '{algorithm}'!")

    # clear lookups
    net._pd2ppc_lookups = {
        "bus": array([], dtype=int64),
        "bus_dc": array([], dtype=int64),
        "ext_grid": array([], dtype=int64),
        "gen": array([], dtype=int64),
        "branch": array([], dtype=int64),
        "branch_dc": array([], dtype=int64),
    }

    # convert pandapower net to ppc
    ppc, ppci = _pd2ppc(net, **kwargs)

    # store variables
    net["_ppc"] = ppc

    if "VERBOSE" not in kwargs:
        kwargs["VERBOSE"] = 0

    # ----- run the powerflow -----
    result = _run_pf_algorithm(ppci, net["_options"], **kwargs)
    # read the results (=ppci with results) to net
    _ppci_to_net(result, net)


def _recycled_powerflow(net: pandapowerNet, **kwargs):
    options = net["_options"]
    options["recycle"] = kwargs.get("recycle", None)
    options["init_vm_pu"] = "results"
    options["init_va_degree"] = "results"
    algorithm = options["algorithm"]
    ac = options["ac"]
    recycle = options["recycle"]
    ppci = {
        "bus": net["_ppc"]["internal"]["bus"],
        "gen": net["_ppc"]["internal"]["gen"],
        "branch": net["_ppc"]["internal"]["branch"],
        "baseMVA": net["_ppc"]["internal"]["baseMVA"],
        "internal": net["_ppc"]["internal"],
    }
    if algorithm not in ["nr", "iwamoto_nr"] and ac:
        raise ValueError("recycle is only available with Newton-Raphson power flow. Choose algorithm='nr'")

    ppc = net["_ppc"]
    ppc["success"] = False
    ppc["iterations"] = 0.0
    ppc["et"] = 0.0

    # with distributed slack, pfsoln writes the solved slack power to PD of the pq buses of xwards with slack weight
    # and to PG of the gens and ext_grids with slack weight. With such xwards, the next power flow must not start from
    # it: rebuild both from the elements (newtonpf evaluates Sbus from bus and gen in every iteration if
    # voltage-dependent loads are considered). Gens and ext_grids alone shift together and give the same result.
    xward = net["xward"]
    rebuild_slack = (
        ac
        and options["distributed_slack"]
        and "slack_weight" in xward.columns
        and bool((xward["in_service"].values & (xward["slack_weight"].values != 0)).any())
    )
    if recycle.get("bus_pq") or rebuild_slack:
        # update pq values in bus
        _calc_pq_elements_and_add_on_ppc(net, ppc)

    if recycle.get("trafo"):
        # update trafo in branch and Ybus
        lookup = net._pd2ppc_lookups["branch"]
        if "trafo" in lookup:
            _calc_trafo_parameter(
                net,
                ppc,
            )
        if "trafo3w" in lookup:
            _calc_trafo3w_parameter(net, ppc)

    if recycle.get("gen") or rebuild_slack:
        # updates the ppc["gen"] part
        _build_gen_ppc(net, ppc)
        ppc["gen"] = nan_to_num(ppc["gen"])

    ppci = _ppc2ppci(ppc, net, ppci=ppci)
    ppci["internal"] = net["_ppc"]["internal"]
    net["_ppc"] = ppc

    if not ac:
        # DC recycle
        result = _run_dc_pf(ppci, recycle)
        _ppci_to_net(result, net)
        return

    # run the Newton-Raphson power flow
    result = _run_newton_raphson_pf(ppci, options)
    ppc["success"] = ppci["success"]
    ppc["iterations"] = ppci["iterations"]
    ppc["et"] = ppci["et"]
    if options["only_v_results"]:
        _ppci_bus_to_ppc(result, ppc)
        _ppci_other_to_ppc(result, ppc, options["mode"])
        return
    # read the results from  result (==ppci) to net
    _ppci_to_net(result, net)


def _run_pf_algorithm(ppci, options, **kwargs):
    algorithm = options["algorithm"]
    ac = options["ac"]

    if ac:
        _, pv, pq = bustypes(ppci["bus"], ppci["gen"])
        # ----- run the powerflow -----
        if (
            pq.shape[0] == 0
            and pv.shape[0] == 0
            and not options["distributed_slack"]
            and len(ppci["svc"]) == 0
            and len(ppci["tcsc"]) == 0
            and len(ppci["ssc"]) == 0
            and len(ppci["vsc"]) == 0
        ):
            # ommission not correct if distributed slack is used or facts devices are present
            result = _bypass_pf_and_set_results(ppci)
        elif algorithm == "bfsw":  # forward/backward sweep power flow algorithm
            result = _run_bfswpf(ppci, options, **kwargs)
        elif algorithm in ["nr", "iwamoto_nr"]:
            result = _run_newton_raphson_pf(ppci, options)
        elif algorithm in ["fdbx", "fdxb", "gs"]:  # algorithms existing within pypower
            result = _runpf_pypower(ppci, options, **kwargs)[0]
        elif algorithm == "helm":
            result = _runpf_helmpy_pf(ppci, options, **kwargs)
        else:
            raise AlgorithmUnknown(f"Algorithm {algorithm} is unknown!")
    else:
        result = _run_dc_pf(ppci, options["recycle"])

    return result


def _ppci_to_net(result, net):
    # reads the results from result (== ppci with results) to pandapower net

    mode = net["_options"]["mode"]
    # ppci doesn't contain out of service elements, but ppc does -> copy results accordingly
    ppc = net["_ppc"]
    result = _copy_results_ppci_to_ppc(result, ppc, mode)

    # raise if PF was not successful. If DC -> success is always 1
    if result["success"] != 1:
        _clean_up(net, res=False)
        algorithm = net["_options"]["algorithm"]
        max_iteration = net["_options"]["max_iteration"]
        raise LoadflowNotConverged(f"Power Flow {algorithm} did not converge after {max_iteration} iterations!")
    else:
        net["_ppc"] = result
        net["converged"] = True

    _extract_results(net, result)
    _clean_up(net)

    # transformer thermal model is post-processing: it consumes the solved loading and does not
    # influence the power flow. It must run after the results were extracted.
    if net["_options"].get("tdpf", False):
        calculate_transformer_temperatures(net, dt_minutes=dt_minutes_from_options(net["_options"]))


def _bypass_pf_and_set_results(ppci):
    Ybus, Yf, Yt = makeYbus_pypower(ppci["baseMVA"], ppci["bus"], ppci["branch"])
    baseMVA, bus, gen, branch, svc, tcsc, ssc, vsc, ref, *_, ref_gens = _get_pf_variables_from_ppci(ppci)
    V = ppci["bus"][:, VM]
    bus, gen, branch = pfsoln_pypower(baseMVA, bus, gen, branch, svc, tcsc, ssc, vsc, Ybus, Yf, Yt, V, ref, ref_gens)
    ppci["bus"], ppci["gen"], ppci["branch"] = bus, gen, branch
    ppci["success"] = True
    ppci["iterations"] = 1
    ppci["et"] = 0
    return ppci
