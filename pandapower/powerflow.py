# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import pandas as pd
from numpy import nan_to_num, array, allclose, asarray, int64, concatenate

from pandapower.auxiliary import LoadflowNotConverged, AlgorithmUnknown, _clean_up, _add_auxiliary_elements, \
    _remove_vsc_bipolar_aux
from pandapower.build_branch import _calc_trafo_parameter, _calc_trafo3w_parameter
from pandapower.build_gen import _build_gen_ppc
from pandapower.pd2ppc import _pd2ppc, _calc_pq_elements_and_add_on_ppc, _ppc2ppci
from pandapower.pf.ppci_variables import _get_pf_variables_from_ppci
from pandapower.pf.run_bfswpf import _run_bfswpf
from pandapower.pf.run_dc_pf import _run_dc_pf
from pandapower.pf.run_newton_raphson_pf import _run_newton_raphson_pf
from pandapower.pf.runpf_pypower import _runpf_pypower
from pandapower.pf.run_helmpy_pf import _runpf_helmpy_pf
from pandapower.pypower.bustypes import bustypes
from pandapower.pypower.idx_bus import VM, VA
from pandapower.pypower.makeYbus import makeYbus as makeYbus_pypower
from pandapower.pypower.pfsoln import pfsoln as pfsoln_pypower
from pandapower.results import _extract_results, _copy_results_ppci_to_ppc, init_results, \
    verify_results, _ppci_bus_to_ppc, _ppci_other_to_ppc

import logging

logger = logging.getLogger(__name__)


def _powerflow(net, **kwargs):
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


def _powerflow_with_auxiliary_elements(net, **kwargs):
    # get infos from options
    ac = net["_options"]["ac"]
    algorithm = net["_options"]["algorithm"]

    if not ac or net["_options"]["init_results"]:
        verify_results(net, mode='pf' if ac else 'dc')
    else:
        init_results(net)

    if net["_options"]["voltage_depend_loads"] and algorithm not in ['nr', 'bfsw'] and not (
            allclose(concatenate((net.load.const_z_p_percent.values, net.load.const_z_q_percent.values)), 0) and
            allclose(concatenate((net.load.const_z_p_percent.values, net.load.const_z_q_percent.values)), 0)):
        logger.error(("pandapower powerflow does not support voltage depend loads for algorithm "
                      "'%s'!") % algorithm)

    # clear lookups
    net._pd2ppc_lookups = {"bus": array([], dtype=int64), "bus_dc": array([], dtype=int64),
                           "ext_grid": array([], dtype=int64), "gen": array([], dtype=int64),
                           "branch": array([], dtype=int64), "branch_dc": array([], dtype=int64)}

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


def _update_ext_grid_va_in_ppc(net, ppc, va_degree):
    """
    Updates the voltage angles (va_degree) of the external grids in the ppc bus matrix
    without rebuilding the ppc.

    :param net: the pandapower net
    :param ppc: the ppc in which the ext_grid voltage angles are updated
    :param va_degree: a pandas Series with the new voltage angles. The index of the Series
        must match the index of net.ext_grid, otherwise an array-like with one value
        per in-service ext_grid (in the order of net.ext_grid) can be given.
    """
    eg_is = net["_is_elements"]["ext_grid"]
    bus_lookup = net["_pd2ppc_lookups"]["bus"]
    eg_buses = bus_lookup[net["ext_grid"]["bus"].values[eg_is]]
    if isinstance(va_degree, pd.Series):
        va_degree = va_degree.reindex(net["ext_grid"].index[eg_is]).values
        if pd.isnull(va_degree).any():
            missing = net["ext_grid"].index[eg_is][pd.isnull(va_degree)]
            raise ValueError("recycle['ext_grid_va']: va_degree values are missing for the "
                             "ext_grids with the indexes %s" % missing)
    else:
        va_degree = asarray(va_degree, dtype=float)
        if len(va_degree) != len(eg_buses):
            raise ValueError("recycle['ext_grid_va']: the number of va_degree values (%i) does "
                             "not match the number of in-service ext_grids (%i)"
                             % (len(va_degree), len(eg_buses)))
    ppc["bus"][eg_buses, VA] = va_degree


def _recycled_powerflow(net, **kwargs):
    options = net["_options"]
    options["recycle"] = kwargs.get("recycle", None)
    options["init_vm_pu"] = "results"
    options["init_va_degree"] = "results"
    algorithm = options["algorithm"]
    ac = options["ac"]
    recycle = options["recycle"]
    ppci = {"bus": net["_ppc"]["internal"]["bus"],
            "gen": net["_ppc"]["internal"]["gen"],
            "branch": net["_ppc"]["internal"]["branch"],
            "baseMVA": net["_ppc"]["internal"]["baseMVA"],
            "internal": net["_ppc"]["internal"],
            }
    if algorithm not in ['nr', 'iwamoto_nr'] and ac:
        raise ValueError("recycle is only available with Newton-Raphson power flow. Choose "
                         "algorithm='nr'")

    ppc = net["_ppc"]
    ppc["success"] = False
    ppc["iterations"] = 0.
    ppc["et"] = 0.

    if "bus_pq" in recycle and recycle["bus_pq"]:
        # update pq values in bus
        _calc_pq_elements_and_add_on_ppc(net, ppc)

    if "trafo" in recycle and recycle["trafo"]:
        # update trafo in branch and Ybus
        lookup = net._pd2ppc_lookups["branch"]
        if "trafo" in lookup:
            _calc_trafo_parameter(net, ppc,)
        if "trafo3w" in lookup:
            _calc_trafo3w_parameter(net, ppc)


    _add_auxiliary_elements(net)  # LL, 03.08.2026
    from pandapower.results import init_element  # ...
    init_element(net, 'gen')  # ...

    if "gen" in recycle and recycle["gen"]:
        # updates the ppc["gen"] part

#        _add_auxiliary_elements(net)  # LL, 03.08.2026
#        from pandapower.results import init_element # ...
#        init_element(net, 'gen') # ...

        _build_gen_ppc(net, ppc)
        ppc["gen"] = nan_to_num(ppc["gen"])

    if recycle.get("ext_grid_va") is not None:
        # updates the ext_grid voltage angles in ppc["bus"] without rebuilding the ppc
        _update_ext_grid_va_in_ppc(net, ppc, recycle["ext_grid_va"])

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
        if pq.shape[0] == 0 and pv.shape[0] == 0 and not options['distributed_slack'] \
                and len(ppci["svc"]) == 0 and len(ppci["tcsc"]) == 0 and len(ppci["ssc"]) == 0 and len(ppci["vsc"]) == 0:
            # ommission not correct if distributed slack is used or facts devices are present
            result = _bypass_pf_and_set_results(ppci, options)
        elif algorithm == 'bfsw':  # forward/backward sweep power flow algorithm
            result = _run_bfswpf(ppci, options, **kwargs)
        elif algorithm in ['nr', 'iwamoto_nr']:
            result = _run_newton_raphson_pf(ppci, options)
        elif algorithm in ['fdbx', 'fdxb', 'gs']:  # algorithms existing within pypower
            result = _runpf_pypower(ppci, options, **kwargs)[0]
        elif algorithm == 'helm':
            result = _runpf_helmpy_pf(ppci, options, **kwargs)
        else:
            raise AlgorithmUnknown("Algorithm {0} is unknown!".format(algorithm))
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
        raise LoadflowNotConverged("Power Flow {0} did not converge after "
                                   "{1} iterations!".format(algorithm, max_iteration))
    else:
        net["_ppc"] = result
        net["converged"] = True

    _extract_results(net, result)
    _clean_up(net)


def _bypass_pf_and_set_results(ppci, options):
    Ybus, Yf, Yt = makeYbus_pypower(ppci["baseMVA"], ppci["bus"], ppci["branch"])
    baseMVA, bus, gen, branch, svc, tcsc, ssc, vsc, ref, *_, ref_gens = _get_pf_variables_from_ppci(ppci)
    V = ppci["bus"][:, VM]
    bus, gen, branch = pfsoln_pypower(baseMVA, bus, gen, branch, svc, tcsc, ssc, vsc, Ybus, Yf, Yt, V, ref, ref_gens)
    ppci["bus"], ppci["gen"], ppci["branch"] = bus, gen, branch
    ppci["success"] = True
    ppci["iterations"] = 1
    ppci["et"] = 0
    return ppci
