# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


import logging
import warnings
from sys import stdout

from numpy import allclose, concatenate, pi
from scipy.sparse import csr_matrix as sparse

from pandapower.auxiliary import OPFNotConverged, _add_auxiliary_elements, _clean_up
from pandapower.network import pandapowerNet
from pandapower.pd2ppc import _pd2ppc
from pandapower.pf.run_newton_raphson_pf import _run_newton_raphson_pf
from pandapower.pypower.add_userfcn import add_userfcn
from pandapower.pypower.idx_brch import BR_X
from pandapower.pypower.idx_bus import BUS_TYPE, REF, VA, VM
from pandapower.pypower.opf import opf
from pandapower.pypower.pipsopf_solver import _no_load_angles
from pandapower.pypower.ppoption import ppoption
from pandapower.pypower.printpf import printpf
from pandapower.results import _copy_results_ppci_to_ppc, _extract_results, init_results, verify_results

logger = logging.getLogger(__name__)


def _optimal_powerflow(net: pandapowerNet, verbose, suppress_warnings, **kwargs):
    ac = net["_options"]["ac"]
    init = net["_options"]["init"]

    if "OPF_FLOW_LIM" not in kwargs:
        kwargs["OPF_FLOW_LIM"] = 2

    if net["_options"]["voltage_depend_loads"] and not (
        allclose(concatenate((net.load.const_z_p_percent.values, net.load.const_z_q_percent.values)), 0)
        and allclose(concatenate((net.load.const_i_p_percent.values, net.load.const_i_q_percent.values)), 0)
    ):
        logger.error("pandapower optimal_powerflow does not support voltage depend loads.")

    ppopt = ppoption(VERBOSE=verbose, PF_DC=not ac, INIT=init, **kwargs)
    net["OPF_converged"] = False
    net["converged"] = False
    _add_auxiliary_elements(net)

    if not ac or net["_options"]["init_results"]:
        verify_results(net)
    else:
        init_results(net, "opf")

    ppc, ppci = _pd2ppc(net)

    if not ac:
        ppci["bus"][:, VM] = 1.0
    net["_ppc_opf"] = ppci
    if len(net.dcline) > 0:
        ppci = add_userfcn(ppci, "formulation", _add_dcline_constraints, args=net)

    if init == "pf":
        ppci = _run_pf_before_opf(net, ppci)
        if not ppci["success"]:
            logger.warning("The power flow before the OPF did not converge. The OPF uses a flat start instead.")
            ppopt["INIT"] = "flat"
    if suppress_warnings:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = opf(ppci, ppopt)
    else:
        result = opf(ppci, ppopt)

    if verbose:
        ppopt["OUT_ALL"] = 1
        printpf(
            baseMVA=result["baseMVA"],
            bus=result["bus"],
            gen=result["gen"],
            branch=result["branch"],
            f=result["f"],
            success=result["success"],
            et=result["et"],
            fd=stdout,
            ppopt=ppopt,
        )

    if not result["success"]:
        _clean_up(net)
        raise OPFNotConverged("Optimal Power Flow did not converge!")

    # ppci doesn't contain out of service elements, but ppc does -> copy results accordingly
    mode = net["_options"]["mode"]
    result = _copy_results_ppci_to_ppc(result, ppc, mode=mode)

    net["OPF_converged"] = True
    _extract_results(net, result)
    _clean_up(net)


def _add_dcline_constraints(om, net):
    ppc = om.get_ppc()
    ndc = net.dcline.in_service.sum()  # number of in-service DC lines
    if ndc > 0:
        ng = ppc["gen"].shape[0]  # number of total gens
        Adc = sparse((ndc, ng))
        gen_lookup = net._pd2ppc_lookups["gen"]

        dcline_gens_from = net.gen.index[-2 * ndc :: 2]
        dcline_gens_to = net.gen.index[-2 * ndc + 1 :: 2]
        for i, (f, t, loss, active) in enumerate(
            zip(dcline_gens_from, dcline_gens_to, net.dcline.loss_percent.values, net.dcline.in_service.values)
        ):
            if active:
                Adc[i, gen_lookup[f]] = 1.0 + loss / 100
                Adc[i, gen_lookup[t]] = 1.0

        # constraints
        nL0 = -net.dcline.loss_mw.values  # absolute losses
        #    L1  = -net.dcline.loss_percent.values * 1e-2 #relative losses
        #    Adc = sparse(hstack([zeros((ndc, ng)), diag(1-L1), eye(ndc)]))

        # add them to the model
        om = om.add_constraints("dcline", Adc, nL0, nL0, ["Pg"])


def _run_pf_before_opf(net: pandapowerNet, ppci):
    net._options["tolerance"] = 1e-8
    net._options["max_iteration"] = 10
    net._options["algorithm"] = "nr"
    # like runpp with init="auto": the phase shifts of transformers can prevent convergence from a flat start
    net._options["init_va_degree"] = "dc" if net._options["calculate_voltage_angles"] else "flat"
    if net._options["calculate_voltage_angles"] and (ppci["branch"][:, BR_X] == 0).any():
        # a DC power flow cannot represent a branch without reactance: start with the angles without load instead.
        # Every reference bus keeps its own angle.
        net._options["init_va_degree"] = "flat"
        not_ref = ppci["bus"][:, BUS_TYPE] != REF
        ppci["bus"][not_ref, VA] = _no_load_angles(ppci["bus"], ppci["branch"])[not_ref] * (180 / pi)
    return _run_newton_raphson_pf(ppci, net["_options"])
